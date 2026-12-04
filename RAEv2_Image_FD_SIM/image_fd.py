"""Differentiable image FD-SIM, streaming warm-start and independent fresh FD."""
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from fd_vendor.losses import compute_frechet_distance_loss, diff_all_gather, precompute_sigma_ref_sqrt
from fd_vendor.queue import FeatureQueue
from fd_vendor.repr_models import load_repr_model
from generator import generate_latent


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def require_finite(flag, message):
    ok = flag.detach().to(torch.int32)
    if world() > 1:
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise FloatingPointError(message)


def read_reference(path, dim, device):
    with np.load(path, allow_pickle=False) as stats:
        mu, sigma = (torch.as_tensor(stats[k], device=device, dtype=torch.float64) for k in ("mu", "sigma"))
    if mu.shape != (dim,) or sigma.shape != (dim, dim):
        raise ValueError(f"Unexpected primary feature statistics in {path}: {mu.shape}, {sigma.shape}")
    if not (torch.isfinite(mu).all() and torch.isfinite(sigma).all()):
        raise ValueError(f"Nonfinite reference: {path}")
    return mu, (sigma + sigma.T) * 0.5


class Judge:
    def __init__(self, net, mu, sigma, beta, count):
        self.net = net.eval().requires_grad_(False)
        self.mu, self.sigma = mu, sigma
        self.sqrt = precompute_sigma_ref_sqrt(sigma)
        self.queue = FeatureQueue(count, mu.numel(), ema_beta=beta).to(mu.device)

    def distance(self, mu, sigma):
        return compute_frechet_distance_loss(self.mu, self.sigma, mu=mu, sigma=sigma,
                                             sigma_ref_sqrt=self.sqrt)


def make_judges(cfg, stats_dir, device):
    result = {}
    for name, spec in cfg.judges.items():
        mu, sigma = read_reference(Path(stats_dir) / spec.stats, spec.dim, device)
        net, dim, _, _ = load_repr_model(spec.model, device=device, target_size=spec.size)
        if dim != spec.dim:
            raise ValueError(f"{name}: extractor dimension {dim}, configured {spec.dim}")
        result[name] = Judge(net, mu, sigma, cfg.beta, cfg.warm_images)
    return result


def features(ddt, decoder, judges, noise, labels, recompute=False, clamp_rgb=True):
    def run(func, arg):
        return checkpoint(func, arg, use_reentrant=False) if recompute else func(arg)

    with amp(noise.device):
        latent = generate_latent(ddt, noise, labels)
        rgb = run(decoder.decode, latent)
        require_finite(torch.isfinite(rgb).all() & torch.isfinite(latent).all(), "Invalid latent or decoded RGB")
        images = rgb.clamp(0, 1) if clamp_rgb else rgb
        feats = {name: run(judge.net, images)[0].float().contiguous() for name, judge in judges.items()}
    for name, f in feats.items():
        require_finite(torch.isfinite(f).all(), f"Invalid {name} features")
    with torch.no_grad():
        metrics = {"clamped_fraction": ((rgb < 0) | (rgb > 1)).float().mean(),
                   "latent_std": latent.detach().float().std()}
    return feats, metrics


@torch.no_grad()
def collect(ddt, decoder, judges, shape, classes, device, total, batch, seed, *, warm, clamp_rgb=True):
    """All ranks see exactly total generated samples; padding never enters the moments."""
    queues = {name: (j.queue if warm else FeatureQueue(total, j.mu.numel(), ema_beta=j.queue.ema_beta).to(device))
              for name, j in judges.items()}
    rng = torch.Generator(device=device).manual_seed(seed + rank())
    was_training = ddt.training
    ddt.eval()
    try:
        for name, queue in queues.items():
            if queue._ema_count.item():
                raise ValueError(f"{name} moments already initialized")
        for start in range(0, total, batch * world()):
            count = min(batch * world(), total - start)
            noise = torch.randn(batch, *shape, device=device, generator=rng)
            if warm:
                y = torch.randint(classes, (batch,), device=device, generator=rng)
            else:
                y = (start + rank() * batch + torch.arange(batch, device=device)) % classes
            local, _ = features(ddt, decoder, judges, noise, y, clamp_rgb=clamp_rgb)
            for name, queue in queues.items():
                queue.accumulate_batch(diff_all_gather(local[name])[:count])
            done = start + count
            if rank() == 0 and total >= 1000 and (done == total or start // 2000 != done // 2000):
                print(f"{'warm-start' if warm else 'fresh FD'}: {done}/{total}", flush=True)
        metrics = {}
        for name, queue in queues.items():
            if queue._ema_count.item() != total:
                raise RuntimeError("Incorrect global feature count")
            queue._finalize_streaming_init()
            require_finite(torch.isfinite(queue.m2_ema).all() & torch.isfinite(queue.mu_ema).all(),
                           f"Invalid {name} moments")
            if not warm:
                mu = queue.mu_ema
                sigma = (queue.m2_ema - torch.outer(mu, mu)) * (total / (total - 1))
                metrics["fresh_fd_" + name] = judges[name].distance(mu, sigma).item()
        return metrics
    finally:
        ddt.train(was_training)


def update(ddt, decoder, judges, noise, labels, optimizer, cfg):
    optimizer.zero_grad(set_to_none=True)
    local, metrics = features(ddt, decoder, judges, noise, labels, cfg.checkpoint_activations,
                              clamp_rgb=getattr(cfg, "clamp_training_rgb", True))
    gathered = {name: diff_all_gather(feat) for name, feat in local.items()}
    terms = []
    for name, judge in judges.items():
        mu, sigma = judge.queue.build_feats_stats(gathered[name])
        try:
            fd = judge.distance(mu, sigma)
        except torch.linalg.LinAlgError:
            fd = mu.new_tensor(float("nan"))
        require_finite(torch.isfinite(fd), f"Invalid {name} FD or covariance eigendecomposition")
        terms.append(fd / (fd.detach() + cfg.fd_eps))
        metrics["fd_" + name] = fd.detach()
    loss = torch.stack(terms).sum()
    require_finite(torch.isfinite(loss), "Nonfinite FD-SIM before backward")
    # Official gather returns the local gradient slice. DDP averages parameter gradients.
    scale = world() if cfg.ddp_loss_scale == "world" else 1
    (loss * scale).backward()
    params = [p for p in ddt.parameters() if p.grad is not None]
    if cfg.grad_clip:
        grad = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
    else:
        grad = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params])))
    require_finite(torch.isfinite(grad), "Nonfinite gradient; stopping before optimizer or moment updates")
    optimizer.step()
    for name, judge in judges.items():
        judge.queue.enqueue(gathered[name].detach())
    return dict(metrics, loss=loss.detach(), grad_norm=grad.detach())
