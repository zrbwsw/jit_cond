"""torchrun entry for one-step DDT post-training, independent FD and latent/RGB sampling."""
import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.utils import save_image

from generator import RAEV2, ROOT, build_ddt, generate_latent, load_ddt, load_decoder, read_config, read_stage2
from image_fd import amp, collect, make_judges, rank, read_reference, update, world


def atomic_save(value, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rng_state(device):
    algo, keys, pos, gauss, cached = np.random.get_state()
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                python=random.getstate(), numpy=(algo, keys.tolist(), pos, gauss, cached))


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    algo, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))


class WeightEMA:
    """EDM weight averages on rank zero, after the synchronized optimizer update."""
    def __init__(self, model, halflives, restored=None):
        self.params = {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}
        self.shadows = {}
        for half in halflives:
            self.shadows[half] = {
                k: p.clone() if restored is None else restored[half][k].to(p)
                for k, p in self.params.items()
            }

    @torch.no_grad()
    def update(self, step, batch):
        params = list(self.params.values())
        for half, shadow in self.shadows.items():
            half_images = min(1000 * half, 0.05 * step * batch)
            decay = 0.5 ** (batch / half_images)
            torch._foreach_lerp_(list(shadow.values()), params, 1 - decay)


def save_run(out, model, opt, sched, judges, protocol, ema, step, device):
    local = rng_state(device)
    states = [None] * world() if rank() == 0 else None
    if world() > 1:
        dist.gather_object(local, states, dst=0)
    else:
        states = [local]
    if rank() == 0:
        weights = model.state_dict()
        # Stock RAEv2 accepts a bare strict state dict (its 'model' branch raises).
        cfg = protocol["config"]
        if step % cfg.get("export_every", cfg["save_every"]) == 0 or step == cfg["steps"]:
            atomic_save(weights, out / f"ddt-step-{step:06d}.pt")
        if ema and step == cfg["steps"]:
            for half, shadow in ema.shadows.items():
                atomic_save({**weights, **shadow}, out / f"ddt-edm{half}-step-{step:06d}.pt")
        atomic_save(dict(format="image-fd-sim-v1", model=weights, optimizer=opt.state_dict(),
                         weight_ema=ema.shadows if ema else {},
                         scheduler=sched.state_dict(), step=step, protocol=protocol, rng=states,
                         moments={k: j.queue.state_dict() for k, j in judges.items()}), out / "last.pt")
    if world() > 1:
        dist.barrier()


def lr_scale(index, steps, warmup):
    if index < warmup:
        return (index + 1) / warmup
    progress = (index - warmup) / max(steps - warmup - 1, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))


def log(out, **values):
    if rank() == 0:
        line = json.dumps(values, allow_nan=False)
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")


@torch.no_grad()
def preview(model, decoder, shape, classes, device, seed, path, generate=generate_latent):
    rng = torch.Generator(device=device).manual_seed(seed)
    was_training = model.training
    model.eval()
    try:
        # Keep this diagnostic small even when the H200 training batch is large.
        samples = []
        for label in torch.linspace(0, classes - 1, 8, device=device).long():
            noise = torch.randn(1, *shape, device=device, generator=rng)
            with amp(device):
                samples.append(decoder.decode(generate(model, noise, label[None])).float().clamp(0, 1))
        save_image(torch.cat(samples), path, nrow=4)
    finally:
        model.train(was_training)


def baseline_previews(model, decoder, shape, classes, device, seed, out):
    from stage2.transport import create_sampler, create_transport
    from utils.guidance_utils import get_model_forward_fn

    original = read_stage2(RAEV2 / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml")
    shift = math.sqrt(original.misc.time_dist_shift_dim / original.misc.time_dist_shift_base)
    transport = create_transport(original.transport, shift)
    guidance = original.guidance
    model_fn, kwargs = get_model_forward_fn(model, guidance)
    ode = create_sampler(transport, guidance).sample_ode(num_steps=original.sampler.num_steps)

    def multistep(ddt, noise, labels):
        context = torch.cat([labels, torch.full_like(labels, classes)])
        pair = ode(torch.cat([noise, noise]), model_fn, context=context, attn_mask=None, **kwargs)[-1]
        return pair.chunk(2)[0]

    out.mkdir(parents=True, exist_ok=True)
    preview(model, decoder, shape, classes, device, seed, out / "baseline-multistep.png", multistep)
    preview(model, decoder, shape, classes, device, seed, out / "baseline-one-step.png")


def validate(cfg):
    positive = ("global_batch", "steps", "warm_images", "inference_batch_per_rank", "fd_eps",
                "lr", "log_every", "save_every")
    if any(cfg[k] <= 0 for k in positive) or cfg.grad_clip < 0 or not 0 < cfg.beta < 1 or cfg.warm_images < 2:
        raise ValueError("Invalid batch, step, warm-start, FD or optimizer parameters")
    if any(h <= 0 for h in cfg.get("ema_halflife_kimg", [])) or cfg.get("export_every", cfg.save_every) <= 0:
        raise ValueError("Weight EMA half-lives and checkpoint export interval must be positive")
    if cfg.global_batch % world() or not 0 <= cfg.warmup < cfg.steps:
        raise ValueError("global_batch must be divisible by world size; require 0 <= warmup < steps")
    if cfg.ddp_loss_scale not in ("world", 1) or min(cfg.sample_every, cfg.eval_every) < 0 or cfg.eval_images < 2:
        raise ValueError("Invalid DDP loss scale or evaluation settings")


def train(args, cfg, arch, device):
    validate(cfg)
    out = args.output
    if not args.resume and (out / "last.pt").exists():
        raise FileExistsError(f"Training checkpoint exists at {out}/last.pt; use --resume or a new output")
    out.mkdir(parents=True, exist_ok=True)
    shape, classes = arch.misc.latent_size, arch.misc.num_classes
    protocol = dict(config=OmegaConf.to_container(cfg, resolve=True), world=world(), model_config=digest(args.config),
                    decoder=digest(args.decoder), normalization=digest(args.norm_stats),
                    references={k: digest(args.stats_dir / j.stats) for k, j in cfg.judges.items()})
    saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True) if args.resume else None
    extending = False
    if saved is not None:
        if saved.get("format") != "image-fd-sim-v1":
            raise ValueError("Unrecognized FD checkpoint format")
        previous = saved["protocol"]
        previous_steps = previous["config"]["steps"]
        extending = cfg.steps > previous_steps
        expected = dict(previous, config=dict(previous["config"], steps=cfg.steps)) if extending else previous
        if expected != protocol:
            raise ValueError("FD checkpoint protocol differs from this run")
    model = build_ddt(arch, saved["model"], device) if saved else load_ddt(arch, args.weights, device)
    if cfg.get("compile_ddt", False):
        model.compile()
    log(out, event="generator", weights=str(args.resume or args.weights), nfe=arch.sampler.num_steps,
        cfg_scale=arch.guidance.cfg.scale, ig_scale=model.ig_scale, base_head_trainable=model.base_final_layer.linear.weight.requires_grad,
        global_batch=cfg.global_batch, steps=cfg.steps)
    wrapped = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                  broadcast_buffers=False, gradient_as_bucket_view=True) if world() > 1 else model
    decoder = load_decoder(arch, args.decoder, args.norm_stats, device)
    judges = make_judges(cfg, args.stats_dir, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                            betas=tuple(cfg.betas), weight_decay=0.0)
    ema = None
    if rank() == 0 and cfg.get("ema_halflife_kimg"):
        ema = WeightEMA(model, cfg.ema_halflife_kimg, saved["weight_ema"] if saved else None)
    start = saved["step"] if saved else 0
    if saved:
        opt.load_state_dict(saved["optimizer"])
    # LambdaLR initializes the upcoming update at index 'start', using the restored AdamW base LR.
    def schedule(i):
        if cfg.get("upstream_schedule", False):
            if i < cfg.warmup:
                return i / cfg.warmup
            return 0.5 * (1 + math.cos(math.pi * min(i - cfg.warmup, cfg.steps - cfg.warmup) / (cfg.steps - cfg.warmup)))
        return lr_scale(i, cfg.steps, cfg.warmup)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule, last_epoch=start - 1)
    if saved:
        if extending:
            log(out, event="extend_schedule", step=start, previous_steps=previous_steps, steps=cfg.steps,
                previous_lr=saved["optimizer"]["param_groups"][0]["lr"], next_lr=opt.param_groups[0]["lr"])
        else:
            sched.load_state_dict(saved["scheduler"])
        for name, judge in judges.items():
            judge.queue.load_state_dict(saved["moments"][name], strict=True)
            if judge.queue._ema_count.item() != cfg.warm_images:
                raise ValueError(f"Incomplete restored {name} moments")
        restore_rng(saved["rng"][rank()], device)
        del saved
    else:
        collect(model, decoder, judges, shape, classes, device, cfg.warm_images,
                cfg.get("warm_batch_per_rank", cfg.inference_batch_per_rank),
                cfg.seed + 10_000, warm=True)
        save_run(out, model, opt, sched, judges, protocol, ema, 0, device)
    log(out, event="resume" if args.resume else "warm_start", step=start, global_count=cfg.warm_images)
    wrapped.train()
    last_log, timer = start, time.monotonic()
    n = cfg.global_batch // world()
    if cfg.sample_every and start == 0 and rank() == 0:
        preview(model, decoder, shape, classes, device, cfg.seed + 1000, out / "preview-000000.png")
    for step in range(start + 1, cfg.steps + 1):
        noise = torch.randn(n, *shape, device=device)
        labels = torch.randint(classes, (n,), device=device)
        lr = opt.param_groups[0]["lr"]
        values = update(wrapped, decoder, judges, noise, labels, opt, cfg)
        if ema:
            ema.update(step, cfg.global_batch)
        if step == start + 1 and model.ig_scale > 1:
            values["grad_full_head"] = model.final_layer.linear.weight.grad.norm()
            values["grad_base_head"] = model.base_final_layer.linear.weight.grad.norm()
        sched.step()
        if step == start + 1 or step % cfg.log_every == 0 or step == cfg.steps:
            for key in ("latent_std", "clamped_fraction"):
                if world() > 1:
                    dist.all_reduce(values[key])
                    values[key] /= world()
            log(out, step=step, lr=lr, **{k: v.item() for k, v in values.items()},
                images_per_second=(step-last_log)*cfg.global_batch/(time.monotonic()-timer),
                peak_gpu_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else 0.)
            last_log, timer = step, time.monotonic()
        if step % cfg.save_every == 0 or step == cfg.steps:
            save_run(out, model, opt, sched, judges, protocol, ema, step, device)
        if cfg.sample_every and step % cfg.sample_every == 0 and rank() == 0:
            preview(model, decoder, shape, classes, device, cfg.seed + 1000, out / f"preview-{step:06d}.png")
        if cfg.eval_every and step % cfg.eval_every == 0:
            scores = collect(model, decoder, judges, shape, classes, device, cfg.eval_images,
                             cfg.inference_batch_per_rank, cfg.seed + 20_000, warm=False)
            log(out, step=step, fresh_images=cfg.eval_images, **scores)


@torch.no_grad()
def sample(args, model, decoder, shape, classes, device, batch, seed):
    from torchvision.io import write_png
    ids = range(rank(), args.count, world())
    rng = torch.Generator(device=device).manual_seed(seed + rank())
    args.output.mkdir(parents=True, exist_ok=True)
    pattern = "latents-*.pt" if decoder is None else "*.png"
    if any(args.output.glob(pattern)):
        raise FileExistsError(f"Sampling destination already contains {pattern}: {args.output}")
    if world() > 1:
        dist.barrier()
    for start in range(0, len(ids), batch):
        shard = ids[start:start + batch]
        indices = torch.tensor(list(shard), device=device)
        labels = indices % classes
        noise = torch.randn(len(shard), *shape, generator=rng, device=device)
        with amp(device):
            g = generate_latent(model, noise, labels)
            if decoder is not None:
                rgb = decoder.decode(g).float().clamp(0, 1).mul_(255).round_().byte().cpu()
        if decoder is None:
            atomic_save(dict(ids=indices.cpu(), labels=labels.cpu(), normalized_latents=g.cpu()),
                        args.output / f"latents-{shard.start:06d}.pt")
        else:
            for i, pixels in zip(shard, rgb):
                write_png(pixels, str(args.output / f"{i:06d}.png"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "train", "fresh", "sample", "latent", "baselines"))
    p.add_argument("--config", type=Path, default=ROOT / "configs/ddt-xl-k7-1nfe.yaml")
    p.add_argument("--fd-config", type=Path, default=ROOT / "configs/image_sim.yaml")
    p.add_argument("--only-inception", action="store_true", help="use the Table 3 FD-Inception objective")
    p.add_argument("--weights", type=Path, help="official DDT or exported FD weights")
    p.add_argument("--resume", type=Path)
    p.add_argument("--decoder", type=Path)
    p.add_argument("--norm-stats", type=Path)
    p.add_argument("--stats-dir", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/image_fd_sim")
    p.add_argument("--count", type=int)
    p.add_argument("overrides", nargs="*", help="FD config overrides, e.g. global_batch=128")
    args = p.parse_intermixed_args()
    cfg = OmegaConf.load(args.fd_config)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    if args.only_inception:
        cfg.judges = {"inception": cfg.judges.inception}
    arch = read_config(args.config)
    if args.resume and (args.mode != "train" or args.weights):
        p.error("--resume restores a complete FD training run; omit --weights")
    if args.mode != "check" and not (args.weights or args.resume):
        p.error("provide --weights (or --resume for training)")
    if args.mode in ("train", "fresh", "sample", "baselines") and not (args.decoder and args.norm_stats):
        p.error("image generation requires --decoder and --norm-stats")
    if args.mode in ("train", "fresh", "check") and not args.stats_dir:
        p.error("provide --stats-dir containing the three reference NPZ files")
    if args.count is None:
        args.count = {"sample": 50000, "latent": 8}.get(args.mode, cfg.eval_images)
    if args.count < (2 if args.mode == "fresh" else 1) or cfg.inference_batch_per_rank < 1:
        p.error("invalid sample count or inference batch size")
    if args.mode == "check":
        for name, j in cfg.judges.items():
            mu, sigma = read_reference(args.stats_dir / j.stats, j.dim, "cpu")
            print(name, list(mu.shape), list(sigma.shape), args.stats_dir / j.stats)
        return
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        seed = cfg.seed + rank()
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if args.mode == "train":
            train(args, cfg, arch, device)
        else:
            model = load_ddt(arch, args.weights, device).eval()
            decoder = None if args.mode == "latent" else load_decoder(arch, args.decoder, args.norm_stats, device)
            if args.mode == "baselines":
                if rank() == 0:
                    baseline_previews(model, decoder, arch.misc.latent_size, arch.misc.num_classes,
                                      device, cfg.seed + 1000, args.output)
            elif args.mode == "fresh":
                scores = collect(model, decoder, make_judges(cfg, args.stats_dir, device), arch.misc.latent_size,
                                 arch.misc.num_classes, device, args.count, cfg.inference_batch_per_rank,
                                 cfg.seed + 20_000, warm=False)
                if rank() == 0:
                    print(json.dumps(dict(count=args.count, **scores), allow_nan=False))
            else:
                sample(args, model, decoder, arch.misc.latent_size, arch.misc.num_classes, device,
                       cfg.inference_batch_per_rank, cfg.seed)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
