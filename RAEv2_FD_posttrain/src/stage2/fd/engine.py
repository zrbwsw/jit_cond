import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from .evaluation import evaluate, generated_collection
from .generator import build_model, load_weights
from .losses import distance
from .moments import batch_moments, covariance, features, rank, world
from .runtime import atomic_save, autocast


def all_good(flag):
    flag = flag.detach().to(torch.int32)
    if world() > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def update_step(model, optimizer, spec, device, cfg, refs, ema, measure_update=False):
    optimizer.zero_grad(set_to_none=True)
    n = cfg.global_batch // world()
    noise = torch.randn(n, *spec["shape"], device=device)
    y = torch.randint(spec["classes"], (n,), device=device)
    with autocast(device):
        z = model(noise, y)
    if z.shape != noise.shape or not all_good(torch.isfinite(z).all()):
        raise FloatingPointError("invalid one-step latent; stopping before updating weights or moments")
    raw, candidate, traces = {}, {}, {}
    loss = z.new_zeros((), dtype=torch.float64)
    for name, feat in features(z, cfg.patches).items():
        mu_batch, second_batch = batch_moments(feat)
        mu = torch.lerp(ema[name][0], mu_batch, 1 - cfg.beta)
        second = torch.lerp(ema[name][1], second_batch, 1 - cfg.beta)
        cov = covariance(mu, second)
        try:
            fd = distance(mu, cov, refs[name], cfg.jitter)
        except (FloatingPointError, torch.linalg.LinAlgError):
            fd = mu.new_tensor(float("nan"))
        if not all_good(torch.isfinite(fd)):
            raise FloatingPointError(f"invalid {name} FD on at least one rank")
        loss = loss + 0.5 * fd / (fd.detach() + cfg.fd_eps)
        raw["fd_" + name] = fd.detach()
        candidate[name] = (mu.detach(), second.detach())
        traces["trace_" + name] = cov.trace().detach()

    # Each rank differentiates its local contribution to the same global moments.
    # DDP averages parameter gradients; compensate exactly once.
    (loss * world()).backward()
    params = [p for p in model.parameters() if p.requires_grad]
    grad = torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
    if not all_good(torch.isfinite(grad)):
        raise FloatingPointError("non-finite DDT gradient; optimizer and FD EMA not advanced")
    before = [p.detach().clone() for p in params] if measure_update else None
    optimizer.step()
    ema.update(candidate)
    metrics = dict(raw, **traces, loss=loss.detach(), grad_norm=grad)
    if before is not None:
        with torch.no_grad():
            metrics["update_norm"] = torch.stack(
                [(p - old).norm() for p, old in zip(params, before)]
            ).norm()
    return metrics


def rng_state(device):
    algo, keys, pos, gauss, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": (algo, keys.tolist(), pos, gauss, cached),
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    algo, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))


def save_training(path, model, optimizer, scheduler, step, ema, protocol, device):
    local = rng_state(device)
    states = [None] * world() if rank() == 0 else None
    if world() > 1:
        dist.gather_object(local, states, dst=0)
    else:
        states = [local]
    if rank() == 0:
        atomic_save(
            dict(
                format="e3-training-v1",
                model=model.ddt.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                step=step,
                moments=ema,
                rng=states,
                protocol=protocol,
            ),
            path,
        )
    if world() > 1:
        dist.barrier()


def lr_multiplier(index, steps, warmup):
    if index < warmup:
        return (index + 1) / warmup
    progress = (index - warmup) / max(steps - warmup - 1, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def record_metrics(path, data):
    line = json.dumps(data, allow_nan=False)
    with path.open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    print(line, flush=True)


def train(args, cfg, spec, refs, fresh, prototypes, meta, device, reference_hash):
    if cfg.global_batch % world():
        raise ValueError("global_batch must be divisible by the number of ranks")
    out = Path(args.output)
    if rank() == 0:
        # Reserve a new run directory before writing logs or weights.
        out.mkdir(parents=True, exist_ok=bool(args.resume))
        if args.resume and (out / "last.pt").exists() and not (out / "last.pt").samefile(args.resume):
            raise FileExistsError(f"output contains a different checkpoint: {out}")
    if world() > 1:
        dist.barrier()
    path = out / "last.pt"
    config = OmegaConf.to_container(cfg, resolve=True)
    protocol = dict(
        config=config,
        spec=spec,
        reference_hash=reference_hash,
        norm_sha256=meta["norm_sha256"],
        world=world(),
    )
    saved = (
        torch.load(args.resume, map_location="cpu", mmap=True, weights_only=True) if args.resume else None
    )
    if saved and (saved["format"] != "e3-training-v1" or saved["protocol"] != protocol):
        raise ValueError("resume requires the saved model, FD protocol, reference, schedule and world size")
    seed = cfg.seed + rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    weights = saved["model"] if saved else load_weights(args.pretrained)
    model = build_model(spec, weights, cfg.ig_scale, device)
    del weights
    wrapped = (
        DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world() > 1
        else model
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        betas=tuple(cfg.betas),
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: lr_multiplier(i, cfg.steps, cfg.warmup)
    )
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        ema = {name: tuple(t.to(device) for t in pair) for name, pair in saved["moments"].items()}
        start = saved["step"]
        restore_rng(saved["rng"][rank()], device)
        del saved
    else:
        model.eval()
        ema, _ = generated_collection(
            model,
            spec,
            device,
            cfg.warm_images,
            cfg.inference_batch_per_rank,
            cfg.patches,
            cfg.seed + 100000,
            False,
        )
        start = 0
    if rank() == 0:
        record_metrics(out / "metrics.jsonl", dict(event="resume" if args.resume else "start", step=start))
    wrapped.train()
    timer = time.monotonic()
    last_log = start
    for step in range(start + 1, cfg.steps + 1):
        log = step == start + 1 or step % cfg.log_every == 0 or step == cfg.steps
        lr = optimizer.param_groups[0]["lr"]
        metrics = update_step(wrapped, optimizer, spec, device, cfg, refs, ema, log and rank() == 0)
        scheduler.step()
        if log and rank() == 0:
            record = {k: v.item() for k, v in metrics.items()}
            record.update(
                step=step,
                lr=lr,
                images_per_sec=(step - last_log) * cfg.global_batch / (time.monotonic() - timer),
                gpu_peak_gib=torch.cuda.max_memory_allocated(device) / 2**30
                if device.type == "cuda"
                else 0,
            )
            record_metrics(out / "metrics.jsonl", record)
        if step % cfg.save_every == 0 or step == cfg.steps:
            save_training(path, model, optimizer, scheduler, step, ema, protocol, device)
        if cfg.eval_every and step % cfg.eval_every == 0:
            metrics = evaluate(model, spec, device, cfg.eval_images, cfg, fresh, prototypes)
            if rank() == 0:
                record_metrics(
                    out / "metrics.jsonl", dict(step=step, eval_images=cfg.eval_images, **metrics)
                )
        if log:
            timer, last_log = time.monotonic(), step
    if rank() == 0:
        atomic_save(
            dict(format="e3-generator-v1", model=model.ddt.state_dict(), protocol=protocol, step=cfg.steps),
            out / "generator.pt",
        )
