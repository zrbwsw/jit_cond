"""E3 entry points. Run from RAEv2_FD_posttrain; torchrun handles multi-GPU commands."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from stage2.fd.engine import train
from stage2.fd.evaluation import evaluate
from stage2.fd.generator import build_model, model_spec
from stage2.fd.moments import rank, world
from stage2.fd.reference import compute_reference, load_reference, norm_stats
from stage2.fd.runtime import atomic_save, autocast, digest, setup

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/stage2/post_training/imagenet-dinov3l-k7-fd-e3.yaml"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("files", nargs="+")
    ref = sub.add_parser("reference")
    ref.add_argument("--data", required=True, help="ImageFolder root containing train/")
    ref.add_argument("--norm-stats", required=True)
    ref.add_argument("--workers", type=int, default=6)
    ref.add_argument("--limit", type=int, help="Class-balanced development subset")
    training = sub.add_parser("train")
    source = training.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrained")
    source.add_argument("--resume")
    training.add_argument("--output", default="results/e3")
    evaluation = sub.add_parser("eval")
    sampling = sub.add_parser("sample")
    sampling.add_argument("--output", required=True)
    sampling.add_argument("--labels", nargs="+", type=int, help="One latent per listed ImageNet class ID")
    for cmd in (ref, training):
        cmd.add_argument("--config", default=str(DEFAULT_CONFIG))
        cmd.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    for cmd in (ref, training, evaluation):
        cmd.add_argument("--reference", default="results/latent_fd_stats")
    for cmd in (sampling, evaluation):
        cmd.add_argument("--checkpoint", required=True)
        cmd.add_argument("--count", type=int)
        cmd.add_argument("--seed", type=int)
    for cmd in (ref, sampling, evaluation):
        cmd.add_argument("--batch", type=int, default=16, help="Images per rank per forward")
    return p


def configuration(args):
    cfg = OmegaConf.load(args.config)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.set))
    if (
        not 0 <= cfg.beta < 1
        or not 1 <= cfg.patches <= 256
        or not 0 <= cfg.warmup < cfg.steps
        or not 0 < cfg.ig_scale
        or cfg.eval_every < 0
        or cfg.warm_images < 2
        or not all(math.isfinite(v) and v > 0 for v in (cfg.fd_eps, cfg.jitter, cfg.lr, cfg.clip_grad))
        or min(cfg.global_batch, cfg.inference_batch_per_rank, cfg.log_every, cfg.save_every) < 1
        or cfg.eval_images < 2
        or not math.isfinite(cfg.ig_scale)
    ):
        raise ValueError("invalid E3 configuration")
    return cfg


def load_generator(path, device):
    """Load the standalone export or last training checkpoint without the pretrained DDT or references."""
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state["format"] not in ("e3-generator-v1", "e3-training-v1"):
        raise ValueError("expected an E3 generator or training checkpoint")
    protocol = state["protocol"]
    model = build_model(protocol["spec"], state["model"], protocol["config"]["ig_scale"], device)
    return model.eval(), protocol


@torch.no_grad()
def sample(args, model, protocol, device):
    spec = protocol["spec"]
    if args.labels is not None and (min(args.labels) < 0 or max(args.labels) >= spec["classes"]):
        raise ValueError("invalid ImageNet label")
    if args.labels is not None and args.count is not None and len(args.labels) != args.count:
        raise ValueError("--count must match the number of explicit labels")
    total = len(args.labels) if args.labels else (args.count if args.count is not None else 16)
    if total < 1:
        raise ValueError("sample count must be positive")
    output = Path(args.output)
    if rank() == 0:
        output.mkdir(parents=True, exist_ok=False)
    if world() > 1:
        dist.barrier()
    seed = protocol["config"]["eval_seed"] if args.seed is None else args.seed
    rng = torch.Generator(device=device).manual_seed(seed + rank())
    indices = range(rank(), total, world())
    for start in range(0, len(indices), args.batch):
        ids = list(indices[start : start + args.batch])
        labels = torch.tensor(
            [args.labels[i] if args.labels else i % spec["classes"] for i in ids], device=device
        )
        noise = torch.randn(len(ids), *spec["shape"], generator=rng, device=device)
        with autocast(device):
            latents = model(noise, labels)
        if not latents.isfinite().all():
            raise FloatingPointError("non-finite grounding latent")
        atomic_save(
            dict(
                indices=ids,
                labels=labels.cpu(),
                latents=latents.float().cpu(),
                norm_sha256=protocol["norm_sha256"],
            ),
            output / f"latents-{ids[0]:08d}.pt",
        )


def main():
    args = parser().parse_args()
    if args.action == "inspect":
        for path in args.files:
            mu, var = norm_stats(path)
            print(
                json.dumps(
                    dict(
                        file=path,
                        sha256=digest(path),
                        **{
                            k: dict(
                                shape=list(x.shape),
                                dtype=str(x.dtype),
                                min=x.min().item(),
                                max=x.max().item(),
                            )
                            for k, x in (("mean", mu), ("var", var))
                        },
                    )
                )
            )
        return
    if getattr(args, "batch", 1) < 1:
        raise ValueError("--batch must be positive")
    device = setup()
    try:
        if args.action in ("train", "reference"):
            cfg = configuration(args)
        if args.action == "reference":
            compute_reference(args, cfg, device)
        elif args.action == "train":
            spec = model_spec(ROOT / cfg.model_config)
            refs, fresh, prototypes, meta = load_reference(
                args.reference, spec, cfg.patches, cfg.jitter, device
            )
            train(
                args,
                cfg,
                spec,
                refs,
                fresh,
                prototypes,
                meta,
                device,
                digest(Path(args.reference) / "metadata.json"),
            )
        else:
            model, protocol = load_generator(args.checkpoint, device)
            if args.action == "sample":
                sample(args, model, protocol, device)
                return
            cfg = OmegaConf.create(protocol["config"])
            cfg.inference_batch_per_rank = args.batch
            if args.seed is not None:
                cfg.eval_seed = args.seed
            if digest(Path(args.reference) / "metadata.json") != protocol["reference_hash"]:
                raise ValueError("evaluation reference differs from training")
            _, fresh, prototypes, meta = load_reference(
                args.reference, protocol["spec"], cfg.patches, 0.0, device
            )
            total = 50000 if args.count is None else args.count
            if total < 2:
                raise ValueError("fresh FD requires at least two images")
            metrics = evaluate(model, protocol["spec"], device, total, cfg, fresh, prototypes)
            if rank() == 0:
                print(
                    json.dumps(dict(images=total, seed=cfg.eval_seed, **metrics, real=meta["diagnostics"]))
                )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
