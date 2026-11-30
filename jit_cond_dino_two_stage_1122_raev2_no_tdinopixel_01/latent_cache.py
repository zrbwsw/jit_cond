"""Cache one RAEv2 latent per image and reuse them for Pixel sampling sweeps."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import util.misc as misc


FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"


def _barrier():
    if misc.is_dist_avail_and_initialized():
        torch.distributed.barrier()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raev2_spec(args):
    checkpoint = Path(args.raev2_checkpoint).expanduser().resolve()
    config = Path(args.raev2_config).expanduser().resolve()
    stat = checkpoint.stat()
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_size": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
        "config": str(config),
        "config_sha256": _sha256(config),
    }


def _write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _latent_path(root, index):
    return root / f"{index:05d}.pt"


def _save_latent(path, latent):
    temporary = path.with_suffix(".pt.tmp")
    try:
        with temporary.open("wb") as handle:
            # batch 切片共享底层存储；clone 避免每个文件都序列化整个 batch。
            torch.save(latent.clone(), handle)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def cache_raev2_latents(args, device, batch_size, sampler=None):
    root = Path(args.latent_cache_dir).expanduser().resolve()
    world_size = misc.get_world_size()
    rank = misc.get_rank()
    num_steps = math.ceil(args.num_images / (batch_size * world_size))
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Latent cache directory must be empty: {root}")
    _barrier()

    torch.manual_seed(args.seed + rank)
    if sampler is None:
        from raev2_latent_sampler import RAEv2LatentSampler
        sampler = RAEv2LatentSampler(args.raev2_checkpoint, args.raev2_config, device)

    manifest = {
        "format_version": FORMAT_VERSION,
        "complete": False,
        "num_images": args.num_images,
        "class_num": args.class_num,
        "seed": args.seed,
        "cache_world_size": world_size,
        "cache_batch_size": batch_size,
        "rng_order": "raev2_then_pixel_initial_noise",
        "latent_size": list(sampler.latent_size),
        "latent_spec": args.latent_spec,
        "raev2": _raev2_spec(args),
    }
    if misc.is_main_process():
        _write_json(root / MANIFEST_NAME, manifest)
    _barrier()

    class_labels = np.arange(args.class_num).repeat(args.num_images // args.class_num)
    for batch_index in range(num_steps):
        if misc.is_main_process():
            print(f"RAEv2 cache step {batch_index}/{num_steps}", flush=True)
        start = world_size * batch_size * batch_index + rank * batch_size
        indices = np.arange(start, start + batch_size)
        labels_np = class_labels[np.minimum(indices, args.num_images - 1)]
        labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
        latents = sampler.sample_dino_latent(labels)
        expected_shape = (batch_size, *sampler.latent_size)
        if latents.shape != expected_shape:
            raise ValueError(f"Unexpected RAEv2 latent shape: {latents.shape}; expected {expected_shape}")
        latents = latents.detach().cpu()
        for index, latent in zip(indices, latents):
            if index < args.num_images:
                _save_latent(_latent_path(root, int(index)), latent)
        # 与历史在线两阶段采样保持相同的 RNG 消耗顺序，但不执行 Pixel 网络。
        torch.randn(batch_size, 3, args.img_size, args.img_size, device=device)

    _barrier()
    if misc.is_main_process():
        manifest["complete"] = True
        _write_json(root / MANIFEST_NAME, manifest)
        print(f"Saved {args.num_images} RAEv2 latents to {root}", flush=True)
    _barrier()


class LatentCacheReader:
    def __init__(self, args):
        self.root = Path(args.latent_cache_dir).expanduser().resolve()
        self.num_images = args.num_images
        self.samples_per_class = args.num_images // args.class_num
        manifest_path = self.root / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Latent cache manifest not found: {manifest_path}")
        with manifest_path.open(encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        if not self.manifest.get("complete"):
            raise ValueError(f"Latent cache is incomplete: {self.root}")

        expected = {
            "format_version": FORMAT_VERSION,
            "num_images": args.num_images,
            "class_num": args.class_num,
            "latent_spec": args.latent_spec,
            "raev2": _raev2_spec(args),
        }
        for key, value in expected.items():
            if self.manifest.get(key) != value:
                raise ValueError(
                    f"Latent cache {key}={self.manifest.get(key)!r}, requested {value!r}; "
                    "use the original cache configuration"
                )

    def load(self, indices, labels, device):
        labels = labels.detach().cpu().tolist()
        if len(indices) != len(labels):
            raise ValueError("Latent cache indices and labels have different lengths")
        latents = []
        for index, label in zip(indices, labels):
            source_index = min(int(index), self.num_images - 1)
            expected_label = source_index // self.samples_per_class
            if label != expected_label:
                raise ValueError(
                    f"Latent cache label mismatch at index {source_index}: {label} != {expected_label}"
                )
            path = _latent_path(self.root, source_index)
            if not path.is_file():
                raise FileNotFoundError(f"Cached latent not found: {path}")
            latent = torch.load(path, map_location="cpu", weights_only=True)
            if latent.shape != tuple(self.manifest["latent_size"]):
                raise ValueError(
                    f"Cached latent shape {latent.shape} at {path}, "
                    f"expected {tuple(self.manifest['latent_size'])}"
                )
            latents.append(latent)
        return torch.stack(latents).to(device)
