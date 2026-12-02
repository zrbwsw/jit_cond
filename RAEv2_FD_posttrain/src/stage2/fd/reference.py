import json
import os
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .evaluation import Collection
from .losses import checked_spectrum, prepare_reference
from .moments import covariance, rank, world
from .runtime import digest
from utils.train_utils import center_crop_arr


ENCODER = "dinov3mls-vit-l16[layers=11.13.15.17.19.21.23]"
SHAPE = (1024, 16, 16)


def norm_stats(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    mean, var = (data[key] for key in ("mean", "var"))
    if any(
        tuple(x.shape) != SHAPE or not x.is_floating_point() or not x.isfinite().all() for x in (mean, var)
    ):
        raise ValueError("expected finite floating-point CHW ImageNet k7 normalization tensors")
    if (var < 0).any():
        raise ValueError("negative latent normalization variance")
    return mean, var


def make_encoder(path, device):
    # Inherit the released encode() itself, but allocate no decoder or decoder checkpoint.
    from stage1.rae import RAE
    from encoders.vision_encoder import create_encoder

    class EncoderOnly(RAE):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.resolution, self.eps, self.noise_tau = 256, 1e-5, 0.0
            self.encoder = create_encoder(ENCODER, device=device, resolution=self.resolution)
            mean, var = norm_stats(path)
            self.register_buffer("latent_mean", mean)
            self.register_buffer("latent_var", var)
            self.do_normalization = True

    return EncoderOnly().to(device).requires_grad_(False).eval()


def subset_indices(labels, limit, seed):
    if limit is None:
        return range(len(labels))
    if not 2 <= limit <= len(labels):
        raise ValueError("--limit must be within [2,dataset size]")
    rng = np.random.default_rng(seed)
    # Randomize within each class, then round-robin the classes for a balanced smoke subset.
    labels = np.asarray(labels)
    perm = rng.permutation(len(labels))
    groups = np.split(perm[np.argsort(labels[perm], kind="stable")], np.cumsum(np.bincount(labels))[:-1])
    order = np.argsort(np.concatenate([np.arange(len(g)) for g in groups]), kind="stable")
    return np.concatenate(groups)[order[:limit]].tolist()


@torch.no_grad()
def compute_reference(args, cfg, device):
    output = Path(args.reference)
    if output.exists():
        raise FileExistsError(f"reference directory already exists: {output}")
    norm_hash = digest(args.norm_stats)
    if norm_hash == "afa68587b68223b70c348c6f6f49b4677e39af65b8d01f737d8e07e7b7b1e4ba":
        raise ValueError(
            "the released general stats were supplied; the ImageNet checkpoint uses ImageNet stats"
        )
    torch.manual_seed(cfg.seed + rank())
    rng = torch.Generator(device=device).manual_seed(cfg.seed + rank())
    enc = make_encoder(args.norm_stats, device)
    transform = transforms.Compose(
        [
            transforms.Lambda(partial(center_crop_arr, image_size=256)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
        ]
    )
    dataset = datasets.ImageFolder(Path(args.data) / "train", transform=transform)
    if len(dataset.classes) != 1000:
        raise ValueError("ImageNet train must contain the 1000 class folders in ImageFolder order")
    indices = subset_indices(dataset.targets, args.limit, cfg.seed)
    subset = Subset(dataset, indices[rank() :: world()])
    loader = DataLoader(
        subset, batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    acc = Collection(SHAPE[0], device, 1000, True)
    for images, labels in loader:
        z = enc.encode(images.to(device))
        acc.add(z, labels.to(device), cfg.patches, rng)
    moments, summary = acc.finish()
    if rank() != 0:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "reference"
        stage.mkdir()
        spectra = {}
        for name, (mu, second) in moments.items():
            cov = covariance(mu, second)
            values = checked_spectrum(torch.linalg.eigvalsh(cov))
            spectra[name] = {
                "min": values.min().item(),
                "max": values.max().item(),
                "numerical_rank": int((values > values.max() * len(mu) * torch.finfo(mu.dtype).eps).sum()),
                "mean_norm": mu.norm().item(),
                "variance_mean": cov.diag().mean().item(),
            }
            np.savez(
                stage / (name + ".npz"),
                mu=mu.cpu().numpy(),
                sigma=cov.cpu().numpy(),
                count=acc.sums[name].n.item(),
            )
        np.savez(stage / "classes.npz", means=acc.centers.cpu().numpy(), counts=acc.classes.cpu().numpy())
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        meta = dict(
            version=1,
            encoder=ENCODER,
            shape=SHAPE,
            resolution=256,
            norm_sha256=norm_hash,
            covariance="population",
            split="train",
            preprocess="ADM center crop 256 + random flip 0.5",
            patches=cfg.patches,
            seed=cfg.seed,
            world_size=world(),
            workers=args.workers,
            images=len(indices),
            dataset_images=len(dataset),
            class_names=dataset.classes,
            diagnostics=summary,
            spectrum=spectra,
            git_revision=rev,
            files={p.name: digest(p) for p in stage.glob("*.npz")},
        )
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.rename(stage, output)
    print(f"Reference: {output}, images={len(indices)}, spectrum={spectra}", flush=True)


def load_reference(folder, spec, k, jitter, device):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if (
        meta["version"] != 1
        or meta["encoder"] != ENCODER
        or meta["split"] != "train"
        or meta["covariance"] != "population"
        or meta["patches"] != k
        or meta["shape"] != spec["shape"]
    ):
        raise ValueError("incompatible FD reference protocol, latent shape or patch count")
    refs, fresh = {}, {}
    for name in ("global", "patch", "classes"):
        file = folder / (name + ".npz")
        if digest(file) != meta["files"][file.name]:
            raise ValueError(f"FD reference checksum mismatch: {file}")
        with np.load(file) as data:
            if name == "classes":
                prototypes = torch.from_numpy(data["means"]).to(device).double()
                if (
                    prototypes.shape != (spec["classes"], spec["shape"][0])
                    or not prototypes.isfinite().all()
                ):
                    raise ValueError("invalid real class means")
                continue
            mu, cov = (torch.from_numpy(data[key]).to(device) for key in ("mu", "sigma"))
            if (
                mu.shape != (spec["shape"][0],)
                or cov.shape != (len(mu), len(mu))
                or int(data["count"]) != meta["images"] * (k if name == "patch" else 1)
            ):
                raise ValueError(f"invalid {name} reference dimensions/count")
            fresh[name] = prepare_reference(mu, cov, 0.0)
            refs[name] = prepare_reference(mu, cov, jitter)
    return refs, fresh, prototypes, meta
