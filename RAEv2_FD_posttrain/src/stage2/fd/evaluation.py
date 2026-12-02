"""Streaming normalized-latent statistics and independent, label-aware diagnostics."""

import torch
import torch.nn.functional as F

from .moments import Sums, covariance, features, rank, sum_, world
from .runtime import autocast
from .losses import distance


class Collection:
    def __init__(self, dim, device, classes, diagnostics=False, prototypes=None):
        self.sums = {name: Sums(dim, device) for name in ("global", "patch")}
        self.diagnostics = diagnostics
        self.prototypes = F.normalize(prototypes) if prototypes is not None else None
        if diagnostics:
            self.classes = torch.zeros(classes, dtype=torch.long, device=device)
            self.centers = torch.zeros(classes, dim, dtype=torch.float64, device=device)
            self.measures = self.centers.new_zeros(4)

    @torch.no_grad()
    def add(self, z, labels, k, rng):
        views = features(z, k, rng)
        for name, x in views.items():
            self.sums[name].add(x)
        if self.diagnostics:
            x = views["global"].double()
            self.classes.index_add_(0, labels, torch.ones_like(labels))
            self.centers.index_add_(0, labels, x)
            self.measures[0] += x.square().sum()
            unit = F.normalize(z.float(), dim=1)
            near = (
                (unit[:, :, :, 1:] * unit[:, :, :, :-1]).sum(1).mean((1, 2))
                + (unit[:, :, 1:] * unit[:, :, :-1]).sum(1).mean((1, 2))
            ) * 0.5
            self.measures[1] += near.sum()
            far = unit.roll((z.size(-2) // 2, z.size(-1) // 2), dims=(-2, -1))
            self.measures[2] += (unit * far).sum(1).mean((1, 2)).sum()
            if self.prototypes is not None:
                self.measures[3] += ((F.normalize(x) @ self.prototypes.T).argmax(1) == labels).sum()

    def finish(self):
        moments = {name: item.finish() for name, item in self.sums.items()}
        if not all(t.isfinite().all() for pair in moments.values() for t in pair):
            raise FloatingPointError("non-finite aggregate latent statistics")
        if not self.diagnostics:
            return moments, {}
        for x in (self.classes, self.centers, self.measures):
            sum_(x)
        count = self.classes.sum().item()
        centers = self.centers / self.classes.clamp_min(1)[:, None]
        measures = self.measures / count
        summary = {
            "neighbor_cosine": measures[1].item(),
            "distant_cosine": measures[2].item(),
            "within_class_global_variance_trace": (
                measures[0] - (self.centers * centers).sum() / count
            ).item(),
        }
        if self.prototypes is not None:
            summary["real_centroid_top1"] = measures[3].item()
        self.centers = centers
        return moments, summary


@torch.no_grad()
def generated_collection(
    model, spec, device, total, local_batch, k, seed, diagnostics=False, prototypes=None
):
    # Use the unwrapped model: ranks may see a different number of final batches.
    rng = torch.Generator(device=device).manual_seed(seed + rank())
    acc = Collection(spec["shape"][0], device, spec["classes"], diagnostics, prototypes)
    indices = range(rank(), total, world())
    for start in range(0, len(indices), local_batch):
        ids = indices[start : start + local_batch]
        labels = torch.arange(ids.start, ids.stop, ids.step, device=device) % spec["classes"]
        noise = torch.randn(len(labels), *spec["shape"], generator=rng, device=device)
        with autocast(device):
            z = model(noise, labels)
        acc.add(z, labels, k, rng)
    return acc.finish()


@torch.no_grad()
def evaluate(model, spec, device, total, cfg, references, prototypes):
    was_training = model.training
    model.eval()
    try:
        moments, metrics = generated_collection(
            model,
            spec,
            device,
            total,
            cfg.inference_batch_per_rank,
            cfg.patches,
            cfg.eval_seed,
            True,
            prototypes,
        )
        for name, (mu, m2) in moments.items():
            metrics["fresh_fd_" + name] = distance(mu, covariance(mu, m2), references[name], 0.0).item()
        return metrics
    finally:
        model.train(was_training)
