"""Symmetric Fréchet distance based on FD-Loss, with population moments and FP64 jitter."""

import torch


def checked_spectrum(values):
    if not torch.isfinite(values).all() or values.min() < -1e-8 * values.abs().max().clamp_min(1):
        raise FloatingPointError("non-finite or significantly non-PSD covariance spectrum")
    return values


@torch.no_grad()
def prepare_reference(mean, cov, jitter):
    mean, cov = mean.double(), cov.double()
    if not torch.isfinite(mean).all() or not torch.isfinite(cov).all():
        raise ValueError("non-finite reference moments")
    if not torch.allclose(cov, cov.T, atol=1e-9, rtol=1e-8):
        raise ValueError("asymmetric reference covariance")
    vals, vecs = torch.linalg.eigh((cov + cov.T) * 0.5)
    checked_spectrum(vals)
    regularized = vals.clamp_min(0) + jitter
    return mean, regularized.sum(), (vecs * regularized.sqrt()) @ vecs.T


def distance(mean, cov, reference, jitter):
    target_mean, target_trace, root = reference
    cov = cov.double()
    if jitter:
        cov = cov + jitter * torch.eye(len(mean), device=cov.device, dtype=cov.dtype)
    product = root @ cov @ root
    if not torch.isfinite(product).all():
        raise FloatingPointError("non-finite generated second moments")
    eig = checked_spectrum(torch.linalg.eigvalsh((product + product.T) * 0.5))
    cross = eig.clamp_min(1e-24 if jitter else 0).sqrt().sum()
    trace = cov.trace() + target_trace
    fd = (mean - target_mean).square().sum() + trace - 2 * cross
    if not torch.isfinite(fd) or fd < -1e-8 * trace.abs().clamp_min(1):
        raise FloatingPointError("invalid Fréchet distance")
    return fd.clamp_min(0)
