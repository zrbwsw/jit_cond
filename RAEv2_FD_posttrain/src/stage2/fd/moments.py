"""E3 population moments. Distributed training communicates sums, never patch batches."""

import torch
import torch.distributed as dist


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def sum_(value):
    if world() > 1:
        dist.all_reduce(value)
    return value


def features(z, k, rng=None):
    tokens = z.float().flatten(2).transpose(1, 2)
    b, n, c = tokens.shape
    if not 1 <= k <= n:
        raise ValueError(f"patch count {k} outside [1,{n}]")
    if k == n:
        patches = tokens
    else:
        index = torch.rand((b, n), device=z.device, generator=rng).argsort(dim=1)[:, :k]
        patches = tokens.gather(1, index.unsqueeze(-1).expand(-1, -1, c))
    return {"global": tokens.mean(1), "patch": patches.reshape(-1, c)}


class Sums:
    def __init__(self, dim, device):
        self.n = torch.zeros((), dtype=torch.long, device=device)
        self.s1 = torch.zeros(dim, dtype=torch.float64, device=device)
        self.s2 = self.s1.new_zeros(dim, dim)

    @torch.no_grad()
    def add(self, x):
        x = x.double()
        self.n += len(x)
        self.s1 += x.sum(0)
        self.s2.addmm_(x.T, x)

    def finish(self):
        for tensor in (self.n, self.s1, self.s2):
            sum_(tensor)
        if self.n.item() < 2:
            raise ValueError("at least two observations are required")
        return self.s1 / self.n, self.s2 / self.n


def sum_with_local_gradient(value):
    if world() == 1:
        return value
    total = sum_(value.detach().clone())
    return total + (value - value.detach())


def batch_moments(x):
    x = x.double()
    n = sum_(torch.tensor(len(x), device=x.device))
    return sum_with_local_gradient(x.sum(0)) / n, sum_with_local_gradient(x.T @ x) / n


def covariance(mu, second):
    cov = second - torch.outer(mu, mu)
    return (cov + cov.T) * 0.5
