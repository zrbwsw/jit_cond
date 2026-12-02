"""CPU Gloo oracle: local-path SUM + DDP AVG must match a single global batch."""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from types import SimpleNamespace
from stage2.fd.engine import update_step, save_training
from stage2.fd.generator import OneStepDDT
from stage2.models.DDT import DiTwDDTHeadIG
from stage2.fd.losses import distance, prepare_reference
from stage2.fd.moments import batch_moments, covariance, features, world


def compute(net, z):
    r = prepare_reference(torch.zeros(4).double(), torch.eye(4).double(), 1e-6)
    values = []
    for x in features(net(z), 4).values():
        mu, m2 = batch_moments(x)
        mu = 0.2 * mu
        m2 = 0.8 * torch.eye(4, dtype=m2.dtype) + 0.2 * m2
        values.append(distance(mu, covariance(mu, m2), r, 1e-6))
    raw = torch.stack(values)
    (world() * (raw / (raw.detach() + 0.01)).mean()).backward()
    return raw.detach()


def worker(rank, rendezvous, expected):
    dist.init_process_group(
        "gloo", init_method=Path(rendezvous).resolve().as_uri(), rank=rank, world_size=2
    )
    try:
        torch.manual_seed(126)
        model = torch.nn.Conv2d(4, 4, 1, bias=False)
        z = torch.randn(7, 4, 2, 2)
        wrapped = DDP(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.03)
        raw = compute(wrapped, z[:3] if rank == 0 else z[3:])
        grad = model.weight.grad.clone()
        opt.step()
        torch.testing.assert_close((raw, grad, model.weight), expected, atol=1e-7, rtol=1e-5)

        # A second iteration forces DDP to detect unused trainable heads.
        ddt = DiTwDDTHeadIG(
            input_size=2,
            in_channels=4,
            hidden_size=[32, 32],
            depth=[2, 1],
            num_heads=[4, 4],
            base_model_depth=1,
            cond_arch=SimpleNamespace(num_t_tokens=4, num_c_tokens=8),
        )
        with torch.no_grad():
            ddt.final_layer.linear.weight.normal_(std=0.02)
        generator = OneStepDDT(ddt)
        wrapped = DDP(generator, broadcast_buffers=False)
        opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        cfg = SimpleNamespace(global_batch=6, beta=0.9, jitter=1e-6, patches=2, clip_grad=1.0, fd_eps=0.01)
        ref = prepare_reference(torch.ones(4), torch.eye(4), cfg.jitter)
        refs = {key: ref for key in ("global", "patch")}
        ema = {key: (torch.zeros(4).double(), torch.eye(4).double()) for key in refs}
        torch.manual_seed(212 + rank)
        for _ in range(2):
            update_step(
                wrapped, opt, {"shape": [4, 2, 2], "classes": 1000}, torch.device("cpu"), cfg, refs, ema
            )
            scheduler.step()
        output = Path(rendezvous).parent / "last.pt"
        save_training(output, generator, opt, scheduler, 2, ema, {}, torch.device("cpu"))
        state = torch.load(output, weights_only=True)
        assert len(state["rng"]) == 2 and not torch.equal(
            state["rng"][0]["torch"], state["rng"][1]["torch"]
        )
        torch.testing.assert_close(
            state["model"]["final_layer.linear.weight"], ddt.final_layer.linear.weight
        )
    finally:
        dist.destroy_process_group()


def test_distributed_raw_fd_grad_and_update(tmp_path):
    torch.manual_seed(126)
    model = torch.nn.Conv2d(4, 4, 1, bias=False)
    z = torch.randn(7, 4, 2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.03)
    raw = compute(model, z)
    grad = model.weight.grad.clone()
    opt.step()
    mp.spawn(worker, args=(str(tmp_path / "store"), (raw, grad, model.weight.detach().clone())), nprocs=2)
