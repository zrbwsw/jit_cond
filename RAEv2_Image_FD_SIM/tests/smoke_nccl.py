"""Run with torchrun on GPUs. Only tiny random models and temporary fixtures are used."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from test_image_fd import tiny_config, judges
from generator import load_ddt, load_decoder
from image_fd import collect, update


def main():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        with TemporaryDirectory() as folder:
            p = Path(folder)
            cfg, _ = tiny_config(p)
            model = load_ddt(cfg, p / "weights.pt", device)
            decoder = load_decoder(cfg, p / "decoder.pt", p / "stats.pt", device)
            js = judges(device)
            wrapped = DDP(model, device_ids=[rank], broadcast_buffers=False)
            collect(model, decoder, js, (4, 2, 2), 3, device, 47, 2, 907, warm=True)
            opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad), lr=1e-5)
            opts = SimpleNamespace(checkpoint_activations=True, fd_eps=.01, ddp_loss_scale="world", grad_clip=1.)
            torch.manual_seed(73 + rank)
            for _ in range(2):
                logs = update(wrapped, decoder, js, torch.randn(2, 4, 2, 2, device=device),
                              torch.tensor([0, 1], device=device), opt, opts)
                assert logs["grad_norm"].isfinite() and logs["grad_norm"] > 0
            probes = torch.stack((model.final_layer.linear.weight.sum(), js["siglip2"].queue.mu_ema.sum().float())).detach()
            gathered = [torch.zeros_like(probes) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, probes)
            assert all(torch.equal(a, probes) for a in gathered)
            assert all(j.queue._ema_count.item() == 47 for j in js.values())
            if rank == 0:
                print(f"{dist.get_world_size()} ranks, warm count 47, grad norm {logs['grad_norm'].item()}, replicas match")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
