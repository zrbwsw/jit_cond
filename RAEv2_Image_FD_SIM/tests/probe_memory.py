"""Disposable full-size backward and AdamW step for measuring batch capacity before warm-start."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch
from omegaconf import OmegaConf

from generator import ROOT, RAEV2, read_config
from image_fd import make_judges, update
from stage1.rae import RAE, _load_decoder
from utils.model_utils import instantiate_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--stats-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(ROOT / "configs/image_sim.yaml")
    arch = read_config()
    device = torch.device("cuda", 0)
    model = instantiate_from_config(replace(arch.stage_2, ckpt=None)).to(device)
    model.base_final_layer.requires_grad_(False)
    torch.nn.init.normal_(model.final_layer.linear.weight, std=.001)
    decoder = RAE.__new__(RAE)
    torch.nn.Module.__init__(decoder)
    decoder.decoder = _load_decoder(str(RAEV2 / arch.stage_1.params["decoder_config_path"]), 1024, 16, 256)
    decoder.do_normalization, decoder.eps = True, 1e-5
    decoder.latent_mean = torch.zeros(*arch.misc.latent_size, device=device)
    decoder.latent_var = torch.ones_like(decoder.latent_mean)
    decoder.to(device).requires_grad_(False).eval()
    judges = make_judges(cfg, args.stats_dir, device)
    # A full-rank prior is only a stand-in for the 50K warm-start in this memory probe.
    for j in judges.values():
        j.queue.mu_ema.copy_(j.mu)
        j.queue.m2_ema.copy_(j.sigma + torch.outer(j.mu, j.mu))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                            betas=tuple(cfg.betas), weight_decay=0.)
    for i in range(2):
        noise = torch.randn(args.batch, *arch.misc.latent_size, device=device)
        labels = torch.randint(arch.misc.num_classes, (args.batch,), device=device)
        metrics = update(model, decoder, judges, noise, labels, opt, cfg)
        torch.cuda.synchronize()
        print("batch", args.batch, "update", i+1, "peak_allocated_GiB", torch.cuda.max_memory_allocated()/2**30,
              "peak_reserved_GiB", torch.cuda.max_memory_reserved()/2**30,
              "gradient", metrics["grad_norm"].item(), flush=True)


if __name__ == "__main__":
    main()
