"""ImageNet DDT-XL at t=1. Loading the latent generator needs only RAEv2/src and its DDT weights."""
import math
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parent
RAEV2 = Path(os.environ.get("RAEV2_ROOT", ROOT.parent / "RAEv2")).resolve()
sys.path.insert(0, str(RAEV2 / "src"))

from configs.stage2 import Stage2Config
from utils.model_utils import instantiate_from_config


def read_stage2(path):
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Stage2Config), OmegaConf.load(path)))
    cfg.post_process()
    cfg.prepare_model_params()
    return cfg


def read_config(path=ROOT / "configs/ddt-xl-k7-1nfe.yaml"):
    cfg = read_stage2(path)
    if (cfg.stage_2.target != "stage2.models.DDT.DiTwDDTHeadIG" or cfg.transport.prediction != "x"
            or cfg.conditioning.type != "label" or cfg.conditioning.cfg_dropout_prob != 0
            or cfg.guidance.cfg.scale != 1 or cfg.sampler.num_steps != 1):
        raise ValueError("Expected one-step, class-conditional x-prediction with CFG=1")
    ig = cfg.guidance.ig
    if not math.isfinite(ig.scale) or ig.scale < 1:
        raise ValueError("Expected finite IG scale >= 1")
    if ig.scale > 1 and not (ig.t_min < ig.t_max and ig.t_min <= 1 <= ig.t_max):
        raise ValueError("One-step internal guidance must be active at t=1")
    return cfg


def load_ddt(cfg, path, device):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return build_ddt(cfg, state.get("ema", state.get("model", state)), device)


def build_ddt(cfg, weights, device):
    from dataclasses import replace
    ddt = instantiate_from_config(replace(cfg.stage_2, ckpt=None))
    ddt.load_state_dict(weights, strict=True)
    ddt.ig_scale = cfg.guidance.ig.scale
    ddt.base_final_layer.requires_grad_(ddt.ig_scale > 1)
    return ddt.to(device)


def generate_latent(ddt, noise, labels):
    """One conditional DDT forward per example, using the same IG mix for FD and sampling."""
    t = torch.ones(len(labels), device=noise.device, dtype=torch.float32)
    model = ddt.module if isinstance(ddt, DistributedDataParallel) else ddt
    scale = getattr(model, "ig_scale", 1.0)
    full, base = ddt(noise, t, context=labels, attn_mask=None)
    if scale == 1:
        return full
    return base + scale * (full - base)


def load_decoder(cfg, decoder_file, stats_file, device):
    from stage1.rae import RAE, _load_decoder

    # Reuse RAE.decode verbatim, without constructing an unused DINO encoder.
    class DecoderOnly(RAE):
        def __init__(self):
            nn.Module.__init__(self)
            channels, height, width = cfg.misc.latent_size
            params = cfg.stage_1.params
            self.decoder = _load_decoder(str(RAEV2 / params["decoder_config_path"]), channels,
                                         params.get("decoder_patch_size", 16), height * width)
            self.decoder.load_state_dict(torch.load(decoder_file, map_location="cpu", weights_only=True), strict=True)
            stats = torch.load(stats_file, map_location="cpu", weights_only=True)
            for key in ("mean", "var"):
                value = stats[key]
                if tuple(value.shape) != (channels, height, width) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid RAE {key} in {stats_file}: {tuple(value.shape)}")
                self.register_buffer("latent_" + key, value)
            if self.latent_var.min() < 0:
                raise ValueError("RAE latent variance must be nonnegative")
            self.eps = params.get("eps", 1e-5)
            self.do_normalization = True

    return DecoderOnly().eval().requires_grad_(False).to(device)
