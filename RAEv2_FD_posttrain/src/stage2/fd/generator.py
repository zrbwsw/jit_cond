from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import nn

from configs.stage2 import Stage2Config
from utils.model_utils import instantiate_from_config


class OneStepDDT(nn.Module):
    """RAEv2 x-prediction at the pure-noise endpoint; no label dropout or CFG duplication."""

    def __init__(self, ddt, ig_scale=1.0):
        super().__init__()
        self.ddt = ddt
        self.ig_scale = ig_scale
        if ig_scale == 1.0:
            ddt.base_final_layer.requires_grad_(False)
        if hasattr(ddt, "repa_projector"):
            ddt.repa_projector.requires_grad_(False)

    def forward(self, noise, labels):
        t = torch.ones(len(noise), device=noise.device, dtype=torch.float32)
        full, base = self.ddt(noise, t, context=labels, attn_mask=None)
        if self.ig_scale == 1.0:
            return full
        return base + self.ig_scale * (full - base)


def model_spec(path):
    config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Stage2Config), OmegaConf.load(path)))
    config.post_process()
    config.prepare_model_params()
    if (
        config.transport.prediction != "x"
        or config.conditioning.type != "label"
        or config.stage_2.target != "stage2.models.DDT.DiTwDDTHeadIG"
    ):
        raise ValueError("E3 requires a class-conditional RAEv2 x-predicting IG DDT")
    return {
        "target": config.stage_2.target,
        "params": OmegaConf.to_container(OmegaConf.create(config.stage_2.params), resolve=True),
        "shape": list(config.misc.latent_size),
        "classes": config.misc.num_classes,
    }


def build_model(spec, weights, ig_scale, device):
    cfg = OmegaConf.create({"target": spec["target"], "params": spec["params"]})
    model = instantiate_from_config(cfg)
    model.load_state_dict(weights, strict=True)
    return OneStepDDT(model, ig_scale).to(device)


def load_weights(path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    return checkpoint.get("ema", checkpoint.get("model", checkpoint))
