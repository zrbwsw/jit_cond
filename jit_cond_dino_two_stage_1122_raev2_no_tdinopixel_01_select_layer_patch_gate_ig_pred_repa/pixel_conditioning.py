"""Shared Pixel conditioning and REPA components for the JiT experiment."""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from PixelDiTv2_cond_RAEv2.pixel_conditioning import (
    PixelConditioningMixin, add_pixel_conditioning_args, probability, validate_cfg_branches,
)
from PixelDiTv2_cond_RAEv2.repa import REPATeacher, build_repa_projection, repa_cosine_loss
