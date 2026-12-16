"""Table 10, fixed E80 PixelDiT2-H checkpoints and one 50K offline point per call."""
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from typing import NamedTuple


PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT.parent.parent
PY = ROOT / "envs/irepa-py310-cu126-20261015/bin/python"
RAE = ROOT / "jit_cond/RAEv2"
WEIGHTS = ROOT / "pretrain_models/RAEv2"
DDT = WEIGHTS / "stage2/imagenet/dinov3l-k7/checkpoint.pt"
STATS = WEIGHTS / "stage1/imagenet/dinov3l-k7/stats.pt"
CONFIG = RAE / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"
PREFIX = "stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-"
CFG_GRID = tuple(f"{i / 10:.1f}" for i in range(10, 21))


class Method(NamedTuple):
    tag: str
    layers: range
    repa: float
    final: bool = False


METHODS = {
    "47": Method("4567-patch-gate-inddrop-norepa", range(4, 8), 0.0),
    "47r": Method("4567-patch-gate-inddrop", range(4, 8), 0.5),
    "1219": Method("12to19-patch-gate-inddrop-norepa", range(12, 20), 0.0),
    "1219r": Method("12to19-patch-gate-inddrop-repa-dinov2b", range(12, 20), 0.5),
    "all": Method("all-patch-gate-inddrop-norepa", range(32), 0.0, True),
    "allr": Method("all-patch-gate-inddrop-repa-dinov2b", range(32), 0.5, True),
}


def checkpoint(key):
    return PROJECT / "checkpoints" / (PREFIX + METHODS[key].tag + "-e80") / "checkpoint-80.pth"


def output_for(key, scale):
    if scale not in CFG_GRID:
        raise ValueError(f"Unexpected Pixel CFG {scale!r}")
    return checkpoint(key).parent / (
        f"eval_checkpoint-80_jitcfg{scale}_v_1_1-v_0_0_interval0.1-1.0_raev2_euler100_pixelheun50_image50000"
    )


def _gpu_only():
    if not socket.gethostname().split(".")[0].startswith("gpu-"):
        raise RuntimeError("Checkpoint inspection and sampling must run on a GPU node")


def configure():
    _gpu_only()
    os.chdir(PROJECT)
    sys.dont_write_bytecode = True
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    for name in ("GPU_HOST", "IMAGES_DIR", "PIXEL_CHECKPOINT"):
        os.environ.pop(name, None)
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "NPROC_PER_NODE": "8",
        "PYTHON_BIN": str(PY), "PYTHONPATH": f"{PROJECT}:{RAE}/src",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
        "EVAL_BATCH_SIZE": "16", "OFFLINE_GPU_MEMORY_FRACTION": "0.16", "HF_HUB_OFFLINE": "1",
        "NANOGEN_EVALS_ROOT": str(ROOT / "nanogen-evals"), "FID_STATS_ROOT": str(ROOT / "fid_stats"),
        "PRETRAIN_MODELS_ROOT": str(WEIGHTS.parent), "RAEV2_ROOT": str(RAE),
        "RAEV2_MODELS_ROOT": str(WEIGHTS), "RAEV2_CHECKPOINT": str(DDT),
        "DINO_STAT_PATH": str(STATS), "RAEV2_CONFIG": str(CONFIG),
    })
    if os.environ["PATH"].split(":")[0] != str(PY.parent):
        os.environ["PATH"] = f"{PY.parent}:{os.environ['PATH']}"


def check_assets():
    """Run the same read-only asset check as offline_sample_eval.sh before handoff."""
    _gpu_only()
    evaluator = ROOT / "jit_cond/jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred"
    env = dict(os.environ, PYTHONPATH=f"{evaluator}:{os.environ['PYTHONPATH']}")
    subprocess.run([str(PY), "-m", "evaluation.evaluate_fdr6", "--cache-root",
                    env["NANOGEN_EVALS_ROOT"], "--metrics", "fid,inception_score,fdr6",
                    "--check-assets"], env=env, cwd=PROJECT, stdout=subprocess.DEVNULL, check=True)


def sample_args(key, scale):
    method = METHODS[key]
    return [
        "--checkpoint", str(checkpoint(key)), "--output_dir", str(output_for(key, scale)),
        "--depth", "32", "--grounding_layers", *map(str, method.layers),
        *(["--grounding_final"] if method.final else []),
        "--repa_weight", str(method.repa), "--condition_mode_pixel", "pred", "--noise_beta_dino_pixel", "0.25",
        "--steps_raev2", "100", "--sampling_method_pixel", "heun", "--steps_pixel", "50",
        "--cfg_pixel", scale, "--cfg_branches_pixel", "v_1_1", "v_0_0",
        "--interval_min_pixel", "0.1", "--interval_max_pixel", "1.0",
        "--num_images", "50000", "--gen_bsz", "16", "--seed", "0", "--samples_only",
    ]


def validate_checkpoint(key):
    """GPU host only. Inspect the archive with mmap and no model allocation."""
    _gpu_only()
    from checkpoint_io import ARCH_FIELDS, latent_spec, read_checkpoint
    from main_jit import get_args_parser, validate_args
    from omegaconf import OmegaConf

    path = checkpoint(key)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a fixed snapshot at {path}")
    options = get_args_parser().parse_args(["--evaluate_gen", *sample_args(key, "1.6")])
    validate_args(options)
    cfg = OmegaConf.load(CONFIG).guidance
    if (cfg.cfg.scale, cfg.ig.scale, cfg.ig.t_min, cfg.ig.t_max) != (1.0, 1.78, 0.1, 1.0):
        raise ValueError(f"Unexpected RAEv2 guidance in {CONFIG}")
    state = read_checkpoint(path)
    if (state["epoch"] != 80 or not state["model"] or not state["model_ema"]
            or not state["repa_projection"] or state["latent_spec"] != latent_spec(options)):
        raise ValueError(f"Missing E80 model/EMA or mismatched DINO statistics in {path}")
    for name in ARCH_FIELDS + ("repa_weight",):
        value = state["args"].get(name, False if name == "grounding_final" else None)
        if value != getattr(options, name):
            raise ValueError(f"Unexpected {name}={value!r} in {path}")


def _weights(path):
    info = path.stat()
    return [str(path.resolve()), info.st_size, info.st_mtime_ns]


def _validate_manifest(key, scale, folder):
    # An existing image_dir.txt skips the generator and its normal resume checks.
    meta = folder / "sampling.json"
    if not meta.is_file():
        meta = folder.parent / "sampling.json"
    info = json.loads(meta.read_text())
    method = METHODS[key]
    expected = dict(epoch=80, model="PixelDiT2-H/16", img_size=256, num_images=50000,
                    depth=32, grounding_layers=list(method.layers), grounding_final=method.final,
                    repa_weight=method.repa, condition_mode_pixel="pred", steps_raev2=100,
                    sampling_method_pixel="heun", steps_pixel=50, cfg_pixel=float(scale),
                    cfg_branches_pixel=["v_1_1", "v_0_0"], interval_min_pixel=0.1, interval_max_pixel=1.0,
                    seed=0, world_size=8, gen_bsz=16, checkpoint=_weights(checkpoint(key)),
                    raev2_checkpoint=_weights(DDT))
    for field, value in expected.items():
        if info.get(field) != value:
            raise ValueError(f"Unexpected {field} in {meta}")


def read_result(key, scale):
    out = output_for(key, scale)
    report = out / "offline_metrics.json"
    if not report.exists():
        return None
    if out.is_symlink() or report.is_symlink() or report.stat().st_size > 131072:
        raise ValueError(f"Invalid report path or size: {report}")
    data = json.loads(report.read_text())
    source = Path(data["source"])
    if (data["num_images"] != 50000 or data["image_shape"] != [256, 256, 3]
            or data["fid_reference"] != "imagenet_256_fid_stats" or "fd-evaluator 0.1.0" not in data["evaluator"]
            or source.parent != out or source.is_symlink() or not source.name.startswith(f"epoch80-cfg{scale}-")
            or (out / "image_dir.txt").read_text().strip() != str(source)):
        raise ValueError(f"Evaluation provenance mismatch in {report}")
    # Historical 12–19 no-REPA sample folders were removed after evaluation.
    if key != "1219" or (source / "sampling.json").exists() or (out / "sampling.json").exists():
        _validate_manifest(key, scale, source)
    metrics = {name: float(data["metrics"][name]) for name in ("fid", "inception_score", "fdr6")}
    if not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
        raise ValueError(f"Invalid scores in {report}")
    return metrics


def run_point(key, scale):
    """Generate, resume, or finish scoring a single point. Leave all outputs intact."""
    _gpu_only()
    out = output_for(key, scale)
    result = read_result(key, scale)
    if result is not None:
        return result
    if key == "1219" or out.is_symlink():
        raise ValueError(f"Refusing to start a new run in {out}")
    validate_checkpoint(key)
    args = sample_args(key, scale)
    folders = list(out.glob("epoch*-cfg*-*"))
    if len(folders) > 1:
        raise ValueError(f"Ambiguous sample directories in {out}")
    if folders:
        folder = folders[0]
        if folder.is_symlink() or not folder.is_dir() or not folder.name.startswith(f"epoch80-cfg{scale}-"):
            raise ValueError(f"Unexpected sample path {folder}")
        args.extend(["--resume_samples", str(folder)])
    marker = out / "image_dir.txt"
    if marker.exists() and marker.stat().st_size:
        if len(folders) != 1 or marker.read_text().strip() != str(folders[0]):
            raise ValueError(f"Unverified sample source in {marker}")
        _validate_manifest(key, scale, folders[0])
    subprocess.run(["bash", str(PROJECT / "sh/offline_sample_eval.sh"), str(out), "50000", *args],
                   cwd=PROJECT, check=True)
    result = read_result(key, scale)
    if result is None:
        raise RuntimeError(f"Missing evaluation report in {out}")
    return result
