"""Run one Table 10 evaluation directly on an allocated eight-GPU node."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

from table10_e80_sampling import CFG_GRID, PROJECT, checkpoint, output_for, sample_args


def check_report(report, scale):
    data = json.loads(report.read_text())
    folder = Path(data["source"])
    if (data["num_images"] != 50000 or data["image_shape"] != [256, 256, 3]
            or data["fid_reference"] != "imagenet_256_fid_stats"
            or "fd-evaluator 0.1.0" not in data["evaluator"]
            or folder.parent != report.parent or not folder.name.startswith(f"epoch80-cfg{scale}-")
            or folder != Path((report.parent / "image_dir.txt").read_text().strip())
            or not all(math.isfinite(float(data["metrics"][metric]))
                       for metric in ("fid", "inception_score", "fdr6"))):
        raise ValueError(f"Unexpected evaluation report at {report}")
    print(f"Verified {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("all", "allr", "47r"))
    parser.add_argument("scale", choices=CFG_GRID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    key, scale = args.method, args.scale
    repo = PROJECT.parent
    rae = Path(os.environ.get("RAEV2_ROOT", repo / "RAEv2")).expanduser().resolve()
    weights = Path(os.environ.get("RAEV2_MODELS_ROOT", repo.parent / "pretrain_models/RAEv2")).expanduser().resolve()
    assets = Path(os.environ.get("NANOGEN_EVALS_ROOT", repo.parent / "nanogen-evals")).expanduser().resolve()
    # The original workstation also has the JiT evaluator in the non-REPA tree.
    # The REPA tree ships the same fd-evaluator in a clean checkout of jit_cond.
    evaluator = repo / "jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred_repa"
    env = os.environ.copy()
    for name in ("GPU_HOST", "IMAGES_DIR", "PIXEL_CHECKPOINT"):
        env.pop(name, None)
    devices = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")]
    if len(set(devices)) != 8 or len(devices) != 8 or not all(devices):
        parser.error("Use eight distinct visible GPUs to preserve the Table 10 seed and batch layout")
    env.update(
        PYTHON_BIN=sys.executable, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
        PYTHONPATH=os.pathsep.join(map(str, (PROJECT, rae / "src", evaluator))),
        RAEV2_ROOT=str(rae), RAEV2_MODELS_ROOT=str(weights), NANOGEN_EVALS_ROOT=str(assets),
        CUDA_VISIBLE_DEVICES=",".join(devices), NPROC_PER_NODE="8", EVAL_BATCH_SIZE="16",
    )
    env.setdefault("DINO_STAT_PATH", str(weights / "stage1/imagenet/dinov3l-k7/stats.pt"))
    env.setdefault("RAEV2_CHECKPOINT", str(weights / "stage2/imagenet/dinov3l-k7/checkpoint.pt"))
    env.setdefault("RAEV2_CONFIG", str(rae / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"))

    out = output_for(key, scale)
    cmd = ["bash", "sh/offline_sample_eval.sh", str(out), "50000", *sample_args(key, scale)]
    if out.is_symlink():
        parser.error(f"Unexpected symlink at {out}")
    folders = list(out.glob("epoch*-cfg*-*"))
    if len(folders) > 1:
        parser.error(f"Multiple image directories in {out}")
    if folders:
        folder = folders[0]
        if folder.is_symlink() or not folder.is_dir() or not folder.name.startswith(f"epoch80-cfg{scale}-"):
            parser.error(f"Unexpected image directory {folder}")
        cmd += ["--resume_samples", str(folder)]
    marker = out / "image_dir.txt"
    report = out / "offline_metrics.json"
    if report.is_file() and report.stat().st_size:
        check_report(report, scale)
        return
    if marker.is_file() and marker.stat().st_size:
        if not folders or marker.read_text().strip() != str(folders[0]):
            parser.error(f"Unexpected image source in {marker}")
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if socket.gethostname().split(".")[0] == "agent":
        parser.error("Run sampling on the allocated GPU node")
    for path in (checkpoint(key), evaluator / "evaluation/evaluate_fdr6.py",
                 *(Path(env[k]) for k in ("DINO_STAT_PATH", "RAEV2_CHECKPOINT", "RAEV2_CONFIG"))):
        if not path.is_file():
            parser.error(f"Missing {path}")
    subprocess.run(cmd, env=env, cwd=PROJECT, check=True)
    check_report(report, scale)


if __name__ == "__main__":
    main()
