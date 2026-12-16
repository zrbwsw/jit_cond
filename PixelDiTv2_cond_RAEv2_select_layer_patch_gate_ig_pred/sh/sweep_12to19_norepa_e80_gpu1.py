#!/usr/bin/env python3
"""Continue the E80 CFG sweep after the existing CFG 1.5 tmux job finishes."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import time


PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT.parent.parent
PYTHON = ROOT / "envs/irepa-py310-cu126-20261015/bin/python"
RUN = ROOT / "scripts/run_on_gpu.sh"
HOST = "agent-gpu-l2-1"
SESSION = "gpu1-pixeldith-e80-12to19-cfg-sweep"
PREVIOUS = "gpu1-pixeldith-e80-12to19-cfg15-resume"
EXPERIMENT = "stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e80"
CK = PROJECT / "checkpoints" / EXPERIMENT
STATE = CK / "cfg_sweep_gpu1"


def output_for(tenth):
    return CK / (f"eval_checkpoint-80_jitcfg{tenth / 10:.1f}_v_1_1-v_0_0_"
                 "interval0.1-1.0_raev2_euler100_pixelheun50_image50000")


def run(command, **kwargs):
    return subprocess.run([str(item) for item in command], check=True, **kwargs)


def read_result(tenth):
    out = output_for(tenth)
    report = out / "offline_metrics.json"
    if not report.is_file():
        return None
    if report.stat().st_size > 131072:
        raise ValueError(f"Unexpected report size in {out}")
    data = json.loads(report.read_text())
    source = Path(data["source"])
    if (data.get("num_images") != 50000 or data.get("fid_reference") != "imagenet_256_fid_stats"
            or "fd-evaluator 0.1.0" not in data.get("evaluator", "")
            or source.parent.resolve() != out.resolve()
            or not source.name.startswith(f"epoch80-cfg{tenth / 10:.1f}-")):
        raise ValueError(f"Unexpected evaluation provenance in {report}")
    metrics = {key: float(data["metrics"][key]) for key in ("fid", "inception_score", "fdr6")}
    if not all(math.isfinite(value) and value >= 0 for value in metrics.values()):
        raise ValueError(f"Invalid metrics in {report}")
    return {"scale": tenth / 10, "output_dir": str(out), "source": str(source), **metrics}


def write_status(phase, results, **extra):
    best = min(results, key=lambda point: results[point]["fid"]) if results else None
    data = {"phase": phase, "updated_unix": time.time(), "host": socket.gethostname().split(".")[0],
            "objective": "fid", "step": 0.1, "best_scale": best / 10 if best is not None else None,
            "results": [results[key] for key in sorted(results)], **extra}
    temporary = STATE / "status.json.incomplete"
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(STATE / "status.json")
    rows = ["scale\tfid\tinception_score\tfdr6\toutput_dir"]
    rows.extend("\t".join(str(results[key][field]) for field in
                          ("scale", "fid", "inception_score", "fdr6", "output_dir"))
                for key in sorted(results))
    (STATE / "metrics.tsv").write_text("\n".join(rows) + "\n")


def next_point(results):
    best = min(results, key=lambda point: results[point]["fid"])
    return next((point for point in (best - 1, best + 1) if point >= 0 and point not in results), None)


def clean_completed(tenth):
    result = read_result(tenth)
    if result is None:
        raise ValueError("Refusing cleanup without complete metrics")
    out, source = output_for(tenth), Path(result["source"])
    if out.is_symlink() or source.is_symlink():
        raise ValueError("Refusing cleanup through a symlink")
    removed = 0
    with (out / ".offline_eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for directory in (source, out):
            if not directory.exists():
                continue
            for path in directory.iterdir():
                generated_png = directory == source and re.fullmatch(r"[0-9]{5}(?:\.tmp)?\.png", path.name)
                if (generated_png or path.suffix == ".npz") and path.is_file() and not path.is_symlink():
                    path.unlink()
                    removed += 1
    print(f"CFG {tenth / 10:.1f}, removed {removed} generated files after metrics verification", flush=True)


def require_free_gpus():
    apps = run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
               capture_output=True, text=True).stdout.strip()
    free = run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
               capture_output=True, text=True).stdout.split()
    if apps or len(free) != 8 or any(int(value) < 24576 for value in free):
        raise RuntimeError("GPU1 is busy or does not have eight GPUs with 24 GiB free. No processes stopped.")


def worker(expected_host):
    actual = socket.gethostname().split(".")[0]
    print(f"Host {actual}, cwd {Path.cwd()}", flush=True)
    if actual == "agent" or actual != expected_host:
        raise RuntimeError(f"Unexpected worker host, expected {expected_host}")
    os.chdir(PROJECT)
    os.environ.pop("GPU_HOST", None)
    os.environ.pop("IMAGES_DIR", None)
    pretrain = ROOT / "pretrain_models"
    raev2 = ROOT / "jit_cond/RAEv2"
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "NPROC_PER_NODE": "8",
        "PYTHON_BIN": str(PYTHON), "PATH": f"{PYTHON.parent}:{os.environ['PATH']}",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "EVAL_BATCH_SIZE": "16", "OFFLINE_GPU_MEMORY_FRACTION": "0.16", "HF_HUB_OFFLINE": "1",
        "NANOGEN_EVALS_ROOT": str(ROOT / "nanogen-evals"), "FID_STATS_ROOT": str(ROOT / "fid_stats"),
        "PRETRAIN_MODELS_ROOT": str(pretrain), "RAEV2_ROOT": str(raev2),
        "RAEV2_MODELS_ROOT": str(pretrain / "RAEv2"),
        "RAEV2_CHECKPOINT": str(pretrain / "RAEv2/stage2/imagenet/dinov3l-k7/checkpoint.pt"),
        "DINO_STAT_PATH": str(pretrain / "RAEv2/stage1/imagenet/dinov3l-k7/stats.pt"),
        "RAEV2_CONFIG": str(raev2 / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"),
        "PYTHONPATH": f"{PROJECT}:{raev2}/src",
    })
    STATE.mkdir(exist_ok=True)
    results = {}
    with (STATE / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            # The interrupted point must finish successfully before any new point starts.
            if read_result(15) is None:
                raise RuntimeError("CFG 1.5 did not complete. Preserve its samples and check its log.")
            for tenth in range(0, 20):
                result = read_result(tenth)
                if result is not None:
                    results[tenth] = result
                    clean_completed(tenth)
            while True:
                best = min(results, key=lambda point: results[point]["fid"])
                tenth = next_point(results)
                if tenth is None:
                    write_status("complete", results,
                                 stop_reason="Best measured FID has both adjacent 0.1 points, or is at zero.")
                    print(f"Sweep complete, best measured CFG {best / 10:.1f}, FID {results[best]['fid']}",
                          flush=True)
                    return
                out = output_for(tenth)
                require_free_gpus()
                run(["df", "-h", CK])
                run(["df", "-i", CK])
                if shutil.disk_usage(CK).free < 32 * 1024 ** 3:
                    raise RuntimeError("Less than 32 GiB free for the next 50k sample set and evaluation")
                directories = list(out.glob(f"epoch80-cfg{tenth / 10:.1f}-*")) if out.exists() else []
                if len(directories) > 1 or any(path.is_symlink() or not path.is_dir() for path in directories):
                    raise RuntimeError(f"Ambiguous sample directories in {out}")
                args = ["--checkpoint", str(CK / "checkpoint-80.pth"), "--output_dir", str(out),
                        "--depth", "32", "--grounding_layers", *map(str, range(12, 20)),
                        "--repa_weight", "0", "--condition_mode_pixel", "pred",
                        "--noise_beta_dino_pixel", "0.25", "--steps_raev2", "100", "--steps_pixel", "50",
                        "--cfg_pixel", f"{tenth / 10:.1f}", "--cfg_branches_pixel", "v_1_1", "v_0_0",
                        "--interval_min_pixel", "0.1", "--interval_max_pixel", "1.0",
                        "--num_images", "50000", "--gen_bsz", "16", "--seed", "0", "--samples_only"]
                if directories:
                    args.extend(["--resume_samples", str(directories[0])])
                write_status("sampling_and_evaluation", results, current_scale=tenth / 10)
                run(["bash", PROJECT / "sh/offline_sample_eval.sh", out, "50000", *args])
                result = read_result(tenth)
                if result is None:
                    raise RuntimeError(f"Missing metrics after CFG {tenth / 10:.1f}")
                results[tenth] = result
                clean_completed(tenth)
                write_status("point_complete", results, current_scale=tenth / 10)
        except Exception as error:
            write_status("failed", results, error=str(error))
            raise


def launch(preview):
    if socket.gethostname().split(".")[0] != "agent":
        raise RuntimeError("Launch from the development host agent")
    jobs = run(["rjob", "get", "--namespace", "ailab-safeshared", "--name", HOST],
               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    matches = re.findall(r"replica agent-gpu-l2-1-[^\s:]+: RUNNING, ([^.\s,]+)", jobs)
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one running GPU1 replica")
    remote = ["bash", RUN, HOST, PYTHON, Path(__file__).resolve(), "--worker", matches[0]]
    print(f"Wait for tmux {PREVIOUS}, then {shlex.join(map(str, remote))}", flush=True)
    if preview:
        return
    STATE.mkdir(exist_ok=True)
    with (STATE / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.run(["tmux", "has-session", "-t", f"={SESSION}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            raise RuntimeError(f"tmux {SESSION} already exists")
        body = '''set -euo pipefail
previous=$1
report=$2
log=$3
shift 3
while tmux has-session -t "=$previous" 2>/dev/null; do sleep 30; done
if [[ ! -s "$report" ]]; then
    printf 'CFG 1.5 has no metrics, continuation cancelled. Original samples preserved.\\n' | tee -a "$log"
    exit 1
fi
"$@" 2>&1 | tee -a "$log"
'''
        run(["tmux", "new-session", "-d", "-s", SESSION, "-c", PROJECT, "bash", "-c", body,
             "bash", PREVIOUS, output_for(15) / "offline_metrics.json", STATE / "launcher.log", *remote])
        write_status("waiting_for_cfg1.5", {}, waiting_for_tmux=PREVIOUS)
    print(f"Queued in tmux {SESSION}, status in {STATE}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", metavar="EXPECTED_HOST")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if options.worker:
        if options.dry_run:
            parser.error("--dry-run is a development-host option")
        worker(options.worker)
    else:
        launch(options.dry_run)
