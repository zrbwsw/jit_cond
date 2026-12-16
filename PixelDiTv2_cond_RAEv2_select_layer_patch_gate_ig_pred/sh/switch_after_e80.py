"""Run in a dedicated development tmux pane. Hand off one GPU node after E80."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import socket
import subprocess as sp
import sys
import time
from datetime import datetime, timezone


SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parent.parent
ROOT = PROJECT.parent.parent
PY = ROOT / "envs/irepa-py310-cu126-20261015/bin/python"
RUN = ROOT / "scripts/run_on_gpu.sh"
PREFIX = "stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-"
PLANS = {
    "gpu1": ("gpu1-pixeldith-4567-norepa-e50-to-e80",
             "4567-patch-gate-inddrop-norepa-e80", "4567-patch-gate-inddrop-e80",
             "checkpoint-60.pth", 60, 80, range(4, 8), 0.5),
    "gpu2": ("gpu2-pixeldith-12to19-repa-dinov2b-e80",
             "12to19-patch-gate-inddrop-repa-dinov2b-e80", "12to19-patch-gate-inddrop-norepa-e160",
             "checkpoint-last.pth", 128, 160, range(12, 20), 0.0),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def output(*args):
    return sp.check_output(args, text=True).strip()


def note(message):
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with (old / "handoff-e80.log").open("a") as log:
        print(line, file=log)


def fingerprint(path):
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def pane():
    line = output("tmux", "display-message", "-p", "-t", f"={session}:",
                  "#S #{pane_id} #{pane_pid} #{pane_current_command}")
    name, ident, pid, command = line.split()
    proc = Path("/proc") / pid
    argv = (proc / "cmdline").read_bytes().split(b"\0")
    require(name == session and command == "ssh" and b"-t" in argv
            and (proc / "cwd").resolve() == PROJECT
            and any(old.name.encode() in arg for arg in argv), "Unexpected previous SSH pane")
    return ident, pid, (proc / "stat").read_text().split()[21]


def controller():
    require(output("hostname", "-s") == "agent", "Start from the development node")
    original = pane()
    require(not fixed.exists(), "E80 was already present before monitoring")
    token = secrets.token_hex(12)
    command = ["bash", str(RUN), "agent-gpu-l2-" + args.gpu[-1], str(PY), "-u", str(SCRIPT),
               args.gpu, args.host, str(args.pid), args.start, "--worker", token]
    sp.run([command[0], command[1], "--dry-run", *command[2:]], stdout=sp.DEVNULL, check=True)
    if args.dry_run:
        print("Previous pane", original, "Target", args.host, "Source", fixed)
        print(shlex.join(train_command()))
        return
    require(os.environ.get("TMUX") and sys.stdin.isatty(), "Expected a dedicated tmux pane")
    # The worker validates the file on the GPU node. Only the development host
    # can send Ctrl-C to the existing foreground SSH session.
    with sp.Popen(command, stdout=sp.PIPE, text=True, errors="replace") as child:
        for line in child.stdout:
            if line.strip() != "E80_READY " + token:
                print(line, end="", flush=True)
                continue
            require(pane() == original, "Previous tmux pane changed; refusing to interrupt")
            sp.run(["tmux", "send-keys", "-t", original[0], "C-c"], check=True)
            note(f"Sent Ctrl-C to {session} {original[0]} after validating E80")
            break
        for line in child.stdout:
            print(line, end="", flush=True)
        raise SystemExit(child.wait())


def previous_running():
    proc = Path("/proc") / str(args.pid)
    try:
        stat = (proc / "stat").read_text().split()
        if stat[2] == "Z":
            return False
        argv = os.fsdecode((proc / "cmdline").read_bytes()).split("\0")
        cwd = (proc / "cwd").readlink()
    except (ProcessLookupError, FileNotFoundError):
        return False
    require(stat[21] == args.start and cwd == PROJECT and "torch.distributed.run" in argv
            and str(PROJECT / "main_jit.py") in argv and "--output_dir" in argv
            and argv[argv.index("--output_dir") + 1] == str(old)
            and [argv[i + 1] for i, arg in enumerate(argv) if arg == "--epochs"][-1] == "80",
            "Previous launcher identity changed")
    return True


def train_command():
    return ["bash", "sh/train_pixel.sh", "--output_dir", str(dest), "--epochs", str(goal),
            "--depth", "32", "--grounding_layers", *map(str, layers), "--condition_mode_pixel", "pred",
            "--noise_beta_dino_pixel", "0.25", "--repa_weight", str(repa), "--repa_align_layer", "8",
            "--label_drop_prob", "0.1", "--grounding_drop_p", "0.1", "--cfg_pixel", "2.0",
            "--cfg_branches_pixel", "v_1_1", "v_0_0", "--interval_min_pixel", "0.1",
            "--interval_max_pixel", "1.0", "--online_eval", "--eval_freq", "20",
            "--save_last_freq", "1", "--save_interval", "20", "--batch_size", "64",
            "--accum_steps", "2", "--resume", str(resume)]


def configure():
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    assets = ROOT / "pretrain_models"
    rae = ROOT / "jit_cond/RAEv2"
    os.environ.pop("GPU_HOST", None)
    os.environ.update({
        "PYTHON_BIN": str(PY), "PYTHONPATH": f"{PROJECT}:{rae}/src", "PATH": f"{PY.parent}:{os.environ['PATH']}",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
        "NPROC_PER_NODE": "8", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HF_HUB_OFFLINE": "1", "TORCH_NCCL_TRACE_BUFFER_SIZE": "4096",
        "IMAGENET_ROOT": str(ROOT.parent / "imagenet"), "PRETRAIN_MODELS_ROOT": str(assets),
        "DINOV3_REPO": str(ROOT / "Pixel_DIffusion/Ours_BaseT_rmsnorm2_Residual_1016/SSL_code/dinov3"),
        "DINO_ENCODER_WEIGHTS_PATH": str(assets / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
        "REPA_ENCODER_WEIGHTS_PATH": str(assets / "dinov2_vitb14_pretrain.pth"),
        "DINO_STAT_PATH": str(assets / "RAEv2/stage1/imagenet/dinov3l-k7/stats.pt"),
        "RAEV2_ROOT": str(rae), "RAEV2_MODELS_ROOT": str(assets / "RAEv2"),
        "RAEV2_CHECKPOINT": str(assets / "RAEv2/stage2/imagenet/dinov3l-k7/checkpoint.pt"),
        "RAEV2_CONFIG": str(rae / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"),
        "FID_STATS_ROOT": str(ROOT / "fid_stats"), "FID_STATS_PATH": str(ROOT / "fid_stats/jit_in256_stats.npz"),
    })
    sys.dont_write_bytecode = True


def verify(path, epoch, current=False):
    # This function is only called on the assigned GPU host. No model is built.
    from checkpoint_io import ARCH_FIELDS, TRAIN_FIELDS, latent_spec, read_checkpoint
    from main_jit import get_args_parser, validate_args
    ck = read_checkpoint(path)
    params = ck["args"]
    group = ck["optimizer"]["param_groups"][0]
    require(ck["epoch"] == epoch and params["epochs"] == (80 if current else goal)
            and params["grounding_layers"] == list(layers)
            and params["repa_weight"] == (0.5 - repa if current else repa)
            and params["world_size"] == 8 and params["batch_size"] == 64 and params["accum_steps"] == 2
            and ck["model"] and ck["model_ema"] and ck["optimizer"]["state"]
            and group["completed_updates"] == epoch * 1251, f"Unexpected checkpoint state: {path}")
    if not current:
        options = get_args_parser().parse_args(train_command()[2:])
        require(validate_args(options) == path and ck["latent_spec"] == latent_spec(options),
                "Resume assets or statistics differ")
        defaults = {"grounding_final": False, "noise_beta_dino_pixel": 0.25}
        for key in ARCH_FIELDS + TRAIN_FIELDS + ("lr", "weight_decay", "warmup_steps", "seed", "eval_freq"):
            require(params.get(key, defaults.get(key)) == getattr(options, key), f"Mismatch in {key}")
    note(f"Verified {path.parent.name}/{path.name} E{epoch}, updates={group['completed_updates']}, "
         f"REPA={params['repa_weight']}, optimizer and EMA present")


def destination_state():
    require(not (dest / f"checkpoint-{goal}.pth").exists(), "Destination already complete")
    return [fingerprint(resume), fingerprint(dest / "train.log"),
            sorted((p.name, fingerprint(p)) for p in dest.glob("checkpoint-*.pth"))]


def idle():
    if output("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"):
        return False
    free = output("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()
    return len(free) == 8 and min(map(int, free)) > 120000


def worker():
    here = output("hostname", "-s")
    require(here == args.host and here != "agent" and socket.gethostname().split(".")[0] == here,
            "GPU host mismatch")
    configure()
    note(f"{args.gpu} {here} cwd={Path.cwd()} pid={args.pid}, waiting for {fixed}")
    require(previous_running() and not fixed.exists(), "Expected active pre-E80 training")
    initial = destination_state()
    verify(resume, start_epoch)
    note(f"Monitoring E80. Next: {dest.name} E{start_epoch} -> E{goal}")
    heartbeat = 0
    while not fixed.is_file():
        require(previous_running(), "Previous job ended before E80")
        if time.monotonic() >= heartbeat:
            with (old / "train.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 8192))
                steps = re.findall(rb"Epoch \[(\d+)\]\s+\[\s*(\d+)/(\d+)\]", log.read())
            if steps:
                epoch, batch, length = map(int, steps[-1])
                note(f"Waiting at epoch {epoch + 1}/80, batch {batch}/{length}")
            heartbeat = time.monotonic() + 300
        time.sleep(1)
    # save_epoch closes the temporary file and atomically replaces the fixed
    # checkpoint after writing last. Never use last alone as the trigger.
    require(not fixed.is_symlink() and fixed.stat().st_size == (old / "checkpoint-last.pth").stat().st_size,
            "Incomplete E80 save")
    verify(fixed, 80, current=True)
    require(previous_running(), "E80 launcher changed")
    print("E80_READY " + args.worker, flush=True)
    for _ in range(120):
        if not previous_running() and idle():
            break
        time.sleep(2)
    else:
        raise RuntimeError("Previous job or another GPU process is still active. No new job started.")
    require(initial == destination_state(), "Destination changed while queued")
    require(shutil.disk_usage(dest).free > 96 * 1024**3, "Insufficient checkpoint space")
    verify(resume, start_epoch)
    require(idle(), "GPUs became busy")
    note(f"Launching {dest.name} on GPUs 0-7 from {resume.name}, logging to {dest}/train.log")
    os.execvp("bash", ["bash", "-c", 'set -o pipefail; log=$1; shift; "$@" 2>&1 | tee -a "$log"',
                       "bash", str(dest / "train.log"), *train_command()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", choices=PLANS)
    parser.add_argument("host")
    parser.add_argument("pid", type=int)
    parser.add_argument("start", help="Previous torchrun start time from /proc/PID/stat field 22")
    parser.add_argument("--worker")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    session, src_name, dst_name, filename, start_epoch, goal, layers, repa = PLANS[args.gpu]
    old, dest = (PROJECT / "checkpoints" / (PREFIX + name) for name in (src_name, dst_name))
    fixed, resume = old / "checkpoint-80.pth", dest / filename
    if args.worker:
        require(not args.dry_run, "Dry-run is a development host option")
        with (dest / ".e80-handoff.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                worker()
            except Exception as exc:
                note(f"Handoff failed: {exc}")
                raise
    else:
        controller()
