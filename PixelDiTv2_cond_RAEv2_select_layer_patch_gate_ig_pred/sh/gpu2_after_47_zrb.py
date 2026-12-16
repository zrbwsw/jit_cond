"""Stop the current Table 10 GPU2 lane after E80 4–7 CFG 1.7, then run zrb.sh."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess as sp
import time
from datetime import datetime, timezone

import table10_e80_sampling as sample


ROOT, PROJECT = sample.ROOT, sample.PROJECT
SCRIPT = Path(__file__).resolve()
QUEUE = PROJECT / "sh/queue_table10_e80.py"
HOST = "gpu-lg-cmc-h-h200-1869"
RUN_ID = "20261214T174326Z-d774f270"
STATE = PROJECT / "checkpoints/table10_e80_cfg16_17" / RUN_ID
OUT = sample.output_for("47", "1.7")
OLD = "table10-e80-cfg16-17"
PANE = "%12"
SSH, SSH_BIRTH = 232795, "11417758"
WORKER, BIRTH = 942444, "401284611"
ZRB = ROOT / "scripts/zrb.sh"
KEEP = ROOT / "scripts/gpu_keepalive.py"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def capture(*args):
    return sp.check_output(args, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def note(message):
    line = f"{now()} {message}"
    print(line, flush=True)
    with (STATE / "gpu2-zrb.log").open("a") as f:
        print(line, file=f)


def process(pid):
    root = Path("/proc") / str(pid)
    stat = (root / "stat").read_text().split()
    if stat[2] == "Z":
        raise ProcessLookupError(pid)
    argv = os.fsdecode((root / "cmdline").read_bytes()).rstrip("\0").split("\0")
    return stat, argv, (root / "cwd").readlink()


def check_pane():
    target = capture("tmux", "display-message", "-p", "-t", PANE,
                     "#S #W #{pane_id} #{pane_pid} #{pane_current_command}")
    check(target == f"{OLD} gpu2 {PANE} {SSH} ssh", "GPU2 pane changed")
    stat, argv, cwd = process(SSH)
    check(stat[21] == SSH_BIRTH and cwd == PROJECT and "-t" in argv
          and any("agent-gpu-l2-2-52360329-cfcd2" in a for a in argv)
          and all(s in argv[-1] for s in (str(QUEUE), "--worker", "gpu2", RUN_ID)),
          "GPU2 SSH identity changed")


def lane():
    return json.loads((STATE / "gpu2.json").read_text())


def check_point():
    info = lane()
    check(info.get("phase") == "running" and info.get("current") == "47"
          and info.get("scale") == "1.7", "Expected 4–7 no REPA CFG 1.7 on GPU2")


def controller(dry_run):
    check(capture("hostname", "-s") == "agent", "Run controller on agent")
    check_pane()
    check_point()
    marker = "READY_" + secrets.token_hex(16)
    # GPU2's system interpreter supports pidfds. zrb.sh uses the project CUDA environment.
    remote = ["agent-gpu-l2-2", "env", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1",
              "/usr/bin/python3", "-B", "-u", str(SCRIPT), "--worker", marker]
    run = ["bash", str(ROOT / "scripts/run_on_gpu.sh")]
    sp.run([*run, "--dry-run", *remote], check=True, stdout=sp.DEVNULL)
    if dry_run:
        print(f"{HOST}, {OLD} {PANE}, {OUT}/offline_metrics.json -> {ZRB} start")
        return
    with sp.Popen([*run, *remote], stdout=sp.PIPE, text=True) as child:
        for line in child.stdout:
            if line.strip() != marker:
                print(line, end="", flush=True)
                continue
            check_pane()
            check(sample.read_result("47", "1.7") is not None, "Metrics not available on agent")
            sp.run(["tmux", "send-keys", "-t", PANE, "C-c"], check=True)
            note(f"Sent Ctrl-C only to {OLD} gpu2 pane {PANE}")
        check(child.wait() == 0, "GPU2 handoff failed; see gpu2-zrb.log")


def same_worker():
    try:
        stat, argv, cwd = process(WORKER)
    except (FileNotFoundError, ProcessLookupError):
        return False
    check(stat[21] == BIRTH and cwd == PROJECT and stat[4] == str(WORKER)
          and argv[-5:] == [str(QUEUE), "--worker", "gpu2", "--run", RUN_ID],
          "GPU2 queue process changed")
    return True


def check_child():
    pids = capture("pgrep", "-P", str(WORKER), "-x", "bash").split()
    check(len(pids) == 1, "Expected one foreground evaluation child")
    stat, argv, cwd = process(int(pids[0]))
    check(stat[3] == str(WORKER) and stat[4] == str(WORKER) and cwd == PROJECT
          and argv[1:4] == [str(PROJECT / "sh/offline_sample_eval.sh"), str(OUT), "50000"]
          and argv[argv.index("--checkpoint") + 1] == str(sample.checkpoint("47"))
          and argv[argv.index("--cfg_pixel") + 1] == "1.7", "Unexpected offline point")


def wait_for_metrics():
    check_point()
    check_child()
    heartbeat = 0
    while True:
        check(same_worker(), "GPU2 worker exited before scoring")
        if (OUT / "offline_metrics.json").is_file():
            return sample.read_result("47", "1.7")
        if time.monotonic() >= heartbeat:
            check_point()
            stage = "evaluating" if (OUT / "image_dir.txt").is_file() else "sampling"
            note(f"Waiting for 47 CFG 1.7 50K FID/IS/FDR6, {stage}, GPU2 PID {WORKER}")
            heartbeat = time.monotonic() + 300
        time.sleep(0.2 if (OUT / "image_dir.txt").is_file() else 3)


def stop_lane(fd, marker):
    # Keep the scheduler alone from advancing between the atomic report and
    # evaluator exit. Never suspend the evaluator, GPU workers, or process group.
    check(same_worker(), "GPU2 queue exited before handoff")
    try:
        signal.pidfd_send_signal(fd, signal.SIGSTOP)
        with (OUT / ".offline_eval.lock").open("r") as lock:
            for _ in range(180):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(1)
            else:
                raise RuntimeError("Evaluation did not release its lock")
            check(same_worker(), "Unexpected queue exit")
            print(marker, flush=True)
            for _ in range(150):
                flags = Path(f"/proc/{WORKER}/status").read_text().splitlines()
                if any(int(s.split()[1], 16) & 2 for s in flags if s.startswith(("SigPnd:", "ShdPnd:"))):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("GPU2 pane did not acknowledge Ctrl-C")
    finally:
        try:
            signal.pidfd_send_signal(fd, signal.SIGCONT)
        except ProcessLookupError:
            pass
    for _ in range(90):
        if not same_worker():
            return
        time.sleep(1)
    raise RuntimeError("GPU2 scheduler still active")


def record(result):
    # The original report loop reads gpu2.json even after this pane exits.
    data = lane()
    data["results"]["47"] = result
    data.update(phase="incomplete", current=None, utc=now(), reason="Stopped by request after 47 CFG 1.7",
                remaining=["47r", "all", "allr"])
    tmp = STATE / "gpu2.zrb.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(STATE / "gpu2.json")


def check_free():
    apps = capture("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
    mem = capture("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").split()
    return not apps and len(mem) == 8 and max(map(int, mem)) < 1024


def keepalive():
    for _ in range(120):
        if check_free():
            break
        time.sleep(1)
    else:
        raise RuntimeError("GPU2 is still occupied; no other tasks touched")
    check("Supervisor: not running" in capture("bash", ZRB, "status"), "Supervisor already running")
    check(check_free(), "GPU2 is no longer idle")
    note("All eight GPU2 devices free, starting zrb.sh")
    sp.run(["bash", ZRB, "start"], env=dict(os.environ, GPU_KEEPALIVE_PYTHON=str(sample.PY)), check=True)
    for _ in range(45):
        status = capture("bash", ZRB, "status")
        util = capture("nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits").split()
        if (f"{KEEP} supervisor" in status and status.count(f"{KEEP} worker") == 8
                and len(util) == 8 and all(int(x) > 20 for x in util)):
            note(f"zrb.sh verified, 8 workers, GPU utilization {util}")
            return
        time.sleep(2)
    raise RuntimeError("zrb.sh started but the 8-worker utilization check did not pass")


def worker(marker):
    check(capture("hostname", "-s") == HOST and Path.cwd() == ROOT, "Wrong GPU2 node or directory")
    def handle_disconnect(signum, frame):
        raise SystemExit(128 + signum)

    # Unwind the short scheduler hold even if SSH closes during the transition.
    signal.signal(signal.SIGHUP, handle_disconnect)
    signal.signal(signal.SIGTERM, handle_disconnect)
    check(same_worker(), "Missing original GPU2 queue")
    fd = os.pidfd_open(WORKER)
    try:
        note(f"Monitoring on {HOST} in {Path.cwd()} for {OUT}")
        result = wait_for_metrics()
        check(result is not None, "No verified report")
        note(f"Validated 47 CFG 1.7: {result}")
        stop_lane(fd, marker)
        record(result)
        note("GPU2 sampling stopped, 47 metrics recorded. GPU1 remains independent.")
        keepalive()
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--worker")
    opts = parser.parse_args()
    if opts.worker:
        with (STATE / "gpu2-zrb.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                worker(opts.worker)
            except Exception as error:
                note(f"GPU2 monitor error: {error}")
                raise
    else:
        controller(opts.dry_run)
