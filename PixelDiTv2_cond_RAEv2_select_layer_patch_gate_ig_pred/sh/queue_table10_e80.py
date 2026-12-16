"""One development tmux session, with one foreground SSH worker per GPU node."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess as sp
import sys
import time
from datetime import datetime, timezone

import table10_e80_sampling as sampling


HERE = Path(__file__).resolve()
PROJECT = sampling.PROJECT
RUN = sampling.ROOT / "scripts/run_on_gpu.sh"
BASE = PROJECT / "checkpoints/table10_e80_cfg16_17"
SESSION = "table10-e80-cfg16-17"
SCALES = {"gpu1": "1.6", "gpu2": "1.7"}
TRAINING = {"gpu1": "gpu1-pixeldith-4567-repa-e60-to-e80",
            "gpu2": "gpu2-e80-to-12to19-norepa-e160"}
ORDER = ("1219r", "47", "47r", "all", "allr")
ALL = ("1219", *ORDER)
NAMES = {"1219r": "12-19 + REPA", "47": "4-7", "47r": "4-7 + REPA",
         "all": "0-31 + final", "allr": "0-31 + final + REPA"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def command(*args):
    return sp.check_output(args, text=True).strip()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(text):
    line = f"{stamp()} {role} {text}"
    print(line, flush=True)
    with (folder / f"{role}.log").open("a") as out:
        print(line, file=out)


def status(phase, **data):
    atomic(folder / f"{role}.json", json.dumps(dict(phase=phase, utc=stamp(), **data), indent=2) + "\n")


def state(node):
    p = folder / f"{node}.json"
    return json.loads(p.read_text()) if p.exists() else {"phase": "starting"}


def proc(pid):
    p = Path("/proc") / str(pid)
    fields = (p / "stat").read_text().split()
    if fields[2] == "Z":
        raise ProcessLookupError(pid)
    argv = os.fsdecode((p / "cmdline").read_bytes()).rstrip("\0").split("\0")
    return fields[21], (p / "cwd").readlink(), argv


def pane(node, host):
    # GPU2's previous handoff retained its Python controller as pane leader.
    name, target, pid, tty = command("tmux", "display-message", "-p", "-t", f"={TRAINING[node]}:",
                                    "#S #{pane_id} #{pane_pid} #{pane_tty}").split()
    birth, cwd, argv = proc(pid)
    require(name == TRAINING[node] and cwd == PROJECT, "Unexpected training pane")
    ssh = pid
    if node == "gpu2":
        require("sh/switch_after_e80.py" in argv and node in argv and host in argv,
                "Wrong GPU2 controller")
        ssh, = command("pgrep", "-P", pid, "-x", "ssh").split()
    started, cwd, argv = proc(ssh)
    marker = "checkpoint-60.pth" if node == "gpu1" else "switch_after_e80.py"
    require(Path(argv[0]).name == "ssh" and "-t" in argv and cwd == PROJECT
            and os.readlink(f"/proc/{ssh}/fd/0") == tty and host in argv[-1] and marker in argv[-1],
            "Training SSH identity mismatch")
    return [target, pid, birth, ssh, started]


def training_dir(node):
    if node == "gpu1":
        return sampling.checkpoint("47r").parent
    path = sampling.checkpoint("1219").parent
    return path.with_name(path.name.removesuffix("-e80") + "-e160")


def trainer(node, job):
    try:
        birth, cwd, argv = proc(job["pid"])
    except (FileNotFoundError, ProcessLookupError):
        return False
    dest = training_dir(node)
    source = dest / ("checkpoint-60.pth" if node == "gpu1" else "checkpoint-last.pth")
    expected = {"--output_dir": str(dest), "--resume": str(source),
                "--epochs": "80" if node == "gpu1" else "160",
                "--repa_weight": "0.5" if node == "gpu1" else "0.0"}
    opts = {a: b for a, b in zip(argv, argv[1:]) if a.startswith("--")}
    require(birth == job["birth"] and cwd == PROJECT and "torch.distributed.run" in argv
            and str(PROJECT / "main_jit.py") in argv and "--nproc_per_node=8" in argv
            and all(opts.get(k) == v for k, v in expected.items()), "Training launcher changed")
    return True


def snapshots():
    result = {}
    for key in ALL:
        path = sampling.checkpoint(key)
        if path.is_file():
            require(not path.is_symlink(), f"Unexpected symlink {path}")
            stat = path.stat()
            result[key] = [stat.st_size, stat.st_mtime_ns]
    return result


def space(count):
    fs = os.statvfs(BASE)
    # Each 50K set is ~9.2 GiB at uncompressed RGB size, plus PNG and filesystem overhead.
    require(shutil.disk_usage(BASE).free > count * 12 * 1024**3 and fs.f_favail > count * 51000,
            f"Insufficient storage for {count} sets")


def idle():
    if command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"):
        return False
    free = command("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()
    return len(free) == 8 and min(map(int, free)) > 24000


def wait_idle(seconds):
    for _ in range(seconds // 2):
        if idle():
            return
        time.sleep(2)
    raise RuntimeError("GPU node still busy. No unrelated processes will be stopped.")


def wait_for_files(job):
    # Only the six fixed, atomically published files participate in the barrier.
    verified = {}
    heartbeat = 0
    while True:
        require(not (folder / "abort").exists(), "Monitor aborted before E80")
        require(trainer(role, job), "Original training ended before the E80 barrier")
        current = snapshots()
        for key, fingerprint in current.items():
            if verified.get(key) != fingerprint:
                sampling.validate_checkpoint(key)
                verified[key] = fingerprint
                log(f"Verified {key} {sampling.checkpoint(key)}")
        if len(current) == len(ALL) and current == snapshots():
            space(10)
            return current
        if time.monotonic() >= heartbeat:
            missing = sorted(set(ALL) - current.keys())
            status("waiting", verified=sorted(current), missing=missing)
            log(f"Waiting for {missing}, verified {len(current)}/6, trainer PID {job['pid']}")
            heartbeat = time.monotonic() + 300
        time.sleep(2)


def worker(job):
    host = command("hostname", "-s")
    require(host == job["host"] and host != "agent", "Wrong GPU node")
    sampling.configure()
    log(f"{host}, cwd={Path.cwd()}, Pixel CFG {SCALES[role]}, order={ORDER}")
    sampling.check_assets()
    marks = wait_for_files(job)
    require(trainer(role, job), "Training changed before handoff")
    status("ready", snapshots=marks)
    log("Six E80 snapshots verified. Waiting for development controller.")
    for _ in range(240):
        if (folder / "abort").exists():
            raise RuntimeError("Controller aborted the handoff")
        if (folder / f"{role}.interrupt").exists():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Controller did not confirm the interrupt")
    # A disconnected controlling SSH can leave torchrun alive. Only signal the
    # original launcher after the controller has confirmed the old SSH is gone.
    for second in range(180):
        if not trainer(role, job):
            break
        if second >= 25 and (folder / f"{role}.disconnected").exists():
            require(trainer(role, job), "Launcher changed")
            os.kill(job["pid"], signal.SIGTERM)
            log("TERM sent to verified orphan launcher")
            break
        time.sleep(1)
    wait_idle(180)
    require(not trainer(role, job), "Training launcher is still present")
    status("idle")
    log("Previous training stopped, GPUs 0-7 free")
    for _ in range(450):
        require(not (folder / "abort").exists(), "Controller aborted")
        if (folder / "go").is_file():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Second node not ready")
    scale = SCALES[role]
    results, errors = {}, {}
    for key in ORDER:
        for attempt in (1, 2):
            try:
                require(snapshots().get(key) == marks[key], f"{key} E80 changed")
                space(2)
                wait_idle(90)
                status("running", current=key, scale=scale, attempt=attempt, results=results, errors=errors)
                log(f"Starting {key} CFG {scale} attempt {attempt}, {sampling.output_for(key, scale)}")
                result = sampling.run_point(key, scale)
                require(result and sampling.read_result(key, scale) == result, "Missing metrics")
                results[key] = result
                log(f"Finished {key} CFG {scale} {result}")
                break
            except Exception as exc:
                log(f"Point {key} attempt {attempt} failed: {exc}")
                if attempt == 1:
                    time.sleep(20)
                else:
                    errors[key] = str(exc)
    status("incomplete" if errors else "complete", scale=scale, results=results, errors=errors)
    log(f"Finished {len(results)}/5, failed={sorted(errors)}")


def remote(node, run_id):
    return ["bash", str(RUN), "agent-gpu-l2-" + node[-1], "env", "-u", "GPU_HOST",
            "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1", str(sampling.PY),
            "-B", "-u", str(HERE), "--worker", node, "--run", run_id]


def worker_window(node, action):
    return ["tmux", "new-window", "-d", "-P", "-F", "#{pane_id}", "-t", SESSION + ":",
            "-n", node, "-c", str(PROJECT), *action]


def live_workers(panes):
    entries = command("tmux", "list-panes", "-s", "-t", SESSION, "-F",
                      "#{pane_id} #{pane_current_command} #{pane_dead}").splitlines()
    return {n for n, p in panes.items() if f"{p} ssh 0" in entries}


def report():
    rows = ["method\tfid_1.6\tfid_1.7\tdelta_fid_1.7_minus_1.6\tis_1.6\tis_1.7\tfdr6_1.6\tfdr6_1.7"]
    for key in ORDER:
        a, b = (state(node).get("results", {}).get(key, {}) for node in SCALES)
        delta = round(b["fid"] - a["fid"], 8) if a and b else ""
        row = [NAMES[key], a.get("fid", ""), b.get("fid", ""), delta]
        for name in ("inception_score", "fdr6"):
            row.extend((a.get(name, ""), b.get(name, "")))
        rows.append("\t".join(map(str, row)))
    atomic(folder / "comparison.tsv", "\n".join(rows) + "\n")


def monitor(plan):
    require(command("hostname", "-s") == "agent", "Monitor must run on agent")
    report()
    panes = {n: command(*worker_window(n, remote(n, folder.name))) for n in SCALES}
    log(f"Worker panes {panes}")
    next_check = time.monotonic() + 20
    phases = {}
    while True:
        states = {n: state(n) for n in SCALES}
        updates = {n: s["phase"] for n, s in states.items()}
        if phases != updates:
            phases = updates
            log(f"Barrier {phases}")
            status("barrier", nodes=phases)
        require("failed" not in phases.values(), "GPU preflight failed")
        if time.monotonic() >= next_check:
            require(live_workers(panes) == set(SCALES), "Lost a worker before E80")
            next_check = time.monotonic() + 60
        if all(p == "ready" for p in phases.values()):
            break
        time.sleep(2 if "ready" in phases.values() else 5)
    require(live_workers(panes) == set(SCALES), "A sampling window lost its connection")
    marks = snapshots()
    require(len(marks) == 6 and all(s["snapshots"] == marks for s in states.values()),
            "GPU nodes disagree on fixed E80 files")
    for node, job in plan.items():
        require(pane(node, job["host"]) == job["pane"], "Training pane changed; stopping nothing")
    log("All six E80 files verified on both nodes. Stopping only the two original training panes.")
    for node, job in plan.items():
        require(pane(node, job["host"]) == job["pane"], "Training pane changed")
        sp.run(["tmux", "send-keys", "-t", job["pane"][0], "C-c"], check=True)
        (folder / f"{node}.interrupt").touch()
        log(f"Sent Ctrl-C to {TRAINING[node]} {job['pane'][0]}")
    for _ in range(400):
        for node, job in plan.items():
            _, _, _, ssh, birth = job["pane"]
            if not (folder / f"{node}.disconnected").exists():
                try:
                    gone = proc(ssh)[0] != birth
                except (FileNotFoundError, ProcessLookupError):
                    gone = True
                if gone and sp.run(["tmux", "has-session", "-t", "=" + TRAINING[node]],
                                   stderr=sp.DEVNULL).returncode == 1:
                    (folder / f"{node}.disconnected").touch()
        phases = [state(n)["phase"] for n in SCALES]
        require("failed" not in phases, "GPU handoff failed")
        if phases == ["idle", "idle"]:
            break
        time.sleep(1)
    else:
        raise RuntimeError("GPUs did not become available")
    require(snapshots() == marks, "E80 file changed")
    require(live_workers(panes) == set(SCALES), "A worker disconnected during handoff")
    (folder / "go").touch()
    log("Both nodes free. Releasing ten offline evaluations.")
    last = None
    while True:
        live = live_workers(panes)
        states = {n: state(n) for n in SCALES}
        for node in set(SCALES) - live:
            if states[node]["phase"] not in ("complete", "incomplete", "failed"):
                states[node] = dict(states[node], phase="failed", reason="Sampling SSH disconnected")
        if states != last:
            report()
            last = states
            status("sampling", nodes=states)
            log(str({n: (s["phase"], s.get("current"), len(s.get("results", {}))) for n, s in states.items()}))
        if all(s["phase"] in ("complete", "incomplete", "failed") for s in states.values()):
            phase = "complete" if all(s["phase"] == "complete" for s in states.values()) else "incomplete"
            status(phase, nodes=states)
            log(f"{phase}: {folder / 'comparison.tsv'}")
            return
        time.sleep(15)


def launch(args):
    require(command("hostname", "-s") == "agent", "Launch from agent")
    plan = {}
    for node in SCALES:
        host, pid, birth = getattr(args, node)
        plan[node] = dict(host=host, pid=int(pid), birth=birth, pane=pane(node, host))
        cmd = remote(node, folder.name)
        sp.run([*cmd[:2], "--dry-run", *cmd[2:]], check=True, stdout=sp.DEVNULL)
        print(node, plan[node], training_dir(node), "scale", SCALES[node])
    for key in ALL:
        print(key, sampling.checkpoint(key), "present" if key in snapshots() else "pending")
    for key in ORDER:
        for scale in SCALES.values():
            print(key, scale, sampling.output_for(key, scale))
    if args.dry_run:
        return
    require(sp.run(["tmux", "has-session", "-t", "=" + SESSION], stderr=sp.DEVNULL).returncode != 0,
            "Queue already exists")
    folder.mkdir(parents=True)
    space(10)
    atomic(folder / "plan.json", json.dumps(plan, indent=2) + "\n")
    sp.run(["tmux", "new-session", "-d", "-s", SESSION, "-n", "monitor", "-c", str(PROJECT),
            sys.executable, "-B", "-u", str(HERE), "--monitor", "--run", folder.name], check=True)
    print("Session", SESSION, "state", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--monitor", action="store_true")
    mode.add_argument("--worker", choices=SCALES)
    parser.add_argument("--run")
    for node in SCALES:
        parser.add_argument("--" + node, nargs=3, metavar=("HOST", "PID", "START_TICKS"))
    args = parser.parse_args()
    role = args.worker or "monitor"
    if args.start or args.dry_run:
        if not args.gpu1 or not args.gpu2:
            parser.error("Provide the verified --gpu1 and --gpu2 launcher identities")
        folder = BASE / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(4))
        launch(args)
    else:
        require(args.run and Path(args.run).name == args.run and args.run not in (".", ".."), "Invalid run")
        folder = BASE / args.run
        plan = json.loads((folder / "plan.json").read_text())
        with (BASE / f"{role}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                if args.monitor:
                    monitor(plan)
                else:
                    worker(plan[role])
            except Exception as exc:
                if args.monitor:
                    (folder / "abort").touch()
                status("failed", reason=str(exc))
                log(f"Failed: {exc}")
                raise
