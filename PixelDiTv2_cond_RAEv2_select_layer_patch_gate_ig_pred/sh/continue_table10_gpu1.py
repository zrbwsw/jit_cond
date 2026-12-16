"""Continue the Table 10 E80 sweep on GPU1 after the original 1.6 queue exits."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time

import table10_e80_sampling as sample
from queue_table10_e80 import BASE, NAMES, ORDER, atomic, command, idle, require, space


PREVIOUS = BASE / "20261214T174326Z-d774f270"
OUT = BASE / "gpu1-cfg15-20261216"
HOST = "gpu-lg-cmc-h-h200-0675"
DEADLINE = datetime.fromisoformat("2026-12-16T18:00:00+08:00")
SCALES = ("1.4", "1.5", "1.6", "1.7")


def now():
    return datetime.now(DEADLINE.tzinfo)


def note(text):
    line = f"{now().isoformat(timespec='seconds')} {text}"
    print(line, flush=True)
    with (OUT / "queue.log").open("a") as log:
        print(line, file=log)


def state(phase, **values):
    data = dict(phase=phase, updated=now().isoformat(timespec="seconds"),
                deadline=DEADLINE.isoformat(), **values)
    atomic(OUT / "status.json", json.dumps(data, indent=2) + "\n")


def scores():
    return {(key, scale): result for key in ORDER for scale in SCALES
            if (result := sample.read_result(key, scale)) is not None}


def summarize(table):
    cols = [("fid", "fid"), ("is", "inception_score"), ("fdr6", "fdr6")]
    header = ["method", "best_measured_cfg", "fid_1.5_minus_1.6"]
    header.extend(f"{name}_{s}" for name, _ in cols for s in SCALES)
    rows = [header]
    for k in ORDER:
        fid = {s: table[k, s]["fid"] for s in SCALES if (k, s) in table}
        diff = fid["1.5"] - fid["1.6"] if {"1.5", "1.6"} <= fid.keys() else ""
        row = [NAMES[k], min(fid, key=fid.get) if fid else "", diff]
        row.extend(table.get((k, s), {}).get(metric, "") for _, metric in cols for s in SCALES)
        rows.append(row)
    atomic(OUT / "comparison.tsv", "".join("\t".join(map(str, row)) + "\n" for row in rows))


def choose(table, failed, clock):
    def missing(k, s):
        return (k, s) not in table and (k, s) not in failed

    # Finish the five requested CFG 1.5 runs even if the preceding queue was slow.
    for key in ORDER:
        if missing(key, "1.5"):
            return key, "1.5"
    if clock >= DEADLINE:
        return None
    # Recover any missing baseline before comparing guidance strengths.
    for key in ORDER:
        if missing(key, "1.6"):
            return key, "1.6"
    changes = {k: table[k, "1.5"]["fid"] - table[k, "1.6"]["fid"]
               for k in ORDER if (k, "1.5") in table and (k, "1.6") in table}
    for key in sorted(changes, key=changes.get):
        if changes[key] < 0 and missing(key, "1.4"):
            return key, "1.4"
    for key in ORDER:
        if missing(key, "1.7"):
            return key, "1.7"
    # If throughput exceeds the estimate, check the low side nearest a tie first.
    for key in sorted(changes, key=changes.get):
        if missing(key, "1.4"):
            return key, "1.4"
    return None


def mark(key):
    path = sample.checkpoint(key)
    require(path.is_file() and not path.is_symlink(), f"Missing E80 for {key}")
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def acquire_lane(lock):
    # Do not start between points, even while the previous evaluator is using only GPU 0.
    next_note = 0
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= next_note:
                previous = json.loads((PREVIOUS / "gpu1.json").read_text())
                state("waiting", previous=previous.get("current"), previous_phase=previous["phase"],
                      priority=list(ORDER))
                note(f"Waiting on GPU1 queue lock, current={previous.get('current')} CFG 1.6")
                next_note = time.monotonic() + 300
            time.sleep(10)
    note("GPU1 queue lock acquired")


def wait_free():
    logged = False
    while not idle():
        if not logged:
            note("Waiting for all eight GPUs to become free")
            state("waiting_for_idle")
            logged = True
        time.sleep(10)


def worker():
    sample.configure()
    note(f"{HOST}, cwd={Path.cwd()}, 8 GPUs, CFG 1.5 first. Finish through {DEADLINE.isoformat()}")
    state("checking")
    space(10)
    table = scores()
    summarize(table)
    marks = {key: mark(key) for key in ORDER}
    sample.check_assets()
    for key in ORDER:
        sample.validate_checkpoint(key)
        note(f"Verified {NAMES[key]} {sample.checkpoint(key)}")
    failed, finished = {}, []
    with (BASE / "gpu1.lock").open("a") as lock:
        acquire_lane(lock)
        while True:
            table = scores()
            summarize(table)
            point = choose(table, failed, now())
            if point is None:
                break
            key, scale = point
            for attempt in (1, 2):
                wait_free()
                if attempt == 1 and scale != "1.5" and now() >= DEADLINE:
                    break
                require(mark(key) == marks[key], f"{NAMES[key]} fixed checkpoint changed")
                space(2)
                state("running", method=NAMES[key], scale=scale, attempt=attempt, finished=finished,
                      output=str(sample.output_for(key, scale)))
                note(f"Starting {NAMES[key]} CFG {scale}, attempt {attempt}, {sample.output_for(key, scale)}")
                try:
                    result = sample.run_point(key, scale)
                    require(result and sample.read_result(key, scale) == result, "Incomplete report")
                    finished.append([key, scale])
                    note(f"Finished {NAMES[key]} CFG {scale} {result}")
                    break
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
                    note(f"{key} CFG {scale} attempt {attempt} failed: {exc}")
                    if attempt == 2:
                        failed[point] = str(exc)
                    else:
                        time.sleep(30)
    errors = {f"{k} CFG {s}": v for (k, s), v in failed.items()}
    covered = now() >= DEADLINE
    state("complete" if covered and not errors else "incomplete",
          finished=finished, errors=errors, covered_deadline=covered)
    note(f"Queue ended, finished={finished}, errors={errors}, covered_deadline={covered}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        table = scores()
        for key in ORDER:
            print(NAMES[key], mark(key), sample.output_for(key, "1.5"))
        print("Verified reports", sorted(table), "first", choose(table, {}, now()), "deadline", DEADLINE)
    elif args.worker:
        require(command("hostname", "-s") == HOST, "Wrong GPU node")
        OUT.mkdir(exist_ok=True)
        with (OUT / "queue.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                worker()
            except Exception as exc:
                note(f"Queue failed: {exc}")
                state("failed", reason=str(exc))
                raise
    else:
        parser.error("Select --dry-run or --worker")
