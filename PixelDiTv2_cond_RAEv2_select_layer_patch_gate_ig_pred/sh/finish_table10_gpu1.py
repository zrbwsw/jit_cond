"""After the timed GPU1 queue, measure both neighbors of each E80 FID minimum."""
import argparse
import fcntl
import json
import subprocess
import time

import table10_e80_sampling as sample
from continue_table10_gpu1 import HOST, OUT as PREVIOUS, mark, now
from queue_table10_e80 import BASE, NAMES as QUEUE_NAMES, ORDER, atomic, command, idle, require, space


OUT = BASE / "gpu1-neighbors-20261216"
NAMES = {**QUEUE_NAMES, "1219": "12-19"}
GRID = sample.CFG_GRID


def status(phase, **info):
    timestamp = now().isoformat(timespec="seconds")
    data = dict(phase=phase, updated=timestamp, host=HOST, **info)
    atomic(OUT / "status.json", json.dumps(data, indent=2) + "\n")
    line = f"{timestamp} {phase} {info}"
    print(line, flush=True)
    with (OUT / "queue.log").open("a") as log:
        print(line, file=log)


def read_scores():
    return {k: {s: r for s in GRID if (r := sample.read_result(k, s)) is not None}
            for k in sample.METHODS}


def best(row):
    return min(row, key=lambda s: row[s]["fid"])


def neighbors(scale):
    i = GRID.index(scale)
    return [GRID[j] for j in (i - 1, i + 1) if 0 <= j < len(GRID)]


def plan(table, failed):
    # Restore missing baselines first if the previous process exited unexpectedly.
    # Only the five unfinished methods are writable. The 12-19 reference is read-only.
    points = []
    for k in ORDER:
        row = table[k]
        missing = [s for s in ("1.5", "1.6") if s not in row]
        if not missing:
            missing = [s for s in neighbors(best(row)) if s not in row]
        for s in missing:
            if (k, s) not in failed:
                points.append((k, s))
                break
    # Prefer the common low-side checks, then go farther only if the minimum moved.
    center = (GRID.index("1.5") + GRID.index("1.6")) / 2
    return sorted(points, key=lambda p: (abs(GRID.index(p[1]) - center), p[1]))


def summarize(table):
    rows = ["method\tcfg\tfid\tis\tfdr6\tbest_measured\tboth_neighbors_measured"]
    unresolved = []
    for k, row in table.items():
        optimum = best(row) if row else None
        sides = neighbors(optimum) if row else []
        covered = len(sides) == 2 and all(s in row for s in sides)
        if not covered:
            unresolved.append(k)
        for s, r in row.items():
            values = (NAMES[k], s, r["fid"], r["inception_score"], r["fdr6"],
                      s == optimum, covered)
            rows.append("\t".join(map(str, values)))
    atomic(OUT / "comparison.tsv", "\n".join(rows) + "\n")
    return unresolved


def wait_turn(lock):
    last = None
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            previous = json.loads((PREVIOUS / "status.json").read_text())
            if previous.get("updated") != last:
                last = previous["updated"]
                table = read_scores()
                summarize(table)
                status("waiting", previous=previous.get("method"), cfg=previous.get("scale"),
                       pending_before_handoff=plan(table, {}))
            time.sleep(15)


def wait_resources():
    previous = None
    while True:
        try:
            space(2)
            if idle():
                return
            phase = "waiting_for_idle"
        except RuntimeError:
            phase = "waiting_for_space"
        if previous != phase:
            status(phase)
            previous = phase
        time.sleep(30)


def worker():
    sample.configure()
    status("checking")
    sample.check_assets()
    marks = {k: mark(k) for k in ORDER}
    for k in ORDER:
        sample.validate_checkpoint(k)
    status("verified", checkpoints=list(marks))
    failed, finished = {}, []
    with (BASE / "gpu1.lock").open("a") as lock:
        wait_turn(lock)
        while True:
            table = read_scores()
            unresolved = summarize(table)
            todo = plan(table, failed)
            if not todo:
                status("incomplete" if unresolved else "complete", finished=finished,
                       unresolved=unresolved, errors=list(failed.values()))
                return
            key, scale = todo[0]
            for attempt in (1, 2):
                wait_resources()
                require(marks[key] == mark(key), f"Fixed E80 snapshot changed for {key}")
                status("running", method=NAMES[key], cfg=scale, attempt=attempt,
                       output=str(sample.output_for(key, scale)), pending=todo[1:])
                try:
                    result = sample.run_point(key, scale)
                    require(result and sample.read_result(key, scale) == result, "Incomplete result")
                    finished.append([key, scale])
                    status("measured", method=NAMES[key], cfg=scale, metrics=result)
                    break
                except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                    error = f"{key} CFG {scale} attempt {attempt}: {exc}"
                    status("attempt_failed", error=error)
                    if attempt == 2:
                        failed[key, scale] = error
                    else:
                        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--worker", action="store_true")
    if parser.parse_args().dry_run:
        table = read_scores()
        for key, row in table.items():
            print(NAMES[key], {s: round(r["fid"], 5) for s, r in row.items()})
        print("Pending based on current results, rechecked after handoff:", plan(table, {}))
    else:
        require(command("hostname", "-s") == HOST, "Wrong GPU node")
        OUT.mkdir(exist_ok=True)
        with (OUT / "queue.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                worker()
            except Exception as exc:
                status("failed", error=str(exc))
                raise
