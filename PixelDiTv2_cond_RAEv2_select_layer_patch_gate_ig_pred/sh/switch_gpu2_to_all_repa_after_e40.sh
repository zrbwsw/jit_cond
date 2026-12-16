#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$script_dir")"
gpu_host=agent-gpu-l2-2
run_on_gpu="$script_dir/run_on_gpu.sh"
previous_dir="$project_dir/checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-repa-dinov2b-e80"
next_dir="$project_dir/checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-all-patch-gate-inddrop-repa-dinov2b-e80"
next_entry="$script_dir/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_all_patch_gate_inddrop_repa_dinov2b_e80.sh"

[[ -s "$previous_dir/train.log" ]] || { echo "Missing previous training log: $previous_dir/train.log" >&2; exit 1; }
[[ -r "$next_entry" ]] || { echo "Missing next experiment launcher: $next_entry" >&2; exit 1; }
[[ ! -e "$next_dir" ]] || { echo "The next experiment already has an output directory: $next_dir" >&2; exit 1; }
exec 9>"$previous_dir/.switch-gpu2-e40.lock"
flock -n 9 || { echo "A GPU2 switch is already queued." >&2; exit 1; }

wait_and_stop() {
    bash "$run_on_gpu" "$gpu_host" python3 -u - "$previous_dir" "$next_dir" "$project_dir/main_jit.py" <<'PY'
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def find_launcher(output_dir, entry):
    launchers = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = os.fsdecode(cmdline.read_bytes()).split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if "torch.distributed.run" not in argv or entry not in argv or "--output_dir" not in argv:
            continue
        if Path(argv[argv.index("--output_dir") + 1]).resolve() == output_dir:
            launchers.append(int(cmdline.parent.name))
    if len(launchers) > 1:
        raise SystemExit(f"Multiple torchrun processes match the previous experiment: {launchers}")
    return next(iter(launchers), None)


previous_dir, next_dir = (Path(value).resolve() for value in sys.argv[1:3])
entry = sys.argv[3]
log = previous_dir / "train.log"
previous_status = None
while True:
    # Training logs use zero-based epoch numbers. E40 evaluation follows epoch [39].
    _, end_of_epoch, after_e40 = log.read_text(errors="replace").rpartition("Epoch [39] Total time:")
    evaluation, epoch_41_started, _ = (after_e40 if end_of_epoch else "").partition("Epoch [40]")
    metrics = re.search(r"FID: [0-9.]+, Inception Score: [0-9.]+", evaluation)
    launcher = find_launcher(previous_dir, entry)
    # The next epoch starts only after the evaluator finishes and cleans up its images.
    if metrics and epoch_41_started:
        print(f"E40 online evaluation completed. {metrics.group()}")
        break
    if launcher is None:
        raise SystemExit("The previous training exited before E40 evaluation finished.")
    steps = re.findall(r"Generation step (\d+/\d+)", evaluation)
    status = f"E40 evaluation at batch {steps[-1]}" if steps else "Waiting for E40 evaluation"
    if metrics:
        status = "Waiting for E40 evaluator cleanup"
    if status != previous_status:
        print(status)
        previous_status = status
    time.sleep(20)

if next_dir.exists():
    raise SystemExit(f"The next experiment already has an output directory: {next_dir}")
checkpoint = previous_dir / "checkpoint-40.pth"
if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
    raise SystemExit(f"Missing E40 checkpoint: {checkpoint}")
if launcher is not None:
    try:
        os.kill(launcher, signal.SIGTERM)
    except ProcessLookupError:
        pass
    print(f"Stopping the 12–19 REPA torchrun on GPU2 (PID {launcher}).")

for _ in range(30):
    compute_jobs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if not compute_jobs.strip() and find_launcher(previous_dir, entry) is None:
        print("GPU2 is idle.")
        break
    time.sleep(2)
else:
    raise SystemExit("GPU2 is still in use after stopping the previous experiment.")
PY
}

while true; do
    if wait_and_stop; then
        break
    else
        status=$?
    fi
    if (( status != 255 )); then exit "$status"; fi
    echo "GPU2 SSH connection ended. Retrying in 20 seconds." >&2
    sleep 20
done

echo "Starting the all-layer DINOv2-B REPA experiment on GPU2."
exec env -u RESUME GPU_HOST="$gpu_host" EPOCHS=80 OUTPUT_DIR="$next_dir" bash "$next_entry"
