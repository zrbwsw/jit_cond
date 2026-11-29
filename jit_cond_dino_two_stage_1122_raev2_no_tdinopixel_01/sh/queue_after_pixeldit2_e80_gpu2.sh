#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OLD_SESSION="${OLD_SESSION:-raev2-dinov3l-k7-pixeldit2-h16-e160}"
OLD_DIR="${OLD_DIR:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/jit_cond_ablation/PixelDiTv2_cond_RAEv2/checkpoints/raev2-dinov3l-k7-pixeldit2-h16-e160}"
NEXT_SCRIPT="${NEXT_SCRIPT:-$PROJECT_ROOT/sh/stage1_raev2xl_stage2_jitb_0.75_pred_e80.sh}"
if [[ "${1:-}" == --dry-run ]]; then
    printf 'Wait for %s, stop the E160 launcher, then run %s on GPU2\n' "$OLD_DIR/checkpoint-80.pth" "$NEXT_SCRIPT"
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo '用法：bash sh/queue_after_pixeldit2_e80_gpu2.sh [--dry-run]' >&2
    exit 2
fi
while [[ ! -f "$OLD_DIR/checkpoint-80.pth" ]]; do
    if ! tmux has-session -t "$OLD_SESSION" 2>/dev/null; then
        echo "Original training ended before checkpoint-80.pth was saved" >&2
        exit 1
    fi
    sleep 30
done
printf 'Found %s; stopping the E160 launcher before online sampling\n' "$OLD_DIR/checkpoint-80.pth"

bash "$PROJECT_ROOT/sh/run_on_gpu.sh" agent-gpu-l2-2 python3 - "$OLD_DIR" <<'PY'
import os
from pathlib import Path
import signal
import sys
output = os.fsencode(sys.argv[1])
pids = []
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():
        continue
    try:
        argv = (entry / 'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if b'torch.distributed.run' in argv and any(arg.rsplit(b'/', 1)[-1] == b'main_jit.py' for arg in argv) and output in argv:
        pids.append(int(entry.name))
if len(pids) != 1:
    raise SystemExit(f'Expected one PixelDiT2-H torchrun launcher, found {pids}; refusing to stop anything')
os.kill(pids[0], signal.SIGTERM)
print(f'Stopped PixelDiT2-H torchrun launcher pid={pids[0]}', flush=True)
PY

while tmux has-session -t "$OLD_SESSION" 2>/dev/null; do
    sleep 5
done
exec bash "$NEXT_SCRIPT"
