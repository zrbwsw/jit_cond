#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/sh/launch_common.sh"
run_torch main_jit.py --cache_raev2_latents "$@"
