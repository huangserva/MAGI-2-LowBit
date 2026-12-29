#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec systemd-run --user --wait --collect --pipe --same-dir \
  -p MemoryMax=94G -p MemorySwapMax=0 -p Nice=10 -p OOMScoreAdjust=1000 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=OMP_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=2 \
  --setenv=MAGI_LOCK_LIBS=1 --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PWD/.venv/bin/python" -I -B "$PWD/run.py" "$@"
