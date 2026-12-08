#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# TorchCodec needs shared FFmpeg libraries, supplied by this HPC module.
module load FFmpeg/6.0-GCCcore-13.2.0
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
exec "$ROOT/.venv/bin/python" -u "$ROOT/test/infer_ring_timeline.py" "$@"
