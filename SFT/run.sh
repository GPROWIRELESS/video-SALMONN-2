#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
if type module >/dev/null 2>&1; then
    module load FFmpeg/6.0-GCCcore-13.2.0 binutils/2.40-GCCcore-13.2.0
fi
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=131072
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command_name=${1:?Provide prepare_data, check_data, smoke, train, joint_search, joint_overfit, test, predict, or evaluate}
shift
case "$command_name" in
    train)
        exec "$project/.venv/bin/python" -u "$project/SFT/train.py" \
            --test-video "$project/../test/test.mp4" "$@" ;;
    test)
        exec "$project/.venv/bin/python" -u "$project/SFT/predict_timeline.py" "$@" ;;
    prepare_data|check_data|smoke|predict|evaluate|joint_search|joint_overfit)
        exec "$project/.venv/bin/python" -u "$project/SFT/$command_name.py" "$@" ;;
    *) echo "Unknown SFT command: $command_name" >&2; exit 2 ;;
esac
