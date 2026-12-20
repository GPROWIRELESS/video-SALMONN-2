#!/usr/bin/env bash
# Explicit V5 entry point. There is no default training action.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
action=${1:-help}
if (( $# )); then shift; fi
python_bin=${PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
case "$action" in
    prepare_data|make_folds|replay|calibrate|predict|evaluate|train) ;;
    runtime) python_bin=${PYTHON:-.venv_qwen4/bin/python} ;;
    preview) action=prompt_preview ;;
    test) exec "$python_bin" -m unittest discover -s SFT_v5/test -t . "$@" ;;
    *) echo 'Usage: bash SFT_v5/run.sh {prepare_data|make_folds|preview|replay|calibrate|runtime|train|evaluate|predict|test} [arguments]'
       [[ $action == help || $action == --help ]] && exit 0
       exit 2 ;;
esac
if [[ $action == train && ${NPROC_PER_NODE:-1} != 1 ]]; then
    exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="$NPROC_PER_NODE" \
        --module SFT_v5.train --ddp "$@"
fi
exec "$python_bin" -u -m "SFT_v5.$action" "$@"
