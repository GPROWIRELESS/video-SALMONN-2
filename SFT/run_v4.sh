#!/usr/bin/env bash
# Preview by default. Only an explicit training, smoke or export action uses a GPU.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

usage() {
    echo "Usage: bash SFT/run_v4.sh {event|event-base|stage|v4c1|v4c2|event-from-stage} [plan|smoke|train|resume|export|tensorboard] [--prompt-file PATH] [--run-name NAME]" >&2
    echo "Stage DDP: v4c1 (30 FPS) or v4c2 (60 FPS), actions plan, train, resume or tensorboard" >&2
    echo "DDP: V4A_ONE_EPOCH=1 event train, V4A_CONTINUE=1 event resume, V4A_DDP=1 event train or V4B_DDP=1 event-base train" >&2
    exit 2
}
experiment=${1:-event}
if (( $# )); then shift; fi
action=plan
if (( $# )) && [[ $1 != --* ]]; then action=$1; shift; fi
prompt_file=
run_name=
while (( $# )); do
    [[ $# -ge 2 && -n $2 ]] || usage
    case "$1" in
        --prompt-file) prompt_file=$2 ;;
        --run-name) [[ $2 =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]] || usage; run_name=$2 ;;
        *) usage ;;
    esac
    shift 2
done
if [[ -n $prompt_file && $action =~ ^(export|tensorboard)$ ]]; then usage; fi
v3=output/joint_sft_v3
v4=output/joint_sft_v4
run="$v4/$experiment"
task=event
fps=60
step=1
checkpoint_layers=26
stage_ddp=0
init=()
case "$experiment" in
    event)
        run="$v4/v4a_queue"
        init=(--init-adapter "$v3/stage_only_sft_8b_train/checkpoints/epoch-10") ;;
    event-base) ;;
    stage) task=stage; fps=20 ;;
    v4c1|v4c2)
        task=stage
        stage_ddp=1
        step=2
        if [[ $experiment == v4c1 ]]; then
            fps=30
            checkpoint_layers=14
        else
            fps=60
            checkpoint_layers=25
        fi
        run="$v4/${experiment}_stage_${fps}fps" ;;
    event-from-stage) init=(--init-adapter "$v4/stage/checkpoints/best_stage.json") ;;
    *) usage ;;
esac
epochs=10
patience=0
if [[ $task == event || $stage_ddp == 1 ]]; then
    patience=${EARLY_STOP_PATIENCE:-3}
    [[ $patience =~ ^[0-9]+$ ]] || { echo "EARLY_STOP_PATIENCE must be a nonnegative integer" >&2; exit 2; }
fi
launcher=(.venv/bin/python -u)
performance=()
cache_dir=
continue_a=${V4A_CONTINUE:-0}
if [[ $stage_ddp == 1 || $continue_a == 1 || ${V4A_DDP:-0} == 1 || ${V4A_ONE_EPOCH:-0} == 1 || ${V4B_DDP:-0} == 1 ]]; then
    [[ $action =~ ^(plan|train|resume|tensorboard)$ ]] || usage
    if [[ $stage_ddp == 1 ]]; then
        [[ $continue_a != 1 && ${V4A_DDP:-0} != 1 && ${V4A_ONE_EPOCH:-0} != 1 && ${V4B_DDP:-0} != 1 ]] || usage
    elif [[ ${V4B_DDP:-0} == 1 ]]; then
        [[ $experiment == event-base && $continue_a != 1 && ${V4A_ONE_EPOCH:-0} != 1 && ${V4A_DDP:-0} != 1 ]] || usage
        run="$v4/v4b_ddp"
    else
        [[ $experiment == event ]] || usage
        run="$v4/v4a_ddp"
        if [[ $continue_a == 1 ]]; then
            [[ ${V4A_ONE_EPOCH:-0} != 1 && $action != train ]] || usage
            run="$v4/v4a_ddp_1epoch"
        elif [[ ${V4A_ONE_EPOCH:-0} == 1 ]]; then
            epochs=1
            run="$v4/v4a_ddp_1epoch"
        fi
    fi
    launcher=(.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2)
    cache_dir=/scratch/pioneer/users/yxl3527/.cache/video-SALMONN-2
    performance=(--ddp --checkpoint-layers "$checkpoint_layers" --visual-cache "$cache_dir" --prefetch --vision-batch-size 2
                 --ram-cache-gib 24 --disk-cache-gib 1080 --scratch-reserve-gib 300)
fi
if [[ -n $run_name ]]; then run="$v4/$run_name"; fi
out="$run/checkpoints"
if [[ $action == tensorboard ]]; then
    case "$experiment" in
        v4c2) export TB_PORT="${TB_PORT:-6007}" ;;
        *)    export TB_PORT="${TB_PORT:-6006}" ;;
    esac
    exec bash SFT/run.sh tensorboard "$run/tensorboard"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
args=(--model 8B --manifest "$v3/manifest.json" --task-mode "$task"
      --fps "$fps" --resolution 256 192 --window-seconds 4 --window-step "$step" --prediction-stride 0.25)
if [[ -n $prompt_file ]]; then args+=(--prompt-file "$prompt_file"); fi
if [[ $task == event ]]; then
    args+=(--event-positive-fraction 0.5 --event-frame-lr 1e-4)
else
    args+=(--stage-mode both)
fi
train=("${launcher[@]}" SFT/train.py "${performance[@]}" "${args[@]}" --out "$out" --link-manifest --stdout-only
       --tensorboard-dir "$run/tensorboard"
       --epochs "$epochs" --seed 2025 --rank 16 --alpha 32 --lr 2e-5 --grad-clip 1 --timing-weight 1 --max-tokens 4096)
if [[ $task == event ]]; then
    train+=(--event-frame-weight 1 --event-ce-weight 1 --early-stop-patience "$patience")
else
    train+=(--frame-lr 1e-3 --stage-frame-weight 1)
    if [[ $stage_ddp == 1 ]]; then
        train+=(--early-stop-patience "$patience" --lr-scheduler plateau)
    fi
fi
if [[ -f "$out/config.json" ]]; then
    train+=(--resume)
else
    train+=("${init[@]}")
fi

# A one-epoch preview or an older stopping policy may have left a final.json.
training_result() {
    [[ -s "$out/final.json" && -s "$out/best_$task.json" ]] || return 1
    .venv/bin/python - "$out" "$epochs" "$patience" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]).resolve()
target, patience = map(int, sys.argv[2:])
final = json.loads((out/'final.json').read_text())
completed = max((int(p.name.split('-')[1]) for p in out.glob('epoch-[0-9]*')), default=0)
last = out/f'epoch-{completed}'
if (final.get('checkpoint') != str(last) or
        not all((last/f).is_file() and (last/f).stat().st_size for f in ('state.pt', 'validation/metrics.json'))):
    sys.exit(1)
if completed >= target:
    print('TRAINED')
elif patience and final.get('stop_reason') == 'early_stopping' and final['epochs_without_improvement'] >= patience:
    print('EARLY_STOPPED')
else:
    sys.exit(1)
PY
}

# Check explicit overrides even when a completed run would skip the training command.
if [[ $action == plan || ( -n $prompt_file && -s "$out/config.json" && $action != smoke ) ]]; then
    PYTHONPATH="$PWD/SFT" .venv/bin/python - "$out/config.json" "$task" "$prompt_file" <<'PY'
import argparse
from pathlib import Path
import sys
from joint_windows import settings_from_args, window_arguments
from prompt_loader import PROMPTS, prompt_hash
from timeline import read_json

path, task, override = sys.argv[1:]
parser = argparse.ArgumentParser()
window_arguments(parser)
args = parser.parse_args(['--task-mode', task] + (['--prompt-file', override] if override else []))
previous = read_json(path) if Path(path).is_file() else None
settings = settings_from_args(args, previous)
source = path if previous else override or PROMPTS / f'{task}.yaml'
print('Prompt:', source, '| SHA-256:', prompt_hash(settings.prompt_config))
PY
fi
case "$action" in
    plan)
        echo "Preview only. Run directory: $run"
        if [[ -s "$out/config.json" ]]; then
            .venv/bin/python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
config = json.loads((out/'config.json').read_text())
print('Completed epochs:', len(list(out.glob('epoch-*/state.pt'))))
print('Initial LoRA:', config.get('init_adapter', {}).get('checkpoint', 'fresh'))
PY
            if result=$(training_result); then
                echo "Already complete ($result). No training would start."
            fi
        fi
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_VISIBLE_DEVICES"
        printf '%q ' "${train[@]}"
        printf '\n'
        exit 0 ;;
    resume) [[ -s "$out/config.json" ]] || { echo "No saved config in $out" >&2; exit 1; } ;;
    export) [[ -s "$out/final.json" ]] || { echo "Finish training before export" >&2; exit 1; } ;;
    train|smoke) ;;
    *) usage ;;
esac

if type module >/dev/null 2>&1; then
    module load FFmpeg/6.0-GCCcore-13.2.0 binutils/2.40-GCCcore-13.2.0
fi
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$run"
exec 9>"$run/.run.lock"
if [[ $continue_a == 1 ]]; then
    echo "Waiting for V4-A to release its run lock before continuing to epoch $epochs"
    flock 9
    # Epoch directories are published atomically after validation and optimizer save.
    if [[ ! -s "$out/epoch-1/state.pt" || ! -s "$out/epoch-1/validation/metrics.json" ]]; then
        echo "No complete epoch 1 in $out. Refusing to restart from zero." | tee -a "$run/run.log" >&2
        exit 1
    fi
else
    flock -n 9 || { echo "Run already active in $run" >&2; exit 1; }
fi
if [[ $action == smoke ]]; then
    exec .venv/bin/python -u SFT/smoke.py "${args[@]}" "${init[@]}" --output "$run/smoke.json"
fi
exec > >(tee -a "$run/run.log") 2>&1
status() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee "$run/status.txt"
}
trap 'rc=$?; if ((rc)); then status "FAILED (exit $rc)"; fi' EXIT
echo "Node $(hostname) | Slurm ${SLURM_JOB_ID:-none} | GPUs $CUDA_VISIBLE_DEVICES | $experiment | $fps FPS"
if [[ $action == export ]]; then
    status PREDICTING
    inputs="$v3/${task}_only_sft_8b_train"
    for file in videos.json manifest.json; do
        [[ -e "$run/$file" ]] || ln -s "$(realpath "$inputs/$file")" "$run/$file"
    done
    # Call the v3 exporter as a library so all writes go to this run.
    PYTHONPATH="$PWD/SFT:$PWD/$inputs" .venv/bin/python -u - "$run" "$task" <<'PY'
from pathlib import Path
import sys
from predict_all import export
export(Path(sys.argv[1]).resolve(), sys.argv[2])
PY
    test -s "$run/metrics_by_split.json"
    status COMPLETE
elif result=$(training_result); then
    echo "Training already complete in $out ($result)"
else
    if [[ -n ${cache_dir:-} ]]; then
        export TMPDIR="$cache_dir" XDG_CACHE_HOME="$cache_dir" TORCH_HOME="$cache_dir/torch"
        export CUDA_CACHE_PATH="$cache_dir/cuda" PYTORCH_KERNEL_CACHE_PATH="$cache_dir/torch/kernels"
        mkdir -p -m 700 "$cache_dir" "$CUDA_CACHE_PATH" "$PYTORCH_KERNEL_CACHE_PATH"
    fi
    status TRAINING
    "${train[@]}"
    result=$(training_result) || { echo "Training exited without a complete final checkpoint" >&2; exit 1; }
    status "$result"
fi
