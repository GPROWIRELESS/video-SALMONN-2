#!/usr/bin/env bash
# Generate one whole-video first-pass answer per recording.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=model/models--tsinghua-ee--video-SALMONN-2-Pro-8B
snapshot="$cache/snapshots/$(cat "$cache/refs/main")"
destination=output/pred8b_all
mkdir -p "$destination"
shopt -s nullglob
records=(Error_dataset/recording_*)
(( ${#records[@]} )) || { echo "No recordings found" >&2; exit 1; }
failed=0
for record in "${records[@]}"; do
    run="$destination/${record##*/}"
    mkdir -p "$run"
    if [[ -s "$run/answer.json" ]]; then
        continue
    fi
    echo "Predicting ${record##*/}"
    if ! bash test/run_salmonn32b.sh --model "$snapshot" --video "$record/left.mp4" \
            --prompts SFT/timeline_prompt.txt --fps 4 --resolution 256 192 \
            --mlp-chunk-tokens 4096 --run-dir "$run" --output "$run/answer.json" \
            > "$run/run.log" 2>&1; then
        echo "Inference failed for $record; see $run/run.log" >&2
        failed=1
    fi
done
exit "$failed"
