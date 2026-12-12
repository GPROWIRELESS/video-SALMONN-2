"""Generate a single stage_vlm.json from a video using the trained whole-video adapter."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import torch

from model_runtime import load_model
from joint_timing import BoundaryHead, predict_joint
from predict import decode_video, inference_data, parse_response, prediction_window, window_arguments
from window_prediction import predict_windows
from timeline import OUTPUT, ROOT, read_json


def predict_timeline(model, data, video, max_tokens, window_seconds):
    if isinstance(getattr(model, 'timing_head', None), BoundaryHead):
        return predict_joint(model, data, video, window_seconds)[0]
    if window_seconds is None:
        return parse_response(*decode_video(model, data, video, max_tokens))
    timeline, _, _ = predict_windows(model, data, video, max_tokens, window_seconds)
    return timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, help='Defaults to the final pro8b_all8 checkpoint')
    parser.add_argument('--output', default=str(ROOT/'output/stage_vlm.json'),
                        help='Write a new JSON file, or use - for standard output')
    parser.add_argument('--max-tokens', type=int, default=4096,
                        help='Maximum generated tokens per event list or whole-video answer')
    window_arguments(parser)
    args = parser.parse_args()
    path = None if args.output == '-' else Path(args.output)
    if path is not None and path.exists():
        parser.error(f'Output already exists: {path}. Choose a new output path.')
    if not args.video.is_file() or args.max_tokens <= 0:
        parser.error('Provide an existing video and a positive generation budget')
    # The upstream Pro implementation prints visual tensor shapes during generation.
    with redirect_stdout(sys.stderr):
        adapter = args.adapter or Path(read_json(OUTPUT/'pro8b_all8/final.json')['checkpoint'])
        torch.set_num_threads(4)
        data = inference_data(adapter, None, None, None)
        model = load_model(data.model, adapter)
        timeline = predict_timeline(model, data, args.video, args.max_tokens, prediction_window(args, model))
    formatted = json.dumps(timeline, indent=2, ensure_ascii=False) + '\n'
    if path is None:
        sys.stdout.write(formatted)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(formatted)


if __name__ == '__main__':
    main()
