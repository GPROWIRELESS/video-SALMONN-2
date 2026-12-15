"""Write joint annotation files or reproduce a historical single-file prediction."""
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
from timeline import read_json
from joint_data import OUTPUT, export_annotations
from joint_frames import FrameHeads
from joint_decode import predict_frames, save_predictions


def predict_timeline(model, data, video, max_tokens, window_seconds):
    if isinstance(getattr(model, 'frame_heads', None), FrameHeads):
        return predict_frames(model, data, video, window_seconds)[0]
    if isinstance(getattr(model, 'timing_head', None), BoundaryHead):
        return predict_joint(model, data, video, window_seconds)[0]
    if window_seconds is None:
        return parse_response(*decode_video(model, data, video, max_tokens))
    timeline, _, _ = predict_windows(model, data, video, max_tokens, window_seconds)
    return timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, help='Defaults to joint_sft/pro8b/best.json')
    parser.add_argument('--output',
                        help='New directory for joint predictions, legacy file path, or - for stdout')
    parser.add_argument('--max-tokens', type=int, default=4096,
                        help='Maximum generated tokens per event list or whole-video answer')
    window_arguments(parser)
    args = parser.parse_args()
    adapter = args.adapter or Path(read_json(OUTPUT/'pro8b/best.json')['checkpoint'])
    path = None if args.output == '-' else Path(args.output or OUTPUT/'test_prediction')
    if path is not None and path.exists():
        parser.error(f'Output already exists: {path}. Choose a new output path.')
    if not args.video.is_file() or args.max_tokens <= 0:
        parser.error('Provide an existing video and a positive generation budget')
    # The upstream Pro implementation prints visual tensor shapes during generation.
    with redirect_stdout(sys.stderr):
        torch.set_num_threads(4)
        data = inference_data(adapter, None, None, None)
        model = load_model(data.model, adapter)
        timeline = predict_timeline(model, data, args.video, args.max_tokens, prediction_window(args, model))
    if isinstance(getattr(model, 'frame_heads', None), FrameHeads):
        settings = model.frame_heads.settings
        if path is not None:
            path.mkdir(parents=True)
            save_predictions(path, timeline, settings)
            return
        timeline = {k: export_annotations(timeline, k) for k in settings.stages}
    formatted = json.dumps(timeline, indent=2, ensure_ascii=False) + '\n'
    if path is None:
        sys.stdout.write(formatted)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(formatted)


if __name__ == '__main__':
    main()
