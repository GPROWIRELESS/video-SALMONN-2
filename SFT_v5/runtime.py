"""Load the native Qwen4 checkpoint (P01) and optionally run one video window (P02)."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import monotonic

from decord import VideoReader
import torch

from .backbones.qwen4 import MODEL_ID, REVISION, encode_video
from .joint_frames import FrameQueries
from .joint_windows import settings_from_args, source_spans, window_arguments, windows
from .model_runtime import load_runtime
from .timeline import HERE, write_json


def check_forward(runtime, inputs, details):
    """Require both video features and finite next-token logits from the same pass."""
    output = runtime.forward(inputs)
    text = runtime.model.config.text_config
    if output.video_outputs is None:
        raise RuntimeError('Missing Qwen4 video encoder output')
    features, = output.video_outputs.pooler_output
    logits = output.logits
    if features.shape != (details['visual_tokens'], text.hidden_size) or logits.shape != (1, 1, text.vocab_size):
        raise RuntimeError(f'Unexpected Qwen4 output shapes: {features.shape}, {logits.shape}')
    if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
        raise RuntimeError('Nonfinite Qwen4 output')
    return dict(video_features=list(features.shape), logits=list(logits.shape),
                logits_dtype=str(logits.dtype), finite=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    window_arguments(parser, model_help=f'{MODEL_ID} or its local BF16 snapshot')
    parser.set_defaults(model=MODEL_ID, task_mode='stage', window_seconds=15.,
                        prompt_file=HERE / 'prompts/v5_32b/stage.yaml')
    parser.add_argument('--backbone', choices=['qwen4'], required=True)
    parser.add_argument('--video', type=Path, help='Run P02 on the first V5 window of this left.mp4')
    parser.add_argument('--fps', type=float, default=8.)
    parser.add_argument('--resolution', type=int, nargs=2, default=[256, 192])
    parser.add_argument('--out', type=Path, help='Optional new JSON file for the runtime check')
    args = parser.parse_args()
    if args.task_mode != 'stage' or args.stage_mode != 'both':
        parser.error('This runtime check expects --task-mode stage --stage-mode both')
    if args.video and not args.video.is_file():
        parser.error(f'Missing video: {args.video}')
    if args.out and args.out.exists():
        parser.error('Choose a new report file')

    torch.set_num_threads(4)
    torch.manual_seed(2025)
    settings = settings_from_args(args)
    if args.video:
        width, height = args.resolution
        reader = VideoReader(str(args.video), width=width, height=height, num_threads=2)
        window = windows(source_spans(reader), settings)[0]
    start = monotonic()
    runtime = load_runtime(args.backbone, args.model)
    choices = FrameQueries(runtime.processor.tokenizer, settings).choices
    placement = getattr(runtime.model, 'hf_device_map', {'': runtime.model.device})
    report = dict(backbone=args.backbone, model=MODEL_ID, processor_revision=REVISION,
                  checkpoint=str(runtime.checkpoint), device_map={k: str(v) for k, v in placement.items()},
                  architecture=type(runtime.model).__name__, processor=type(runtime.processor).__name__,
                  python=platform.python_version(), cuda=torch.version.cuda, seed=2025,
                  packages={name: version(name) for name in ('torch', 'torchvision', 'transformers', 'accelerate',
                                                            'safetensors', 'tiktoken', 'decord')},
                  gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  model_dtype=str(runtime.model.dtype), prompt_file=str(args.prompt_file),
                  answer_token_ids=dict(zip(settings.stages, choices)),
                  load_seconds=round(monotonic() - start, 3))
    print(f"P01 loaded {report['architecture']} with {report['processor']}.", flush=True)
    if args.video:
        inputs, details = encode_video(runtime.processor, reader, window, settings, args.fps, args.resolution)
        before = monotonic()
        result = check_forward(runtime, inputs, details)
        report.update(video=str(args.video), audio=False, fps=args.fps, resolution=args.resolution,
                      window_seconds=args.window_seconds, window_step=args.window_step,
                      prediction_stride=args.prediction_stride, **details, **result,
                      forward_seconds=round(monotonic() - before, 3))
    report['peak_allocated_mib'] = [round(torch.cuda.max_memory_allocated(i) / 2**20)
                                    for i in range(torch.cuda.device_count())]
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
