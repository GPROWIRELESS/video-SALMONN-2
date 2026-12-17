"""Generate one timeline from a complete video with an optional saved adapter."""
import argparse
import json
from pathlib import Path

import torch

from visual_cache import CacheLimits
from timeline import OUTPUT, read_json, unique_keys, validate, write_json
from timeline_data import VideoInput
from timeline_decoder import TimelineDecoder
from model_runtime import gpu_inputs, load_model
from joint_timing import BoundaryHead, predict_joint
from joint_frames import FrameHeads
from joint_decode import predict_frames, save_predictions
from joint_data import OUTPUT as JOINT_OUTPUT

from window_prediction import IncompleteEventList, WINDOW_SECONDS, predict_windows


def inference_data(adapter, base, fps, resolution):
    if adapter:
        config = read_json(Path(adapter)/'input_config.json')
        config = {k: v for k, v in config.items() if k in ('model', 'fps', 'resolution', 'prompt')}
        if base is not None or fps is not None or resolution is not None:
            raise ValueError('Adapter already specifies the base, prompt and sampling settings')
        return VideoInput(**config)
    return VideoInput(base or '8B', 4.0 if fps is None else fps, resolution or [256, 192])


@torch.inference_mode()
def decode_video(model, data, video, max_tokens):
    if max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    inputs, stats = data.encode(video, reserve=max_tokens)
    raw, stats = decode_inputs(model, data, inputs, stats, max_tokens)
    return raw, dict(video=str(Path(video).resolve()), **stats)


@torch.inference_mode()
def decode_inputs(model, data, inputs, stats, max_tokens):
    length = inputs['input_ids'].shape[-1]
    decoder = TimelineDecoder(data.tokenizer, stats['frames'])
    result = model.generate(**gpu_inputs(inputs, model), max_new_tokens=max_tokens,
                            do_sample=False, use_cache=True, logits_to_keep=1,
                            temperature=None, top_p=None, top_k=None,
                            pad_token_id=data.tokenizer.pad_token_id, prefix_allowed_tokens_fn=decoder)
    ids = result[0, length:].tolist()
    raw = data.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    reached_limit = len(ids) == max_tokens and ids[-1] not in eos
    return raw, dict(**stats, decoder="compact_timeline", generated_tokens=len(ids), reached_limit=reached_limit)


def parse_response(raw, stats):
    if stats['reached_limit']:
        raise ValueError('Generation exhausted its output token budget')
    timeline = json.loads(raw, object_pairs_hook=unique_keys)
    validate(timeline, stats['frames'])
    return timeline


def generate(model, data, video, directory, max_tokens, *, window_seconds=None, cache_dir=None, prefetch=False, limits=CacheLimits()):
    directory = Path(directory)
    directory.mkdir(parents=True)
    if isinstance(getattr(model, 'frame_heads', None), FrameHeads):
        try:
            target, answers, stats = predict_frames(model, data, video, window_seconds,
                                                     cache_dir=cache_dir, prefetch=prefetch, limits=limits)
        except ValueError as exc:
            write_json(directory/'generation.json', dict(video=str(video), error=str(exc)))
            return None, str(exc)
        save_predictions(directory, target, model.frame_heads.settings)
        write_json(directory/'window_answers.json', answers)
        write_json(directory/'generation.json', dict(**stats, error=None))
        return target, None
    joint = isinstance(getattr(model, 'timing_head', None), BoundaryHead)
    if joint or window_seconds is not None:
        try:
            if joint:
                timeline, answers, stats = predict_joint(model, data, video, window_seconds)
            else:
                timeline, answers, stats = predict_windows(model, data, video, max_tokens, window_seconds)
        except IncompleteEventList as exc:
            (directory/'raw.txt').write_text(exc.raw, encoding='utf-8')
            write_json(directory/'generation.json', dict(video=str(video), window_seconds=window_seconds,
                       decoder='window_labels', reached_limit=True, error=str(exc)))
            return None, str(exc)
        write_json(directory/'window_answers.json', answers)
        write_json(directory/'generation.json', dict(**stats, error=None))
        write_json(directory/'timeline.json', timeline)
        return timeline, None
    raw, stats = decode_video(model, data, video, max_tokens)
    (directory/'raw.txt').write_text(raw, encoding='utf-8')
    error = None
    try:
        timeline = parse_response(raw, stats)
    except ValueError as exc:
        timeline, error = None, str(exc)
    if timeline is not None:
        write_json(directory/'timeline.json', timeline)
    write_json(directory/'generation.json', dict(**stats, error=error))
    return timeline, error


def window_arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--window-seconds', type=float,
                      help='Duration per stage/event decision (joint checkpoint setting or 2 seconds by default)')
    mode.add_argument('--whole-video', action='store_true',
                      help='Generate frame numbers directly with the saved training prompt')


def prediction_window(args, model):
    if isinstance(getattr(model, 'frame_heads', None), FrameHeads):
        length = model.frame_heads.settings.window_seconds
        if args.whole_video or args.window_seconds not in (None, length):
            raise ValueError('Joint frame checkpoints require their saved window settings')
        return length
    if args.whole_video or args.window_seconds is not None:
        return args.window_seconds
    head = getattr(model, 'timing_head', None)
    return head.window_seconds if isinstance(head, BoundaryHead) else WINDOW_SECONDS


def model_arguments(parser):
    window_arguments(parser)
    parser.add_argument('--adapter', type=Path, help='Saved epoch checkpoint; omit for base model')
    parser.add_argument('--model', help='8B, 32B, or local snapshot for base inference')
    parser.add_argument('--fps', type=float, help='Base-model sampling FPS (default 4)')
    parser.add_argument('--resolution', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--max-tokens', type=int, default=4096,
                        help='Maximum generated tokens per event list or whole-video answer')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--out', type=Path,
                        help='New directory for predictions and metadata')
    args = parser.parse_args()
    joint = args.adapter and read_json(args.adapter/'input_config.json').get('joint_frames')
    args.out = args.out or (JOINT_OUTPUT if joint else OUTPUT)/'prediction'
    if args.out.exists():
        parser.error(f'Choose a new prediction directory: {args.out}')
    torch.set_num_threads(4)
    data = inference_data(args.adapter, args.model, args.fps, args.resolution)
    model = load_model(data.model, args.adapter)
    _, error = generate(model, data, args.video, args.out, args.max_tokens,
                        window_seconds=prediction_window(args, model))
    metadata = model.frame_heads.settings.metadata() if joint else {}
    write_json(args.out/'input_config.json', dict(**data.settings(), **metadata, max_tokens=args.max_tokens,
               adapter=str(args.adapter.resolve()) if args.adapter else None))
    if error:
        raise SystemExit(f'Invalid timeline: {error}. See {args.out} for raw output.')
    print(args.out if joint else args.out/'timeline.json')
