#!/usr/bin/env python3
"""Generate a whole-video SALMONN Pro answer; no labels or output scoring."""

import argparse
from functools import cache, partial
import importlib.metadata
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_clips import clip_windows

DATA = ROOT.parent / 'test'


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def install_mlp_chunking(model, chunk_tokens):
    """Limit token-independent feed-forward temporaries without splitting attention."""
    import torch

    def wrap(original):
        def forward(hidden_states):
            if hidden_states.shape[-2] <= chunk_tokens:
                return original(hidden_states)
            return torch.cat([original(chunk) for chunk in
                              hidden_states.split(chunk_tokens, dim=-2)], dim=-2)
        return forward

    count = 0
    for module in model.modules():
        if type(module).__name__ == 'Qwen3VLTextMLP':
            module.forward = wrap(module.forward)
            count += 1
    return count


def prepare_resized_inputs(dataset, reader, frame_count, duration, source_fps,
                           resolution, prompt, tag_source_frames=False):
    """Decode sampled frames at the requested size, retaining source timestamps."""
    return prepare_frame_inputs(dataset, reader, 0, len(reader), frame_count, duration,
                                source_fps, resolution, math.prod(resolution), prompt, tag_source_frames)


def prepare_frame_inputs(dataset, reader, first, stop, frame_count, duration, source_fps,
                         resolution, pixel_budget, prompt, tag_source_frames):
    import numpy as np

    indices = np.unique(np.linspace(first, stop - 1, frame_count, dtype=int))
    # Vision patches span two frames, including when the final clip has just one.
    if len(indices) == 1:
        indices = np.repeat(indices, 2)
    frames = reader.get_batch(indices.tolist()).asnumpy().transpose(0, 3, 1, 2)
    dataset.data_args.video_processor.do_resize = resolution is None
    dataset.data_args.video_processor.do_sample_frames = False
    indices = indices - first
    pixels, grid, seconds = dataset.process_video_frames(
        frames, indices, duration, max_frame=len(indices), max_pixel=pixel_budget)
    sample = {
        'videos': [{'pixel_values_videos': pixels, 'video_grid_thw': grid,
                    'second_per_grid_ts': seconds, 'fps': source_fps,
                    'frame_idx': indices}],
        'use_audio': False,
        'conversations': [{'from': 'human', 'value': '<video>\n' + prompt,
                           'tag_source_frames': tag_source_frames},
                          {'from': 'gpt', 'value': ''}],
    }
    return dataset._get_item([sample], inference=True)


def arguments(argv=None, session=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=DATA / 'test.mp4')
    parser.add_argument('--output', type=Path, default=DATA / 'video-SALMONN-2-Pro-32B.json')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'test/prompts.txt')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'test/results/pro32b_timeline',
                        help='Directory for run settings, expanded prompt, and raw response')
    parser.add_argument('--model', default='tsinghua-ee/video-SALMONN-2-Pro-32B')
    parser.add_argument('--fps', type=float, default=4.0)
    spatial = parser.add_mutually_exclusive_group()
    spatial.add_argument('--max-pixels', type=int,
                         help='Automatic resize pixel budget per frame (default: 61250)')
    spatial.add_argument('--resolution', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                         help='Exact downsampled model input size, e.g. 640 512 or 160 128; '
                              'both dimensions must be multiples of 32; replaces automatic resizing')
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    parser.add_argument('--mlp-chunk-tokens', type=int, default=0,
                        help='Reduce feed-forward temporary memory using token batches; '
                             '0 disables; attention still sees the complete video')
    parser.add_argument('--gpu-weight-memory', type=int, default=38, help='GiB per GPU reserved for weights')
    parser.add_argument('--attn-implementation', default='sdpa')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--prepare-only', action='store_true', help='Preprocess the full video without loading weights')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--interactive', action='store_true',
                        help='Keep the model on the GPUs and accept more runs after the first')
    if session is not None:
        # Each request starts from the launch settings. Require an explicit overwrite each time.
        parser.set_defaults(video=session.video, prompts=session.prompts, fps=session.fps,
                            run_dir=session.run_dir, output=None, max_new_tokens=session.max_new_tokens,
                            seed=session.seed, model=session.model, attn_implementation=session.attn_implementation,
                            gpu_weight_memory=session.gpu_weight_memory, mlp_chunk_tokens=session.mlp_chunk_tokens)
    args = parser.parse_args(argv)
    if session is not None:
        for key in ('model', 'attn_implementation', 'gpu_weight_memory', 'mlp_chunk_tokens'):
            if getattr(args, key) != getattr(session, key):
                parser.error(f'--{key.replace("_", "-")} is fixed for this session')
        if args.output is None:
            args.output = session.output if args.run_dir == session.run_dir else args.run_dir / 'answer.json'
        if args.resolution is None and args.max_pixels is None:
            args.resolution, args.max_pixels = session.resolution, session.max_pixels
    if args.max_pixels is None:
        args.max_pixels = 61250
    if not math.isfinite(args.fps) or args.fps <= 0 or args.max_pixels < 3136:
        parser.error('FPS must be positive and pixel budget must be >= 3136')
    if args.max_new_tokens <= 0 or args.gpu_weight_memory <= 0:
        parser.error('Token and GPU memory budgets must be positive')
    if args.mlp_chunk_tokens < 0:
        parser.error('--mlp-chunk-tokens must be nonnegative')
    if args.resolution and any(d < 32 or d % 32 for d in args.resolution):
        parser.error('--resolution dimensions must be positive multiples of 32')
    if not args.video.is_file():
        parser.error(f'Video not found: {args.video}')
    if args.output.exists() and not args.overwrite and not args.prepare_only:
        parser.error(f'Output already exists: {args.output}; use --overwrite explicitly')
    return args


def load_model(runtime, args):
    import torch

    model_class = runtime.Qwen3VLForConditionalGeneration
    # Vision positional weights are indexed directly, so keep that encoder intact.
    model_class._no_split_modules = list(dict.fromkeys(
        model_class._no_split_modules + ['Qwen3VLVisionModel', 'WhisperEncoder']))
    print(f'Loading {args.model} in BF16...', flush=True)
    model = model_class.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation, device_map='auto',
        max_memory={0: f'{args.gpu_weight_memory}GiB',
                    1: f'{args.gpu_weight_memory}GiB', 'cpu': 0}).eval()
    if any(str(d) in ('cpu', 'disk') for d in model.hf_device_map.values()):
        raise RuntimeError('GPU budget insufficient; CPU/disk weight offload is disabled')
    if args.mlp_chunk_tokens:
        patched = install_mlp_chunking(model, args.mlp_chunk_tokens)
        if not patched:
            raise RuntimeError('No supported text MLP modules found for chunking')
        print(f'Feed-forward token batching enabled for {patched} layers: '
              f'{args.mlp_chunk_tokens} tokens per batch', flush=True)
    return model


def merge_clip_answers(answers, windows, source_fps, template):
    """Map the supported timeline formats from clip coordinates to source coordinates."""
    if '{frames}' in template and 'frame_number' in template:
        tracks = {'left': [], 'right': []}
        for number, (answer, (first, stop)) in enumerate(zip(answers, windows), 1):
            try:
                data = json.loads(answer.removeprefix('```json').removeprefix('```').removesuffix('```').strip())
                if not isinstance(data, dict) or set(data) != set(tracks):
                    raise ValueError('expected left and right tracks')
                for hand in tracks:
                    if not isinstance(data[hand], list):
                        raise ValueError(f'{hand} must contain a list of intervals')
                    for interval in data[hand]:
                        start, end = interval['frame_number']
                        if (type(start) is not int or type(end) is not int
                                or not 1 <= start <= end <= stop - first):
                            raise ValueError(f'invalid clip frame range {start}, {end}')
                        tracks[hand].append({**interval, 'frame_number': [first + start, first + end]})
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f'Cannot merge clip-{number:03d}/raw_response.txt: {exc}') from exc
        return json.dumps(tracks, ensure_ascii=False)

    from generate_timeline_video import TIME_VALUE, parse_timestamp

    # Match structural fields only. Leave observations and descriptive text verbatim.
    header = re.compile(rf'^(\s*\(maneuver-)\d+(\s+:start\s+)({TIME_VALUE})(\s+:stop\s+)({TIME_VALUE})', re.M)
    action = re.compile(rf'^([ \t]*\([a-z]+(?:-ring)?\s+)({TIME_VALUE})(\s+)({TIME_VALUE})(?=\s|\))', re.M)
    sections = []
    maneuver = 0
    for answer, (first, stop) in zip(answers, windows):
        offset = first / source_fps

        def seconds(value):
            return value if value == 'unknown' else f'{offset + parse_timestamp(value):.2f}'

        def renumber(match):
            nonlocal maneuver
            maneuver += 1
            return (f'{match[1]}{maneuver:02d}{match[2]}{seconds(match[3])}'
                    f'{match[4]}{seconds(match[5])}')

        text = header.sub(renumber, answer)
        text = action.sub(lambda m: f'{m[1]}{seconds(m[2])}{m[3]}{seconds(m[4])}', text)
        sections.append(f'Clip {offset:.3f}–{stop / source_fps:.3f}s\n{text}')
    return '\n\n'.join(sections)


def run_video(args, runtime, get_model):
    started = time.perf_counter()
    import torch
    from decord import VideoReader, cpu

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError('Expose exactly the two allocated GPUs with CUDA_VISIBLE_DEVICES')
    torch.cuda.set_device(0)
    torch.cuda.manual_seed_all(args.seed)
    for device_index in range(2):
        torch.cuda.reset_peak_memory_stats(device_index)
    reader = VideoReader(str(args.video.resolve()), ctx=cpu(0), num_threads=1)
    count, source_fps = len(reader), float(reader.get_avg_fps())
    source_height, source_width = reader[0].shape[:2]
    if args.resolution:
        width, height = args.resolution
        if width > source_width or height > source_height:
            raise ValueError('--resolution must not exceed the original video dimensions')
        reader = VideoReader(str(args.video.resolve()), ctx=cpu(0), num_threads=1,
                             width=width, height=height)
    pixel_budget = math.prod(args.resolution) if args.resolution else args.max_pixels
    duration = count / source_fps
    windows = clip_windows(count, source_fps)
    print(f'Video: {count} frames at {source_fps:.6f} FPS, {duration:.3f}s; '
          f'sampling at {args.fps:g} FPS, {pixel_budget} pixels/frame budget', flush=True)
    template = args.prompts.read_text(encoding='utf-8')
    tag_source_frames = '{frames}' in template
    processor = runtime.Qwen3VLProcessor.from_pretrained(args.model)
    tokenizer = runtime.AutoTokenizer.from_pretrained(
        args.model, model_max_length=262144, padding_side='right', use_fast=False)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        'model': args.model, 'video': str(args.video.resolve()), 'output': str(args.output.resolve()),
        'frame_count': count, 'source_fps': source_fps, 'duration_seconds': duration,
        'sampling_fps': args.fps, 'source_resolution': [source_width, source_height],
        'requested_resolution': args.resolution, 'max_pixels': pixel_budget,
        'max_new_tokens': args.max_new_tokens, 'use_audio': False,
        'source_frame_tags': tag_source_frames, 'mlp_chunk_tokens': args.mlp_chunk_tokens,
        'gpu_weight_memory_gib': args.gpu_weight_memory,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'attention': args.attn_implementation, 'seed': args.seed,
        'versions': {p: importlib.metadata.version(p) for p in
                     ['torch', 'transformers', 'accelerate', 'torchcodec', 'liger-kernel']},
    }
    split = len(windows) > 1
    if split:
        print(f'{duration:.3f}s video: processing {len(windows)} consecutive clips.', flush=True)
        config['clips'] = []
        (run_dir / 'prompt.txt').write_text(template, encoding='utf-8')
    answers = []
    for number, (first, stop) in enumerate(windows, 1):
        clip_dir = run_dir / f'clip-{number:03d}' if split else run_dir
        clip_dir.mkdir(exist_ok=True)
        clip_duration = (stop - first) / source_fps
        prompt = template.replace('{duration_seconds}', f'{clip_duration:.3f}').replace('{frames}', str(stop - first))
        if split:
            prompt += ('\nThis input is one clip. Report only events visible within it. '
                       'Use clip-local seconds starting at zero and clip-local frame numbers starting at one.')
        (clip_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')
        print(f'Clip {number}/{len(windows)}: {first / source_fps:.3f}–{stop / source_fps:.3f}s', flush=True)
        stats = config
        if split:
            stats = dict(first_frame=first + 1, last_frame=stop, start_seconds=first / source_fps,
                         end_seconds=stop / source_fps)
            config['clips'].append(stats)
        try:
            answer = predict_clip(args, runtime, get_model, reader, processor, tokenizer, (first, stop),
                                  prompt, tag_source_frames, pixel_budget, stats)
        finally:
            write_json(run_dir / 'config.json', config)
        if answer is not None:
            (clip_dir / 'raw_response.txt').write_text(answer + '\n', encoding='utf-8')
            answers.append(answer)
    if args.prepare_only:
        print('Preprocessing complete.', flush=True)
        return
    answer = merge_clip_answers(answers, windows, source_fps, template) if split else answers[0]
    if split:
        (run_dir / 'raw_response.txt').write_text(answer + '\n', encoding='utf-8')
        config['output_tokens'] = sum(clip['output_tokens'] for clip in config['clips'])
        config['reached_token_limit'] = any(clip['reached_token_limit'] for clip in config['clips'])
    config.update(elapsed_seconds=time.perf_counter() - started,
                  peak_gpu_memory_gib={str(i): torch.cuda.max_memory_allocated(i) / 2**30 for i in range(2)})
    write_json(run_dir / 'config.json', config)
    write_json(args.output, {'answer': answer})
    print(f'Saved {args.output} ({config["output_tokens"]} generated tokens; '
          f'{config["elapsed_seconds"]:.1f}s elapsed)', flush=True)


def predict_clip(args, runtime, get_model, reader, processor, tokenizer, window, prompt,
                 tag_source_frames, pixel_budget, stats):
    import torch

    started = time.perf_counter()
    first, stop = window
    source_fps = float(reader.get_avg_fps())
    duration = (stop - first) / source_fps
    max_frames = min(stop - first, max(4, round(duration * args.fps)))
    data_args = argparse.Namespace(
        video_min_frames=4, video_max_frames=max_frames,
        base_interval=1 / args.fps, min_pixels=3136, max_pixels=pixel_budget,
        video_min_frame_pixels=3136, video_max_frame_pixels=pixel_budget)
    dataset = runtime.build_dataset(data_args, tokenizer, processor)
    if args.resolution or window != (0, len(reader)):
        inputs = prepare_frame_inputs(dataset, reader, first, stop, max_frames, duration, source_fps,
                                      args.resolution, pixel_budget, prompt, tag_source_frames)
        inputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    else:
        inputs = runtime.prepare_inputs(dataset, str(args.video.resolve()), prompt, False,
                                        torch.device('cpu'), tag_source_frames=tag_source_frames)
    grid = inputs['video_grid_thw'][0]
    patch_size = dataset.data_args.video_processor.patch_size
    effective_resolution = [int(grid[2]) * patch_size, int(grid[1]) * patch_size]
    if args.resolution and effective_resolution != args.resolution:
        raise RuntimeError(f'Processor changed requested resolution to {effective_resolution}')
    input_length = int(inputs['input_ids'].shape[1])
    print(f'Effective model resolution: {effective_resolution}; input tokens: {input_length}; tensors: '
          f'{ {k: list(v.shape) for k, v in inputs.items()} }', flush=True)
    stats.update(max_frames=max_frames, input_tokens=input_length, effective_resolution=effective_resolution,
                 video_grid_thw=inputs['video_grid_thw'].tolist())
    if args.prepare_only:
        return None

    model = get_model()
    context_limit = model.config.text_config.max_position_embeddings
    if input_length + args.max_new_tokens > context_limit:
        raise RuntimeError(f'Input plus output exceeds model context ({context_limit})')
    print(f'Model placement: {model.hf_device_map}', flush=True)
    stats['model_placement'] = model.hf_device_map
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    print('Generating timeline...', flush=True)
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Progress(StoppingCriteria):
        last_report = time.perf_counter()

        def __call__(self, input_ids, scores, **kwargs):
            now = time.perf_counter()
            if now - self.last_report >= 30:
                print(f'Generated {input_ids.shape[1] - input_length} tokens; '
                      f'{now - started:.0f}s elapsed', flush=True)
                self.last_report = now
            return False

    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, use_cache=True,
            logits_to_keep=1, stopping_criteria=StoppingCriteriaList([Progress()]))
    answer_ids = outputs[0, input_length:]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False).strip()
    stats.update(output_tokens=len(answer_ids), reached_token_limit=len(answer_ids) >= args.max_new_tokens)
    return answer


def main():
    session = arguments()
    spec = importlib.util.spec_from_file_location(
        'salmonn_pro_inference', ROOT / 'video_SALMONN2_pro/scripts/inference.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    get_model = cache(partial(load_model, runtime, session))
    if not session.interactive:
        run_video(session, runtime, get_model)
        return

    print('Interactive mode. After each run, enter overrides on one line, or exit.')
    args = session
    while True:
        try:
            run_video(args, runtime, get_model)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Run failed: {exc}', file=sys.stderr, flush=True)
        while True:
            try:
                line = input('timeline> ').strip()
                if line in ('exit', 'quit'):
                    return
                if line:
                    args = arguments(shlex.split(line), session)
                    break
            except EOFError:
                return
            except ValueError as exc:
                print(exc, file=sys.stderr)
            except SystemExit:
                # argparse already displayed help or the invalid option.
                continue


if __name__ == '__main__':
    main()
