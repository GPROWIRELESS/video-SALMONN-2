#!/usr/bin/env python3
"""Generate a whole-video SALMONN Pro answer; no labels or output scoring."""

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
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
                           resolution, prompt):
    """Decode sampled frames at the requested size, retaining source timestamps."""
    import numpy as np
    indices = np.unique(np.linspace(0, len(reader) - 1, frame_count, dtype=int))
    frames = reader.get_batch(indices.tolist()).asnumpy().transpose(0, 3, 1, 2)
    # These frames are already sized and sampled. Keep native patch encoding and
    # timestamp formatting without a second resize or frame-sampling pass.
    dataset.data_args.video_processor.do_resize = False
    dataset.data_args.video_processor.do_sample_frames = False
    pixels, grid, seconds = dataset.process_video_frames(
        frames, indices, duration, max_frame=len(indices),
        max_pixel=resolution[0] * resolution[1])
    sample = {
        'videos': [{'pixel_values_videos': pixels, 'video_grid_thw': grid,
                    'second_per_grid_ts': seconds, 'fps': source_fps,
                    'frame_idx': indices}],
        'use_audio': False,
        'conversations': [{'from': 'human', 'value': '<video>\n' + prompt},
                          {'from': 'gpt', 'value': ''}],
    }
    return dataset._get_item([sample], inference=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=DATA / 'test.mp4')
    parser.add_argument('--output', type=Path, default=DATA / 'video-SALMONN-2-Pro-32B.json')
    parser.add_argument('--prompts', type=Path, default=ROOT / 'test/prompts.txt')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'test/results/pro32b_timeline',
                        help='Directory for run settings, expanded prompt, and raw response')
    parser.add_argument('--model', default='tsinghua-ee/video-SALMONN-2-Pro-32B')
    parser.add_argument('--fps', type=float, default=4.0)
    spatial = parser.add_mutually_exclusive_group()
    spatial.add_argument('--max-pixels', type=int, default=61250,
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
    args = parser.parse_args()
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


def main():
    args = arguments()
    started = time.perf_counter()
    import torch
    from decord import VideoReader, cpu

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError('Expose exactly the two allocated GPUs with CUDA_VISIBLE_DEVICES')
    torch.cuda.set_device(0)
    torch.cuda.manual_seed_all(args.seed)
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
    max_frames = min(count, max(4, round(duration * args.fps)))
    prompt = args.prompts.read_text(encoding='utf-8').replace('{duration_seconds}', f'{duration:.3f}')
    print(f'Video: {count} frames, {source_fps:.6f} FPS, {duration:.3f}s; '
          f'whole-video sampling: {max_frames} frames, {pixel_budget} pixels/frame budget; '
          f'source: {source_width}x{source_height}, '
          f'resolution: {args.resolution or "automatic"}', flush=True)

    spec = importlib.util.spec_from_file_location(
        'salmonn_pro_inference', ROOT / 'video_SALMONN2_pro/scripts/inference.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    processor = runtime.Qwen3VLProcessor.from_pretrained(args.model)
    tokenizer = runtime.AutoTokenizer.from_pretrained(
        args.model, model_max_length=262144, padding_side='right', use_fast=False)
    data_args = argparse.Namespace(
        video_min_frames=4, video_max_frames=max_frames,
        base_interval=1 / args.fps, min_pixels=3136, max_pixels=pixel_budget,
        video_min_frame_pixels=3136, video_max_frame_pixels=pixel_budget)
    dataset = runtime.build_dataset(data_args, tokenizer, processor)
    if args.resolution:
        inputs = prepare_resized_inputs(dataset, reader, max_frames, duration,
                                         source_fps, args.resolution, prompt)
        inputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    else:
        inputs = runtime.prepare_inputs(dataset, str(args.video.resolve()), prompt, False, torch.device('cpu'))
    grid = inputs['video_grid_thw'][0]
    patch_size = dataset.data_args.video_processor.patch_size
    effective_resolution = [int(grid[2]) * patch_size, int(grid[1]) * patch_size]
    if args.resolution and effective_resolution != args.resolution:
        raise RuntimeError(f'Processor changed requested resolution to {effective_resolution}')
    input_length = int(inputs['input_ids'].shape[1])
    print(f'Effective model resolution: {effective_resolution}; input tokens: {input_length}; tensors: '
          f'{ {k: list(v.shape) for k, v in inputs.items()} }', flush=True)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')
    config = {
        'model': args.model, 'video': str(args.video.resolve()),
        'output': str(args.output.resolve()), 'frame_count': count,
        'source_fps': source_fps, 'duration_seconds': duration,
        'sampling_fps': args.fps, 'max_frames': max_frames,
        'video_grid_thw': inputs['video_grid_thw'].tolist(),
        'source_resolution': [source_width, source_height],
        'requested_resolution': args.resolution, 'effective_resolution': effective_resolution,
        'max_pixels': pixel_budget, 'input_tokens': input_length,
        'max_new_tokens': args.max_new_tokens, 'use_audio': False,
        'mlp_chunk_tokens': args.mlp_chunk_tokens,
        'gpu_weight_memory_gib': args.gpu_weight_memory,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'attention': args.attn_implementation, 'seed': args.seed,
        'versions': {p: importlib.metadata.version(p) for p in
                     ['torch', 'transformers', 'accelerate', 'torchcodec', 'liger-kernel']},
    }
    write_json(run_dir / 'config.json', config)
    if args.prepare_only:
        print('Preprocessing complete; no model weights loaded or predictions generated.', flush=True)
        return

    model_class = runtime.Qwen3VLForConditionalGeneration
    # Vision positional weights are indexed directly, so keep that encoder intact.
    model_class._no_split_modules = list(dict.fromkeys(
        model_class._no_split_modules + ['Qwen3VLVisionModel', 'WhisperEncoder']))
    print('Loading one BF16 Pro-32B model across both GPUs...', flush=True)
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
    context_limit = model.config.text_config.max_position_embeddings
    if input_length + args.max_new_tokens > context_limit:
        raise RuntimeError(f'Input plus output exceeds model context ({context_limit})')
    print(f'Model placement: {model.hf_device_map}', flush=True)
    config['model_placement'] = model.hf_device_map
    write_json(run_dir / 'config.json', config)
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    print('Generating the whole-video timeline...', flush=True)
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
    (run_dir / 'raw_response.txt').write_text(answer + '\n', encoding='utf-8')
    # Preserve the model's answer verbatim; do not score or rewrite its predictions.
    write_json(args.output, {'answer': answer})
    config.update(output_tokens=len(answer_ids), elapsed_seconds=time.perf_counter() - started,
                  reached_token_limit=len(answer_ids) >= args.max_new_tokens,
                  peak_gpu_memory_gib={str(i): torch.cuda.max_memory_allocated(i) / 2**30
                                       for i in range(2)})
    write_json(run_dir / 'config.json', config)
    print(f'Saved {args.output} ({len(answer_ids)} generated tokens; '
          f'{config["elapsed_seconds"]:.1f}s elapsed)', flush=True)


if __name__ == '__main__':
    main()
