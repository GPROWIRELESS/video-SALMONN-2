"""Official Qwen4 video processor, multimodal position encoding and BF16 forward."""
from dataclasses import dataclass
import hashlib
from itertools import pairwise
import math
from pathlib import Path

import torch

from ..timeline import read_json
from ..timeline_data import sample_window


MODEL_ID = 'Qwen/Qwen4-35B-A3B'
REVISION = 'c93e56b88723044caa5fb44d752795e41f7a0cc8'
PROCESSOR_FILES = (
    'encoding_qwen4.py', 'processing_qwen4.py', 'tokenization_qwen4.py',
    'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json',
    'video_preprocessor_config.json', 'config.json', 'tiktoken.model',
)
# The official processor requires trust_remote_code. Check the pinned implementation,
# auto mappings and vocabulary before importing it, including for a local snapshot.
PROCESSOR_SHA256 = 'a6deb83682c543c1029ab272eb6bb0550d4124606488ee09e7c3b1443693f392'


def resolve_checkpoint(model):
    """Use the shared Hub cache or an explicitly staged directory on the GPU node."""
    if str(model) == MODEL_ID:
        from huggingface_hub import snapshot_download
        model = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    path = Path(model).resolve()
    if not (path / 'config.json').is_file() or (path / 'adapter_config.json').exists():
        raise ValueError(f'Expected {MODEL_ID} or its local BF16 snapshot, got {model}')
    cfg = read_json(path / 'config.json')
    if (cfg.get('model_type') != 'qwen4_moe' or not cfg.get('vision_config') or
            cfg.get('quantization_config') or cfg.get('language_model_only')):
        raise ValueError(f'Expected the native multimodal BF16 checkpoint of {MODEL_ID}')
    index = read_json(path / 'model.safetensors.index.json')
    missing = sorted(name for name in set(index['weight_map'].values()) if not (path / name).is_file())
    if missing:
        raise FileNotFoundError(f'Incomplete Qwen4 snapshot, missing {len(missing)} shards including {missing[0]}')
    return path


def load_processor(path):
    from transformers import AutoProcessor
    digest = hashlib.sha256()
    for name in PROCESSOR_FILES:
        digest.update((path / name).read_bytes())
    if digest.hexdigest() != PROCESSOR_SHA256:
        raise ValueError(f'Unexpected Qwen4 processor or config. Use {MODEL_ID} at {REVISION}')
    return AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)


def device_map(text, devices):
    """Give the decoder layer holding the 38 GiB PLE table its own L40S."""
    if devices != 4:
        return 'auto'
    # Qwen4 numbers PLE layers from one. Keep the remaining blocks contiguous
    # so a forward crosses each GPU boundary once.
    ple, = text['ple_layer_ids']
    layers = text['num_hidden_layers']
    split = ple + (layers - ple) // 2
    language = 'model.language_model'
    placement = {'model.visual': 0, f'{language}.embed_tokens': 0, f'{language}.rotary_emb': 0,
                 f'{language}.hyper_connection_mixer': 3, 'lm_head': 3}
    for gpu, (start, stop) in enumerate(pairwise((0, ple - 1, ple, split, layers))):
        placement.update({f'{language}.layers.{i}': gpu for i in range(start, stop)})
    return placement


def encode_video(processor, reader, window, settings, fps, resolution):
    """Encode one decoded RGB window without a second resize or frame sampling pass."""
    video = processor.video_processor
    factor = video.patch_size * video.merge_size
    if len(resolution) != 2 or any(n <= 0 or n % factor for n in resolution):
        raise ValueError(f'Width and height must be positive multiples of {factor}')
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Sampling FPS must be positive')
    indices, sampled, duration = sample_window(
        reader, window.first, window.stop, fps, video.temporal_patch_size)
    source_fps = float(reader.get_avg_fps())
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError('Invalid source FPS')
    frames = reader.get_batch(indices.tolist()).asnumpy()
    width, height = resolution
    if frames.shape != (len(indices), height, width, 3):
        raise ValueError(f'Unexpected RGB frame shape: {frames.shape}')

    messages = [
        {'role': 'system', 'content': settings.prompt_config['system_prompt']},
        {'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': settings.prompt}]},
    ]
    ids = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        reasoning_effort='off')
    metadata = dict(total_num_frames=len(reader), frames_indices=indices.tolist(), fps=source_fps)
    batch = processor(input_ids=ids, videos=[frames], video_metadata=[metadata],
                      do_sample_frames=False, do_resize=False, return_mm_token_type_ids=True,
                      return_tensors='pt')
    keys = ('input_ids', 'attention_mask', 'mm_token_type_ids', 'video_grid_thw', 'pixel_values_videos')
    inputs = {key: batch[key] for key in keys}
    grid = [len(indices) // video.temporal_patch_size, height // video.patch_size, width // video.patch_size]
    count = math.prod(grid) // video.merge_size**2
    mask = inputs['input_ids'] == processor.video_token_id
    if (inputs['video_grid_thw'].tolist() != [grid] or inputs['pixel_values_videos'].shape[0] != math.prod(grid)
            or mask.sum().item() != count or not torch.equal(mask, inputs['mm_token_type_ids'] == 2)):
        raise ValueError('Video pixels, visual placeholders and multimodal position IDs disagree')
    details = dict(source_fps=source_fps, source_frame_range=[window.first + 1, window.stop],
                   duration_seconds=duration, sampled_frames=sampled, padded_frames=len(indices) - sampled,
                   video_grid_thw=grid, visual_tokens=count, input_tokens=inputs['input_ids'].shape[1])
    return inputs, details


@dataclass
class Qwen4Runtime:
    model: torch.nn.Module
    processor: object
    checkpoint: Path

    @classmethod
    def load(cls, model):
        from transformers import Qwen4MoeForConditionalGeneration
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Qwen4 BF16 execution requires a BF16-capable CUDA GPU')
        path = resolve_checkpoint(model)
        processor = load_processor(path)
        placement = device_map(read_json(path / 'config.json')['text_config'], torch.cuda.device_count())
        base, info = Qwen4MoeForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map=placement,
            attn_implementation='sdpa', output_loading_info=True)
        unexpected = [key for key in info.get('unexpected_keys', ()) if not key.startswith('mtp.')]
        if unexpected or any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'Incomplete or incompatible Qwen4 checkpoint: {info}')
        if processor.video_token_id != base.config.video_token_id:
            raise ValueError('Qwen4 video token ID does not match model config')
        return cls(base.requires_grad_(False).eval(), processor, path)

    @torch.inference_mode()
    def forward(self, inputs, *, logits_to_keep=1):
        """Use Qwen4's native M-RoPE and PLE. Limit LM-head memory to the requested positions."""
        device = self.model.get_input_embeddings().weight.device
        if inputs['input_ids'].shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError('Video input exceeds the Qwen4 context length')
        batch = {k: v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                 for k, v in inputs.items()}
        return self.model(**batch, use_cache=False, logits_to_keep=logits_to_keep, return_dict=True)
