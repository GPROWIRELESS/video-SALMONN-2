"""Build visual tokens for joint source-frame queries."""
import math
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader
from transformers import AutoTokenizer, AutoVideoProcessor

from .timeline import ROOT, read_json


def sample_window(reader, start, stop, fps, temporal):
    """Return V5's zero-based source indices, unpadded count and elapsed time."""
    if not 0 <= start < stop <= len(reader):
        raise ValueError(f'Invalid source frame range [{start}, {stop})')
    frames = stop - start
    origin = float(reader.get_frame_timestamp(start)[0])
    duration = float(reader.get_frame_timestamp(stop - 1)[1]) - origin
    sampled = min(frames, max(min(2, frames), round(duration * fps)))
    indices = np.linspace(start, stop - 1, sampled, dtype=np.int64)
    return np.pad(indices, (0, (-sampled) % temporal), mode='edge'), sampled, duration


def resolve_model(model):
    if model in ('8B', '32B'):
        cache = ROOT / 'model' / f'models--tsinghua-ee--video-SALMONN-2-Pro-{model}'
        model = cache / 'snapshots' / (cache / 'refs/main').read_text().strip()
    path = Path(model).resolve()
    if not (path / 'config.json').is_file():
        raise ValueError(f'Expected a local SALMONN Pro snapshot: {path}')
    return str(path)


class VideoInput:
    def __init__(self, model, fps=4.0, resolution=(256, 192), prompt=None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Sampling FPS must be positive')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('A rendered joint frame prompt is required')
        self.prompt = prompt
        self.model = resolve_model(model)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model, use_fast=False)
        self.processor = AutoVideoProcessor.from_pretrained(self.model)
        self.limit = read_json(Path(self.model) / 'config.json')['text_config']['max_position_embeddings']
        factor = self.processor.patch_size * self.processor.merge_size
        if len(resolution) != 2 or any(n <= 0 or n % factor for n in resolution):
            raise ValueError(f'Width and height must be positive multiples of {factor}')
        self.resolution = list(resolution)
        self.fps = fps

    def settings(self):
        return dict(model=self.model, fps=self.fps, resolution=self.resolution, prompt=self.prompt,
                    include_unknown=True)

    def open_video(self, video):
        width, height = self.resolution
        return VideoReader(str(video), width=width, height=height, num_threads=2)

    def encode_frames(self, reader, start, stop, *, frame_prompts, decode=True, reserve=0):
        """Encode [start, stop) with global frame IDs for joint training and inference."""
        width, height = self.resolution
        frames = stop - start
        temporal = self.processor.temporal_patch_size
        indices, sampled, duration = sample_window(reader, start, stop, self.fps, temporal)
        source_fps = float(reader.get_avg_fps())
        frame_ids = indices + 1
        grid_h = height // self.processor.patch_size
        grid_w = width // self.processor.patch_size
        block_size = grid_h * grid_w // self.processor.merge_size**2
        vision = '<|vision_start|>' + '<|video_pad|>' * block_size + '<|vision_end|>'
        video_frame_prompt = frame_prompts['video_frame_prompt']
        blocks = []
        for i in range(0, len(indices), temporal):
            ids = ','.join(str(n) for n in frame_ids[i:i+temporal])
            blocks.append(f'{video_frame_prompt.format(ids=ids)} {vision}')
        message = ''.join(blocks) + '\n' + self.prompt
        chat = [{'role': 'system', 'content': frame_prompts['system_prompt']},
                {'role': 'user', 'content': message}]
        prefix = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True)
        grid_t = len(blocks)
        if prefix.count(self.tokenizer.convert_tokens_to_ids('<|video_pad|>')) != grid_t * block_size:
            raise ValueError('Visual placeholders do not match video grid')
        if len(prefix) + reserve > self.limit:
            raise ValueError(f'Frames [{start}, {stop}): {len(prefix)} input + {reserve} query '
                             f'tokens exceeds context {self.limit}')
        inputs = {'input_ids': torch.tensor([prefix]),
                  'video_grid_thw': torch.tensor([[grid_t, grid_h, grid_w]])}
        # This is one unpadded recording. Explicit masking prevents the upstream
        # text model from interpreting repeated visual RoPE positions as packed examples.
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        if decode:
            chunks = []
            chunk_size = temporal * 16
            for i in range(0, len(indices), chunk_size):
                selection = indices[i:i+chunk_size]
                video_chunk = reader.get_batch(selection.tolist()).asnumpy().transpose(0, 3, 1, 2)
                batch = self.processor(videos=video_chunk, do_resize=False, do_sample_frames=False,
                                       return_tensors='pt')
                expected = [len(selection) // temporal, grid_h, grid_w]
                if batch.video_grid_thw.tolist() != [expected]:
                    raise ValueError(f'Processor changed the expected grid {expected}')
                chunks.append(batch.pixel_values_videos.to(torch.bfloat16))
            inputs['pixel_values_videos'] = torch.cat(chunks)
        details = dict(frames=frames, source_fps=source_fps, duration_seconds=duration,
                       sampled_frames=sampled, effective_fps=sampled/duration,
                       input_tokens=len(prefix), visual_tokens=grid_t*block_size,
                       supervised_tokens=0, total_tokens=len(prefix))
        return inputs, details
