"""Build visual tokens for joint source-frame queries and legacy inference."""
import math
import json
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader
from transformers import AutoTokenizer, AutoVideoProcessor

from prompt_loader import legacy_defaults
from timeline import HERE, ROOT, TRACKS, read_json, validate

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
        self.prompt = (HERE / 'timeline_prompt.txt').read_text() if prompt is None else prompt
        if '"none"' in self.prompt or "'none'" in self.prompt:
            raise ValueError("Timeline prompt uses the legacy 'none' label; use 'unknown'")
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

    def encode(self, video, target=None, decode=True, reserve=0):
        reader = self.open_video(video)
        return self.encode_frames(reader, 0, len(reader), target=target, decode=decode, reserve=reserve)

    def encode_frames(self, reader, start, stop, *, target=None, decode=True, reserve=0, sampled_ids=False, question=None,
                      global_ids=False, frame_prompts=None):
        """Encode [start, stop) with global frame IDs for joint training and inference."""
        if sampled_ids and target is not None:
            raise ValueError('Training annotations use source frame IDs')
        if not 0 <= start < stop <= len(reader):
            raise ValueError(f'Invalid source frame range [{start}, {stop})')
        width, height = self.resolution
        frames = stop - start
        source_fps = float(reader.get_avg_fps())
        origin = float(reader.get_frame_timestamp(start)[0])
        duration = float(reader.get_frame_timestamp(stop - 1)[1]) - origin
        sampled = min(frames, max(min(2, frames), round(duration * self.fps)))
        indices = np.linspace(start, stop - 1, sampled, dtype=np.int64)
        source_ids = indices + 1
        frame_ids = np.arange(1, sampled + 1) if sampled_ids else source_ids - start
        if global_ids:
            frame_ids = source_ids
        times = reader.get_frame_timestamp(indices)[:, 0] - origin
        temporal = self.processor.temporal_patch_size
        pad = (-sampled) % temporal
        indices = np.pad(indices, (0, pad), mode='edge')
        frame_ids = np.pad(frame_ids, (0, pad), mode='edge')
        times = np.pad(times, (0, pad), mode='edge')
        grid_h = height // self.processor.patch_size
        grid_w = width // self.processor.patch_size
        block_size = grid_h * grid_w // self.processor.merge_size**2
        vision = '<|vision_start|>' + '<|video_pad|>' * block_size + '<|vision_end|>'
        if frame_prompts is None:
            frame_prompts = legacy_defaults()
        video_frame_prompt = frame_prompts['video_frame_prompt']
        blocks = []
        for i in range(0, len(indices), temporal):
            ids = ','.join(str(n) for n in frame_ids[i:i+temporal])
            prefix = '' if global_ids else f'<{times[i:i+temporal].mean():.2f} seconds> '
            blocks.append(f'{prefix}{video_frame_prompt.format(ids=ids)} {vision}')
        prompt = self.prompt.replace('{frames}', str(sampled if sampled_ids else frames))
        message = ''.join(blocks) + '\n' + (prompt if question is None else question)
        if question is None and not sampled_ids and (start or stop != len(reader)):
            message += '\nThis is a clip from a longer recording. Use only this clip and its local frame numbers.'
        chat = [{'role': 'system', 'content': frame_prompts['system_prompt']},
                {'role': 'user', 'content': message}]
        prefix = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True)
        grid_t = len(blocks)
        if prefix.count(self.tokenizer.convert_tokens_to_ids('<|video_pad|>')) != grid_t * block_size:
            raise ValueError('Visual placeholders do not match video grid')
        answer = []
        if target is not None:
            validate(target, frames)
            # Keep the decoder's field order.
            target = {
                hand: [{key: row[key] for key in ('frame_number', 'stage', 'events')}
                       for row in target[hand]]
                for hand in TRACKS
            }
            compact = json.dumps(target, ensure_ascii=False, separators=(',', ':'))
            answer = self.tokenizer.encode(compact, add_special_tokens=False)
            if self.tokenizer.decode(answer, clean_up_tokenization_spaces=False) != compact:
                raise ValueError('Target failed tokenizer round trip')
            answer.append(self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        if len(prefix) + max(reserve, len(answer)) > self.limit:
            raise ValueError(f'Frames [{start}, {stop}): {len(prefix)} input + {max(reserve,len(answer))} output '
                             f'tokens exceeds context {self.limit}')
        inputs = {'input_ids': torch.tensor([prefix + answer]),
                  'video_grid_thw': torch.tensor([[grid_t, grid_h, grid_w]])}
        # This is one unpadded recording. Explicit masking prevents the upstream
        # text model from interpreting repeated visual RoPE positions as packed examples.
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        if target is not None:
            inputs['labels'] = torch.tensor([[-100] * len(prefix) + answer])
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
                       supervised_tokens=len(answer), total_tokens=len(prefix)+len(answer))
        if sampled_ids:
            details['sampled_source_frames'] = source_ids.tolist()
        if target is not None:
            details['intervals'] = {hand: len(target[hand]) for hand in TRACKS}
        return inputs, details
