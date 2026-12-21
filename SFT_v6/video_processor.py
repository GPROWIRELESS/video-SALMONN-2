"""Turn exact P2 frame pairs into SALMONN visual blocks and query positions."""
from pathlib import Path

import torch

from .event_dataset import read_frames
from .joint_data import EVENTS
from .legacy_event import legacy_prompt
from .timeline import read_json
from .visual_cache import identity


class VideoProcessor:
    def __init__(self, base, resolution, prompt, legacy=False):
        import decord
        import transformers
        from transformers import AutoTokenizer, AutoVideoProcessor
        self.tokenizer = AutoTokenizer.from_pretrained(base, use_fast=False, local_files_only=True)
        self.processor = AutoVideoProcessor.from_pretrained(base, local_files_only=True)
        p = self.processor
        self.limit = read_json(Path(base)/'config.json')['text_config']['max_position_embeddings']
        w, h = resolution
        if p.temporal_patch_size != 2 or any(n <= 0 or n % (p.patch_size*p.merge_size) for n in (w, h)):
            raise ValueError('Expected two-frame patches and spatially aligned resolution')
        self.grid = [h//p.patch_size, w//p.patch_size]
        self.block = self.grid[0]*self.grid[1]//p.merge_size**2
        self.version = [1, resolution, p.to_dict(), transformers.__version__, torch.__version__,
                        decord.__version__, [identity(f) for f in sorted(Path(base).glob('*.safetensors'))],
                        identity(Path(base)/'config.json')]
        self.legacy, self.prompt, self.choices = legacy, prompt, None
        if legacy:
            self.system = prompt['system_prompt']
            self.task, self.readouts = legacy_prompt(prompt)
            choices = [self.encode(prompt['event_choices'][k]) for k in ('inactive', 'active')]
            if any(len(ids) != 1 for ids in choices) or choices[0] == choices[1]:
                raise ValueError('Legacy N/Y require distinct one-token answers')
            self.choices = [ids[0] for ids in choices]
        else:
            if tuple(prompt['events']) != EVENTS or len(prompt['readouts']) != 3:
                raise ValueError('Expected canonical Event labels and three readouts')
            self.system, self.readouts = prompt['system'], prompt['readouts']
            self.task = prompt['task']+'\n'+'\n'.join(f"{k}: {v}" for k, v in prompt['events'].items())

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def pixels(self, reader, view):
        ids = view['frame_ids']
        chunks = []
        for i in range(0, len(ids), 32):
            group = ids[i:i+32]
            frames = read_frames(reader, group).transpose(0, 3, 1, 2)
            batch = self.processor(videos=frames, do_resize=False, do_sample_frames=False, return_tensors='pt')
            if batch.video_grid_thw.tolist() != [[len(group)//2, *self.grid]]:
                raise ValueError('Processor changed the P2 frame grid')
            chunks.append(batch.pixel_values_videos)
        return torch.cat(chunks)

    def inputs(self, views, queries, stage_text):
        vision = '<|vision_start|>' + '<|video_pad|>'*self.block + '<|vision_end|>'
        blocks, grids = [], []
        for name, view in views.items():
            ids = view['frame_ids']
            if not len(ids) or len(ids) % 2:
                raise ValueError('Each view must be pair-padded separately')
            grids.append([len(ids)//2, *self.grid])
            for i in range(0, len(ids), 2):
                pair = ','.join(map(str, ids[i:i+2]))
                label = (self.prompt['video_frame_prompt'].format(ids=pair) if self.legacy else
                         f"\n{name} {view['timestamps'][i]:.3f}s frames {pair}")
                blocks.append(label+' '+vision)
        text = ''.join(blocks)+'\n'+self.task
        if stage_text:
            text += '\n'+stage_text
        chat = [dict(role='system', content=self.system), dict(role='user', content=text)]
        tokens = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True)
        if tokens.count(self.tokenizer.convert_tokens_to_ids('<|video_pad|>')) != len(blocks)*self.block:
            raise ValueError('Video placeholder count mismatch')
        positions = []
        for frame, t in zip(queries['frame_ids'], queries['timestamps']):
            line = (self.prompt['frame_prompt'].format(frame=frame) if self.legacy else
                    f'Source frame {frame} at {t:.3f}s:')
            tokens.extend(self.encode('\n'+line))
            for readout in self.readouts:
                tokens.extend(self.encode('\n'+readout))
                positions.append(len(tokens)-1)
        if len(tokens) > self.limit:
            raise ValueError(f'Window exceeds context length: {len(tokens)} > {self.limit}')
        ids = torch.tensor([tokens])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    video_grid_thw=torch.tensor(grids)), positions
