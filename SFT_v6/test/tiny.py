"""CPU-only test fixture using the repository model class, never pretrained weights."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from unittest.mock import Mock

from SFT_v6.event_dataset import EventDataset
from SFT_v6.event_model import EventModel
from SFT_v6.joint_data import interval
from SFT_v6.model_runtime import attach_lora, model_class, resolve_model
from SFT_v6.prompt_loader import load_prompt
from SFT_v6.timeline import HERE, read_json
from SFT_v6.video_processor import VideoProcessor
from SFT_v6.windows import WindowConfig


@lru_cache()
def processor(legacy=False):
    prompt = load_prompt(HERE/'prompts'/('v5_32b' if legacy else 'v6_32b')/'event.yaml')
    return VideoProcessor(resolve_model('32B'), [64, 64], prompt, legacy)


def backbone():
    cls = model_class()
    cfg = read_json(Path(resolve_model('32B'))/'config.json')
    cfg['text_config'].update(hidden_size=32, intermediate_size=64, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=16, num_hidden_layers=2,
                              dtype='float32', rope_scaling=dict(mrope_section=[4, 2, 2],
                                                                 mrope_interleaved=True, rope_type='default'))
    cfg['vision_config'].update(depth=1, deepstack_visual_indexes=[0], hidden_size=32, num_heads=2,
                                intermediate_size=64, out_hidden_size=32, dtype='float32')
    cfg['audio_config'].update(encoder_layers=1, encoder_attention_heads=2, d_model=32,
                               encoder_ffn_dim=64, dtype='float32')
    cfg['audio_config']['qformer_config'].update(hidden_size=32, num_attention_heads=2,
                                                 intermediate_size=64, encoder_width=32, num_hidden_layers=1)
    config = cls.config_class(**cfg)
    config._attn_implementation = 'sdpa'
    base = cls(config)
    return attach_lora(base, 2, 4, True)


def setup(legacy=False):
    video = np.random.default_rng(5).integers(0, 255, (24, 64, 64, 3), dtype=np.uint8)
    reader = Mock()
    reader.__len__ = Mock(return_value=len(video))
    reader.get_batch.side_effect = lambda ids: Mock(asnumpy=lambda: video[ids])
    record = dict(id='test', split='train', target=dict(left=dict(events=[interval('drop ring', 1, 6)]),
                                                       right=dict(events=[])))
    ds = EventDataset([record], 'grid', WindowConfig(1, 4, 1, .25), times_by_id={'test': np.arange(25)/8},
                      legacy=legacy, visual_context=None if legacy else {'global': dict(enabled=True, max_frames=3)})
    return EventModel(backbone(), processor(legacy)), reader, ds
