"""Offline checks for the native Qwen4 runtime. No external weights or video required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from ..joint_windows import Settings, Window
from ..timeline import write_json


class Qwen4Tests(unittest.TestCase):
    def test_reject_other_backbones_and_quantized_snapshots(self):
        from ..backbones.qwen4 import resolve_checkpoint
        from ..model_runtime import load_runtime

        with self.assertRaises(ValueError):
            load_runtime('salmonn', '32B')
        with TemporaryDirectory() as directory:
            for config in [dict(model_type='qwen3_vl'), dict(model_type='qwen4_moe'),
                           dict(model_type='qwen4_moe', vision_config={'depth': 1},
                                quantization_config={'quant_method': 'fp8'})]:
                write_json(Path(directory) / 'config.json', config)
                with self.assertRaises(ValueError):
                    resolve_checkpoint(directory)

    def test_sampling_and_modality_mask(self):
        from ..backbones.qwen4 import encode_video

        reader = Mock()
        reader.__len__ = lambda _: 600
        reader.get_avg_fps.return_value = 30.
        reader.get_frame_timestamp.side_effect = lambda i: (i / 30, (i + 1) / 30)
        reader.get_batch.return_value.asnumpy.return_value = np.zeros((120, 192, 256, 3), dtype=np.uint8)
        processor = Mock(video_token_id=99, video_processor=SimpleNamespace(
            temporal_patch_size=2, patch_size=16, merge_size=2))
        ids = torch.tensor([[1] + [99] * 2880 + [3]])
        processor.return_value = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      mm_token_type_ids=2 * (ids == 99), video_grid_thw=torch.tensor([[60, 12, 16]]),
                                      pixel_values_videos=torch.empty(11520, 1))
        window = Window(60, 510, (65,))
        settings = Settings(task_mode='stage', window_seconds=15)
        _, details = encode_video(processor, reader, window, settings, 8, (256, 192))
        self.assertEqual(details['source_frame_range'], [61, 510])
        self.assertEqual(details['sampled_frames'], 120)
        args = processor.call_args.kwargs
        self.assertFalse(args['do_sample_frames'])
        self.assertFalse(args['do_resize'])
        self.assertEqual(args['video_metadata'][0]['frames_indices'], np.linspace(60, 509, 120, dtype=int).tolist())
        processor.return_value['mm_token_type_ids'].zero_()
        with self.assertRaisesRegex(ValueError, 'placeholders'):
            encode_video(processor, reader, window, settings, 8, (256, 192))

    def test_ple_layer_has_its_own_gpu(self):
        from ..backbones.qwen4 import device_map

        text = dict(num_hidden_layers=40, ple_layer_ids=[2])
        mapping = device_map(text, 4)
        self.assertEqual(mapping['model.visual'], 0)
        self.assertEqual(mapping['lm_head'], 3)
        devices = [mapping[f'model.language_model.layers.{i}'] for i in range(40)]
        self.assertEqual(devices, [0, 1] + [2] * 19 + [3] * 19)
        self.assertEqual(device_map(text, 2), 'auto')

    def test_requires_video_and_finite_logits(self):
        from ..runtime import check_forward

        runtime = Mock()
        runtime.model.config.text_config = SimpleNamespace(hidden_size=8, vocab_size=32)
        output = runtime.forward.return_value
        output.video_outputs.pooler_output = (torch.ones(4, 8),)
        output.logits = torch.ones(1, 1, 32)
        self.assertTrue(check_forward(runtime, {}, dict(visual_tokens=4))['finite'])
        output.logits[0, 0, 1] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'Nonfinite'):
            check_forward(runtime, {}, dict(visual_tokens=4))
        output.video_outputs = None
        with self.assertRaisesRegex(RuntimeError, 'Missing'):
            check_forward(runtime, {}, dict(visual_tokens=4))
