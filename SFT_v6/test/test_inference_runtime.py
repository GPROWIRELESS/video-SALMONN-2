from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from SFT_v6 import checkpoint
from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.prediction_io import Predictions
from SFT_v6.inference_runtime import load_model, predict_record, stage_for_record
from SFT_v6.prompt_loader import load_prompt, prompt_hash, save_prompt
from SFT_v6.stage_context import digest
from SFT_v6.test.test_stage_context import example
from SFT_v6.test.tiny import setup
from SFT_v6.timeline import HERE, write_json


class RuntimeTests(TestCase):
    def test_load_without_stage_or_training_dependencies(self):
        m, _, _ = setup()
        opt = torch.optim.AdamW(m.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(prompt_sha256=prompt_hash(load_prompt(HERE/'prompts/v6_32b/event.yaml')),
                       rank=2, alpha=4, model='tiny', init_adapter='does-not-exist',
                       stage=dict(mode='predicted', numeric=True))
            write_json(root/'config.json', cfg)
            save_prompt(root/'prompt.yaml', load_prompt(HERE/'prompts/v6_32b/event.yaml'))
            path = checkpoint.save(root/'checkpoints', m, opt, sched, 2, 8, [])
            for name in ('rng_state.pt', 'optimizer.pt', 'scheduler.pt', 'training_state.json'):
                (path/name).unlink()
            with patch('SFT_v6.inference_runtime.build', return_value=m) as build:
                model, cfg, provenance = load_model(path, torch.device('cpu'))
                self.assertFalse(model.training)
                self.assertIsNone(cfg['init_adapter'])
                self.assertFalse(cfg['gradient_checkpointing'])
                self.assertTrue(build.call_args.kwargs['resume'])
                self.assertIn('context_encoder.pt', provenance['weights_sha256'])
                original = (root/'prompt.yaml').read_text()
                (root/'prompt.yaml').write_text('# same prompt\n'+original)
                load_model(path, torch.device('cpu'))
                (root/'prompt.yaml').write_text('prompt: other\n')
                with self.assertRaisesRegex(ValueError, 'prompt'):
                    load_model(path, torch.device('cpu'))
                (root/'prompt.yaml').write_text(original)
                write_json(root/'config.json', dict(cfg, alpha=8))
                with self.assertRaisesRegex(ValueError, 'disagree'):
                    load_model(path, torch.device('cpu'))

    def test_stage_must_match_video_and_p3(self):
        ctx = example()
        ctx.metadata['video_sha256'] = digest(__file__)
        cfg = dict(stage=dict(mode='predicted'), stage_files={'training':dict(fps=12)})
        rec = dict(id='demo', video=__file__)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            ctx.save(path/'demo')
            write_json(path/'index.json', dict(demo=digest(path/'demo/metadata.json')))
            write_json(path/'metadata.json', dict(ctx.metadata, schema=1, index_sha256=digest(path/'index.json')))
            self.assertEqual(stage_for_record(rec,cfg,[path]).metadata, ctx.metadata)
            for changed in (dict(video=path/'index.json'), dict(split='train')):
                with self.assertRaises(ValueError):
                    stage_for_record(rec | changed, cfg, [path])
            for caches in ([], [path,path]):
                with self.assertRaises(ValueError):
                    stage_for_record(rec, cfg, caches)
            cfg['stage_files']['training']['fps'] = 8
            with self.assertRaisesRegex(ValueError, 'FPS'):
                stage_for_record(rec, cfg, [path])

    def test_stage_inputs_deterministic(self):
        m, reader, _ = setup()
        m.eval()
        ctx = example()
        rec = dict(id='demo',video=__file__)
        cfg = dict(stage=dict(mode='predicted', dropout=1., jitter=10., caches=[]),
                   window=dict(visual_fps=4), independent_handover=False, legacy=False,
                   resolution=[64,64], visual_context=None)
        with (patch('SFT_v6.inference_runtime.open_video',return_value=reader),
              patch('SFT_v6.inference_runtime.video_times',return_value=ctx.times),
              patch('SFT_v6.inference_runtime.stage_for_record',return_value=ctx),
              patch.object(m, 'forward', wraps=m.forward) as forward):
            raw = predict_record(m,cfg,{},rec)
            self.assertIn('reach ring',forward.call_args.args[3])
            self.assertIsNotNone(forward.call_args.args[4])
            other = predict_record(m,cfg,{},rec)
            np.testing.assert_array_equal(raw.arrays['probabilities'], other.arrays['probabilities'])
            self.assertEqual(raw.metadata['stage_timeline'], ctx.timeline)
            raw.arrays['probabilities'].fill(0.)
            raw.arrays['probabilities'][:, 0, 0] = 1.
            cfg = load_config()
            cfg['linking']['enabled'] = False
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'raw'
                raw.save(path)
                row, = decode(Predictions.load(path), cfg)[0]['left']
                self.assertTrue(row['crosses_stage_transition'])
                self.assertAlmostEqual(row['stage_midpoint_confidence']['all'], 5/6)
