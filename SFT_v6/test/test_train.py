from unittest import TestCase
from unittest.mock import patch

import torch

from SFT_v6.test.tiny import setup
from SFT_v6.timeline import HERE
from SFT_v6.train import configuration, load_contexts, optimization, sample_indices, train_epoch


class TrainTest(TestCase):
    def test_config_and_source_guard(self):
        cfg = configuration(HERE/'configs/p3_smoke.yaml', base=True)
        self.assertEqual(cfg['fixed_windows'], 8)
        self.assertIsNone(cfg['init_adapter'])
        with self.assertRaises(ValueError):
            load_contexts([dict(id='missing')], dict(mode='predicted', caches=[]))

    def test_tail(self):
        per_rank = [sample_indices(11, rank, 3, 0) for rank in range(3)]
        self.assertEqual([len(x) for x in per_rank], [4, 4, 4])
        self.assertEqual(set(sum(per_rank, [])), set(range(11)))

    def test_step_and_partial_accumulation(self):
        m, reader, ds = setup()
        cfg = configuration(HERE/'configs/p3_smoke.yaml', base=True)
        cfg['accumulation'] = 2
        ds.videos['test'] = __file__
        opt, scheduler = optimization(m, cfg, 2)
        before = m.heads.direction.weight.detach().clone()
        logs = []
        with patch('SFT_v6.train.open_video', return_value=reader):
            step = train_epoch(m, ds, cfg, opt, scheduler, 0, 0, log=lambda i, d: logs.append(d))
        self.assertEqual(step, 2)
        self.assertEqual(len(logs), 2)
        self.assertFalse(torch.equal(before, m.heads.direction.weight))

    def test_fixed_run_with_real_video_and_tiny_weights(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from SFT_v6.joint_data import OUTPUT
        from SFT_v6.test.tiny import backbone
        from SFT_v6.timeline import read_json
        from SFT_v6.train import run
        manifest = OUTPUT/'manifest.json'
        if not manifest.exists() or not Path(read_json(manifest)['recordings'][0]['video']).exists():
            self.skipTest('Requires training video')
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp)/'config.yaml'
            cfg.write_text('fixed_windows: 8\nresolution: [64, 64]\nwindow: {visual_fps: 4}\n')
            args = Namespace(config=cfg, base=True, init_adapter=None, recording=None, prompt=None,
                             manifest=manifest, epochs=1, out=Path(tmp)/'run', resume=False)
            with patch('SFT_v6.train.load_backbone', return_value=backbone()):
                run(args, torch.device('cpu'))
                args.resume = True
                run(args, torch.device('cpu'))
            self.assertTrue((args.out/'checkpoints/epoch-1/adapter_model.safetensors').is_file())
            self.assertEqual(len((args.out/'training.log').read_text().splitlines()), 2)
            self.assertIn('continuation', read_json(args.out/'normalization-1.json'))
            for i in (0, 1):
                metrics = read_json(args.out/f'fixed-{i}.json')
                self.assertIn('positive_probability', metrics)
                self.assertIn('continuation_accuracy', metrics)

    def test_mining_config_guard(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'mine.yaml'
            sampling = 'sampling: {hard_negative_fraction: 0.30, hard_negative_manifest: x}\n'
            for invalid in ('legacy: true', 'fixed_windows: 8'):
                path.write_text(sampling+invalid)
                with self.assertRaisesRegex(ValueError, 'regular Event'):
                    configuration(path, base=True)
            path.write_text(sampling)
            self.assertEqual(configuration(path, base=True)['sampling']['hard_negative_fraction'], .3)
