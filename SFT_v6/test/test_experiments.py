from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from SFT_v6.event_dataset import EventDataset
from SFT_v6.event_heads import EventHeads
from SFT_v6.event_loss import event_loss
from SFT_v6.experiment_config import EXPERIMENTS, resolve
from SFT_v6.joint_data import interval
from SFT_v6.prompt_loader import load_prompt
from SFT_v6.sampler import SamplingConfig
from SFT_v6.test.tiny import setup
from SFT_v6.train import optimization, train_epoch
from SFT_v6.windows import WindowConfig


class Experiments(TestCase):
    def test_capped_rare_direction_is_balanced(self):
        from collections import Counter
        from random import Random
        from SFT_v6.sampler import _anchor_order
        from SFT_v6.targets import EventInstance
        sizes = {'handover_l_r':11, 'handover_r_l':4, 'drop ring':49}
        events = [EventInstance(i+1,c,1,3,('left','right')) for c,n in sizes.items() for i in range(n)]
        cfg = SamplingConfig(balance_handover=True)
        plan = list(_anchor_order({'demo':events}, 650, cfg, Random(0)))
        counts = Counter(e.label for _,e,_ in plan)
        self.assertEqual(counts['handover_l_r'],64)
        self.assertEqual(counts['handover_r_l'],64)
        self.assertEqual(len(plan),650)
        self.assertLess(max(view for _,_,view in plan),16)

    def test_presets_and_controls(self):
        configs = {k:resolve(experiment=k, max_updates=32) for k in load_prompt(EXPERIMENTS)}
        self.assertEqual(configs['E01']['initialization'], 'base')
        self.assertTrue(all(v['training']['max_updates'] == 32 for v in configs.values()))
        self.assertEqual([(configs[k]['window']['window_seconds'], configs[k]['window']['visual_fps'])
                          for k in ('E00','E02a','E02b','E02c')], [(4,24),(2,24),(4,60),(2,60)])
        self.assertEqual(configs['E02d']['window']['prediction_stride'], .25)
        self.assertTrue(configs['E03a']['legacy'])
        self.assertEqual(configs['E03a']['sampling']['strategy'], 'instance')
        self.assertTrue(configs['E03b']['independent_handover'])
        self.assertFalse(configs['E03c']['independent_handover'])
        self.assertFalse(configs['E03d']['localization']['continuation'])
        self.assertTrue(configs['E03e']['localization']['continuation'])
        self.assertTrue(configs['E06']['stage']['global_summary'])
        self.assertTrue(configs['E07r']['refinement']['enabled'])
        self.assertFalse(configs['E07']['refinement']['enabled'])
        self.assertEqual(resolve()['stage']['mode'], 'none')
        for options in (dict(experiment='typo'), dict(max_updates=0)):
            with self.assertRaises(ValueError):
                resolve(**options)

    def test_full_targets_and_loss_switches(self):
        cfg = resolve(experiment='E03c')
        rec = dict(id='demo', split='train', target=dict(
            left=dict(events=[interval('drop ring', 1, 360)]), right=dict(events=[])))
        ds = EventDataset([rec], 'grid', times_by_id={'demo':np.arange(361)/60},
                          localization=cfg['localization'])
        item = ds[2]
        t, q = item['targets'], item['inputs']['queries']
        self.assertGreater(t['seconds_since_event_start'].max(), 2.)
        self.assertFalse(t['event_start_in_visual_window'].any())
        out = EventHeads(8)(torch.randn(len(q['frame_ids']), 3, 8))
        losses = event_loss(out, t, q, localization=cfg['localization'])
        self.assertGreater(losses['distance'].item(), 0)
        for k in ('temporal_iou','continuation','boundary'):
            self.assertEqual(losses[k].item(), 0.)
        losses['total'].backward()

    def test_update_limit_and_legacy_instance_sampling(self):
        for name in ('E03a', 'E03c'):
            cfg = resolve(experiment=name, max_updates=1)
            m, reader, _ = setup(cfg['legacy'])
            cfg['accumulation'] = 1
            record = dict(id='test', split='train', video=__file__, target=dict(
                left=dict(events=[interval('drop ring', 1, 6)]), right=dict(events=[])))
            ds = EventDataset([record], 'train', WindowConfig(1, 4, 1, .25),
                              times_by_id={'test': np.arange(25)/8}, legacy=cfg['legacy'],
                              sampling=SamplingConfig(**cfg['sampling']), localization=cfg['localization'])
            self.assertEqual(sum(s.sample_type == 'positive' for s in ds.samples), 1)
            opt, scheduler = optimization(m, cfg, 1)
            with patch('SFT_v6.train.open_video', return_value=reader):
                self.assertEqual(train_epoch(m, ds, cfg, opt, scheduler, 0, 0), 1)
                self.assertEqual(train_epoch(m, ds, cfg, opt, scheduler, 1, 1), 1)
            self.assertEqual(len(ds), 3)
            self.assertEqual(scheduler.last_epoch, 1)

    def test_e03a_legacy_archive_uses_the_same_grid_as_e03b(self):
        from SFT_v6.prediction_io import LEGACY_SHAPES, Predictions
        cfg = resolve(experiment='E03a')
        times = {'test': np.arange(301)/59.94}
        ds = EventDataset([dict(id='test')], 'inference', times_by_id=times, legacy=True,
                          sampling=SamplingConfig(**cfg['sampling']))
        dedicated = EventDataset([dict(id='test')], 'inference', times_by_id=times)
        self.assertEqual(ds.samples, dedicated.samples)
        frames = np.array([q for s in ds.samples for q in s.window.query_frames])
        arrays = {k: np.zeros((len(frames),*shape),'f') for k,shape in LEGACY_SHAPES.items()}
        raw = Predictions.from_dataset(ds, dict(arrays,query_frames=frames))
        raw.validate()
        self.assertEqual(raw.metadata['sampling_strategy'], 'instance')
