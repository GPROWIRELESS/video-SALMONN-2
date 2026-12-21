from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from SFT_v6.event_dataset import EventDataset, read_frames
from SFT_v6.joint_data import interval
from SFT_v6.sampler import SamplingConfig
from SFT_v6.test.test_stage_context import example
from SFT_v6.windows import WindowConfig


class DatasetTests(TestCase):
    def setUp(self):
        self.times = {'demo': np.arange(601)/60}
        self.record = dict(id='demo', frames=600, split='train',
                           target=dict(left=dict(events=[interval('drop ring', 1, 1),
                                                         interval('drop ring', 61, 181)]),
                                       right=dict(events=[])))

    def test_no_label_leakage(self):
        val = dict(self.record, split='val')
        altered = dict(val, target=dict(left=dict(events=[]), right=dict(events=[])))
        grid = EventDataset([val], 'validation', times_by_id=self.times)
        altered_grid = EventDataset([altered], 'validation', times_by_id=self.times)
        self.assertFalse(grid[0]['targets']['is_query_inside_event'].any())
        self.assertTrue(grid[1]['targets']['is_query_inside_event'].any())
        self.assertFalse(altered_grid[1]['targets']['is_query_inside_event'].any())
        self.assertEqual(grid.samples, altered_grid.samples)
        for source in (dict(id='demo'), dict(val, target='unreadable')):
            ds = EventDataset([source], 'inference', times_by_id=self.times)
            self.assertEqual(set(ds[0]), {'inputs', 'recording_id'})
            self.assertEqual(ds.samples, grid.samples)
            for item in ds:
                self.assertEqual(set(item['inputs']), {'visual', 'queries', 'window'})
        with self.assertRaises(ValueError):
            EventDataset([val], 'train', times_by_id=self.times)

    def test_training_normalizes_per_instance(self):
        ds = EventDataset([self.record], 'train', times_by_id=self.times,
                          sampling=SamplingConfig(budget=20, jitter=False))
        self.assertEqual(len(ds), 20)
        for event_id in (1, 2):
            total = 0.
            for item in ds:
                self.assertIn('sampling', item)
                t = item['targets']
                self.assertEqual(t['instance_id'].shape[1:], (2, 9))
                total += float(t['instance_positive_weight'][t['instance_id'] == event_id].sum())
            self.assertAlmostEqual(total, 1., places=5)

    def test_legacy_policy_preserves_supplement_and_source_bounds(self):
        config = WindowConfig(4, 24, 1, .25)
        ds = EventDataset([self.record], 'train', config, times_by_id=self.times, legacy=True)
        self.assertTrue(any(s.window.query_frames == (1,) for s in ds.samples))
        self.assertEqual(ds[0]['targets']['source_frame_bounds'].shape[-1], 2)
        grid = EventDataset([dict(id='demo')], 'inference', config, times_by_id=self.times, legacy=True)
        self.assertEqual(len(grid), 10)
        self.assertEqual(len(grid[0]['inputs']['visual']['frame_ids']), 96)
        self.assertEqual(len(grid[0]['inputs']['queries']['frame_ids']), 4)

    def test_reader_index_conversion(self):
        reader = Mock()
        reader.__len__ = Mock(return_value=600)
        ds = EventDataset([dict(id='demo')], 'inference', times_by_id=self.times)
        ds.decode(0, reader)
        reader.get_batch.assert_called_once_with(list(range(120)))
        for ids in ([0], [601], [1.2], []):
            with self.assertRaises(ValueError):
                read_frames(reader, ids)

    def test_context_opt_in_and_split_guard(self):
        ctx = example()
        val = dict(id='demo', split='val', target=dict(left=dict(events=[]), right=dict(events=[])))
        opts = dict(times_by_id={'demo': ctx.times}, stage_contexts={'demo': ctx})
        ds = EventDataset([val], 'validation', **opts)
        self.assertIn('stage', ds[0]['inputs'])
        with self.assertRaisesRegex(ValueError, 'out-of-fold'):
            EventDataset([dict(val, split='train')], 'train', **opts)
        ctx.metadata['recording_id'] = 'different'
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            EventDataset([val], 'validation', **opts)

    def test_replaced_video_even_when_axis_and_size_identical(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from SFT_v6.stage_context import digest
        ctx = example()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'video'
            path.write_bytes(b'first')
            ctx.metadata.update(prediction_source='oof', video_sha256=digest(path))
            rec = dict(id='demo', split='train', video=path, target=dict(left=dict(events=[]), right=dict(events=[])))
            opts = dict(times_by_id={'demo': ctx.times}, stage_contexts={'demo': ctx})
            EventDataset([rec], 'grid', **opts)
            path.write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'different video'):
                EventDataset([rec], 'grid', **opts)

    def test_negatives_preserve_positive_targets(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from SFT_v6.timeline import write_json
        from SFT_v6.windows import regular_windows
        with TemporaryDirectory() as tmp:
            cfg = WindowConfig()
            path = Path(tmp)/'mine.json'
            window = regular_windows(self.times['demo'], cfg)[8]
            row = dict(recording='demo', core_index=8, reason='background', query_frame=window.query_frames[0])
            write_json(path, dict(schema=1, samples=[row], mining=dict(margin_seconds=.3),
                                  provenance=dict(split='train', recordings=['demo'], sources=[dict(window=vars(cfg))])))
            settings = SamplingConfig(hard_negative_fraction=.3, hard_negative_manifest=str(path))
            ds = EventDataset([self.record], 'train', times_by_id=self.times, sampling=settings)
            self.assertEqual(sum(s.sample_type == 'hard_negative' for s in ds.samples), 3)
            for item in ds:
                if item['sampling']['sample_type'] == 'hard_negative':
                    self.assertFalse(item['targets']['is_query_inside_event'].any())
