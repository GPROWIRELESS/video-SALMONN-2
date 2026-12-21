from unittest import TestCase

import numpy as np

from SFT_v6.event_dataset import EventDataset
from SFT_v6.joint_data import interval
from SFT_v6.sampler import SamplingConfig
from SFT_v6.sampling_diagnostics import sampling_diagnostics
from SFT_v6.windows import regular_windows


class SamplingLeakageTests(TestCase):
    def data(self, **options):
        axis = np.arange(601)/60
        rec = dict(id='clip', split='train', target={
            'left': dict(events=[interval('drop ring', 115, 122), interval('wrong spikes', 154, 308)]),
            'right': dict(events=[])})
        return EventDataset([rec], 'train', times_by_id={'clip': axis}, seed=2025,
                            sampling=SamplingConfig(budget=40, **options))

    def test_regular_grid_and_equal_phase(self):
        ds = self.data()
        self.assertTrue({s.window for s in ds.samples} <= set(regular_windows(ds.times['clip'])))
        self.assertFalse(any(s.supplemented for s in ds.samples))
        info = sampling_diagnostics(ds)
        self.assertEqual(info['positive']['windows'], 18)
        self.assertEqual(info['negative']['windows'], 22)
        self.assertEqual(info['positive']['off_center'] + info['negative']['off_center'], 0)
        self.assertEqual(info['query_count']['total_variation'], 0)

    def test_augmented_grid_shared_by_both_classes(self):
        ds = self.data(jitter=True)
        self.assertNotEqual(ds.samples, self.data().samples)
        self.assertEqual(ds.samples, self.data(jitter=True).samples)
        centers = {}
        for i, sample in enumerate(ds.samples):
            w = sample.window
            self.assertEqual(centers.setdefault(w.core_start_seconds, w), w)
            self.assertEqual(ds[i]['targets']['is_query_inside_event'].any(), sample.sample_type == 'positive')
        # All first queries share a phase up to source-frame quantization.
        t = [ds.times['clip'][s.window.query_frames[0]-1]-s.window.core_start_seconds for s in ds.samples]
        self.assertLessEqual(max(t)-min(t), 1/60+1e-10)
