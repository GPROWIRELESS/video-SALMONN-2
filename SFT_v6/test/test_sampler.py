from collections import Counter
from unittest import TestCase

import numpy as np

from SFT_v6.sampler import SamplingConfig, training_schedule
from SFT_v6.targets import EventInstance
from SFT_v6.windows import WindowConfig


class SamplerTests(TestCase):
    def setUp(self):
        self.records = [dict(id='demo', split='train')]
        self.times = {'demo': np.arange(601)/60}
        self.events = {'demo': [EventInstance(1, 'drop ring', 61, 69, ('left',)),
                                EventInstance(2, 'drop ring', 120, 350, ('right',)),
                                EventInstance(3, 'handover_l_r', 400, 420, ('left', 'right'))]}

    def schedule(self, seed=0, epoch=0, **kwargs):
        return training_schedule(self.records, self.times, self.events, WindowConfig(),
                                 SamplingConfig(**kwargs), seed=seed, epoch=epoch)

    def test_fixed_budget_coverage_reproducibility_and_jitter(self):
        plan = self.schedule(budget=40)
        self.assertEqual(plan, self.schedule(budget=40))
        self.assertNotEqual(plan, self.schedule(budget=40, seed=2))
        self.assertNotEqual(plan, self.schedule(budget=40, epoch=1))
        positives = [s for s in plan if s.instance_id]
        self.assertEqual(len(plan), 40)
        self.assertEqual(len(positives), 18)
        counts = Counter(s.instance_id for s in positives)
        self.assertEqual(set(counts), {1, 2, 3})
        self.assertLessEqual(abs(counts[1]-counts[2]), 1)
        self.assertGreater(counts[3], counts[1])
        self.assertEqual({s.anchor_type for s in positives}, {'start', 'middle', 'end', 'random'})
        for s in positives:
            e = self.events['demo'][s.instance_id-1]
            self.assertTrue(any(e.start_frame <= q <= e.end_frame for q in s.window.query_frames))
        for s in plan:
            if s.sample_type == 'background':
                for e in self.events['demo']:
                    self.assertFalse(e.start_frame-1 < s.window.core_end_seconds*60 and
                                     e.end_frame > s.window.core_start_seconds*60)

    def test_class_policies_and_anchor_cap(self):
        for policy, expected in [('uniform', 9), ('natural', 6)]:
            plan = self.schedule(budget=40, class_balance=policy)
            self.assertEqual(sum(s.instance_id == 3 for s in plan), expected)
        plan = self.schedule(budget=40, max_anchors_per_instance=6)
        self.assertEqual(sum(s.instance_id == 3 for s in plan), 6)
        with self.assertRaisesRegex(ValueError, 'cap'):
            self.schedule(budget=40, max_anchors_per_instance=5)
        with self.assertRaisesRegex(ValueError, 'cover'):
            self.schedule(budget=3)
        with self.assertRaises(ValueError):
            self.schedule(class_balance='other')

    def test_supplement_only_when_missed(self):
        self.events['demo'] = [EventInstance(1, 'drop ring', 1, 1, ('left',))]
        plan = self.schedule(budget=2, jitter=False)
        sample, = [s for s in plan if s.instance_id]
        self.assertTrue(sample.supplemented)
        self.assertEqual(sample.window.query_frames.count(1), 1)
        # A missed event still disqualifies the core from the negative pool.
        self.assertTrue(all(s.window.core_start_seconds >= 1 for s in plan if not s.instance_id))

    def test_refuse_validation_and_missing_background(self):
        self.events['demo'] = [EventInstance(1, 'drop ring', 1, 600, ('left',))]
        with self.assertRaisesRegex(ValueError, 'background'):
            self.schedule()
        for split in ('val', 'test'):
            self.records[0]['split'] = split
            with self.assertRaisesRegex(ValueError, 'training'):
                self.schedule()
