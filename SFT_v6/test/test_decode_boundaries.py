from unittest import TestCase
import numpy as np

from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.inspect_p4 import ideal_predictions
from SFT_v6.targets import EventInstance
from SFT_v6.test.test_decode import fixture


class BoundaryTest(TestCase):
    def setUp(self):
        self.cfg = load_config()

    def spans(self, raw):
        return [row['frame_number'] for row in decode(raw, self.cfg)[0]['left']]

    def test_short_and_edges(self):
        raw = fixture(('drop ring', 1, 9), ('drop ring', 56, 64), ('drop ring', 232, 240))
        self.assertEqual(self.spans(raw), [[1,9], [56,64], [232,240]])
        self.cfg['boundary']['method'] = 'regression'
        self.assertEqual(self.spans(raw), [[1,9], [56,64], [232,240]])

    def test_cross_window(self):
        raw = fixture(('wrong spikes', 35, 514), seconds=10)
        self.assertEqual(self.spans(raw), [[35,514]])
        raw.arrays['probabilities'][39:41, 0, 7] = 0.
        self.assertEqual(self.spans(raw), [[35,514]])
        self.assertEqual(decode(raw, self.cfg)[2]['bridges'], 1)
        self.cfg['linking']['max_gap_seconds'] = .19
        self.assertEqual(len(self.spans(raw)), 2)

    def test_adjacent_attempts(self):
        raw = fixture(('drop ring', 7, 60), ('drop ring', 61, 99))
        self.assertEqual(self.spans(raw), [[7,60], [61,99]])

    def test_gap_requires_evidence_and_no_conflict(self):
        raw = fixture(('drop ring', 7, 55), ('drop ring', 68, 99))
        self.assertEqual(len(self.spans(raw)), 2)
        raw.arrays['event_continues_after_visual_window_logits'][:, 0, 0] = 10
        self.assertEqual(len(self.spans(raw)), 2)
        self.cfg['linking']['prevent_boundary_conflict'] = False
        self.assertEqual(len(self.spans(raw)), 1)

    def test_peak_order_across_gap(self):
        for end, start, expected in [(None, None, 1), (40, 39, 1), (39, 40, 2), (39, 39, 1)]:
            with self.subTest(end=end, start=start):
                raw = fixture(('wrong spikes', 35, 514), seconds=10)
                raw.arrays['probabilities'][39:41, 0, 7] = 0
                if end is not None:
                    raw.arrays['event_start_proximity_logits'][start, 0, 7] = 12
                    raw.arrays['event_end_proximity_logits'][end, 0, 7] = 12
                self.assertEqual(len(self.spans(raw)), expected)
                if expected == 1:
                    self.assertEqual(self.spans(raw), [[35, 514]])
        # Same peak, but distinct ordered endpoints visible from neighboring active queries.
        for name, k, distance in [('after', 37, .19), ('before', 41, .18)]:
            raw.arrays[f'event_continues_{name}_visual_window_logits'][k, 0, 7] = -12
            field = 'seconds_until_end' if name == 'after' else 'seconds_since_start'
            raw.arrays[field][k, 0, 7] = distance
        self.assertEqual(len(self.spans(raw)), 2)
        raw.arrays['seconds_until_end'][37, 0, 7] = .27
        self.assertEqual(self.spans(raw), [[35, 514]])

    def test_impossible_regression_and_fallback(self):
        raw = fixture(('drop ring', 44, 69))
        raw.arrays['seconds_since_start'].fill(100.)
        raw.arrays['seconds_until_end'].fill(100.)
        details, _, stats = decode(raw, self.cfg)
        self.assertGreater(stats['rejected_distances'], 0)
        self.assertEqual(details['left'][0]['boundary_sources'], ['heatmap', 'heatmap'])
        self.cfg['boundary']['method'] = 'regression'
        self.assertEqual(decode(raw, self.cfg)[2]['midpoint_fallbacks'], 2)

    def test_outlier(self):
        raw = fixture(('drop ring', 44, 96))
        raw.arrays['seconds_since_start'][10, 0, 0] = .57
        self.assertEqual(self.spans(raw), [[44,96]])

    def test_irregular_times_and_single_frame(self):
        axis = np.r_[0., np.cumsum(np.tile([.02, .012, .008, .016], 90))]
        raw = ideal_predictions(axis, [EventInstance(1, 'drop ring', 10, 313, ('left',))])
        self.assertEqual(self.spans(raw), [[10,313]])
        raw = ideal_predictions(np.array([0.,.02]), [EventInstance(1,'drop ring',1,1,('left',))])
        self.assertEqual(self.spans(raw), [[1,1]])
