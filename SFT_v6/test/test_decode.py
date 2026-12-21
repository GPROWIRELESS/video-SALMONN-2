from unittest import TestCase

import numpy as np

from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.inspect_p4 import ideal_predictions
from SFT_v6.joint_data import EVENTS, STAGES, interval
from SFT_v6.targets import EventInstance, HANDOVERS
from SFT_v6.timeline import TRACKS


def fixture(*events, seconds=4):
    instances = [EventInstance(i+1, label, start, end, TRACKS if label in HANDOVERS else ('left',))
                 for i, (label, start, end) in enumerate(events)]
    return ideal_predictions(np.arange(seconds*60+1)/60, instances)


class DecodeTest(TestCase):
    def setUp(self):
        self.config = load_config()

    def test_empty(self):
        rows, events, stats = decode(fixture(), self.config)
        self.assertEqual(stats['named_segments'], 0)
        self.assertEqual(rows, dict(left=[], right=[]))
        self.assertEqual(events['left'], [dict(frame_number=[1, 240], events=['unknown'])])

    def test_one_peak_and_smoothing(self):
        raw = fixture()
        raw.arrays['probabilities'][8:11, 0, 0] = [.05, .90, .05]
        self.assertEqual(len(decode(raw, self.config)[0]['left']), 1)
        self.config['classification']['smoothing'] = 'mean3'
        self.assertFalse(decode(raw, self.config)[0]['left'])
        self.config['classification'].update(smoothing='none', allow_single_peak=False)
        self.assertFalse(decode(raw, self.config)[0]['left'])

    def test_hysteresis(self):
        raw = fixture()
        raw.arrays['probabilities'][4:9, 0, 0] = [.34, .7, .83, .57, .36]
        raw.arrays['probabilities'][15, 0, 0] = .4
        rows = decode(raw, self.config)[0]['left']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['query_frame_range'], raw.arrays['query_frames'][[4, 8]].tolist())

    def test_overlapping_labels_and_stage(self):
        raw = fixture(('drop ring', 55, 117), ('PSM hit spikes', 60, 75))
        raw.metadata['stage_timeline'] = {
            h: {k: [interval(labels[0], 1, 64), interval(labels[1], 65, 240)]
                for k, labels in STAGES.items()} for h in TRACKS}
        result, events, _ = decode(raw, self.config)
        self.assertEqual([r['frame_number'] for r in result['left']], [[55,117], [60,75]])
        self.assertEqual(len(result['left'][0]['stage']['all']), 2)
        self.assertEqual(events['left'][-1]['frame_number'], [118,240])
        self.config['stage']['save_context_metadata'] = False
        self.assertNotIn('stage', decode(raw, self.config)[0]['left'][0])

    def test_shared_reverse_and_same_boundaries(self):
        raw = fixture(('handover_l_r', 12, 120), ('handover_r_l', 121, 208))
        rows = decode(raw, self.config)[0]
        self.assertEqual(rows['left'], rows['right'])
        self.assertEqual([(r['label'], r['frame_number']) for r in rows['left']],
                         [('handover_l_r', [12,120]), ('handover_r_l', [121,208])])

    def test_direction_competition_and_separate_branch(self):
        raw = fixture()
        p = raw.arrays['probabilities']
        p[4:10, :, 1:3] = [.55, .45]
        self.config['classification']['on_threshold'] = .4
        rows = decode(raw, self.config)[0]
        self.assertEqual([r['label'] for r in rows['left']], ['handover_l_r'])
        self.assertEqual(rows['left'], rows['right'])
        raw.metadata['independent_handover'] = True
        p[4:10, 0, 2] = p[4:10, 1, 1] = 0.
        rows = decode(raw, self.config)[0]
        self.assertEqual(rows['left'][0]['label'], 'handover_l_r')
        self.assertEqual(rows['right'][0]['label'], 'handover_r_l')

    def test_all_classes(self):
        for label in EVENTS:
            raw = fixture((label, 9, 103))
            row, = decode(raw, self.config)[0]['left']
            self.assertEqual((row['label'], row['frame_number']), (label, [9,103]))

    def test_no_shared_direction_overlap_after_smoothing(self):
        raw = fixture()
        # At query 5 both smoothed directions exceed the threshold even
        # though neither direction is active in the raw scores there.
        raw.arrays['probabilities'][4, :, 1] = .99
        raw.arrays['probabilities'][6, :, 2] = .96
        self.config['classification'].update(smoothing='mean3', on_threshold=.31)
        rows = decode(raw, self.config)[0]['left']
        self.assertEqual([r['label'] for r in rows], list(HANDOVERS))
        self.assertLess(rows[0]['frame_number'][1], rows[1]['frame_number'][0])
