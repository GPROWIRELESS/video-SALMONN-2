from unittest import TestCase

from SFT_v6.error_analysis import miss_reason
from SFT_v6.event_metrics import stage_report
from SFT_v6.joint_data import interval, STAGES
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_event_metrics import measure
from SFT_v6.timeline import TRACKS


class ErrorTests(TestCase):
    def test_wrong_hand_class_and_reverse(self):
        raw = fixture(('drop ring', 10, 50))
        raw.arrays['probabilities'][:, 1, 0] = raw.arrays['probabilities'][:, 0, 0]
        raw.arrays['probabilities'][:, 0, 0] = 0
        result = measure(raw, ('drop ring', 10, 50)).results()
        self.assertEqual(result['event_micro']['tp'], 0)
        self.assertEqual(result['false_negatives'], {'wrong_hand': 1})
        self.assertEqual(result['false_positives'], {'other_hand': 1})
        result = measure(fixture(('handover_l_r', 10, 50)), ('handover_r_l', 10, 50)).results()
        self.assertEqual(result['false_positives'], {'reverse': 2})
        self.assertEqual(result['false_negatives'], {'wrong_direction': 2})
        result = measure(fixture(('PSM hit spikes', 10, 50)), ('drop ring', 10, 50)).results()
        self.assertEqual(result['false_negatives'], {'wrong_class': 1})

    def test_stage_cannot_gate_match(self):
        raw = fixture(('drop ring', 30, 100))
        raw.metadata['stage_timeline'] = {h: {k: [interval(labels[0], 1, 60), interval(labels[1], 61, 240)]
                                            for k, labels in STAGES.items()} for h in TRACKS}
        data = measure(raw, ('drop ring', 30, 100))
        self.assertEqual(data.summary()['tp'], 1)
        self.assertFalse(data.instances[0]['stage_correct'])
        self.assertTrue(data.instances[0]['crosses_transition'])
        self.assertTrue(stage_report(data.instances, data.predictions))

    def test_misses(self):
        row = interval('drop ring', 1, 2)
        self.assertEqual(miss_reason(row, [], [], False, False), 'no_query')
        self.assertEqual(miss_reason(row, [], [], True, True), 'decoder_suppressed')
        self.assertEqual(miss_reason(row, [], [], True, False), 'not_triggered')
        self.assertEqual(miss_reason(row, ['drop ring'], [], True, True), 'boundary_error')
