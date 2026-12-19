"""CPU-only tests for the P0-1 interval diagnostics."""
import unittest

from ..joint_data import EVENTS, interval
from ..joint_windows import Settings
from ..metrics import event_query_metrics, frame_metrics, validation_rank
from ..timeline import TRACKS, UNKNOWN


def event_pair(left, right):
    return {'left': {'events': left}, 'right': {'events': right}}


class ShortSegmentTests(unittest.TestCase):
    def test_one_match_across_two_short_attempts(self):
        # Each attempt overlaps the single prediction at exactly IoU 0.5.
        gap = [interval(UNKNOWN, 1, 8)]
        truth = event_pair([interval('ring bounce', 1, 4), interval('ring bounce', 5, 8)], gap)
        pred = event_pair([interval('ring bounce', 1, 8)], gap)
        settings = Settings(task_mode='event')
        metrics = frame_metrics([(truth, pred)], settings, source_fps=[4.0])
        short = metrics['event_micro']['short_segments']
        self.assertEqual(short['per_class']['ring bounce'], dict(tp=1, support=2, recall=.5))
        self.assertEqual(short['recall'], .5)
        self.assertEqual(short['max_duration_seconds'], 1.0)
        self.assertEqual(short['iou_threshold'], .5)
        self.assertIsNone(short['per_class']['drop ring']['recall'])
        self.assertEqual(metrics['event_micro']['tp'], 1)
        self.assertNotIn('short_segments', metrics['event_by_iou']['0.3'])

    def test_duration_uses_source_rate_per_recording_and_both_hands(self):
        # 4 frames are exactly one second in the first recording and longer in
        # the second. Only the first recording contributes to short recall.
        truth = event_pair([interval('drop ring', 1, 4)], [interval('PSM hit spikes', 1, 4)])
        wrong_hand = event_pair(truth['right']['events'], truth['left']['events'])
        pairs = [(truth, wrong_hand), (truth, truth)]
        metrics = frame_metrics(pairs, Settings(task_mode='event'), source_fps=[4, 3.999])
        self.assertEqual(metrics['event_micro']['recall'], .5)
        short = metrics['event_micro']['short_segments']
        self.assertEqual((short['tp'], short['support'], short['recall']), (0, 2, 0.))
        self.assertEqual(short['per_class']['PSM hit spikes']['support'], 1)
        self.assertEqual(short['per_class']['drop ring']['support'], 1)

    def test_short_stage_recall_excludes_unknown_and_keeps_failures(self):
        truth = {h: {'all': [interval(UNKNOWN, 1, 1), interval('reach ring', 2, 4)],
                     'combined': [interval('reach and grab ring', 1, 4)]} for h in TRACKS}
        result = frame_metrics([(truth, truth), (truth, None)], Settings(task_mode='stage'),
                               source_fps=[3, 3])
        all_stage = result['stages']['all']
        self.assertEqual(all_stage['support'], 8)
        self.assertEqual(all_stage['short_segments']['support'], 4)
        self.assertEqual(all_stage['short_segments']['tp'], 2)
        self.assertNotIn(UNKNOWN, all_stage['short_segments']['per_class'])
        self.assertIsNone(result['stages']['combined']['short_segments']['recall'])

    def test_joint_selection_unchanged_with_optional_diagnostics(self):
        truth = {h: {'all': [interval('place ring', 1, 2)], 'events': [interval('drop ring', 1, 2)]}
                 for h in TRACKS}
        pred = {h: dict(truth[h], events=[interval(UNKNOWN, 1, 2)]) for h in TRACKS}
        settings = Settings(task_mode='joint', stage_mode='all')
        base = frame_metrics([(truth, pred)], settings)
        extra = frame_metrics([(truth, pred)], settings, source_fps=[2])
        self.assertEqual(base['selection'], dict(stage=1., event=0., score=.8))
        self.assertEqual(validation_rank(dict(invalid_recordings=0, **extra)), (0, .8))
        self.assertEqual(extra['stages']['all'].pop('short_segments')['recall'], 1.)
        self.assertEqual(extra['event_micro'].pop('short_segments')['recall'], 0.)
        self.assertEqual(base, extra)

    def test_fps_validation(self):
        settings = Settings(task_mode='event')
        ref = event_pair([interval(UNKNOWN, 1, 5)], [interval(UNKNOWN, 1, 5)])
        for rates in ([], [25, 25], [-1], [0], [float('nan')], [float('inf')], [True], [None]):
            with self.subTest(rates=rates), self.assertRaises(ValueError):
                frame_metrics([(ref, ref)], settings, source_fps=rates)

    def test_query_metrics_use_unsmoothed_binary_scores(self):
        settings = Settings(task_mode='event')
        ref = event_pair([interval('ring bounce', 1, 1)], [interval(UNKNOWN, 1, 1)])
        row = {'frame': 1}
        for hand in TRACKS:
            row[hand] = {'events': {key: dict(probability=.49, frame_number=[1., 1.]) for key in EVENTS}}
        row['left']['events']['ring bounce']['probability'] = .5
        result = event_query_metrics(ref, [row], settings)
        self.assertEqual((result['questions'], result['tp'], result['predicted']), (18, 1, 1))
        self.assertEqual(result['median_boundary_error_frames'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
