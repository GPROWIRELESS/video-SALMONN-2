"""Small, deterministic tests for the CPU decoder. No model or recordings needed."""
from copy import deepcopy
import unittest

from ..decode_config import DecodeConfig
from ..joint_data import EVENTS, STAGES, interval
from ..joint_windows import Settings
from ..temporal_decode import assemble
from ..timeline import TRACKS, UNKNOWN


def observations(settings, frames):
    rows = []
    for q in frames:
        row = {'frame': q}
        for hand in TRACKS:
            row[hand] = {k: dict(label=UNKNOWN, confidence=1., frame_number=[q, q])
                         for k in settings.stages}
            if settings.events:
                row[hand]['events'] = {k: dict(probability=0., frame_number=[q, q]) for k in settings.events}
        rows.append(row)
    return rows


class StageTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(task_mode='stage', stage_mode='all', prediction_stride=.25)
        self.first, self.second = STAGES['all'][:2]

    def test_original_keeps_adjacent_same_label_attempts(self):
        rows = observations(self.settings, [1, 6, 10])
        for row, span in zip(rows, [[1, 5], [6, 10], [6, 10]]):
            row['left']['all'].update(label=self.first, frame_number=span)
        target = assemble(rows, 10, self.settings, DecodeConfig.original())
        self.assertEqual(target['left']['all'], [interval(self.first, 1, 5), interval(self.first, 6, 10)])
        self.assertEqual(assemble(rows, 10, self.settings)['left']['all'], [interval(self.first, 1, 10)])

    def test_vote_across_windows_does_not_mix_hands_or_tasks(self):
        settings = Settings(task_mode='joint', prediction_stride=.25)
        rows = observations(settings, [2, 5, 9, 14, 15])
        for row in rows:
            row['left']['all'].update(label=self.first)
            row['right']['combined'].update(label=STAGES['combined'][1])
            row['window'] = [1, 10] if row['frame'] < 10 else [7, 15]
        rows[2]['left']['all'].update(label=self.second)
        original = deepcopy(rows)
        target = assemble(rows, 15, settings)
        self.assertEqual(target['left']['all'], [interval(self.first, 1, 15)])
        self.assertEqual(target['right']['all'], [interval(UNKNOWN, 1, 15)])
        self.assertEqual(target['left']['combined'], [interval(UNKNOWN, 1, 15)])
        self.assertEqual(target['right']['combined'], [interval(STAGES['combined'][1], 1, 15)])
        self.assertEqual(target['right']['events'], [interval(UNKNOWN, 1, 15)])
        self.assertEqual(original, rows)

    def test_vote_weights_and_clip_at_the_edges(self):
        rows = observations(self.settings, [2, 8, 11])
        for row, label, p in zip(rows, [self.first, self.second, self.first], [.4, .9, .4]):
            row['left']['all'].update(label=label, confidence=p)
        target = assemble(rows, 14, self.settings, DecodeConfig(stage_radius_seconds=.25))
        self.assertEqual(target['left']['all'], [interval(self.second, 1, 14)])
        target = assemble(rows, 14, self.settings, DecodeConfig(stage_radius_seconds=0.))
        self.assertEqual(target['left']['all'], [interval(self.first, 1, 5), interval(self.second, 6, 9),
                                                 interval(self.first, 10, 14)])

    def test_full_probability_and_top1_disagree(self):
        rows = observations(self.settings, [1, 5, 10])
        cfg = DecodeConfig(stage_method='probability')
        with self.assertRaisesRegex(ValueError, 'full stage probabilities'):
            assemble(rows, 10, self.settings, cfg)
        for row, probs in zip(rows, [[.51, .49], [.25, .75], [.51, .49]]):
            for hand in TRACKS:
                dist = dict.fromkeys(STAGES['all'], 0.)
                dist.update(zip(STAGES['all'][:2], probs))
                row[hand]['all'].update(probabilities=dist, confidence=max(probs), label=max(dist, key=dist.get))
        self.assertEqual(assemble(rows, 10, self.settings)['left']['all'], [interval(self.first, 1, 10)])
        self.assertEqual(assemble(rows, 10, self.settings, cfg)['left']['all'], [interval(self.second, 1, 10)])
        rows[0]['left']['all']['probabilities'][self.first] = .9
        with self.assertRaisesRegex(ValueError, 'distribution'):
            assemble(rows, 10, self.settings, cfg)

    def test_hybrid_requires_two_usable_endpoints(self):
        cfg = DecodeConfig(stage_method='none', stage_boundary='hybrid')
        rows = observations(self.settings, [2, 12])
        rows[0]['left']['all'].update(label=self.first, frame_number=[1, 10])
        rows[1]['left']['all'].update(label=self.second, frame_number=[11, 14])
        # The midpoint is 7. Both regressions point to cut 10.
        self.assertEqual(assemble(rows, 14, self.settings, cfg)['left']['all'],
                         [interval(self.first, 1, 9), interval(self.second, 10, 14)])
        rows[1]['left']['all']['frame_number'][0] = -1
        self.assertEqual(assemble(rows, 14, self.settings, cfg)['left']['all'],
                         [interval(self.first, 1, 7), interval(self.second, 8, 14)])

    def test_bad_queries_fail(self):
        for frames in ([], [0], [1, 1], [7, 3], [11]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                assemble(observations(self.settings, frames), 10, self.settings)
        rows = observations(self.settings, [3])
        rows[0]['left']['all']['frame_number'][0] = float('inf')
        with self.assertRaisesRegex(ValueError, 'finite'):
            assemble(rows, 10, self.settings)


class EventTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(task_mode='event', prediction_stride=.25)
        self.a, self.b = EVENTS[:2]

    def test_truncated_mean_short_recordings(self):
        for frames in ([1], [1, 2]):
            rows = observations(self.settings, frames)
            for row in rows:
                row['left']['events'][self.a].update(probability=.5, frame_number=[1, len(rows)])
            result = assemble(rows, len(rows), self.settings)
            self.assertEqual(result['left']['events'], [interval(self.a, 1, len(rows))])
            self.assertEqual(result['right']['events'], [interval(UNKNOWN, 1, len(rows))])

    def test_spikes_are_suppressed_and_overlaps_preserved(self):
        rows = observations(self.settings, [2, 5, 8])
        rows[1]['left']['events'][self.a].update(probability=.9, frame_number=[3, 7])
        self.assertEqual(assemble(rows, 10, self.settings)['left']['events'], [interval(UNKNOWN, 1, 10)])
        rows[1]['left']['events'][self.b].update(probability=.8, frame_number=[6, 9])
        raw = assemble(rows, 10, self.settings, DecodeConfig.original())
        # The negative at 8 caps the second event's proposed end of 9.
        self.assertEqual(raw['left']['events'], [interval(UNKNOWN, 1, 2), interval(self.a, 3, 7),
                                                 interval(self.b, 5, 7), interval(UNKNOWN, 8, 10)])
        cfg = DecodeConfig(event_thresholds={self.a: [.25, .25], self.b: [.25, .25]},
                           event_boundary='midpoint')
        target = assemble(rows, 10, self.settings, cfg)
        self.assertEqual(target['left']['events'], [interval(self.a, 1, 10), interval(self.b, 1, 10)])

    def test_hysteresis_is_local_to_each_class_hand_and_recording(self):
        rows = observations(self.settings, [2, 4, 6, 8, 10])
        cfg = DecodeConfig(event_radius=0, event_on=.8, event_off=.3, event_boundary='midpoint')
        for row, value in zip(rows, [.6, .8, .3, .2, .9]):
            row['left']['events'][self.a]['probability'] = value
            row['left']['events'][self.b]['probability'] = .45
            row['right']['events'][self.a]['probability'] = .45
        result = assemble(rows, 11, self.settings, cfg)
        self.assertEqual(result['left']['events'], [interval(UNKNOWN, 1, 3), interval(self.a, 4, 7),
                                                   interval(UNKNOWN, 8, 9), interval(self.a, 10, 11)])
        self.assertEqual(result['right']['events'], [interval(UNKNOWN, 1, 11)])
        self.assertEqual(assemble(rows[:1], 11, self.settings, cfg)['left']['events'], [interval(UNKNOWN, 1, 11)])

    def test_invalid_probability_rejected(self):
        rows = observations(self.settings, [2])
        for bad in (-.1, 1.1, float('nan'), None):
            rows[0]['right']['events'][self.a]['probability'] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'invalid probability'):
                assemble(rows, 3, self.settings)


if __name__ == '__main__':
    unittest.main()
