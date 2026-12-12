import json
import unittest

from assess_stage_skills_v2 import stages_from_answer
from infer_ring_timeline import clip_windows, merge_clip_answers


class ClipTimelineTests(unittest.TestCase):
    def test_threshold_and_tail(self):
        self.assertEqual(clip_windows(2700, 30), [(0, 2700)])
        self.assertEqual(clip_windows(2701, 30), [(0, 1800), (1800, 2701)])
        self.assertEqual(clip_windows(3600, 30), [(0, 1800), (1800, 3600)])
        self.assertEqual(clip_windows(3601, 30), [(0, 1800), (1800, 3600), (3600, 3601)])
        fps = 30000 / 1001
        cuts = clip_windows(9000, fps)
        self.assertEqual(cuts[0][0], 0)
        self.assertEqual(cuts[-1][1], 9000)
        for i, (previous, following) in enumerate(zip(cuts, cuts[1:]), 1):
            self.assertEqual(previous[1], following[0])
            self.assertAlmostEqual(previous[1] / fps, i * 60, delta=0.5 / fps)

    def test_seconds_merge_is_readable_by_skill_assessor(self):
        answer = ('(maneuver-01 :start 00:00 :stop 00:01.50 :ring-color "red" :outcome "placed"\n'
                  '  (transfer-ring 0.0 1.50 :manipulator "left" :observation "at 0.0")\n)')
        text = merge_clip_answers([answer, answer], clip_windows(1000, 10), 10, '')
        stages = stages_from_answer(text, 100)
        self.assertEqual([s['action_id'] for s in stages], ['maneuver-01/action-01', 'maneuver-02/action-01'])
        self.assertEqual([s['end_seconds'] for s in stages], [1.5, 61.5])
        self.assertEqual(text.count(':observation "at 0.0"'), 2)

    def test_frame_merge_uses_source_frames_and_keeps_single_frame_tail(self):
        windows = clip_windows(1201, 10)
        template = '{frames} frame_number'
        def answer(start, end):
            return json.dumps({'right': [], 'left': [{'frame_number': [start, end],
                                                     'stage': 'reach ring', 'events': ['none']}]})
        raw = [answer(1, 600), answer(1, 600), answer(1, 1)]
        result = json.loads(merge_clip_answers(raw, windows, 10, template))
        self.assertEqual([row['frame_number'] for row in result['left']], [[1, 600], [601, 1200], [1201, 1201]])
        self.assertEqual(result['right'], [])
        with self.assertRaisesRegex(ValueError, 'clip-003'):
            merge_clip_answers([*raw[:2], answer(1, 2)], windows, 10, template)


if __name__ == '__main__':
    unittest.main()
