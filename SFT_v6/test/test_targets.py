from unittest import TestCase

import numpy as np

from SFT_v6.joint_data import interval
from SFT_v6.targets import EventInstance, event_instances, event_targets
from SFT_v6.windows import WindowConfig, regular_windows


class TargetTests(TestCase):
    def setUp(self):
        self.times = np.arange(361)/60
        self.windows = regular_windows(self.times)

    def test_endpoint_masks_across_five_cores(self):
        event = EventInstance(1, 'drop ring', 40, 278, ('left',))
        for i, expected in enumerate([(1, 0), (1, 0), (0, 0), (0, 0), (0, 1)]):
            t = event_targets(self.times, self.windows[i], [event])
            pos = t['is_query_inside_event']
            self.assertTrue(pos.any())
            for name, side, direction, dist, flag in (
                    ('start', 'start', 'before', 'seconds_since_event_start', expected[0]),
                    ('end', 'end', 'after', 'seconds_until_event_end', expected[1])):
                self.assertTrue(np.all(t[f'event_{name}_in_visual_window'][pos] == flag))
                self.assertTrue(np.all(t[f'event_continues_{direction}_window'][pos] != flag))
                self.assertTrue(np.all(t['loss_mask'][side+'_distance'][pos] == flag))
                self.assertTrue(np.all(t[dist][~t['loss_mask'][side+'_distance']] == 0))
            self.assertFalse(t['loss_mask']['temporal_iou'].any())

    def test_distances_use_pts_and_inclusive_bounds(self):
        times = np.array([0., .07, .2, .41, .55])
        w, = regular_windows(times)
        t = event_targets(times, w, [EventInstance(1, 'drop ring', 2, 4, ('right',))])
        selected = t['is_query_inside_event']
        self.assertEqual(selected.sum(), 3)
        np.testing.assert_allclose(t['seconds_since_event_start'][selected], [0., .13, .34])
        np.testing.assert_allclose(t['seconds_until_event_end'][selected], [.34, .21, 0.])
        np.testing.assert_array_equal(t['loss_mask']['temporal_iou'], selected)

    def test_visible_endpoint_need_not_be_sampled(self):
        w = regular_windows(self.times, WindowConfig(visual_fps=24))[0]
        self.assertNotIn(1, w.visual_frames)
        t = event_targets(self.times, w, [EventInstance(1, 'drop ring', 1, 60, ('left',))])
        self.assertTrue(t['event_start_in_visual_window'][:, 0, 0].all())
        self.assertFalse(t['event_start_in_visual_window'][:, 1, 0].any())

    def test_proximity_on_inactive_neighbor_and_no_duplicate_peak_at_seam(self):
        event = EventInstance(1, 'drop ring', 61, 78, ('left',))
        targets = [event_targets(self.times, w, [event]) for w in self.windows]
        scores = np.concatenate([t['event_start_proximity_score'][:, 0, 0] for t in targets])
        self.assertEqual((scores == 1.).sum(), 1)
        self.assertEqual(scores[9], 1.)
        self.assertFalse(targets[0]['is_query_inside_event'][-1, 0, 0])
        self.assertGreater(scores[10], 0.)
        self.assertEqual(scores[20], 0.)
        self.assertEqual(targets[1]['event_end_proximity_score'][:, 0, 0].argmax(), 2)

    def test_adjacent_same_class_and_concurrent_different_classes(self):
        rows = [interval('drop ring', 1, 30), interval('PSM hit spikes', 1, 60),
                interval('drop ring', 31, 60)]
        instances = event_instances(dict(left=dict(events=rows), right=dict(events=rows)))
        self.assertEqual(len(instances), 6)
        t = event_targets(self.times, self.windows[0], instances)
        self.assertEqual(t['is_query_inside_event'].sum(), 40)
        self.assertEqual(len(np.unique(t['instance_id'][:, 0, 0])), 2)
        self.assertEqual((t['event_start_proximity_score'][:, 0, 0] == 1).sum(), 2)
        self.assertFalse(t['handover_direction'].any())

    def test_pair_and_unpaired_direction(self):
        pair = interval('handover_r_l', 1, 30)
        extra = interval('handover_l_r', 31, 60)
        events = event_instances(dict(left=dict(events=[pair, extra]), right=dict(events=[pair])))
        self.assertEqual(len(events), 2)
        self.assertFalse(events[0].unpaired)
        self.assertTrue(events[1].unpaired)
        t = event_targets(self.times, self.windows[0], events)
        self.assertEqual(t['handover_direction'].tolist(), [2]*5+[0]*5)
        self.assertEqual(t['handover_direction_valid'].tolist(), [True]*5+[False]*5)
        self.assertEqual(t['is_query_inside_event'].sum(), 15)
