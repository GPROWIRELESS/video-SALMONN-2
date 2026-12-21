from unittest import TestCase

import numpy as np

from SFT_v6.windows import WindowConfig, regular_windows, window_inputs


class WindowTests(TestCase):
    def test_shift_at_ends_and_short_last_core(self):
        times = np.arange(254)/60
        windows = regular_windows(times)
        self.assertEqual(len(windows), 5)
        self.assertEqual([w.start_seconds for w in windows[:3]], [0, .5, 1.5])
        self.assertEqual(windows[-1].end_seconds, times[-1])
        self.assertEqual(windows[-1].core_start_seconds, 4.)
        self.assertEqual(windows[-1].core_end_seconds, times[-1])
        self.assertEqual(len(windows[0].visual_frames), 120)
        self.assertEqual(len(windows[0].query_frames), 10)
        self.assertEqual(len(windows[-1].query_frames), 3)

    def test_global_grid_and_visual_rate_independence(self):
        times = np.arange(241)/60
        for stride, count in [(.1, 40), (.25, 16), (.05, 80)]:
            for fps in (24, 60):
                windows = regular_windows(times, WindowConfig(2, fps, 1, stride))
                q = [f for w in windows for f in w.query_frames]
                self.assertEqual(q, sorted(set(q)))
                self.assertEqual(len(q), count)
                for w in windows:
                    self.assertEqual(len(w.visual_frames), fps*2)
                    self.assertEqual(sorted(set(w.visual_frames)), list(w.visual_frames))
                    self.assertTrue(all(w.first_frame <= f <= w.last_frame for f in w.query_frames))

    def test_one_frame_and_temporal_pair_padding(self):
        for n in [1, 3, 17]:
            times = np.arange(n+1)/30
            w, = regular_windows(times)
            data = window_inputs(times, w)
            self.assertEqual(list(w.visual_frames), list(range(1, n+1)))
            self.assertEqual(w.end_seconds, times[-1])
            self.assertEqual(data['visual']['frame_ids'].tolist(), list(range(1, n+1))+[n])
            self.assertEqual(data['visual']['valid_mask'].tolist(), [True]*n+[False])
            self.assertTrue(data['queries']['valid_mask'].all())

    def test_variable_rate_and_slow_source(self):
        times = np.array([0., .09, .39, .46, .50, .70, 1.08, 1.3])
        windows = regular_windows(times)
        self.assertEqual([q for w in windows for q in w.query_frames], [1, 2, 3, 5, 6, 7])
        for w in windows:
            self.assertEqual(w.visual_frames, tuple(range(1, 8)))
        self.assertEqual(len(regular_windows(np.arange(61)/30)[0].visual_frames), 60)

    def test_native_rate_keeps_interior_frames_across_partial_edges(self):
        times = np.arange(241)/60
        times[1:] += .002
        w = regular_windows(times)[1]
        self.assertEqual((w.first_frame, w.last_frame), (30, 150))
        self.assertEqual(w.visual_frames, tuple(range(31, 151)))

    def test_invalid_timestamp_or_config(self):
        for axis in ([0], [0, 1, 1], [0, np.nan], [.1, .5], [0, 1, .5]):
            with self.assertRaises(ValueError):
                regular_windows(axis)
        for kwargs in (dict(visual_fps=0), dict(core_seconds=3), dict(prediction_stride=1.1)):
            with self.assertRaises(ValueError):
                WindowConfig(**kwargs)
