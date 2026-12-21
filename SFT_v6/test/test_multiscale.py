from unittest import TestCase

import numpy as np

from SFT_v6.multiscale import views
from SFT_v6.windows import regular_windows


class MultiscaleTest(TestCase):
    def test_limits_and_edges(self):
        axis = np.arange(4801)/60
        windows = regular_windows(axis)
        config = {name: {'enabled': True} for name in ('temporal', 'historical', 'global')}
        first = views(axis, windows[0], config)
        self.assertNotIn('historical', first)
        result = views(axis, windows[40], config)
        for key, limit in [('historical', 30), ('temporal', 48), ('global', 16)]:
            self.assertEqual(len(result[key]['frame_ids']), limit)
            np.testing.assert_array_equal(axis[result[key]['frame_ids']-1], result[key]['timestamps'])
        self.assertLess(result['historical']['timestamps'][-1], 34.5)
        self.assertEqual(views(axis, windows[-1], {}), {})

    def test_odd_short_views(self):
        axis = np.arange(4)/10
        result = views(axis, regular_windows(axis)[0], {'global': dict(enabled=True)})['global']
        self.assertEqual(result['frame_ids'].tolist(), [1, 2, 3, 3])
        self.assertEqual(result['valid_mask'].tolist(), [True, True, True, False])
