from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from SFT_v6.visual_cache import VisualCache, cache_key


class CacheTest(TestCase):
    def test_memory_disk_and_freeze(self):
        with TemporaryDirectory() as path:
            cache = VisualCache(path, 1)
            tower = torch.nn.Linear(2, 2)
            value = ((torch.randn(2, 2),), [torch.randn(2, 2)])
            with self.assertRaises(ValueError):
                cache.get('a', tower, 'cpu', lambda: value)
            tower.eval().requires_grad_(False)
            cache.get('a', tower, 'cpu', lambda: value)
            for source in [cache, VisualCache(path)]:
                got = source.get('a', tower, 'cpu', lambda: self.fail('cache miss'))
                torch.testing.assert_close(got[1][0], value[1][0])
                self.assertEqual(source.hits, 1)

    def test_key(self):
        def key(version=1, video='x', name='local', frame=2, valid=True):
            return cache_key(version, video, name, dict(frame_ids=np.array([1, frame]),
                                                       valid_mask=np.array([True, valid])))
        self.assertEqual(len({key(), key(version=2), key(video='y'), key(name='global'),
                              key(frame=3), key(valid=False)}), 6)
