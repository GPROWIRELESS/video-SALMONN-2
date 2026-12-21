from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from SFT_v6.prediction_io import Predictions
from SFT_v6.test.test_decode import fixture


class ArchiveTest(TestCase):
    def test_roundtrip_and_corrupt(self):
        raw = fixture(('drop ring', 51, 60))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test'
            raw.save(path)
            saved = Predictions.load(path)
            self.assertEqual(raw.metadata, saved.metadata)
            self.assertEqual(raw.windows, saved.windows)
            for name, array in raw.arrays.items():
                np.testing.assert_array_equal(array, saved.arrays[name])
            with self.assertRaises(FileExistsError):
                raw.save(path)
            (path/'window_index.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'Damaged'):
                Predictions.load(path)

    def test_bad_arrays(self):
        for key, bad in [('query_frames', 0), ('probabilities', 1.1),
                         ('seconds_until_end', -.01), ('seconds_since_start', np.nan)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                raw = fixture()
                raw.arrays[key].flat[0] = bad
                raw.validate()

    def test_missing_and_duplicate(self):
        raw = fixture()
        raw.arrays['query_frames'][0] = raw.arrays['query_frames'][1]
        with self.assertRaisesRegex(ValueError, 'queries'):
            raw.validate()
        raw = fixture()
        raw.arrays = {k: v[:-1] for k,v in raw.arrays.items()}
        with self.assertRaisesRegex(ValueError, 'queries'):
            raw.validate()

    def test_inconsistent_directions(self):
        raw = fixture()
        raw.arrays['probabilities'][0, 0, 1] = .5
        with self.assertRaisesRegex(ValueError, 'shared'):
            raw.validate()
