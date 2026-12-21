from unittest import TestCase

from SFT_v6.decode_config import load_config
from SFT_v6.mine import candidates, CONFIG
from SFT_v6.prompt_loader import load_prompt
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_evaluation_io import recording


class MiningTests(TestCase):
    def test_nearby_conflicting_duplicate_and_high_confidence(self):
        raw = fixture(seconds=6)
        p = raw.arrays['probabilities']
        p[[2, 11, 22], 0, 0] = .8
        p[26, 1, 4] = .9
        p[33, 0, 0] = .99
        rec = recording(raw, 'train', [('PSM hit spikes', 1, 55)])
        good, review = candidates([(rec, raw)], load_config(), load_prompt(CONFIG))
        self.assertEqual(len(good), 1)
        self.assertEqual(good[0]['core_index'], 2)
        self.assertEqual({r['exclusion'] for r in review},
                         {'other_class', 'near_annotation', 'duplicate_or_cap', 'possible_missing_label'})
        for split in ('val', 'test'):
            with self.assertRaises(ValueError):
                candidates([(dict(rec, split=split), raw)], load_config(), load_prompt(CONFIG))

    def test_localization_error_excluded(self):
        raw = fixture(('drop ring', 22, 35))
        raw.arrays['probabilities'] *= .8
        rec = recording(raw, 'train', [('drop ring', 1, 89)])
        good, review = candidates([(rec, raw)], load_config(), load_prompt(CONFIG))
        self.assertFalse(good)
        self.assertEqual(review[0]['exclusion'], 'low_iou')
