import random
from unittest import TestCase

import torch

from SFT_v6.context_encoder import ContextEncoder, WIDTH, condition
from SFT_v6.test.test_stage_context import example


class ContextTest(TestCase):
    def test_no_context_or_dropped(self):
        encoder = ContextEncoder(12)
        h = torch.randn(2, 3, 12)
        torch.testing.assert_close(encoder(h, None), h, rtol=0, atol=0)
        self.assertEqual(condition(None, [0]), ('', None))
        self.assertEqual(condition(example(), [0], training=True, dropout=1, rng=random.Random(1)), ('', None))

    def test_paired_features_and_time_shift(self):
        ctx = example()
        text, features = condition(ctx, [0., .6])
        self.assertIn('reach ring', text)
        self.assertEqual(features.shape, (2, WIDTH))
        self.assertFalse(torch.equal(features, condition(ctx, [0., .6], mode='shuffled')[1]))
        self.assertEqual(condition(ctx, [0], text=False)[0], '')
        self.assertIsNone(condition(ctx, [0], numeric=False)[1])
        encoder = ContextEncoder(12)
        encoder(torch.randn(2, 3, 12), features).sum().backward()
        for p in encoder.parameters():
            self.assertGreater(p.grad.abs().sum(), 0)

    def test_training_alignment_jitter(self):
        from unittest.mock import Mock
        ctx = example()
        rng = Mock()
        rng.random.return_value = .8
        rng.uniform.return_value = .2
        text, numeric = condition(ctx, [.1], training=True, rng=rng)
        self.assertIn('-> grab ring (', text)
        torch.testing.assert_close(numeric, condition(ctx, [.3])[1])
        rng.uniform.assert_called_once_with(-.25, .25)
