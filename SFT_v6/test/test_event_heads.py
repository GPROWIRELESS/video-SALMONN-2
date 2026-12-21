from unittest import TestCase

import torch

from SFT_v6.event_heads import EventHeads, PAIRED, SINGLE
from SFT_v6.joint_data import EVENTS


class HeadsTest(TestCase):
    def test_class_order_and_direction(self):
        model = EventHeads(16)
        with torch.no_grad():
            model.independent.bias.fill_(20)
        out = model(torch.randn(5, 3, 16))
        p = out['probabilities']
        self.assertEqual(tuple(p.shape), (5, 2, 9))
        self.assertEqual([EVENTS[k] for k in PAIRED], ['handover_l_r', 'handover_r_l'])
        self.assertTrue((p[..., SINGLE] > .9).all())
        torch.testing.assert_close(p[:, 0, PAIRED], p[:, 1, PAIRED])
        torch.testing.assert_close(p[:, 0, PAIRED], out['shared_handover_direction_logits'].softmax(-1)[:, 1:])
        self.assertTrue((out['seconds_since_start'] >= 0).all())

    def test_fallback_is_explicit(self):
        model = EventHeads(16)
        out = model(torch.randn(3, 3, 16), independent_handover=True)
        torch.testing.assert_close(out['probabilities'][..., PAIRED], out['per_hand_handover_direction_logits'].sigmoid())
        with self.assertRaises(ValueError):
            model(torch.randn(3, 2, 16))
