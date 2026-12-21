from unittest import TestCase

import numpy as np
import torch

from SFT_v6.event_heads import EventHeads
from SFT_v6.event_loss import event_loss
from SFT_v6.targets import event_targets, EventInstance
from SFT_v6.windows import regular_windows, window_inputs


class LossTest(TestCase):
    def sample(self, events, index=1):
        times = np.arange(401)/60
        window = regular_windows(times)[index]
        queries = window_inputs(times, window)['queries']
        queries['frame_seconds'] = np.full(len(window.query_frames), 1/60)
        targets = event_targets(times, window, events)
        out = EventHeads(16)(torch.randn(len(window.query_frames), 3, 16))
        return out, targets, queries

    def test_invisible_and_continuation(self):
        out, target, q = self.sample([EventInstance(1, 'drop ring', 1, 400, ('left',))])
        l = event_loss(out, target, q)
        self.assertEqual(l['distance'].item()+l['temporal_iou'].item(), 0.)
        self.assertGreater(l['continuation'].item(), 0)
        for key in ('event_continues_before_visual_window_logits', 'event_continues_after_visual_window_logits', 'seconds_since_start', 'seconds_until_end'):
            out[key].retain_grad()
        l['total'].backward()
        self.assertLess(out['event_continues_before_visual_window_logits'].grad.sum(), 0)
        self.assertLess(out['event_continues_after_visual_window_logits'].grad.sum(), 0)
        self.assertEqual(out['seconds_since_start'].grad.abs().sum(), 0)
        self.assertEqual(out['seconds_until_end'].grad.abs().sum(), 0)

    def test_only_start_visible(self):
        out, t, q = self.sample([EventInstance(1, 'drop ring', 69, 400, ('right',))])
        a, b = torch.autograd.grad(event_loss(out, t, q)['distance'],
                                   [out['seconds_since_start'], out['seconds_until_end']])
        self.assertGreater(a.abs().sum(), 0)
        self.assertEqual(b.abs().sum(), 0)

    def test_perfect_iou(self):
        out, t, q = self.sample([EventInstance(1, 'drop ring', 62, 110, ('left',))])
        out['seconds_since_start'] = torch.tensor(t['seconds_since_event_start'])
        out['seconds_until_end'] = torch.tensor(t['seconds_until_event_end'])
        loss = event_loss(out, t, q)
        self.assertTrue(t['loss_mask']['temporal_iou'].any())
        self.assertEqual(loss['temporal_iou'].item(), 0)
        self.assertEqual(loss['distance'].item(), 0)

    def test_negative_and_padding(self):
        out, t, q = self.sample([])
        l = event_loss(out, t, q)
        self.assertGreater(l['boundary'], 0)
        self.assertTrue(torch.isfinite(l['total']))
        self.assertEqual(l['continuation'], 0)
        q['valid_mask'][:] = False
        l = event_loss(out, t, q)
        self.assertEqual(l['total'], 0)
        l['total'].backward()

    def test_paired_and_unpaired(self):
        for hands in [('left',), ('left', 'right')]:
            out, t, q = self.sample([EventInstance(1, 'handover_r_l', 1, 300, hands)])
            loss = event_loss(out, t, q)
            if len(hands) == 2:
                expected = -out['shared_handover_direction_logits'].log_softmax(-1)[:, 2].mean()
                torch.testing.assert_close(expected, loss['direction'])
                self.assertEqual(loss['fallback'], 0)
            else:
                self.assertGreater(loss['fallback'], 0)
                self.assertEqual(loss['direction'], 0)
