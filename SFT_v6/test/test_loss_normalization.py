from unittest import TestCase
from unittest.mock import patch

import torch

from SFT_v6.event_loss import event_loss
from SFT_v6.loss_normalization import EpochNormalization
from SFT_v6.targets import EventInstance
from SFT_v6.test import test_event_loss
from SFT_v6.test.tiny import setup
from SFT_v6.timeline import HERE
from SFT_v6.train import configuration, optimization, train_epoch


class NormalizationTests(TestCase):
    def test_copy_invariance_including_gradients(self):
        """Replicating a window must not multiply its total gradient."""
        sample = test_event_loss.LossTest().sample
        for label, hands in [('drop ring', ('left',)), ('handover_r_l', ('left', 'right'))]:
            out, t, q = sample([EventInstance(1, label, 62, 110, hands)])
            for replicas in (1, 5, 10):
                plan = EpochNormalization([('a', t, q['valid_mask'])]*replicas)
                losses = event_loss(out, t, q, normalization=plan, recording_id='a')
                components = torch.stack(list(losses.values()))*replicas
                grads = torch.autograd.grad(components[0], tuple(v for k, v in out.items()
                                            if k != 'probabilities'), retain_graph=True)
                if replicas == 1:
                    expected, original = components, grads
                else:
                    torch.testing.assert_close(components, expected)
                    torch.testing.assert_close(grads, original)

    def test_recording_local_ids_and_visible_endpoints(self):
        sample = test_event_loss.LossTest().sample
        rows = []
        for rid, last, copies in [('a', 108, 1), ('b', 340, 10)]:
            _, t, q = sample([EventInstance(1, 'drop ring', 64, last, ('left',))])
            rows.extend([(rid, t, q['valid_mask'])]*copies)
        plan = EpochNormalization(rows, fractions={'single': .2, 'start_heat': .1})
        for rid, copies in [('a', 1), ('b', 10)]:
            _, t, valid = next(row for row in rows if row[0] == rid)
            w = plan.weights(rid, t, valid)
            self.assertAlmostEqual(w['continuation'].sum()*copies, .5, places=6)
            self.assertAlmostEqual(w['start_distance'].sum()*copies, .5, places=6)
            self.assertAlmostEqual(w['end_distance'].sum()*copies, float(rid=='a'), places=6)
            self.assertAlmostEqual(w['temporal_iou'].sum()*copies, float(rid=='a'), places=6)
            self.assertAlmostEqual(w['single'][:, 0, 0][t['instance_id'][:, 0, 0] > 0].sum()*copies,
                                   .1, places=6)
            self.assertAlmostEqual(w['start_heat'][t['start_proximity_id'] > 0].sum()*copies, .05, places=6)

    def test_shared_and_independent_masks(self):
        _, t, q = test_event_loss.LossTest().sample([EventInstance(1, 'handover_l_r', 62, 110, ('left','right'))])
        q['valid_mask'][0] = False
        row = ('x', t, q['valid_mask'])
        for independent in (False, True):
            plan = EpochNormalization([row], independent=independent)
            w = plan.weights(*row)
            self.assertAlmostEqual(float(w['direction'].sum()), float(not independent), places=6)
            self.assertAlmostEqual(float(w['fallback'].sum()), float(independent), places=6)
            self.assertTrue(all(not v[0].any() for v in w.values()))

    def test_padding_and_accumulation_match_single_process(self):
        """Average unmodified per-rank gradients for a 3-window, 2-rank final batch."""
        model, reader, ds = setup()
        ds.videos['test'] = __file__
        cfg = configuration(HERE/'configs/p3_smoke.yaml', base=True)
        cfg['clip'] = 1e5
        # No stochastic layers or parameter updates for this gradient comparison.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
        from contextlib import nullcontext
        model.no_sync = nullcontext
        def grad(rank, size, accumulation):
            cfg['accumulation'] = accumulation
            opt, sch = optimization(model, cfg, 1)
            with (patch('SFT_v6.train.open_video', return_value=reader),
                  patch('SFT_v6.train.dist.all_reduce'), patch.object(opt, 'step'), patch.object(sch, 'step')):
                train_epoch(model, ds, cfg, opt, sch, 0, 0, rank, size)
            return torch.cat([p.grad.flatten() for p in model.heads.parameters()]).clone()
        full = grad(0, 1, 3)
        torch.testing.assert_close(grad(0, 1, 5), full)
        torch.testing.assert_close((grad(0, 2, 2)+grad(1, 2, 2))/2, full, atol=1e-6, rtol=1e-5)
