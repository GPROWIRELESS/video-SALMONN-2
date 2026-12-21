from unittest import TestCase

import torch

from SFT_v6.context_encoder import condition
from SFT_v6.event_loss import event_loss
from SFT_v6.legacy_event import legacy_loss, legacy_weights
from SFT_v6.test.test_stage_context import example
from SFT_v6.test.tiny import setup
from SFT_v6.visual_cache import VisualCache


class ModelTest(TestCase):
    def test_real_backbone_class_gradients_and_cache(self):
        m, reader, ds = setup()
        item = ds[0]
        inputs = item['inputs']
        text, context = condition(example(), inputs['queries']['timestamps'])
        out = m(inputs, reader, 'video', text, context)
        loss = event_loss(out, item['targets'], inputs['queries'])['total']
        loss.backward()
        for module in (m.heads, m.context, m.backbone):
            gradients = [p.grad for p in module.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum() for g in gradients), 0)
        self.assertTrue(all(p.grad is None for p in m.backbone.parameters() if not p.requires_grad))
        self.assertFalse(m.backbone.get_base_model().model.visual.training)
        m.eval()
        with torch.no_grad():
            raw = m(inputs, reader, 'video')
            m.cache = VisualCache(ram_mb=2)
            cold = m(inputs, reader, 'video')
            hot = m(inputs, reader, 'video')
            self.assertEqual(m.cache.hits, 2)
            for k in raw:
                torch.testing.assert_close(raw[k], cold[k], atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(cold[k], hot[k], rtol=0, atol=0)

    def test_legacy_control(self):
        m, reader, ds = setup(legacy=True)
        item = ds[0]
        out = m(item['inputs'], reader, 'video')
        self.assertEqual(out['logits'].shape, (4, 2, 9, 2))
        loss = legacy_loss(out, item['targets'], legacy_weights(ds), item['inputs']['window']['frame_count'])
        self.assertTrue(torch.isfinite(loss['total']))
        loss['total'].backward()
        self.assertGreater(m.heads.regressor[-1].weight.grad.abs().sum(), 0)

    def test_legacy_matches_full_vocabulary_and_p2_labels(self):
        from SFT_v6.legacy_event import LegacyHeads
        torch.manual_seed(91)
        layer = torch.nn.Linear(12, 64, bias=False)
        head = LegacyHeads(12, [7, 23])
        states = torch.randn(2, 18, 12)
        output = head(states, layer, [11, 22], 80)
        full = layer(states.view(2, 2, 9, 12))
        torch.testing.assert_close(output['logits'], full[..., [7, 23]])
        self.assertEqual(output['bounds'].shape, (2, 2, 9, 2))
