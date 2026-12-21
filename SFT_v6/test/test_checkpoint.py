import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from peft import get_peft_model_state_dict

from SFT_v6 import checkpoint
from SFT_v6.model_runtime import initialize_lora
from SFT_v6.stage_context import digest
from SFT_v6.test.tiny import setup


class CheckpointTest(TestCase):
    def test_roundtrip(self):
        m, _, _ = setup()
        cpu = torch.device('cpu')
        optim = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 3)
        for group in optim.param_groups:
            for p in group['params']:
                p.grad = torch.ones_like(p)
        optim.step()
        scheduler.step()
        expected = {k: v.clone() for k, v in m.named_parameters() if v.requires_grad}
        with TemporaryDirectory() as tmp:
            path = checkpoint.save(tmp, m, optim, scheduler, 1, 4, [checkpoint.rng_state(cpu)])
            self.assertEqual(checkpoint.latest(tmp), path)
            self.assertFalse((path/'model.safetensors').exists())
            rand = random.random(), torch.rand(1)
            for k, p in m.named_parameters():
                if p.requires_grad:
                    p.detach().zero_()
            optim.state.clear()
            initial = dict(checkpoint=path, sha256=digest(path/'adapter_model.safetensors'))
            initialize_lora(m.backbone, initial)
            self.assertTrue(any(v.abs().sum() for v in get_peft_model_state_dict(m.backbone).values()))
            self.assertEqual(m.heads.direction.weight.abs().sum(), 0)
            with self.assertRaises(ValueError):
                initialize_lora(m.backbone, dict(initial, sha256='changed'))
            self.assertEqual(checkpoint.restore(path, m, optim, scheduler, cpu, 0, 1), (1, 4))
            self.assertEqual(random.random(), rand[0])
            torch.testing.assert_close(torch.rand(1), rand[1])
            self.assertTrue(optim.state)
            for k, p in m.named_parameters():
                if p.requires_grad:
                    torch.testing.assert_close(p, expected[k])
            self.assertEqual(scheduler.last_epoch, 1)

    def test_reject_wrong_adapter(self):
        from SFT_v6.model_runtime import init_adapter_info
        from SFT_v6.timeline import write_json
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_json(path/'input_config.json', dict(task_mode='event'))
            with self.assertRaisesRegex(ValueError, 'Stage-only'):
                init_adapter_info(path, tmp)
            write_json(path/'input_config.json', dict(task_mode='stage', model=tmp))
            write_json(path/'adapter_config.json', dict(base_model_name_or_path=tmp))
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                init_adapter_info(path, tmp)

    def test_inference_weights_only(self):
        m, _, _ = setup()
        expected = {k:v.clone() for k,v in m.named_parameters() if v.requires_grad}
        optim = torch.optim.AdamW(m.parameters())
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 1)
        with TemporaryDirectory() as tmp:
            path = checkpoint.save(tmp, m, optim, scheduler, 1, 1, [])
            for file in ('optimizer.pt', 'scheduler.pt', 'rng_state.pt', 'training_state.json'):
                (path/file).unlink()
            for p in m.parameters():
                if p.requires_grad:
                    p.detach().zero_()
            checkpoint.load_for_inference(path, m)
            self.assertFalse(m.training)
            self.assertFalse(any(p.requires_grad for p in m.parameters()))
            for k, p in m.named_parameters():
                if k in expected:
                    torch.testing.assert_close(p, expected[k])
            (path/'context_encoder.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'context encoder'):
                checkpoint.load_for_inference(path, m)
