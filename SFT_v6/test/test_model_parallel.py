import os
from unittest import TestCase
from unittest.mock import patch

import torch

from SFT_v6.checkpoint import rng_state
from SFT_v6.experiment_config import resolve
from SFT_v6.model_runtime import placement, resolve_model


class ModelParallel(TestCase):
    def setUp(self):
        self.cfg = resolve(experiment='E00')
        self.cfg['model'] = resolve_model(self.cfg['model'])
        self.device = torch.device('cuda:0')

    @patch.dict(os.environ, WORLD_SIZE='1')
    @patch('torch.cuda.device_count', return_value=2)
    def test_decoder_split(self, count):
        mapping = placement(self.cfg, self.device)
        self.assertEqual(mapping['model.visual'], 0)
        self.assertEqual(mapping['lm_head'], 0)
        self.assertEqual(mapping['model.language_model.norm'], 0)
        self.assertEqual([mapping[f'model.language_model.layers.{i}'] for i in range(64)],
                         [0]*29 + [1]*35)
        with self.assertRaises(ValueError):
            placement(self.cfg, torch.device('cuda:1'))
        with self.assertRaises(ValueError):
            placement(dict(self.cfg, world_size=2), self.device)
        with patch.dict(os.environ, WORLD_SIZE='2'), self.assertRaises(ValueError):
            placement(self.cfg, self.device)

    @patch('torch.cuda.device_count', return_value=1)
    def test_missing_gpu(self, count):
        with self.assertRaises(ValueError):
            placement(self.cfg, self.device)
        self.assertEqual(placement(dict(self.cfg, model_parallel_gpus=1), self.device), {'': 0})

    @patch('torch.cuda.get_rng_state', side_effect=[b'first', b'second'])
    def test_rng_pair(self, get_state):
        state = rng_state(self.device, 2)
        self.assertEqual((state['gpu'], state['gpu1']), (b'first', b'second'))
