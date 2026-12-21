from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from SFT_v6.decode_config import load_config
from SFT_v6.event_dataset import EventDataset
from SFT_v6.event_heads import EventHeads, SINGLE
from SFT_v6.loss_normalization import EpochNormalization
from SFT_v6.event_loss import event_loss
from SFT_v6.joint_data import EVENTS, STAGES, interval
from SFT_v6.mine import candidates
from SFT_v6.prompt_loader import load_prompt
from SFT_v6.sampler import SamplingConfig
from SFT_v6.targets import HANDOVERS
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_evaluation_io import recording
from SFT_v6.timeline import HERE, TRACKS, write_json

GRID = load_prompt(HERE/'configs/p7_mining.yaml')


def sample(label, other):
    raw = fixture(seconds=8)
    raw.metadata['stage_timeline'] = {
        h:{k:[interval(labels[0], 1, 480)] for k,labels in STAGES.items()} for h in TRACKS}
    raw.metadata['stage_metadata'] = dict(prediction_source='oof')
    raw.arrays['probabilities'][11, 0, EVENTS.index(label)] = .8
    if label in HANDOVERS:
        raw.arrays['probabilities'][11, 1, EVENTS.index(label)] = .8
    rec = recording(raw, 'train', [(other, 61, 118), (label, 245, 279)])
    return raw, rec


class MatchedNegatives(TestCase):
    def test_other_class_and_reverse_handover(self):
        for label, other, reason in [('drop ring','PSM hit spikes','other_class'), (*HANDOVERS,'reverse')]:
            raw, rec = sample(label, other)
            rows, _ = candidates([(rec,raw)], load_config(), GRID)
            self.assertEqual([r['reason'] for r in rows], [reason])
            self.assertEqual(rows[0]['matched_positive']['recording'], rec['id'])
            proof = dict(split='train', recordings=[rec['id']], sources=[dict(window=raw.metadata['window'])])
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'hard.json'
                write_json(path, dict(schema=1, provenance=proof, mining=GRID, samples=rows))
                sampling = SamplingConfig(hard_negative_manifest=str(path), hard_negative_fraction=.3,
                                          hard_negative_weight=2.)
                ds = EventDataset([rec],'train',times_by_id={rec['id']:raw.times},sampling=sampling)
                item = next(x for x in ds if x['sampling']['sample_type']=='hard_negative')
                t, q = item['targets'], item['inputs']['queries']
                self.assertTrue(t['is_query_inside_event'][:,0,EVENTS.index(other)].any())
                self.assertTrue((t['negative_multiplier'][:,0,EVENTS.index(label)] == 2).all())
                self.assertEqual(t['negative_multiplier'][:,1,:].max(), 1)
                out = EventHeads(8)(torch.randn(len(q['frame_ids']),3,8))
                self.assertFalse(t['loss_mask']['classification'][:,1,EVENTS.index(label)].any())
                plan = EpochNormalization.from_dataset(ds)
                def weights(row):
                    return plan.weights(rec['id'],row['targets'],row['inputs']['queries']['valid_mask'])
                w = weights(item)
                if reason == 'reverse':
                    self.assertTrue(w['direction'].any())
                    self.assertFalse(w['fallback'].any())
                    self.assertFalse(w['single'].any())
                else:
                    k = SINGLE.index(EVENTS.index(label))
                    bg = next(x for x in ds if x['sampling']['sample_type']=='background')
                    np.testing.assert_allclose(w['single'][:,0,k],2*weights(bg)['single'][:,0,k])
                    self.assertFalse(w['single'][:,1].any())
                for key in ('single','direction'):
                    self.assertAlmostEqual(sum(float(weights(x)[key].sum()) for x in ds),1.,places=5)
                loss = event_loss(out,t,q,normalization=plan,recording_id=rec['id'])
                loss['total'].backward()
                rows[0]['label'] = other
                write_json(path, dict(schema=1, provenance=proof, mining=GRID, samples=rows))
                with self.assertRaises(ValueError):
                    EventDataset([rec],'train',times_by_id={rec['id']:raw.times},sampling=sampling)

    def test_requires_matching_predicted_stage(self):
        raw, rec = sample('drop ring', 'PSM hit spikes')
        raw.metadata['stage_timeline']['left']['all'] = [
            interval('grab ring',1,180), interval('reach ring',181,480)]
        rows, review = candidates([(rec,raw)], load_config(), GRID)
        self.assertFalse(rows)
        self.assertEqual(review[0]['exclusion'],'no_same_stage_positive')
        raw.metadata['stage_metadata']['prediction_source'] = 'in_sample'
        with self.assertRaises(ValueError):
            candidates([(rec,raw)], load_config(), GRID)
