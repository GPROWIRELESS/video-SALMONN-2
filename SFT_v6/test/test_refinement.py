from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.evaluate import refinement_comparison, settings
from SFT_v6.event_dataset import EventDataset
from SFT_v6.event_metrics import EventMetrics
from SFT_v6.experiment_config import resolve
from SFT_v6.inference_runtime import predict_record
from SFT_v6.inspect_p4 import check_archive, ideal_predictions, ideal_refinement
from SFT_v6.prediction_io import Predictions
from SFT_v6.refinement import first_pass, fused
from SFT_v6.replay import write_results
from SFT_v6.sampler import SamplingConfig
from SFT_v6.targets import EventInstance
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_evaluation_io import recording
from SFT_v6.test.tiny import setup

POLICY = resolve(experiment='E07r')['refinement']


def second_pass(raw, events):
    ideal_refinement(raw, events, POLICY)


class RefinementTest(TestCase):
    def test_long_both_ends_sparse_and_checksums(self):
        raw = fixture(('drop ring',40,370), seconds=7)
        second_pass(raw,[EventInstance(1,'drop ring',40,370,('left',))])
        self.assertIn(1,raw.metadata['refinement_indices'])
        self.assertIn(12,raw.metadata['refinement_indices'])
        self.assertNotIn(6,raw.metadata['refinement_indices'])
        self.assertTrue((np.diff(fused(raw).arrays['query_frames'])>0).all())
        rows = decode(raw,load_config())[0]['left']
        self.assertEqual([r['frame_number'] for r in rows], [[40,370]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'scores'
            write_results(raw, load_config(), path, save_raw=True)
            check_archive(path)
            restored = Predictions.load(path)
            self.assertEqual(decode(restored,load_config()),decode(raw,load_config()))
            self.assertIsNone(first_pass(restored).refined)
            (path/'refinement.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'Damaged'):
                Predictions.load(path)

    def test_weak_peak_added_and_isolated_error_suppressed(self):
        raw = fixture()
        raw.arrays['probabilities'][[6,25],0,0] = [.4,.85]
        rec = recording(raw, 'val', [('drop ring',33,53)])
        second_pass(raw,[EventInstance(1,'drop ring',33,53,('left',))])
        data = EventMetrics(load_config(), settings())
        data.add(rec,raw)
        report = refinement_comparison([(rec,raw)],data)
        self.assertEqual(report['delta']['tp'],1)
        self.assertEqual(report['delta']['fp'],-1)
        self.assertEqual(report['added_candidates'],1)

    def test_empty_slow_and_training_mix(self):
        raw = fixture(seconds=12)
        rec = recording(raw,'train',[('drop ring',21,84)])
        ds = EventDataset([rec],'train',times_by_id={rec['id']:raw.times},
                          sampling=SamplingConfig(budget=12),refinement=POLICY)
        self.assertEqual(sum(s.fine for s in ds.samples),3)
        for i,s in enumerate(ds.samples):
            if s.fine:
                self.assertEqual(len(s.window.query_frames),10)
                self.assertEqual(len(s.window.visual_frames),60)
            self.assertEqual(ds[i]['targets']['is_query_inside_event'].any(),s.sample_type == 'positive')
        for fps in (2,8,60):
            raw = ideal_predictions(np.arange(2*fps+1)/fps,[])
            second_pass(raw,[])
            self.assertEqual(raw.metadata['refinement_indices'],[])
            self.assertEqual(decode(raw,load_config())[0]['left'],[])
            raw.arrays['probabilities'][0,0,0] = .9
            second_pass(raw,[])
            self.assertTrue((np.diff(fused(raw).arrays['query_frames'])>0).all())

    def test_tiny_same_weights(self):
        m, reader, ds = setup()
        m.eval()
        cfg = resolve()
        cfg.update(window=vars(ds.config),resolution=[64,64], refinement=dict(
            POLICY,candidate_threshold=.00001,active_threshold=.00002))
        with (patch('SFT_v6.inference_runtime.open_video',return_value=reader),
              patch('SFT_v6.inference_runtime.video_times',return_value=ds.times['test'])):
            rec = dict(id='test', video=__file__)
            raw = predict_record(m,cfg,{},rec)
            before = predict_record(m,cfg,{},rec,refine=False)
            self.assertTrue(raw.metadata['refinement_indices'])
            self.assertEqual(decode(first_pass(raw),load_config()),decode(before,load_config()))
            with self.assertRaises(ValueError):
                predict_record(m,resolve(),{},rec,refine=True)

    def test_weak_evidence_required_at_transitions(self):
        from SFT_v6.refinement import fine_config, select_windows
        from SFT_v6.windows import regular_windows
        raw = fixture(seconds=5)
        grid = regular_windows(raw.times, fine_config(POLICY))
        self.assertFalse(select_windows(raw, grid, POLICY, [2.25]))
        raw.arrays['probabilities'][:,0,0] = .32
        self.assertNotIn(4,select_windows(raw, grid, POLICY))
        self.assertIn(4,select_windows(raw, grid, POLICY,[2.25]))
