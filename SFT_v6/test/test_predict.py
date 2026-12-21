from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.inference_runtime import predict_record
from SFT_v6.inspect_p4 import check_archive
from SFT_v6.predict import recordings
from SFT_v6.replay import write_results
from SFT_v6.test.tiny import setup
from SFT_v6.timeline import write_json


class PredictTest(TestCase):
    def test_drop_labels_before_inference(self):
        args = Namespace(video=None, recording_id=None, split='val')
        with TemporaryDirectory() as tmp:
            args.manifest = Path(tmp)/'recordings.json'
            sample = dict(video='a.mp4', id='a', split='val')
            write_json(args.manifest, dict(recordings=[dict(sample, target='poison'),dict(sample, split='test')]))
            self.assertEqual(recordings(args), [sample])
            args.video = Path(tmp)/'a/left.mp4'
            args.split = None
            self.assertEqual(recordings(args)[0]['id'],'a')
            args.recording_id = '..'
            with self.assertRaises(ValueError):
                recordings(args)

    def test_tiny_full_video_and_legacy(self):
        for legacy in (False, True):
            m, reader, ds = setup(legacy)
            m.eval()
            cfg = dict(stage=dict(mode='none'), window=vars(ds.config),
                       resolution=[64,64], visual_context=ds.visual_context,
                       independent_handover=False, legacy=legacy)
            rec = dict(id='test',video=__file__)
            with (patch('SFT_v6.inference_runtime.open_video', return_value=reader),
                  patch('SFT_v6.inference_runtime.video_times', return_value=ds.times['test'])):
                raw = predict_record(m,cfg,{},rec)
                second = predict_record(m,cfg,{},dict(rec,target=object()))
            for name, array in raw.arrays.items():
                np.testing.assert_array_equal(array,second.arrays[name])
            self.assertEqual(len(raw.arrays['query_frames']),12)
            if legacy:
                self.assertIn('bounds', raw.arrays)
                self.assertNotIn('event_start_proximity_logits',raw.arrays)
                raw.arrays['probabilities'].fill(0.)
                raw.arrays['probabilities'][4,0,0] = .9
                raw.arrays['bounds'][4,0,0] = [-5., 200.]
                rows, _, stats = decode(raw,load_config())
                self.assertEqual(rows['left'][0]['frame_number'],[1,24])
                self.assertEqual(stats['clipped_legacy_bounds'],2)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'test'
                write_results(raw,load_config(),path,save_raw=True)
                self.assertEqual(check_archive(path)['queries'],12)
