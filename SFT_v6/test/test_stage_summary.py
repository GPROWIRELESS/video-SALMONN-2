from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from SFT_v6.context_ablation import ablation_sources, oracle_context
from SFT_v6.context_encoder import ContextEncoder, WIDTH, condition
from SFT_v6.evaluation_io import load_split
from SFT_v6.experiment_config import resolve
from SFT_v6.inference_runtime import predict_record
from SFT_v6.multiscale import global_view
from SFT_v6.prediction_io import Predictions
from SFT_v6.stage_summary import StageView
from SFT_v6.test.test_evaluation_io import create_manifest, save_run
from SFT_v6.test.test_stage_context import example
from SFT_v6.test.tiny import setup


class StageSummaryTests(TestCase):
    def test_alignment_padding_shift_and_dropout(self):
        ctx = example()
        text, features = condition(ctx, [0.,.35], local_radius=6, global_summary=True)
        self.assertIn('Global left', text)
        self.assertIn('Local right combined', text)
        self.assertEqual(features.shape, (2, WIDTH+4+49*17))
        self.assertEqual(features[0, WIDTH+4:WIDTH+4+24*17].abs().sum(), 0.)
        self.assertEqual(features[0, WIDTH+4+25*17-1], 1)
        encoder = ContextEncoder(8, local_radius=6)
        encoder(torch.rand(2,3,8), features).sum().backward()
        self.assertGreater(encoder.encoder[0].weight.grad[:,WIDTH:].abs().sum(), 0)
        self.assertEqual(condition(ctx,[0.],training=True, rng=Random(), dropout=1, local_radius=6,
                                   global_summary=True), ('',None))
        self.assertNotEqual(text,condition(ctx,[0.,.35],local_radius=6,
                                           global_summary=True,mode='shuffled_time')[0])

    def test_global_cut_and_clock_transfer(self):
        view = StageView(example(), 7.)
        self.assertAlmostEqual(view.transition_times[0], 3.)
        self.assertEqual(view.at(4.)['left']['all']['label'], 'grab ring')
        axis = np.arange(701)/100
        opts = dict(transition_frames=2, max_frames=6)
        g = global_view(axis, opts, view)
        self.assertEqual(len(set(g['frame_ids'])), 6)
        self.assertIn(axis.searchsorted(view.transition_times[0],side='right'), g['frame_ids'])
        self.assertFalse(np.array_equal(global_view(axis,opts)['frame_ids'],g['frame_ids']))

    def test_validation_only_and_oracle_isolation(self):
        ctx = example()
        records = [dict(id=k, split='val', target=ctx.timeline) for k in ('a','b')]
        self.assertEqual(ablation_sources(records,'shuffled_video')['a']['id'], 'b')
        for split in ('train','test'):
            with self.assertRaises(ValueError):
                ablation_sources([dict(records[0],split=split)], 'oracle')
        oracle = oracle_context(ablation_sources(records,'oracle',dict(recordings=records))['a'],ctx.times,'a')
        self.assertEqual(oracle.at_frame(3,'left')['all']['confidence'],1.)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                oracle.save(root/'leak')
            manifest = create_manifest(root)
            save_run(root/'run', manifest, root/'pred')
            raw = Predictions.load(next((root/'pred').iterdir()))
            raw.metadata.update(stage_mode='predicted', stage_ablation='oracle')
            raw.save(root/'diag')
            with self.assertRaisesRegex(ValueError,'diagnostic'):
                load_split(root/'diag', manifest,'val')

    def test_same_weights_all_modes(self):
        m, reader, _ = setup()
        m.context = ContextEncoder(32, local_radius=6)
        m.eval()
        ctx = example()
        cfg = resolve(experiment='E06')
        cfg['resolution'] = [64,64]
        rec = dict(id='demo', video=__file__, split='val')
        with (patch('SFT_v6.inference_runtime.open_video',return_value=reader),
              patch('SFT_v6.inference_runtime.video_times',return_value=ctx.times),
              patch('SFT_v6.inference_runtime.stage_for_record',return_value=ctx),
              patch.object(m,'forward',wraps=m.forward) as forward):
            for mode in (None, 'empty','shuffled_time','shuffled_video','oracle'):
                donor = ctx.timeline if mode == 'oracle' else dict(rec,id='another')
                raw = predict_record(m,cfg,{},rec,ablation=mode,donor=donor)
                self.assertEqual(raw.metadata.get('stage_ablation'),mode)
                if mode in ('oracle','empty'):
                    self.assertNotIn('stage_timeline',raw.metadata)
                text, numeric = forward.call_args.args[3:]
                self.assertEqual(numeric is None,mode == 'empty')
                self.assertEqual('Global' in text,mode != 'empty')
            with self.assertRaises(ValueError):
                predict_record(m,cfg,{},dict(rec,split='test'),ablation='oracle',donor=ctx.timeline)

    def test_diagnostic_reports_cannot_rank(self):
        from SFT_v6.evaluate import evaluate
        from SFT_v6.select_best import select
        from SFT_v6.test.test_evaluation_io import recording
        from SFT_v6.test.test_decode import fixture
        from SFT_v6.stage_context import digest
        raw = fixture(('drop ring',11,25))
        rec = recording(raw,'val',[('drop ring',11,25)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = create_manifest(root)
            info = dict(split='val', oof=False, manifest_sha256=digest(manifest),
                        recordings=[rec['id']], sources=[dict(stage_ablation='oracle')])
            with patch('SFT_v6.evaluate.load_split',return_value=([(rec,raw)],info)):
                result = evaluate(root/'diag',root/'report',manifest)
            self.assertEqual(result['provenance']['mode'],'exploratory')
            with self.assertRaises(ValueError):
                select([root/'report'],root/'selection',manifest)
