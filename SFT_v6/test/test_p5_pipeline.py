from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from SFT_v6 import checkpoint
from SFT_v6.evaluate import evaluate
from SFT_v6.event_dataset import EventDataset
from SFT_v6.inference_runtime import load_model, predict_record
from SFT_v6.joint_data import STAGES, interval
from SFT_v6.mine import mine
from SFT_v6.prediction_io import Predictions
from SFT_v6.prompt_loader import load_prompt, prompt_hash, save_prompt
from SFT_v6.sampler import SamplingConfig
from SFT_v6.select_best import select
from SFT_v6.stage_context import digest
from SFT_v6.test.test_evaluation_io import create_manifest, clock_patch, save_run
from SFT_v6.test.tiny import setup
from SFT_v6.timeline import HERE, TRACKS, read_json, write_json


class PipelineTests(TestCase):
    def test_tiny_event_checkpoint_through_selection(self):
        model, reader, ds = setup()
        axis = ds.times['test']
        opt = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3)
        with TemporaryDirectory() as d:
            root = Path(d)
            manifest = create_manifest(root)
            primary = read_json(manifest)
            for record in primary['recordings']:
                record.update(frames=24, source_fps=8, target={
                    h: {k: [interval('unknown', 1, 24)] for k in (*STAGES, 'events')} for h in TRACKS})
                record['target']['left']['events'] = [interval('drop ring', 1, 6), interval('unknown', 7, 24)]
            write_json(manifest, primary)
            run = root/'run'
            cfg = dict(prompt_sha256=prompt_hash(load_prompt(HERE/'prompts/v6_32b/event.yaml')),
                       rank=2, alpha=4, model='tiny', initialization='base', init_adapter=None,
                       fixed_windows=0, manifest_sha256=digest(manifest), stage_files={},
                       window=vars(ds.config), resolution=[64, 64], visual_context=ds.visual_context,
                       legacy=False, independent_handover=False, stage=dict(mode='none'))
            write_json(run/'manifest.json', primary)
            write_json(run/'config.json', cfg)
            save_prompt(run/'prompt.yaml', load_prompt(HERE/'prompts/v6_32b/event.yaml'))
            path = checkpoint.save(run/'checkpoints', model, opt, scheduler, 1, 2, [])
            with patch('SFT_v6.inference_runtime.build', return_value=model):
                restored, config, provenance = load_model(path, torch.device('cpu'))
            rec = next(r for r in primary['recordings'] if r['split']=='val')
            with (patch('SFT_v6.inference_runtime.open_video', return_value=reader),
                  patch('SFT_v6.inference_runtime.video_times', return_value=axis)):
                raw = predict_record(restored, config, provenance, rec)
            raw.save(root/'pred'/rec['id'])
            with patch('SFT_v6.evaluation_io.source_times', return_value=axis):
                result = evaluate(root/'pred', root/'eval', manifest)
            self.assertEqual(result['event_micro']['support'], 1)
            self.assertEqual(select([root/'eval'], root/'selection', manifest)['checkpoint'], str(path))

    def test_mining_back_into_sampler(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            save_run(root/'run', manifest, root/'train', 'train')
            records = [r for r in read_json(manifest)['recordings'] if r['split'] == 'train']
            times = {}
            for r in records:
                rid = r['id']
                raw = Predictions.load(root/'train'/rid)
                times[rid] = raw.times
                raw.arrays['probabilities'][27, 0, 0] = .88
                raw.save(root/'altered'/rid)
            stats = mine(root/'altered', root/'mined', manifest)
            self.assertEqual(stats['selected'], 2)
            conf = SamplingConfig(hard_negative_fraction=.3,
                                  hard_negative_manifest=str(root/'mined/hard_negatives.json'))
            ds = EventDataset(records, 'train', times_by_id=times, sampling=conf)
            self.assertEqual(sum(s.sample_type == 'hard_negative' for s in ds.samples), 2)
            from SFT_v6.inspect_p3 import inspect
            from SFT_v6.train import configuration
            cfg = configuration(HERE/'configs/p3_event_32b.yaml', base=True)
            cfg['sampling'].update(vars(conf))
            # Synthetic video files have no pixels. Exercise the real sampler and preflight.
            with (patch('SFT_v6.event_dataset.open_video'), patch('SFT_v6.inspect_p3.open_video'),
                  patch('SFT_v6.event_dataset.video_times', return_value=raw.times),
                  patch('SFT_v6.inspect_p3.VideoProcessor') as processor):
                processor.return_value.inputs.return_value = (
                    dict(video_grid_thw=torch.ones((1, 3), dtype=torch.int), input_ids=torch.ones(1)), [0])
                processor.return_value.pixels.return_value = [0]
                report = inspect(cfg, manifest)
            self.assertEqual(report['windows'], len(ds))
            self.assertEqual(cfg['hard_negative_sha256'], digest(conf.hard_negative_manifest))

    def test_fold_validation_uses_training_oof_context(self):
        from SFT_v6.inference_runtime import stage_for_record
        from SFT_v6.test.test_stage_context import example
        ctx = example()
        ctx.metadata.update(video_sha256=digest(__file__), fold=1, fixed_epoch=4, training_ids=['other'],
                            prediction_source='oof')
        cfg = dict(stage=dict(mode='predicted'), training_fold=1)
        rec = dict(id='demo', video=__file__, split='val')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            ctx.save(path/'demo')
            write_json(path/'index.json', dict(demo=digest(path/'demo/metadata.json')))
            write_json(path/'metadata.json', dict(ctx.metadata, schema=1, index_sha256=digest(path/'index.json')))
            self.assertEqual(stage_for_record(rec, cfg, [path]).metadata, ctx.metadata)
            with self.assertRaisesRegex(ValueError, 'outer fold'):
                stage_for_record(rec, dict(cfg, training_fold=2), [path])
