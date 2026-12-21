from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.calibrate import calibrate, precision_recall, search
from SFT_v6.decode_config import load_config
from SFT_v6.evaluate import evaluate
from SFT_v6.make_folds import make_folds
from SFT_v6.select_best import select
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_evaluation_io import clock_patch, create_manifest, recording, save_run
from SFT_v6.timeline import read_json, write_json

GRID = dict(on_threshold=[.4, .8], off_threshold=[.3], max_gap_seconds=[.2],
            allow_single_peak=[True, False], min_instances=1, min_recordings=1)


class CalibrationTests(TestCase):
    def test_threshold_preserves_recall(self):
        event = ('drop ring', 22, 50)
        raw = fixture(event)
        raw.arrays['probabilities'][20, 0, 0] = .6
        pairs = [(recording(raw, events=[event]), raw)]
        selected, rows, support = search(pairs, load_config(), GRID)
        self.assertEqual(selected['per_class']['drop ring']['on_threshold'], .8)
        self.assertEqual(support['support']['drop ring']['instances'], 1)
        self.assertTrue(all(r['tp'] == 1 and r['fp'] == 0 for r in rows if r['selected']))
        self.assertEqual(len([r for r in precision_recall(pairs) if r['label']=='drop ring']), 3)

    def test_handover_counts_once_and_rare_fallback(self):
        event = ('handover_l_r', 22, 50)
        pairs = [(recording(fixture(event), events=[event]), fixture(event))]
        _, _, report = search(pairs, load_config(), dict(GRID, min_instances=2))
        self.assertEqual(report['support']['handover_l_r']['instances'], 1)
        self.assertIn('handover_l_r', report['shared_labels'])

    def test_fold_partition_and_exploration(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            config = root/'grid.yaml'
            write_json(config, GRID)
            for fold in make_folds(read_json(manifest), 2):
                name = 'fold-'+str(fold['fold'])
                path = root/'folds'/(name+'.json')
                write_json(path, fold)
                save_run(root/name, path, root/'oof'/name)
            meta = calibrate(root/'oof', root/'official', manifest, folds_dir=root/'folds', config=config)
            self.assertTrue(meta['oof'])
            save_run(root/'event', manifest, root/'val')
            with self.assertRaises(ValueError):
                calibrate(root/'val', root/'bad', manifest)
            calibrate(root/'val', root/'dev', manifest, exploratory=True, config=config)
            result = evaluate(root/'val', root/'eval', manifest, root/'dev/calibrated_decoder.yaml')
            self.assertEqual(result['provenance']['mode'], 'exploratory')
            with self.assertRaises(ValueError):
                select([root/'eval'], root/'selection', manifest)
            result = evaluate(root/'val', root/'eligible', manifest, root/'official/calibrated_decoder.yaml')
            self.assertEqual(result['provenance']['mode'], 'oof')
            selected = select([root/'eligible'], root/'selected', manifest)
            self.assertEqual(selected['mode'], 'oof')

    def test_exclude_seen_stage_initialization(self):
        from SFT_v6.evaluation_io import check_upstream
        from SFT_v6.stage_context import digest
        with TemporaryDirectory() as d:
            root = Path(d)
            manifest = create_manifest(root)
            ckpt = root/'epoch-1'
            ckpt.mkdir()
            weight = ckpt/'adapter_model.safetensors'
            weight.write_bytes(b'fake')
            write_json(root/'config.json', dict(manifest_sha256=digest(manifest)))
            cfg = dict(initialization='stage', init_adapter=dict(checkpoint=str(ckpt), sha256=digest(weight)))
            fold = make_folds(read_json(manifest), 2)[0]
            with self.assertRaisesRegex(ValueError, 'outside allowed'):
                check_upstream(cfg, fold, [])
