from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.calibrate import calibrate
from SFT_v6.evaluate import evaluate
from SFT_v6.evaluation_io import fold_settings, load_split
from SFT_v6.make_folds import make_folds
from SFT_v6.mine import mine
from SFT_v6.select_best import select
from SFT_v6.test.test_calibrate import GRID
from SFT_v6.test.test_evaluation_io import clock_patch, create_manifest, save_run
from SFT_v6.timeline import read_json, write_json


class ProvenanceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = create_manifest(self.root)
        self.grid = self.root/'grid.yaml'
        write_json(self.grid, GRID)
        clock = clock_patch()
        clock.start()
        self.addCleanup(clock.stop)

    def folds(self, epochs=(1, 1)):
        for fold, epoch in zip(make_folds(read_json(self.manifest), 2), epochs):
            name = f"fold-{fold['fold']}"
            path = self.root/'folds'/(name+'.json')
            write_json(path, fold)
            save_run(self.root/name, path, self.root/'oof'/name, epoch=epoch)

    def test_no_validation_recycling(self):
        root, manifest = self.root, self.manifest
        self.folds()
        save_run(root/'model', manifest, root/'val')
        save_run(root/'trainer', manifest, root/'train', 'train')
        calibrate(root/'val', root/'explore', manifest, exploratory=True, config=self.grid)
        path = root/'explore/calibrated_decoder.yaml'
        report = evaluate(root/'val', root/'report', manifest, path)
        self.assertEqual(report['provenance']['mode'], 'exploratory')
        for decoder in [path, root/'report/decoder_config.yaml']:
            with self.assertRaisesRegex(ValueError, 'ancestry'):
                calibrate(root/'oof', root/'bad', manifest, folds_dir=root/'folds',
                          config=self.grid, decoder=decoder)
            with self.assertRaisesRegex(ValueError, 'ancestry'):
                mine(root/'train', root/'bad', manifest, decoder=decoder)
        report['provenance']['mode'] = 'oof'
        write_json(root/'report/metrics.json', report)
        with self.assertRaisesRegex(ValueError, 'ancestry'):
            select([root/'report'], root/'bad', manifest)
        self.assertFalse((root/'bad').exists())

    def test_multistep_and_tampered_ancestor(self):
        root, manifest = self.root, self.manifest
        self.folds()
        kwargs = dict(config=self.grid, folds_dir=root/'folds')
        calibrate(root/'oof', root/'a', manifest, **kwargs)
        meta = calibrate(root/'oof', root/'b', manifest, decoder=root/'a/calibrated_decoder.yaml', **kwargs)
        self.assertEqual([s['mode'] for s in meta['decoder_lineage']], ['fixed', 'oof', 'oof'])
        save_run(root/'model', manifest, root/'val')
        decoder = root/'b/calibrated_decoder.yaml'
        evaluate(root/'val', root/'report', manifest, decoder)
        best = select([root/'report'], root/'selected', manifest)
        self.assertEqual(best['decoder_lineage'], meta['decoder_lineage'])
        meta['decoder_lineage'][1]['split'] = 'val'
        write_json(root/'b/calibration_metadata.json', meta)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            evaluate(root/'val', root/'bad', manifest, decoder)

    def test_training_recipe_comparison(self):
        cfg = dict(training_fold=1, stage=dict(mode='none', caches=['a']), stage_files={}, init_adapter=None,
                   initialization='base', resolution=[256, 192], visual_context={'temporal': False},
                   epochs=4, accumulation=4, world_size=2, seed=1)
        original = fold_settings(cfg, 'epoch-2')
        self.assertEqual(original, fold_settings(dict(cfg, training_fold=2,
                         stage=dict(mode='none', caches=['b'])), 'epoch-2'))
        for change in (dict(resolution=[320, 240]), dict(epochs=5), dict(seed=9), dict(accumulation=2),
                       dict(visual_context={'temporal': True}), dict(initialization='stage', stage_init_epoch=1,
                                                                  init_adapter=dict(fps=8))):
            self.assertNotEqual(original, fold_settings(cfg | change, 'epoch-2'))

    def test_mixed_epochs(self):
        self.folds((1, 2))
        with self.assertRaisesRegex(ValueError, 'Mixed fold settings'):
            load_split(self.root/'oof', self.manifest, 'train', folds_dir=self.root/'folds')

    def test_recheck_files_and_semantic_prompt(self):
        root, manifest = self.root, self.manifest
        run = root/'run'
        save_run(run, manifest, root/'val')
        evaluate(root/'val', root/'report', manifest)
        (run/'prompt.yaml').write_text('# harmless formatting\nprompt: tiny\n')
        select([root/'report'], root/'valid', manifest)
        for path in (run/'prompt.yaml', run/'config.json', run/'checkpoints/epoch-1/adapter_config.json',
                     run/'checkpoints/epoch-1/adapter_model.safetensors', run/'checkpoints/epoch-1/event_heads.pt'):
            with self.subTest(file=path):
                original = path.read_bytes()
                if path.name == 'event_heads.pt':
                    path.unlink()
                else:
                    path.write_text('prompt: modified\n' if path.suffix == '.yaml' else '{}')
                with self.assertRaises(ValueError):
                    select([root/'report'], root/'bad', manifest)
                self.assertFalse((root/'bad').exists())
                path.write_bytes(original)
