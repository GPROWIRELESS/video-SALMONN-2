from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from SFT_v6.build_stage_context import build_record, read_predictions, select_records, stage_run
from SFT_v6.joint_data import STAGES, load_manifest
from SFT_v6.make_folds import make_folds, validate_folds
from SFT_v6.prompt_loader import default_prompt_path
from SFT_v6.timeline import ROOT, TRACKS


class IntegrityTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT/'output/joint_sft_v5/manifest.json'
        if cls.path.exists():
            cls.manifest = load_manifest(cls.path)

    def test_prompts(self):
        for model in ('32B', '8B'):
            for task in ('event', 'stage', 'joint'):
                path = default_prompt_path(task, model)
                self.assertEqual(path, ROOT/'SFT_v6/prompts'/f'v5_{model.lower()}'/f'{task}.yaml')
                self.assertEqual(path.read_bytes(), (ROOT/'SFT_v5/prompts'/path.parent.name/path.name).read_bytes())

    def test_folds(self):
        if not self.path.exists():
            self.skipTest('Requires existing v5 manifest')
        folds = make_folds(self.manifest, 4)
        validate_folds(self.manifest, folds)
        with self.assertRaises(ValueError):
            validate_folds(self.manifest, folds[:-1])
        with self.assertRaises(ValueError):
            validate_folds(self.manifest, [folds[0], *folds[:3]])
        folds[0]['recordings'][0]['video'] = 'other'
        with self.assertRaises(ValueError):
            validate_folds(self.manifest, folds)
        with self.assertRaises(ValueError):
            select_records(self.manifest, ['test'])
        with self.assertRaises(ValueError):
            select_records(self.manifest, ['val'], fold=1)

    def test_only_actual_holdouts_are_selected(self):
        if not self.path.exists():
            self.skipTest('Requires existing v5 manifest')
        ids = []
        for fold in range(1, 5):
            records, training = select_records(self.manifest, ['train'], self.path.parent/'folds', fold)
            held = {r['id'] for r in records}
            self.assertEqual(len(held), 2)
            self.assertTrue(all(r['split'] == 'train' for r in records))
            self.assertFalse(held.intersection(r['id'] for r in training['recordings']
                                               if r['split'] == 'train'))
            ids.extend(held)
        self.assertEqual(len(set(ids)), 8)

    def test_source_modes_and_label_isolation(self):
        import numpy as np
        row = dict(frame=1)
        for hand in TRACKS:
            row[hand] = {mode: dict(probabilities={c: float(c == 'unknown') for c in labels})
                         for mode, labels in STAGES.items()}
        track = {h: {mode: [dict(frame_number=[1, 1], label='unknown')] for mode in STAGES}
                 for h in TRACKS}
        for split, fold, source in (('train', None, 'in_sample'), ('val', None, 'held_out'),
                                    ('train', 2, 'oof')):
            record = dict(frames=1, source_fps=60, split=split, video='fake', id='x',
                          target='NEVER_COPY_ME')
            with patch('SFT_v6.build_stage_context.digest', return_value='hash'):
                ctx = build_record(record, dict(fps=16, fold=fold), np.array([0., .02]), [row], track)
            self.assertEqual(ctx.metadata['prediction_source'], source)
            self.assertNotIn('NEVER_COPY_ME', str(vars(ctx)))
            self.assertNotIn('events', ctx.timeline['left'])

    def test_missing_and_mixed_sources(self):
        for fps in (8, 12, 16):
            self.assertIn(f'_{fps}fps', stage_run(fps).name)
        with self.assertRaises(FileNotFoundError):
            read_predictions(Path('absent'), dict(id='demo'), {}, None)
        with patch('SFT_v6.build_stage_context.read_json', return_value={'checkpoint': 'old'}):
            with self.assertRaisesRegex(ValueError, 'inconsistent checkpoint'):
                read_predictions(Path('fake'), dict(id='demo', split='train', video='demo', frames=1),
                                 dict(fold=None, checkpoint='new', prompt_sha256='abc',
                                      decode_config={}, fps=8), type('Spec', (), {'prediction_stride': .25}))
