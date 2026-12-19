"""Synthetic out-of-fold event calibration. No recorded videos or GPU needed."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..calibrate import calibrate, main
from ..decode_config import DecodeConfig
from ..joint_data import EVENTS, SCHEMA, SEPARATE_RECORDINGS, interval
from ..joint_windows import Settings
from ..make_folds import make_folds
from ..timeline import TRACKS, UNKNOWN, read_json, write_json


def record(name, split):
    unknown = [interval(UNKNOWN, 1, 10)]
    target = {h: dict(all=unknown, combined=unknown, events=unknown) for h in TRACKS}
    target['left']['events'] = [interval('ring bounce', 1, 10), interval('PSM hit spikes', 1, 10)]
    return dict(id=name, group=name, video=name+'.mp4', frames=10, source_fps=10.,
                split=split, target=target)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root/'manifest.json'
        rows = [record(n, s) for n, s in zip(SEPARATE_RECORDINGS, ('train', 'val', 'test'))]
        rows.append(record('train2', 'train'))
        write_json(self.manifest, dict(schema_version=SCHEMA, all_train=False, recordings=rows))
        train = [r for r in rows if r['split'] == 'train']
        self.folds = []
        metadata = dict(**Settings(task_mode='event').metadata(), model='toy', fps=10., resolution=[256, 192])
        self.config = DecodeConfig(event_thresholds={'drop ring': [.8, .6], 'PSM hit spikes': [.6, .4]})
        for i, held in enumerate(train):
            epoch = self.root/f'fold-{i}'/'checkpoints'/'epoch-1'
            fold = [dict(r, split='val' if r == held else 'train') for r in train]
            write_json(epoch.parent/'manifest.json', dict(schema_version=SCHEMA, all_train=False,
                                                          oof=True, recordings=fold))
            digest = sha256((epoch.parent/'manifest.json').read_bytes()).hexdigest()
            write_json(epoch.parent/'config.json', dict(**metadata, manifest_sha256=digest))
            write_json(epoch/'input_config.json', metadata)
            write_json(epoch/'validation'/held['id']/'generation.json',
                       dict(**metadata, video=held['video'], frames=10, query_frames=1, error=None))
            row = {'frame': 5}
            for h in TRACKS:
                row[h] = {'events': {e: dict(probability=0., frame_number=[1, 10]) for e in EVENTS}}
            row['left']['events']['ring bounce']['probability'] = .3 if i == 0 else .4
            row['right']['events']['ring bounce']['probability'] = .2
            row['left']['events']['PSM hit spikes']['probability'] = .9
            write_json(epoch/'validation'/held['id']/'window_answers.json', [row])
            self.folds.append(epoch)

    def test_fold_generation_holds_out_each_training_group_once(self):
        data = read_json(self.manifest)
        data['recordings'].append(dict(record('train3', 'train'), group='train2'))
        folds = make_folds(data, 2)
        self.assertEqual(folds, make_folds(data, 2))
        train = {r['id'] for r in data['recordings'] if r['split'] == 'train'}
        held = []
        for fold in folds:
            self.assertEqual({r['id'] for r in fold['recordings']}, train)
            splits = {r['id']: r['split'] for r in fold['recordings']}
            self.assertEqual(splits['train2'], splits['train3'])
            held.extend(name for name, s in splits.items() if s == 'val')
        self.assertCountEqual(held, train)
        for count in (1, 3):
            with self.assertRaises(ValueError):
                make_folds(data, count)
        with self.assertRaises(ValueError):
            make_folds(folds[0], 2)

    def test_cli_exports_best_decoder_and_keeps_ties_and_unseen_classes(self):
        source = self.root/'initial.yaml'
        self.config.save(source)
        out = self.root/'calibrated'
        with redirect_stdout(StringIO()):
            main(['--manifest', str(self.manifest), '--folds', *map(str, self.folds),
                  '--decoder-file', str(source), '--out', str(out)])
        new = DecodeConfig.load(out/'decoder.yaml')
        summary = read_json(out/'calibration.json')
        self.assertEqual(new.thresholds('ring bounce'), (.25, .25))
        self.assertEqual(new.thresholds('PSM hit spikes'), (.6, .4))
        self.assertEqual(new.thresholds('drop ring'), (.8, .6))
        self.assertEqual(DecodeConfig.load(source), self.config)
        bounce = summary['per_class']['ring bounce']
        self.assertEqual(bounce['baseline']['f1'], 0.)
        self.assertEqual(bounce['selected']['tp'], 2)
        self.assertEqual(bounce['selected']['f1'], 1.)

    def test_reject_partial_and_duplicate_folds(self):
        for bad in (self.folds[:1], self.folds+self.folds):
            with self.assertRaises(ValueError):
                calibrate(self.manifest, bad, self.config)

    def test_reject_primary_validation_or_test_as_calibration(self):
        path = self.folds[0].parent/'manifest.json'
        inner = read_json(path)
        outer = read_json(self.manifest)
        for held in outer['recordings'][1:3]:
            inner['recordings'][0] = dict(held, split='val')
            write_json(path, inner)
            with self.assertRaisesRegex(ValueError, 'primary training'):
                calibrate(self.manifest, self.folds, self.config)
        write_json(path, outer)
        with self.assertRaisesRegex(ValueError, 'OOF'):
            calibrate(self.manifest, self.folds, self.config)

    def test_reject_split_group_and_changed_recording(self):
        path = self.folds[0].parent/'manifest.json'
        for key, value in [('group', 'train2'), ('video', 'wrong.mp4'),
                           ('target', record('temp', 'train')['target'])]:
            if key == 'target':
                value['left']['events'] = [interval('drop ring', 1, 10)]
            fold = read_json(self.folds[1].parent/'manifest.json')
            fold['recordings'][0][key] = value
            write_json(path, fold)
            config = read_json(path.parent/'config.json')
            write_json(path.parent/'config.json', dict(config, manifest_sha256=sha256(path.read_bytes()).hexdigest()))
            with self.assertRaisesRegex(ValueError, 'group in multiple splits|differ'):
                calibrate(self.manifest, self.folds, self.config)

    def test_reject_tampered_fold_and_mismatched_prediction(self):
        epoch = self.folds[0]
        path = epoch.parent/'config.json'
        saved = read_json(path)
        write_json(path, dict(manifest_sha256='stale'))
        with self.assertRaisesRegex(ValueError, 'metadata'):
            calibrate(self.manifest, self.folds, self.config)
        write_json(path, saved)
        write_json(epoch/'validation'/SEPARATE_RECORDINGS[0]/'generation.json', dict(video='wrong.mp4', frames=10))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            calibrate(self.manifest, self.folds, self.config)

    def test_reject_incompatible_fold_inputs(self):
        path = self.folds[1]/'input_config.json'
        write_json(path, dict(read_json(path), fps=20.))
        with self.assertRaisesRegex(ValueError, 'inconsistent input'):
            calibrate(self.manifest, self.folds, self.config)

    def test_invalid_thresholds(self):
        for grid in ([], [.1, 0], [float('nan')], [1.1]):
            with self.assertRaises(ValueError):
                calibrate(self.manifest, self.folds, self.config, grid)


if __name__ == '__main__':
    unittest.main()
