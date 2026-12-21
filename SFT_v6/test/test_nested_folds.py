from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from SFT_v6.build_stage_context import inspect_run, select_records
from SFT_v6.make_folds import make_folds, validate_folds
from SFT_v6.mine import mine
from SFT_v6.preflight import check_upstream, prepare
from SFT_v6.prompt_loader import prompt_hash
from SFT_v6.stage_context import digest
from SFT_v6.test.test_evaluation_io import clock_patch, create_manifest, save_run
from SFT_v6.timeline import read_json, write_json


class NestedFoldTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = create_manifest(self.root)
        primary = read_json(self.path)
        for name in ('a', 'b', 'c', 'd'):
            primary['recordings'].append(dict(primary['recordings'][0], id=name, group=name))
        write_json(self.path, primary)
        self.outer = make_folds(primary, 2)[0]
        self.inner = make_folds(self.outer, 3)
        self.fold = self.root/'outer.json'
        write_json(self.fold, self.outer)
        for item in self.inner:
            write_json(self.root/'inner'/f"fold-{item['fold']}.json", item)

    def test_nested_assignment(self):
        validate_folds(self.outer, self.inner)
        train = {r['id'] for r in self.outer['recordings'] if r['split'] == 'train'}
        seen = set()
        for item in self.inner:
            rows, upstream = select_records(self.outer, ['train'], self.root/'inner', item['fold'])
            self.assertEqual(upstream, item)
            held = {r['id'] for r in rows}
            self.assertFalse(held & seen)
            self.assertEqual(train-held, {r['id'] for r in item['recordings'] if r['split'] == 'train'})
            seen |= held
        self.assertEqual(seen, train)
        with self.assertRaisesRegex(ValueError, 'parent'):
            validate_folds(self.outer, [dict(self.inner[0], parent_fold=99), *self.inner[1:]])
        with self.assertRaises(ValueError):
            make_folds(self.inner[0], 2)
        with self.assertRaisesRegex(ValueError, 'stage-epoch'):
            inspect_run(self.root, 8, self.outer)

    def test_stage_reader_uses_fixed_epoch_without_best(self):
        root = self.root/'stage/checkpoints'
        part = self.inner[0]
        ckpt = root/'epoch-2'
        held, = (r['id'] for r in part['recordings'] if r['split'] == 'val')
        (ckpt/'validation'/held).mkdir(parents=True)
        write_json(root/'manifest.json', part)
        write_json(root/'config.json', dict(manifest_sha256=digest(root/'manifest.json'),
                                            prompt_sha256=prompt_hash({})))
        write_json(ckpt/'input_config.json', dict(model='fixture', prompt_config={}, prompt_sha256=prompt_hash({}),
                   task_mode='stage', stage_mode='both', fps=8, decoder_mode='temporal', decode_config={},
                   prediction_stride=.25))
        with patch('SFT_v6.build_stage_context.Settings.from_config'):
            header, _, completed = inspect_run(root, 8, part, 2)
        self.assertEqual(completed, {held})
        self.assertNotIn(held, header['training_ids'])
        self.assertEqual((header['fixed_epoch'], header['parent_fold']), (2, self.outer['fold']))
        self.assertEqual(header['checkpoint'], str(ckpt.resolve()))

    def stage_checkpoint(self, part):
        root = self.root/f"stage-{part['fold']}"
        checkpoint = root/'epoch-2'
        checkpoint.mkdir(parents=True)
        write_json(root/'manifest.json', part)
        sha = digest(root/'manifest.json')
        write_json(root/'config.json', dict(manifest_sha256=sha))
        (checkpoint/'adapter_model.safetensors').write_bytes(b'tiny')
        return checkpoint, sha

    def test_own_fold_and_outer_leakage_blocked_before_model(self):
        from SFT_v6.train import run
        from argparse import Namespace
        ckpt, _ = self.stage_checkpoint(read_json(self.path) | {'fold': 9})
        cfg = dict(initialization='stage', init_adapter=dict(checkpoint=str(ckpt),
                   sha256=digest(ckpt/'adapter_model.safetensors')), fixed_windows=0,
                   sampling={}, stage=dict(mode='none'))
        args = Namespace(base=False, init_adapter=None, epochs=1, manifest=self.fold, recording=None, config=None)
        with (patch('SFT_v6.train.configuration', return_value=cfg),
              patch('SFT_v6.train.build') as build, self.assertRaisesRegex(ValueError, 'outside allowed')):
            run(args, None)
        build.assert_not_called()
        ckpt, _ = self.stage_checkpoint(self.outer)
        cfg['init_adapter']['checkpoint'] = str(ckpt)
        with self.assertRaisesRegex(ValueError, 'stage_init_epoch'):
            prepare(cfg, self.fold)
        cfg['stage_init_epoch'] = 2
        prepare(cfg, self.fold)
        cfg['init_adapter']['selection_pointer'] = True
        with self.assertRaisesRegex(ValueError, 'stage_init_epoch'):
            prepare(cfg, self.fold)

    def test_inner_stage_contexts(self):
        cfg = dict(initialization='base', init_adapter=None, stage=dict(mode='predicted'),
                   manifest_sha256=digest(self.fold), stage_files={})
        for item in self.inner:
            ckpt, sha = self.stage_checkpoint(item)
            train = sorted(r['id'] for r in item['recordings'] if r['split'] == 'train')
            rid, = (r['id'] for r in item['recordings'] if r['split'] == 'val')
            meta = dict(checkpoint=str(ckpt), training_manifest_sha256=sha, manifest_sha256=digest(self.fold),
                        parent_fold=self.outer['fold'], fold=item['fold'], recording_id=rid, fixed_epoch=2,
                        dataset_split='train', prediction_source='oof', stage_model_trained_on_recording=False,
                        training_ids=train)
            cfg['stage_files'][rid] = meta
        check_upstream(cfg, self.outer)
        for change in (dict(parent_fold=3), dict(fixed_epoch=1), dict(manifest_sha256='other'),
                       dict(training_ids=[]), dict(stage_model_trained_on_recording=True)):
            cfg['stage_files'][rid] = meta | change
            with self.assertRaises(ValueError):
                check_upstream(cfg, self.outer)

    def test_fold_local_mining_and_replacement(self):
        root = self.root
        with clock_patch():
            for item in self.inner:
                name = f"fold-{item['fold']}"
                save_run(root/name, root/'inner'/(name+'.json'), root/'pred'/name)
            mine(root/'pred', root/'mined', self.fold, folds_dir=root/'inner')
        mined = root/'mined/hard_negatives.json'
        cfg = dict(initialization='base', init_adapter=None, stage=dict(mode='none'), fixed_windows=0,
                   sampling=dict(hard_negative_fraction=.25, hard_negative_manifest=str(mined)))
        _, rows, contexts = prepare(cfg, self.fold)
        self.assertEqual(cfg['hard_negative_sha256'], digest(mined))
        with self.assertRaisesRegex(ValueError, 'manifest'):
            prepare(dict(cfg), self.path)
        modified = read_json(mined)
        modified['provenance']['decoder_lineage'][0]['mode'] = 'exploratory'
        write_json(mined, modified)
        with self.assertRaisesRegex(ValueError, 'ancestry'):
            prepare(dict(cfg), self.fold)
        mined.write_text('{}')
        from SFT_v6.train import dataset
        with self.assertRaisesRegex(ValueError, 'changed'):
            dataset(cfg, rows, contexts, 0)
