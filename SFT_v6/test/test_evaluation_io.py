from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from SFT_v6.build_stage_context import select_records
from SFT_v6.decode import decode
from SFT_v6.decode_config import load_config
from SFT_v6.evaluation_io import check_record, load_split, output_directory
from SFT_v6.joint_data import SEPARATE_RECORDINGS, STAGES, interval
from SFT_v6.prompt_loader import prompt_hash
from SFT_v6.stage_context import digest
from SFT_v6.test.test_decode import fixture
from SFT_v6.timeline import TRACKS, read_json, write_json


def recording(raw, split='val', events=()):
    rid = raw.metadata['recording_id']
    truth = decode(fixture(*events, seconds=raw.metadata['frames']//60), load_config())[1]
    target = {h: {k: [interval('unknown', 1, raw.metadata['frames'])] for k in STAGES} for h in TRACKS}
    for h in TRACKS:
        target[h]['events'] = [interval(r['events'][0], *r['frame_number']) for r in truth[h]]
    return dict(id=rid, frames=raw.metadata['frames'], target=target, group=rid, split=split)


def create_manifest(root):
    records = []
    for rid, split in zip((*SEPARATE_RECORDINGS, 'another'), ('train', 'val', 'test', 'train')):
        rec = recording(fixture(), split, [('drop ring', 22, 50)])
        video = root/rid/'left.mp4'
        video.parent.mkdir()
        video.write_bytes(b'fixture')
        records.append(dict(rec, id=rid, group=rid, video=str(video), source_fps=60))
    path = root/'manifest.json'
    write_json(path, dict(recordings=records, schema_version=2, all_train=False))
    return path


def save_run(root, manifest, folder, split='val', epoch=1):
    raw = fixture(('drop ring', 22, 50))
    prompt = {'prompt': 'tiny'}
    write_json(root/'prompt.yaml', prompt)
    cfg = dict(prompt_sha256=prompt_hash(prompt), training_fold=read_json(manifest).get('fold'),
               training_parent_fold=read_json(manifest).get('parent_fold'), manifest_sha256=digest(manifest), initialization='base', init_adapter=None,
               fixed_windows=0, stage=dict(mode='none'), stage_files={}, window=raw.metadata['window'])
    path = root/'checkpoints'/f'epoch-{epoch}'
    path.mkdir(parents=True)
    files = {}
    for name in ('event_heads.pt', 'adapter_model.safetensors', 'adapter_config.json'):
        (path/name).write_text(name+str(epoch))
        files[name] = digest(path/name)
    write_json(root/'config.json', cfg)
    write_json(root/'manifest.json', read_json(manifest))
    raw.metadata.pop('ideal_targets')
    for r in read_json(manifest)['recordings']:
        if r['split'] != split:
            continue
        stat = Path(r['video']).stat()
        raw.metadata.update(recording_id=r['id'], checkpoint=str(path), config_sha256=digest(root/'config.json'),
                            weights_sha256=files, prompt_hash=prompt_hash(prompt), stage_mode='none',
                            video=[r['video'], stat.st_size, stat.st_mtime_ns])
        raw.save(folder/r['id'])


def clock_patch():
    return patch('SFT_v6.evaluation_io.source_times', return_value=fixture().times)


class EvaluationIOTests(TestCase):
    def test_mismatch(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            folder = root/'preds'
            save_run(root/'run', manifest, folder)
            pairs, _ = load_split(folder, manifest, 'val')
            record, raw = pairs[0]
            with self.assertRaises(ValueError):
                check_record(dict(record, id='wrong'), raw)
            raw.times[1] += .001
            with self.assertRaisesRegex(ValueError, 'timestamp'):
                check_record(record, raw)
            with self.assertRaisesRegex(ValueError, 'split'):
                load_split(folder, manifest, 'train')
            raw.times[1] -= .001
            raw.save(folder/'copy')
            with self.assertRaises(ValueError):
                load_split(folder, manifest, 'val')

    def test_incomplete_training_and_test_cache_guard(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            folder = root/'train'
            save_run(root/'run', manifest, folder, 'train')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                load_split(folder/'another', manifest, 'train')
            with self.assertRaises(ValueError):
                select_records(read_json(manifest), ['test'])
            result, _ = select_records(read_json(manifest), ['test'], final_test=True)
            self.assertEqual([r['split'] for r in result], ['test'])
            with self.assertRaises(ValueError):
                select_records(read_json(manifest), ['test', 'val'], final_test=True)

    def test_atomic_failure(self):
        with TemporaryDirectory() as d:
            dest = Path(d)/'out'
            with self.assertRaises(ValueError), output_directory(dest):
                raise ValueError()
            self.assertFalse(dest.exists())
