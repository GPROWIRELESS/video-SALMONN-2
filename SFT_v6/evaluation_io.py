"""Shared P5 archive, split and provenance checks. No torch dependency."""
import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .joint_data import OUTPUT, load_manifest
from .make_folds import validate_folds
from .prediction_io import Predictions
from .replay import archives
from .stage_context import digest, require, source_times
from .timeline import read_json

MANIFEST = OUTPUT/'manifest.json'


@contextmanager
def output_directory(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)/'result'
        work.mkdir()
        yield work
        work.rename(out)


def csv_table(path, rows, empty_fields=()):
    with path.open('w', newline='', encoding='utf-8') as stream:
        fields = empty_fields
        if isinstance(rows, list) and rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check_record(record, raw):
    m = raw.metadata
    rid = record['id']
    require(not m.get('ideal_targets'), 'Ideal labels cannot be used as predictions')
    require(Path(rid).name == rid and rid not in ('', '.', '..') and m['recording_id'] == rid
            and record['frames'] == m['frames'], 'Recording or frame count mismatch')
    video = Path(record['video']).resolve()
    stat = video.stat()
    require(list(m['video']) == [str(video), stat.st_size, stat.st_mtime_ns],
            f'{rid}: different source video')
    require(np.array_equal(source_times(record), raw.times), f'{rid}: timestamp mismatch')
    if 'stage_timeline' in m:
        meta = m['stage_metadata']
        expected = 'oof' if record['split'] == 'train' else 'held_out'
        require(meta['recording_id'] == rid and meta['prediction_source'] == expected
                and meta['dataset_split'] == record['split'] and 'stage_probabilities' in m
                and meta['video_sha256'] == digest(video), f'{rid}: invalid Stage source')
    elif m['stage_mode'] != 'none':
        raise ValueError(f'{rid}: missing Stage input')


def training_config(meta, expected, expected_digest):
    """P3 saves a copy of its training manifest next to its immutable config."""
    ckpt = Path(meta['checkpoint'])
    run = ckpt.parent.parent
    config = read_json(run/'config.json')
    require(meta['config_sha256'] == digest(run/'config.json') and
            load_manifest(run/'manifest.json') == expected and not config['fixed_windows'],
            'Unverified training run or fixed-window model')
    require(meta.get('training_manifest_sha256', config['manifest_sha256'])
            == config['manifest_sha256'] == expected_digest
            and config['window'] == meta['window'] and config['stage']['mode'] == meta['stage_mode'],
            'Wrong inference configuration')
    require({'adapter_model.safetensors', 'adapter_config.json', 'event_heads.pt'} <= set(meta['weights_sha256'])
            and all(Path(k).name == k and digest(ckpt/k) == v for k, v in meta['weights_sha256'].items()),
            'Event checkpoint changed')
    return config


def verify_stage_training(path, allowed, hash_value=None, *, adapter=False):
    cfg = read_json(path/'config.json')
    manifest = path/'manifest.json'
    require(digest(manifest) == cfg['manifest_sha256'] and not cfg.get('init_adapter'),
            'Unverified upstream Stage training')
    if not adapter:
        require(hash_value == cfg['manifest_sha256'], 'Wrong Stage manifest')
    records = [r for r in load_manifest(manifest)['recordings'] if r['split'] == 'train']
    require(records and all(allowed.get(r['id']) == r for r in records),
            'Stage trained outside allowed partition')


def check_upstream(cfg, training, metas):
    """For OOF, also exclude held recordings from Stage initialization and inner contexts."""
    allowed = {r['id']: r for r in training['recordings'] if r['split'] == 'train'}
    if cfg['initialization'] == 'stage':
        init = cfg['init_adapter']
        ckpt = Path(init['checkpoint'])
        require(digest(ckpt/'adapter_model.safetensors') == init['sha256'], 'Changed Stage initialization')
        verify_stage_training(ckpt.parent, allowed, adapter=True)
    else:
        require(cfg['initialization'] == 'base' and not cfg['init_adapter'], 'Unknown initialization')
    contexts = cfg['stage_files']
    if cfg['stage']['mode'] != 'none':
        require(set(contexts) == set(allowed), 'Incomplete Stage training context')
    for rid, meta in contexts.items():
        require(meta['recording_id'] == rid and meta['prediction_source'] == 'oof',
                'Unverified Stage training context')
        verify_stage_training(Path(meta['checkpoint']).parent,
                              {k: v for k, v in allowed.items() if k != rid},
                              meta['training_manifest_sha256'])
    for m in metas:
        if 'stage_metadata' in m:
            meta = m['stage_metadata']
            verify_stage_training(Path(meta['checkpoint']).parent, allowed, meta['training_manifest_sha256'])


def load_split(directory, manifest_path, split, *, folds_dir=None):
    """Require exact coverage. OOF input is a parent with fold-N/<recording>/ archives."""
    primary = load_manifest(manifest_path)
    require(not primary.get('oof') and not primary['all_train'], 'Expected primary train/val/test manifest')
    if folds_dir is not None:
        require(split == 'train', 'OOF accepts only train')
        paths = sorted(Path(folds_dir).glob('fold-*.json'))
        parts = [load_manifest(f) for f in paths]
        require(len(parts) >= 2, 'Missing folds')
        validate_folds(primary, parts)
    else:
        paths, parts = [manifest_path], [primary]
    pairs, sources = [], []
    records = {r['id']: r for r in primary['recordings'] if r['split'] == split}
    for training_path, training in zip(paths, parts):
        folder = Path(directory)
        expected = set(records)
        if folds_dir is not None:
            folder /= f"fold-{training['fold']}"
            expected = {r['id'] for r in training['recordings'] if r['split'] == 'val'}
        group = {}
        for path in archives(folder):
            raw = Predictions.load(path)
            rid = raw.metadata['recording_id']
            require(rid in expected and rid not in group, 'Unexpected split or duplicate prediction')
            check_record(records[rid], raw)
            group[rid] = raw
        require(group and set(group) == expected, 'Incomplete split predictions')
        metas = [raw.metadata for raw in group.values()]
        fields = ('checkpoint', 'config_sha256', 'weights_sha256', 'prompt_hash', 'stage_mode',
                  'window', 'legacy', 'independent_handover')
        source = {k: metas[0][k] for k in fields}
        require(all(all(m[k] == source[k] for k in fields) for m in metas), 'Mixed checkpoints')
        cfg = training_config(metas[0], training, digest(training_path))
        check_upstream(cfg, training, metas)
        source['fold'] = training.get('fold')
        stage_keys = ('checkpoint', 'fps', 'training_manifest_sha256', 'prompt_sha256', 'decode_config')
        stages = [{k: m['stage_metadata'][k] for k in stage_keys} for m in metas if 'stage_metadata' in m]
        if stages:
            require(len(stages) == len(metas), 'Partial Stage coverage')
            if split != 'train' or folds_dir is not None:
                require(all(s == stages[0] for s in stages), 'Mixed Stage runs')
            if split == 'train':
                source['stage_sources'] = sorted({s['checkpoint'] for s in stages})
            if source['stage_mode'] != 'none' and split != 'train':
                source['stage_input'] = stages[0]
        if sources:
            for key in ('stage_mode', 'window', 'legacy', 'independent_handover', 'prompt_hash'):
                require(source[key] == sources[0][key], 'Mixed fold settings')
        sources.append(source)
        pairs.extend((records[k], group[k]) for k in sorted(group))
    require(len(pairs) == len(records), 'Incomplete data')
    return pairs, dict(split=split, oof=folds_dir is not None, recordings=sorted(records),
                       manifest_sha256=digest(manifest_path), sources=sources)
