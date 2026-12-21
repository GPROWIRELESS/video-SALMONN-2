"""Shared P5 archive, split and provenance checks. No torch dependency."""
import csv
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .joint_data import OUTPUT, load_manifest
from .make_folds import validate_folds
from .prediction_io import Predictions
from .preflight import check_upstream, stage_settings
from .prompt_loader import load_prompt, prompt_hash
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
    elif m['stage_mode'] != 'none' and m.get('stage_ablation') not in ('empty', 'oracle'):
        raise ValueError(f'{rid}: missing Stage input')


def training_config(meta, expected, expected_digest):
    """P3 saves a copy of its training manifest next to its immutable config."""
    ckpt = Path(meta['checkpoint'])
    run = ckpt.parent.parent
    require(all((run/f).is_file() for f in ('config.json', 'manifest.json', 'prompt.yaml')),
            'Missing Event configuration, manifest or prompt')
    config = read_json(run/'config.json')
    require(meta['config_sha256'] == digest(run/'config.json') and
            load_manifest(run/'manifest.json') == expected and not config['fixed_windows'],
            'Unverified training run or fixed-window model')
    require(meta.get('training_manifest_sha256', config['manifest_sha256'])
            == config['manifest_sha256'] == expected_digest
            and config['window'] == meta['window'] and config['stage']['mode'] == meta['stage_mode'],
            'Wrong inference configuration')
    for key in ('resolution', 'visual_context', 'model', 'legacy', 'localization'):
        if key in config:
            require(meta.get(key) == config[key], f'Wrong inference {key}')
    if meta['legacy']:
        require(meta.get('sampling_strategy', 'legacy') == config.get('sampling', {}).get('strategy', 'legacy'),
                'Wrong legacy inference grid')
    if 'refinement' in meta:
        require(config.get('refinement') == meta['refinement'], 'Wrong refinement settings')
    if 'independent_handover' in config:
        require(meta['independent_handover'] == (config['legacy'] or config['independent_handover']),
                'Wrong handover policy')
    require(config.get('training_fold') == expected.get('fold')
            and config.get('training_parent_fold') == expected.get('parent_fold'), 'Wrong training fold')
    require(config.get('prompt_sha256') == meta['prompt_hash'] == prompt_hash(load_prompt(run/'prompt.yaml')),
            'Event prompt differs from training')
    files = {'adapter_model.safetensors', 'adapter_config.json', 'event_heads.pt'}
    if (ckpt/'context_encoder.pt').is_file() or (config['stage']['mode'] != 'none' and config['stage']['numeric']):
        files.add('context_encoder.pt')
    require(files == set(meta['weights_sha256']) and all(
            Path(k).name == k and (ckpt/k).is_file() and digest(ckpt/k) == v
            for k, v in meta['weights_sha256'].items()), 'Event checkpoint changed')
    return config


def fold_settings(cfg, checkpoint):
    # Paths and file digests identify each fold, while their policies must agree.
    omit = {'training_fold', 'training_parent_fold', 'manifest_sha256', 'stage_files',
            'init_adapter', 'hard_negative_sha256', 'cache'}
    settings = {k: v for k, v in cfg.items() if k not in omit}
    settings['stage'] = {k: v for k, v in cfg['stage'].items() if k != 'caches'}
    settings['sampling'] = {k: v for k, v in cfg.get('sampling', {}).items() if k != 'hard_negative_manifest'}
    if 'mining' in cfg:
        mining = cfg['mining']
        settings['mining'] = {k: mining[k] for k in ('oof', 'settings', 'training_settings_hash')}
        # Training-only calibration may choose different values in different folds.
        settings['mining']['policy'] = [mining['decoder_lineage'][0]] + [
            step['grid_hash'] for step in mining['decoder_lineage'][1:]]
    if cfg['stage_files']:
        settings['stage_inputs'] = stage_settings(next(iter(cfg['stage_files'].values())))
    if cfg['init_adapter']:
        settings['adapter_fps'] = cfg['init_adapter']['fps']
    epoch = Path(checkpoint).name
    require(epoch.startswith('epoch-') and epoch[6:].isdigit() and int(epoch[6:]) >= 1, 'Invalid Event epoch')
    settings['epoch'] = int(epoch[6:])
    return prompt_hash(settings)


def load_split(directory, manifest_path, split, *, folds_dir=None, allow_diagnostics=False):
    """Require exact coverage. OOF input is a parent with fold-N/<recording>/ archives."""
    primary = load_manifest(manifest_path)
    require(not primary['all_train'] and (not primary.get('oof') or
            (split == 'train' and 'parent_fold' not in primary)), 'Expected primary manifest or outer training split')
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
            if 'stage_ablation' in raw.metadata:
                from .context_ablation import DIAGNOSTICS
                require(split == 'val' and allow_diagnostics and raw.metadata['stage_mode'] == 'predicted'
                        and raw.metadata['stage_ablation'] in DIAGNOSTICS, 'Stage diagnostic only')
                if raw.metadata['stage_ablation'] == 'shuffled_video':
                    require(raw.metadata.get('stage_donor') in expected - {rid}, 'Invalid Stage donor')
            check_record(records[rid], raw)
            group[rid] = raw
        require(group and set(group) == expected, 'Incomplete split predictions')
        metas = [raw.metadata for raw in group.values()]
        fields = ('checkpoint', 'config_sha256', 'weights_sha256', 'prompt_hash', 'stage_mode',
                  'window', 'legacy', 'independent_handover')
        fields += ('resolution', 'visual_context', 'model', 'training_manifest_sha256')
        fields += ('localization', 'refinement', 'stage_ablation', 'sampling_strategy')
        source = {k: metas[0].get(k) for k in fields if k in metas[0]}
        require(all(all(m.get(k) == source.get(k) for k in fields) for m in metas), 'Mixed checkpoints')
        cfg = training_config(metas[0], training, digest(training_path))
        check_upstream(cfg, training, metas)
        source['fold'] = training.get('fold')
        source['training_settings_hash'] = fold_settings(cfg, source['checkpoint'])
        if folds_dir is not None and 'stage_metadata' in metas[0]:
            require(all('stage_metadata' in m for m in metas), 'Partial Stage coverage')
            source['stage_settings'] = stage_settings(metas[0]['stage_metadata'])
            require(all(m['stage_metadata'].get('manifest_sha256') == digest(manifest_path) for m in metas),
                    'Wrong fold prediction Stage manifest')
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
            for key in ('stage_mode', 'window', 'legacy', 'independent_handover', 'prompt_hash',
                        'training_settings_hash', 'stage_settings', 'refinement', 'localization'):
                require(source.get(key) == sources[0].get(key), 'Mixed fold settings')
        sources.append(source)
        pairs.extend((records[k], group[k]) for k in sorted(group))
    require(len(pairs) == len(records), 'Incomplete data')
    return pairs, dict(split=split, oof=folds_dir is not None, recordings=sorted(records),
                       manifest_sha256=digest(manifest_path), sources=sources)
