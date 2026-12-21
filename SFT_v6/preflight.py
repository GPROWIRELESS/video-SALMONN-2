"""Check training inputs before model construction and again when reading predictions."""
from pathlib import Path

from .joint_data import load_manifest
from .make_folds import validate_folds
from .prompt_loader import prompt_hash
from .provenance import require_formal
from .stage_context import StageContext, digest, require
from .timeline import read_json


def load_contexts(records, stage, source='oof'):
    if stage['mode'] == 'none':
        return {}
    contexts = {}
    wanted = {r['id']: r for r in records}
    for folder in stage['caches']:
        for rid in wanted.keys() & read_json(Path(folder)/'index.json').keys():
            require(rid not in contexts, f'Duplicate Stage context {rid}')
            ctx = StageContext.load(folder, rid, source=source)
            ctx.verify_video(wanted[rid]['video'])
            contexts[rid] = ctx
    require(set(contexts) == set(wanted) and len({c.metadata['fps'] for c in contexts.values()}) == 1,
            'Missing Stage contexts or inconsistent FPS')
    return contexts


def verify_stage_training(checkpoint, allowed, expected_hash=None):
    root = checkpoint.parent
    cfg = read_json(root/'config.json')
    path = root/'manifest.json'
    require(digest(path) == cfg['manifest_sha256'] and not cfg.get('init_adapter'),
            'Unverified upstream Stage training')
    if expected_hash is not None:
        require(expected_hash == cfg['manifest_sha256'], 'Wrong Stage manifest')
    manifest = load_manifest(path)
    records = [r for r in manifest['recordings'] if r['split'] == 'train']
    require(records and all(allowed.get(r['id']) == r for r in records),
            'Stage trained outside allowed partition')
    return manifest


def verify_context(meta, training, allowed, *, training_input):
    rid = meta['recording_id']
    checkpoint = Path(meta['checkpoint'])
    permitted = {k: v for k, v in allowed.items() if k != rid}
    upstream = verify_stage_training(checkpoint, permitted, meta['training_manifest_sha256'])
    require(not meta.get('stage_model_trained_on_recording', True), 'Stage saw held recording')
    if training_input:
        require(meta['prediction_source'] == 'oof' and meta['dataset_split'] == 'train'
                and upstream.get('oof') and meta['fold'] == upstream['fold']
                and upstream.get('parent_fold') == meta.get('parent_fold') == training.get('fold')
                and upstream.get('parent_manifest_hash') == (prompt_hash(training) if training.get('oof') else None)
                and {r['id']: dict(r, split='train') for r in upstream['recordings']} == allowed
                and any(r['id'] == rid and r['split'] == 'val' for r in upstream['recordings']),
                f'{rid}: wrong Stage training fold or parent')
    else:
        require(upstream == training, f'{rid}: unexpected Stage prediction partition')
    if upstream.get('oof'):
        epoch = meta.get('fixed_epoch')
        ids = sorted(r['id'] for r in upstream['recordings'] if r['split'] == 'train')
        require(type(epoch) is int and epoch > 0 and checkpoint.name == f'epoch-{epoch}'
                and meta.get('training_ids') == ids and meta.get('fold') == upstream['fold']
                and meta.get('parent_fold') == upstream.get('parent_fold'),
                'Expected fixed Stage epoch and exact fold training IDs')
    return upstream


def stage_settings(meta):
    return {k: meta.get(k) for k in ('fixed_epoch', 'fps', 'model', 'prompt_sha256',
                                     'decode_config', 'prediction_stride')}


def check_upstream(cfg, training, metas=()):
    allowed = {r['id']: r for r in training['recordings'] if r['split'] == 'train'}
    if cfg['initialization'] == 'stage':
        init = cfg['init_adapter']
        ckpt = Path(init['checkpoint'])
        require(digest(ckpt/'adapter_model.safetensors') == init['sha256'], 'Changed Stage initialization')
        stage_manifest = verify_stage_training(ckpt, allowed)
        if training.get('oof'):
            epoch = cfg.get('stage_init_epoch')
            require(stage_manifest == training and type(epoch) is int and epoch > 0
                    and ckpt.name == f'epoch-{epoch}' and not init.get('selection_pointer'),
                    'Fold Stage initialization requires its own partition and explicit stage_init_epoch')
    else:
        require(cfg['initialization'] == 'base' and not cfg['init_adapter'], 'Unknown initialization')
    if cfg.get('sampling', {}).get('hard_negative_fraction'):
        proof = cfg.get('mining', {})
        require(proof.get('manifest_sha256') == cfg['manifest_sha256'] and cfg.get('hard_negative_sha256'),
                'Unverified hard negative training partition')
        require_formal(proof.get('decoder_lineage'), proof.get('decoder_hash'), cfg['manifest_sha256'])
    contexts = cfg['stage_files']
    expected = {cfg['recording']} if cfg.get('fixed_windows') else set(allowed)
    if cfg['stage']['mode'] != 'none':
        require(set(contexts) == expected, 'Incomplete Stage training context')
    else:
        require(not contexts, 'Unexpected Stage training context')
    folds = {}
    for rid, meta in contexts.items():
        require(meta['recording_id'] == rid and meta.get('manifest_sha256') == cfg['manifest_sha256'],
                f'{rid}: wrong Stage cache manifest')
        upstream = verify_context(meta, training, allowed, training_input=True)
        require(folds.setdefault(meta['checkpoint'], upstream) == upstream, 'Inconsistent Stage source')
    if folds and not cfg.get('fixed_windows'):
        validate_folds(training, list(folds.values()))
    evidence = list(contexts.values())
    for m in metas:
        if 'stage_metadata' in m:
            meta = m['stage_metadata']
            in_train = m['recording_id'] in allowed
            if in_train or not training.get('oof'):
                require(meta.get('manifest_sha256') == cfg['manifest_sha256'], 'Wrong Stage cache manifest')
            verify_context(meta, training, allowed, training_input=in_train)
            if meta.get('fixed_epoch') is not None:
                evidence.append(meta)
    require(len({prompt_hash(stage_settings(m)) for m in evidence}) <= 1, 'Mixed Stage fold settings')


def prepare(config, manifest_path, recording=None):
    manifest = load_manifest(manifest_path)
    config['manifest_sha256'] = digest(manifest_path)
    config['training_fold'] = manifest.get('fold')
    config['training_parent_fold'] = manifest.get('parent_fold')
    records = [r for r in manifest['recordings'] if r['split'] == 'train']
    negatives = config['sampling'].get('hard_negative_manifest')
    if negatives:
        config['hard_negative_sha256'] = digest(negatives)
        mined = read_json(negatives)
        info = mined.get('provenance', {})
        if config.get('experiment') in ('E07', 'E07r'):
            require(mined['mining'].get('class_aware') and mined['mining'].get('match_stage'),
                    'E07 requires class-aware, Stage-matched mining')
        require(not any('stage_ablation' in s for s in info.get('sources', [])),
                'Diagnostic Stage inputs cannot be mined')
        require(info.get('manifest_sha256') == config['manifest_sha256']
                and info.get('split') == 'train' and info.get('recordings') == sorted(r['id'] for r in records),
                'Different training manifest for hard negatives')
        sources = info.get('sources', [])
        require(sources and all(s.get('training_settings_hash') for s in sources)
                and len({s['training_settings_hash'] for s in sources}) == 1,
                'Unverified hard negative source settings')
        config['mining'] = dict(oof=info['oof'], settings=mined['mining'],
                                training_settings_hash=sources[0]['training_settings_hash'],
                                manifest_sha256=info['manifest_sha256'], decoder_hash=mined.get('decoder_hash'),
                                decoder_lineage=info.get('decoder_lineage'))
    if config['fixed_windows']:
        records = [r for r in records if not recording or r['id'] == recording][:1]
        require(records, 'Unknown training recording')
        config['recording'] = records[0]['id']
    elif recording:
        raise ValueError('--recording is for fixed-window checks only')
    contexts = load_contexts(records, config['stage'])
    config['stage_files'] = {rid: ctx.metadata for rid, ctx in contexts.items()}
    check_upstream(config, manifest)
    return manifest, records, contexts
