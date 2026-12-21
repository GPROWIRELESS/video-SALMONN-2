"""Convert existing Stage predictions only on an explicit build request."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .joint_data import OUTPUT, STAGES, load_manifest, validate_target
from .joint_windows import windows, Settings
from .make_folds import validate_folds
from .prompt_loader import prompt_hash
from .stage_context import STAGE_FPS, StageContext, digest, require, source_times
from .timeline import TRACKS, read_json, write_json


def select_records(primary, splits, folds_dir=None, fold=None, *, final_test=False):
    require(not primary['all_train'] and (not primary.get('oof') or
            (fold is not None and 'parent_fold' not in primary)), 'Expected primary or outer manifest')
    if final_test:
        require(list(splits) == ['test'] and fold is None, 'Final test requires only --splits test')
    else:
        require(splits and set(splits) <= {'train', 'val'}, 'Test cache requires --final-test')
    records = [r for r in primary['recordings'] if r['split'] in splits]
    require(all(Path(r['id']).name == r['id'] and r['id'] not in ('', '.', '..') for r in records),
            'Invalid recording ID')
    if fold is None:
        return records, primary
    require(set(splits) == {'train'}, 'Out-of-fold predictions are for training recordings only')
    folds = [load_manifest(f) for f in sorted(Path(folds_dir).glob('fold-*.json'))]
    validate_folds(primary, folds)
    require(1 <= fold <= len(folds), 'Invalid fold number')
    training = next(f for f in folds if f['fold'] == fold)
    held = {r['id'] for r in training['recordings'] if r['split'] == 'val'}
    return [r for r in records if r['id'] in held], training


def stage_run(fps, run=None):
    require(fps in STAGE_FPS, 'Unsupported Stage FPS')
    return Path(run) if run else OUTPUT.parent/'joint_sft_v5'/f'p02a_32b_{fps}fps'


def inspect_run(run, fps, training, stage_epoch=None):
    """Only primary exports may use the selected Stage checkpoint."""
    if training.get('oof'):
        require(type(stage_epoch) is int and stage_epoch >= 1,
                'Fold Stage cache requires a fixed --stage-epoch and --stage-run checkpoints directory')
        local = (run/f'epoch-{stage_epoch}').resolve()
        checkpoint = local
        completed = {d.name for d in (local/'validation').iterdir() if d.is_dir()}
    else:
        require(stage_epoch is None, '--stage-epoch is for fold caches')
        status = read_json(run/'prediction_status.json')
        checkpoint = Path(status['best']['checkpoint'])
        local = run.joinpath(*checkpoint.parts[-3:])
        completed = set(status['completed'])
    require(checkpoint.parent.name == 'checkpoints' and checkpoint.name.startswith('epoch-')
            and local.is_dir(), f'Missing local checkpoint {local}')
    train_path = local.parent/'manifest.json'
    cfg = read_json(local/'input_config.json')
    train_cfg = read_json(local.parent/'config.json')
    require(load_manifest(train_path) == training and
            train_cfg['manifest_sha256'] == digest(train_path), 'Stage training split mismatch')
    require(cfg['fps'] == fps and cfg['task_mode'] == 'stage' and cfg['stage_mode'] == 'both'
            and cfg['decoder_mode'] == 'temporal', 'Wrong Stage configuration')
    require(cfg['prompt_sha256'] == prompt_hash(cfg['prompt_config']) == train_cfg['prompt_sha256'],
            'Stage prompt mismatch')
    if training.get('oof'):
        require(not train_cfg.get('init_adapter'), 'Unverified initialization of fold Stage model')
    header = dict(schema=1, fps=fps, checkpoint=str(checkpoint), model=cfg['model'],
                  prompt_sha256=cfg['prompt_sha256'], decode_config=cfg['decode_config'],
                  training_manifest_sha256=digest(train_path), fold=training.get('fold'),
                  prediction_stride=cfg['prediction_stride'], stage_run=str(run.resolve()))
    if training.get('oof'):
        header.update(fixed_epoch=stage_epoch, parent_fold=training.get('parent_fold'),
                      training_ids=sorted(r['id'] for r in training['recordings'] if r['split'] == 'train'))
    return header, Settings.from_config(cfg), completed


def read_predictions(run, record, header, settings):
    """Validate source files. Never use target tracks to construct the context."""
    rid = record['id']
    fold = header.get('fixed_epoch') is not None
    root = Path(header['checkpoint'])/'validation' if fold else run
    details = root/rid if fold else root/'prediction_details'/rid
    meta = read_json(details/'generation.json')
    split = 'val' if header['fold'] else record['split']
    expected = dict(checkpoint=header['checkpoint'], prompt_sha256=header['prompt_sha256'],
                    decode_config=header['decode_config'], decoder_mode='temporal',
                    video=record['video'], frames=record['frames'], sampling_fps=header['fps'],
                    prediction_stride=settings.prediction_stride, task_mode='stage', split=split)
    # v5 per-epoch validation is stored under the epoch, without export-only fields.
    if fold:
        for key in ('checkpoint', 'split'):
            if key not in meta:
                del expected[key]
    for key, value in expected.items():
        require(meta.get(key) == value, f'{rid}: inconsistent {key}')
    require(meta['error'] is None and prompt_hash(meta['prompt_config']) == header['prompt_sha256'],
            f'{rid}: invalid generation metadata')
    times = source_times(record)
    require(np.all(np.diff(times) > 0), f'{rid}: non-increasing timestamps')
    spans = np.column_stack((times[:-1], times[1:]))
    queries = [q for w in windows(spans, settings) for q in w.queries]
    raw = read_json(details/'window_answers.json')
    require(len(raw) == meta['query_frames'] and [r['frame'] for r in raw] == queries,
            f'{rid}: incomplete or misaligned Stage queries')
    timeline = {h: {} for h in TRACKS}
    for mode, labels in STAGES.items():
        pred = read_json(root/rid/f'stage_vlm_{mode}.json')
        require(set(pred) == set(TRACKS), f'{rid}: missing hand')
        for hand in TRACKS:
            rows = pred[hand]
            require(all(set(r) == {'frame_number', 'stage'} and len(r['stage']) == 1
                        for r in rows), f'{rid}: expected Stage-only export')
            timeline[hand][mode] = [dict(label=r['stage'][0], frame_number=r['frame_number'])
                                    for r in rows]
            for item in raw:
                probs = item[hand][mode]['probabilities']
                require(set(probs) == set(labels) and all(0 <= x <= 1 for x in probs.values())
                        and abs(sum(probs.values())-1) <= 1e-5, f'{rid}: invalid probabilities')
    validate_target(timeline, record['frames'], tasks=tuple(STAGES))
    return times, raw, timeline


def build_record(record, header, times, raw, timeline):
    source = 'oof' if header['fold'] else ('in_sample' if record['split'] == 'train' else 'held_out')
    meta = dict(header, recording_id=record['id'], dataset_split=record['split'],
                prediction_source=source, stage_model_trained_on_recording=source == 'in_sample',
                frames=record['frames'], source_fps=record['source_fps'],
                video_sha256=digest(record['video']))
    arrays = dict(times=times, queries=np.array([r['frame'] for r in raw], dtype=np.int64))
    for hand in TRACKS:
        for mode, labels in STAGES.items():
            arrays[f'{hand}_{mode}'] = np.array([[r[hand][mode]['probabilities'][c] for c in labels]
                                                 for r in raw], dtype=np.float32)
    return StageContext(meta, timeline, arrays)


def process(run, fps, manifest, splits, folds_dir, fold=None, out=None, *, final_test=False, stage_epoch=None):
    records, training = select_records(load_manifest(manifest), splits, folds_dir, fold, final_test=final_test)
    header, settings, done = inspect_run(run, fps, training, stage_epoch)
    header.update(manifest_sha256=digest(manifest), splits=sorted(set(splits)))
    missing = {r['id'] for r in records} - done
    require(not missing, f'Missing completed recordings: {sorted(missing)}')
    if out is None:
        for record in records:
            read_predictions(run, record, header, settings)
        return dict(status='validated', recordings=len(records), **header)

    require(not out.exists(), f'Choose a new output directory: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        index = {}
        for record in records:
            rid = record['id']
            source = read_predictions(run, record, header, settings)
            build_record(record, header, *source).save(root/rid)
            index[rid] = digest(root/rid/'metadata.json')
        write_json(root/'index.json', index)
        write_json(root/'metadata.json', dict(header, index_sha256=digest(root/'index.json')))
        root.rename(out)
    return dict(status='built', recordings=len(records), **header)


def arguments(parser):
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--stage-run', type=Path, help='Use the checkpoints directory for --fold')
    parser.add_argument('--stage-epoch', type=int, help='Preselected Stage epoch, required for --fold')
    parser.add_argument('--fps', type=int, choices=STAGE_FPS, required=True)
    parser.add_argument('--splits', choices=('train', 'val', 'test'), nargs='+', default=['train', 'val'])
    parser.add_argument('--final-test', action='store_true')
    parser.add_argument('--fold', type=int, help='Only records held out by this training fold')
    parser.add_argument('--folds-dir', type=Path, default=OUTPUT/'folds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument('--out', type=Path, required=True, help='New cache directory')
    args = parser.parse_args()
    result = process(stage_run(args.fps, args.stage_run), args.fps, args.manifest,
                     args.splits, args.folds_dir, args.fold, args.out, final_test=args.final_test,
                     stage_epoch=args.stage_epoch)
    print(args.out, result['recordings'], 'recordings')


if __name__ == '__main__':
    main()
