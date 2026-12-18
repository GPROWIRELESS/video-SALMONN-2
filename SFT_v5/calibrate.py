"""Choose per-event thresholds from complete out-of-fold training predictions on CPU."""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from .decode_config import DEFAULT_FILE, DecodeConfig
from .joint_data import EVENTS, OUTPUT, load_manifest
from .joint_windows import Settings
from .metrics import interval_metrics
from .replay import read_answers
from .temporal_decode import assemble
from .timeline import TRACKS, read_json, write_json

DEFAULT_GRID = (.1, .25, .5, .75)


def _held_out(manifest, folds):
    """Verify every split against the outer manifest before opening any predictions."""
    outer = load_manifest(manifest)
    if outer.get('oof') or outer['all_train']:
        raise ValueError('Calibration needs the primary train/val/test manifest')
    train = {r['id']: r for r in outer['recordings'] if r['split'] == 'train'}
    held_out = {}
    signature = None
    for epoch in folds:
        path = epoch.parent/'manifest.json'
        inner = load_manifest(path)
        if inner.get('oof') is not True:
            raise ValueError(f'{epoch}: expected a training-only OOF fold manifest')
        # load_manifest checks that recording IDs are unique and no group crosses splits.
        if {r['id'] for r in inner['recordings']} != train.keys():
            raise ValueError(f'{epoch}: fold must partition exactly the primary training recordings')
        run = read_json(epoch.parent/'config.json')
        if run.get('overfit_id') is not None:
            raise ValueError(f'{epoch}: cannot use predictions from an overfit run')
        if run.get('manifest_sha256') != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'{epoch}: fold manifest does not match training metadata')
        inputs = read_json(epoch/'input_config.json')
        settings = Settings.from_config(inputs)
        if not settings.events or settings != Settings.from_config(run):
            raise ValueError(f'{epoch}: require matching training and checkpoint event settings')
        current = (settings, inputs['model'], inputs['fps'], inputs['resolution'])
        if signature is not None and current != signature:
            raise ValueError(f'{epoch}: inconsistent input settings between folds')
        signature = current
        for r in inner['recordings']:
            name = r['id']
            if any(r[k] != train[name][k] for k in ('group', 'frames', 'source_fps', 'video', 'target')):
                raise ValueError(f'{epoch}: recording or labels differ from training data for {name}')
            if r['split'] == 'val':
                if name in held_out:
                    raise ValueError(f'{name} appears in multiple OOF validation splits')
                held_out[name] = epoch
    if not held_out or held_out.keys() != train.keys():
        raise ValueError('OOF validation splits must cover every primary training recording once')
    return [(r, held_out[name]) for name, r in train.items()], signature[0]


def calibrate(manifest, folds, config, grid=DEFAULT_GRID):
    """Pool interval counts over all held-out hands, preserving ties with the baseline."""
    held_out, settings = _held_out(manifest, folds)
    if config.event_boundary != 'original':
        raise ValueError('Calibration requires event_boundary original')
    grid = list(dict.fromkeys(grid))
    if not grid:
        raise ValueError('Empty threshold grid')
    candidates = [config] + [replace(config, event_on=t, event_off=t, event_thresholds={})
                             for t in grid]
    pairs = [[] for _ in candidates]
    for record, epoch in held_out:
        directory = epoch/'validation'/record['id']
        rows, _ = read_answers(directory, settings, record)
        for candidate, tracks in zip(candidates, pairs, strict=True):
            decoded = assemble(rows, record['frames'], settings, candidate)
            tracks.extend((record['target'][h]['events'], decoded[h]['events']) for h in TRACKS)

    scores = [interval_metrics(tracks, EVENTS)['per_class'] for tracks in pairs]
    overrides = dict(config.event_thresholds)
    per_class = {}
    for label in EVENTS:
        # The baseline is first. An equal F1 or no positives always retains its thresholds.
        best = max(range(len(scores)), key=lambda i: scores[i][label]['f1'] or 0.)
        thresholds = candidates[best].thresholds(label)
        if best:
            overrides[label] = list(thresholds)
        per_class[label] = dict(before=config.thresholds(label), after=thresholds,
                                baseline=scores[0][label], selected=scores[best][label])
    summary = dict(iou_threshold=.5, grid=grid, event_radius=config.event_radius,
                   held_out={r['id']: str(epoch.resolve()) for r, epoch in held_out},
                   per_class=per_class)
    return replace(config, event_thresholds=overrides), summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', required=True, type=Path, nargs='+',
                        help='One epoch directory per inner training fold')
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--decoder-file', type=Path, default=DEFAULT_FILE)
    parser.add_argument('--grid', type=float, nargs='+', default=DEFAULT_GRID)
    parser.add_argument('--out', type=Path, required=True, help='New calibration output directory')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f'Choose a new directory: {args.out}')
    try:
        config, summary = calibrate(args.manifest, args.folds, DecodeConfig.load(args.decoder_file), args.grid)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True)
    config.save(args.out/'decoder.yaml')
    write_json(args.out/'calibration.json', summary)
    print(args.out/'decoder.yaml')


if __name__ == '__main__':
    main()
