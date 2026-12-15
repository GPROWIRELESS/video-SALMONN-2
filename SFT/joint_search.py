"""Search joint Pro training settings sequentially on the manifest validation split."""
import argparse
import fcntl
import hashlib
from itertools import product
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluate import validation_rank
from joint_data import OUTPUT, SCHEMA, load_manifest
from joint_windows import Settings
from timeline import HERE, ROOT, read_json, write_json


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('expected a finite positive value')
    return number


def search(args, plan):
    directory = args.out
    plan_file = directory / 'search.json'
    if plan_file.exists():
        previous = read_json(plan_file)
        if previous != plan:
            raise ValueError('Search settings changed. Use a new --out for this grid.')
    else:
        if any(p.name != '.search.lock' for p in directory.iterdir()):
            raise ValueError(f'Existing outputs have no search plan. Choose a new --out: {directory}')
        write_json(plan_file, plan)
    ranked = []
    for index, trial in enumerate(plan['trials'], start=1):
        run = directory / f'trial-{index:03d}'
        print(f"Trial {index}/{len(plan['trials'])}: {trial}", flush=True)
        if not (run / 'final.json').is_file():
            cmd = [sys.executable, '-u', str(HERE / 'train.py'), '--joint-timing', '--model', plan['model'],
                   '--manifest', plan['manifest'], '--out', str(run), '--epochs', str(args.epochs)]
            for name, value in trial.items():
                cmd.extend(['--' + name.replace('_', '-'), str(value)])
            if run.exists():
                cmd.append('--resume')
            subprocess.run(cmd, check=True)
        checkpoint = Path(read_json(run / 'best.json')['checkpoint'])
        metrics = read_json(checkpoint / 'validation' / 'metrics.json')
        row = dict(trial=index, model=plan['model'], **trial, checkpoint=str(checkpoint),
                   selection=metrics['selection'], stages=metrics['stages'], event_micro=metrics['event_micro'],
                   invalid_recordings=metrics['invalid_recordings'])
        ranked.append((validation_rank(metrics), row))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        write_json(directory / 'leaderboard.json', [r for _, r in ranked])
    best = ranked[0][1]
    write_json(directory / 'winner.json', best)
    print(f"Winner: trial {best['trial']}, validation score={best['selection']['score']}, {best['checkpoint']}", flush=True)
    prediction = directory / 'test_prediction'
    if not prediction.exists():
        with TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / 'prediction'
            subprocess.run([sys.executable, '-u', str(HERE / 'predict_timeline.py'),
                            '--adapter', best['checkpoint'], '--video', plan['test_video'],
                            '--output', str(target)], check=True)
            target.replace(prediction)
    print(f'Prediction: {prediction}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('8B', '32B'), default='8B',
                        help='Local Pro checkpoint to start each trial from (default %(default)s)')
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, default=OUTPUT/'joint_search')
    parser.add_argument('--test-video', type=Path, default=ROOT.parent/'test'/'test.mp4')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--stage-mode', nargs='+', choices=('all', 'combined', 'both'), default=['both'])
    parser.add_argument('--fps', nargs='+', type=positive, default=[10.])
    parser.add_argument('--lr', nargs='+', type=positive, default=[2e-5, 5e-5])
    parser.add_argument('--grad-clip', nargs='+', type=positive, default=[1., .5])
    parser.add_argument('--frame-lr', '--timing-lr', nargs='+', type=positive, default=[1e-3])
    parser.add_argument('--event-frame-lr', nargs='+', type=positive, default=[1e-4])
    parser.add_argument('--event-positive-fraction', nargs='+', type=float, default=[.5])
    for key in ('timing-weight', 'stage-frame-weight', 'event-frame-weight', 'event-ce-weight'):
        parser.add_argument('--'+key, nargs='+', type=positive, default=[1.])
    for key in ('window_seconds', 'window_step', 'prediction_stride'):
        parser.add_argument('--'+key.replace('_', '-'), nargs='+', type=positive, default=[getattr(Settings, key)])
    parser.add_argument('--ablation', action='store_true',
                        help='Run A–E using the baseline LR and gradient clip, varying mode, FPS and stride')
    parser.add_argument('--dry-run', action='store_true', help='Print the grid without starting training')
    args = parser.parse_args()
    if args.epochs < 1 or not args.test_video.is_file():
        parser.error('Provide a positive epoch count and an existing --test-video')
    if any(not 0 <= f < 1 for f in args.event_positive_fraction):
        parser.error('Event positive fractions must be in [0, 1)')
    rows = load_manifest(args.manifest)['recordings']
    if not all(any(r['split'] == split for r in rows) for split in ('train', 'val')):
        parser.error('The search needs both training and validation recordings in the manifest')
    keys = ('lr', 'grad_clip', 'frame_lr', 'event_frame_lr', 'event_positive_fraction',
            'timing_weight', 'stage_frame_weight', 'event_frame_weight',
            'event_ce_weight', 'fps', 'stage_mode', 'window_seconds', 'window_step', 'prediction_stride')
    if args.ablation:
        base = {k: getattr(args, k)[0] for k in keys}
        trials = [dict(base, stage_mode=mode, fps=fps, prediction_stride=stride)
                  for mode, fps, stride in [('combined', 10., .5), ('all', 10., .5), ('both', 10., .5),
                                            ('both', 4., .5), ('both', 10., .25)]]
    else:
        trials = [dict(zip(keys, combo)) for combo in product(*(dict.fromkeys(getattr(args, k)) for k in keys))]
    for trial in trials:
        Settings(trial['stage_mode'], trial['window_seconds'], trial['window_step'], trial['prediction_stride'])
    plan = dict(schema_version=SCHEMA, model=args.model, manifest=str(args.manifest.resolve()),
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                epochs=args.epochs, test_video=str(args.test_video.resolve()), trials=trials)
    print(f'Pro-{args.model}: {len(trials)} trials x {args.epochs} epochs. Output: {args.out}', flush=True)
    if args.dry_run:
        for i, trial in enumerate(trials, start=1):
            print(f'{i}: {trial}')
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.search.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'A search is already running in {args.out}')
        search(args, plan)


if __name__ == '__main__':
    main()
