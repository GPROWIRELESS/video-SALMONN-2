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
from joint_windows import TASK_MODES, Settings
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
                   selection=metrics['selection'], stages=metrics['stages'],
                   invalid_recordings=metrics['invalid_recordings'])
        if 'event_micro' in metrics:
            row['event_micro'] = metrics['event_micro']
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
    parser.add_argument('--out', type=Path)
    parser.add_argument('--test-video', type=Path, default=ROOT.parent/'test'/'test.mp4')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--task-mode', choices=TASK_MODES, default=Settings.task_mode,
                        help='One task mode per leaderboard so validation scores are comparable')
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
                        help='Vary enabled stage granularity, FPS and stride at baseline LR and gradient clip')
    parser.add_argument('--dry-run', action='store_true', help='Print the grid without starting training')
    args = parser.parse_args()
    if args.out is None:
        args.out = OUTPUT / ('joint_search' if args.task_mode == 'joint' else f'{args.task_mode}_search')
    settings = Settings(task_mode=args.task_mode)
    if args.epochs < 1 or not args.test_video.is_file():
        parser.error('Provide a positive epoch count and an existing --test-video')
    if settings.events and any(not 0 <= f < 1 for f in args.event_positive_fraction):
        parser.error('Event positive fractions must be in [0, 1)')
    rows = load_manifest(args.manifest)['recordings']
    if not all(any(r['split'] == split for r in rows) for split in ('train', 'val')):
        parser.error('The search needs both training and validation recordings in the manifest')
    keys = ('lr', 'grad_clip', 'frame_lr', 'event_frame_lr', 'event_positive_fraction',
            'timing_weight', 'stage_frame_weight', 'event_frame_weight',
            'event_ce_weight', 'fps', 'stage_mode', 'window_seconds', 'window_step', 'prediction_stride')
    if not settings.events:
        keys = tuple(k for k in keys if not k.startswith('event_'))
    if not settings.stages:
        keys = tuple(k for k in keys if k not in ('stage_mode', 'frame_lr', 'stage_frame_weight'))
    if args.ablation:
        base = {k: getattr(args, k)[0] for k in keys}
        trials = []
        if settings.stages:
            trials.extend(dict(base, stage_mode=mode, fps=10., prediction_stride=.5)
                          for mode in ('combined', 'all'))
            base['stage_mode'] = 'both'
        trials.extend(dict(base, fps=fps, prediction_stride=stride)
                      for fps, stride in [(10., .5), (4., .5), (10., .25)])
    else:
        trials = [dict(zip(keys, combo)) for combo in product(*(dict.fromkeys(getattr(args, k)) for k in keys))]
    for trial in trials:
        if args.task_mode != 'joint':
            trial['task_mode'] = args.task_mode
        Settings(trial.get('stage_mode', 'both'), trial['window_seconds'], trial['window_step'],
                 trial['prediction_stride'], task_mode=args.task_mode)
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
