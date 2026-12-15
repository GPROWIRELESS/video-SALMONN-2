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
from timeline import HERE, OUTPUT, ROOT, load_manifest, read_json, write_json

DEFAULT_WINDOW_SECONDS = 2.0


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
        previous.setdefault('model', '8B')
        for trial in previous['trials']:
            trial.setdefault('fps', 4.0)  # Older search plans used the trainer's 4 FPS default.
            trial.setdefault('window_seconds', DEFAULT_WINDOW_SECONDS)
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
        row = dict(trial=index, model=plan['model'], **trial, checkpoint=str(checkpoint), stage_f1=metrics['stage']['f1'],
                   event_f1=metrics['event_micro']['f1'], invalid_recordings=metrics['invalid_recordings'],
                   median_start_error_seconds=metrics['median_start_error_seconds'],
                   median_end_error_seconds=metrics['median_end_error_seconds'])
        ranked.append((validation_rank(metrics), row))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        write_json(directory / 'leaderboard.json', [r for _, r in ranked])
    best = ranked[0][1]
    write_json(directory / 'winner.json', best)
    print(f"Winner: trial {best['trial']}, validation stage F1={best['stage_f1']}, {best['checkpoint']}", flush=True)
    prediction = directory / 'test_prediction.json'
    if not prediction.exists():
        with TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / 'prediction.json'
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
    parser.add_argument('--fps', nargs='+', type=positive, default=[4.0],
                        help='Video sampling rates to try (default 4 FPS)')
    parser.add_argument('--lr', nargs='+', type=positive, default=[2e-5, 5e-5])
    parser.add_argument('--grad-clip', nargs='+', type=positive, default=[1., 0.5])
    parser.add_argument('--timing-lr', nargs='+', type=positive, default=[1e-3])
    parser.add_argument('--timing-weight', nargs='+', type=positive, default=[1.])
    parser.add_argument('--window-seconds', nargs='+', type=positive, default=[DEFAULT_WINDOW_SECONDS],
                        help='Joint training window lengths to try (default 2 seconds)')
    parser.add_argument('--dry-run', action='store_true', help='Print the grid without starting training')
    args = parser.parse_args()
    if args.epochs < 1 or not args.test_video.is_file():
        parser.error('Provide a positive epoch count and an existing --test-video')
    rows = load_manifest(args.manifest)['recordings']
    if not all(any(r['split'] == split for r in rows) for split in ('train', 'val')):
        parser.error('The search needs both training and validation recordings in the manifest')
    keys = ('lr', 'grad_clip', 'timing_lr', 'timing_weight', 'fps', 'window_seconds')
    trials = [dict(zip(keys, combo)) for combo in product(*(dict.fromkeys(getattr(args, k)) for k in keys))]
    plan = dict(model=args.model, manifest=str(args.manifest.resolve()),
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
