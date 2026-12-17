"""Check single-recording memorization for every active joint frame task."""
import argparse
from pathlib import Path
import subprocess
import sys

from joint_data import OUTPUT, load_manifest
from joint_windows import event_training_arguments, settings_from_args, window_arguments
from timeline import HERE, UNKNOWN, read_json, write_json


def passes(metrics, min_f1, max_error):
    return (metrics['support'] > 0 and (metrics['f1'] or 0.) >= min_f1 and
            all(metrics[key] is not None and metrics[key] <= max_error
                for key in ('median_start_error_frames', 'median_end_error_frames')))


def summarize(run, recording_id, epochs, min_f1, max_error):
    history = []
    for epoch in range(1, epochs + 1):
        checkpoint = run / f'epoch-{epoch}'
        steps = read_json(checkpoint / 'steps.json')
        metrics = read_json(checkpoint / 'validation' / 'metrics.json')
        if [s['id'] for s in steps] != [recording_id] or [r['id'] for r in metrics['recordings']] != [recording_id]:
            raise ValueError(f'{checkpoint}: expected training and evaluation on {recording_id} only')
        tasks = metrics['stages'].copy()
        if 'event_micro' in metrics:
            tasks['events'] = metrics['event_micro']
        passed = {k: passes(v, min_f1, max_error) for k, v in tasks.items()}
        entry = dict(epoch=epoch, checkpoint=str(checkpoint.resolve()), training=steps[0],
                     tasks=tasks, passed_tasks=passed,
                     passed=metrics['invalid_recordings'] == 0 and all(passed.values()))
        if 'events' in tasks:
            entry['event_queries'] = metrics['recordings'][0].get('event_queries')
        history.append(entry)
    passing = [row['epoch'] for row in history if row['passed']]
    return dict(recording_id=recording_id, min_f1=min_f1, max_median_boundary_error_frames=max_error,
                memorization_observed=bool(passing), passing_epochs=passing, final_epoch_passed=history[-1]['passed'],
                epochs=history)


def named_count(row, settings):
    keys = ('events',) if settings.events else settings.stages
    return sum(r['label'] != UNKNOWN for t in row['target'].values() for key in keys for r in t[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--recording-id', help='Defaults to most named events, or most named stages in stage mode')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--model', choices=('8B', '32B'), default='8B')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--min-f1', type=float, default=.9)
    parser.add_argument('--max-error-frames', type=float, default=60.)
    window_arguments(parser)
    event_training_arguments(parser)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.min_f1 <= 1 or not 0 <= args.max_error_frames < float('inf'):
        parser.error('Provide positive epochs, F1 in (0, 1], and a finite nonnegative boundary error')
    training = [r for r in load_manifest(args.manifest)['recordings'] if r['split'] == 'train']
    settings = settings_from_args(args)
    selected = args.recording_id or max(training, key=lambda row: named_count(row, settings))['id']
    if not any(r['id'] == selected for r in training):
        parser.error('--recording-id must identify a recording in the training split')
    root = OUTPUT/'joint_overfit'
    if args.task_mode != 'joint':
        root = root/args.task_mode
    run = args.out or root/selected
    cmd = [sys.executable, '-u', str(HERE/'train.py'), '--overfit-id', selected, '--out', str(run)]
    for k in ('model', 'manifest', 'epochs', 'fps', 'task_mode', 'stage_mode', 'window_seconds',
              'window_step', 'prediction_stride', 'event_frame_lr', 'event_positive_fraction'):
        cmd.extend(['--' + k.replace('_', '-'), str(getattr(args, k))])
    if args.prompt_file:
        cmd.extend(['--prompt-file', str(args.prompt_file)])
    if args.resume:
        cmd.append('--resume')
    subprocess.run(cmd, check=True)
    report = summarize(run, selected, args.epochs, args.min_f1, args.max_error_frames)
    write_json(run/'overfit_report.json', report)
    for row in report['epochs']:
        print('Epoch', row['epoch'], 'loss', row['training']['loss'],
              'F1', {k: v['f1'] for k, v in row['tasks'].items()}, 'passed', row['passed_tasks'])
    print('Epochs meeting thresholds:', report['passing_epochs'], run/'overfit_report.json')


if __name__ == '__main__':
    main()
