"""Train and score joint Pro-8B on exactly one training recording."""
import argparse
from pathlib import Path
import subprocess
import sys

from timeline import HERE, OUTPUT, load_manifest, read_json, write_json


def summarize(run, recording_id, epochs, min_f1, max_error):
    history = []
    for epoch in range(1, epochs + 1):
        checkpoint = run / f'epoch-{epoch}'
        steps = read_json(checkpoint / 'steps.json')
        metrics = read_json(checkpoint / 'validation' / 'metrics.json')
        if [s['id'] for s in steps] != [recording_id] or [r['id'] for r in metrics['recordings']] != [recording_id]:
            raise ValueError(f'{checkpoint}: expected training and evaluation on {recording_id} only')
        stage, events = metrics['stage'], metrics['event_micro']
        start, end = metrics['median_start_error_seconds'], metrics['median_end_error_seconds']
        stage_timing_pass = (stage['support'] > 0 and stage['f1'] is not None and stage['f1'] >= min_f1
                             and all(e is not None and e <= max_error for e in (start, end)))
        events_pass = events['f1'] >= min_f1 if events['f1'] is not None else events['predicted'] == events['support'] == 0
        history.append(dict(epoch=epoch, checkpoint=str(checkpoint.resolve()), loss=steps[0]['loss'],
                            language_loss=steps[0]['language_loss'], timing_loss=steps[0]['timing_loss'],
                            stage_f1=stage['f1'], matched_stages=stage['tp'], annotated_stages=stage['support'],
                            event_f1=events['f1'], annotated_events=events['support'], predicted_events=events['predicted'],
                            median_start_error_seconds=start, median_end_error_seconds=end,
                            stage_timing_pass=stage_timing_pass, events_pass=events_pass,
                            passed=metrics['invalid_recordings'] == 0 and stage_timing_pass and events_pass))
    passing = [row['epoch'] for row in history if row['passed']]
    return dict(recording_id=recording_id, min_f1=min_f1, max_median_boundary_error_seconds=max_error,
                memorization_observed=bool(passing), passing_epochs=passing, final_epoch_passed=history[-1]['passed'],
                epochs=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT / 'manifest.json')
    parser.add_argument('--recording-id', help='Defaults to the first training recording in manifest order')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--fps', type=float, default=4.0, help='Video sampling rate (default %(default)s FPS)')
    parser.add_argument('--out', type=Path, help='Defaults to joint_overfit/<recording-id> under whole_video_sft')
    parser.add_argument('--resume', action='store_true', help='Continue from the last completed epoch')
    parser.add_argument('--min-f1', type=float, default=.9, help='Required stage and event F1')
    parser.add_argument('--max-error-seconds', type=float, default=1., help='Largest passing median boundary error')
    args = parser.parse_args()
    if not 0 < args.fps < float('inf'):
        parser.error('--fps must be finite and positive')
    if args.epochs < 1 or not 0 < args.min_f1 <= 1 or not 0 <= args.max_error_seconds < float('inf'):
        parser.error('Provide positive epochs, F1 in (0, 1], and a finite nonnegative boundary error')
    training = [r for r in load_manifest(args.manifest)['recordings'] if r['split'] == 'train']
    if not training:
        parser.error('The manifest has no training recordings')
    selected = args.recording_id if args.recording_id is not None else training[0]['id']
    if not selected or sum(r['id'] == selected for r in training) != 1:
        parser.error('--recording-id must identify exactly one recording in the training split')
    run = args.out or OUTPUT / 'joint_overfit' / selected
    print(f'Training and scoring {selected} for {args.epochs} epochs. Output: {run}', flush=True)
    cmd = [sys.executable, '-u', str(HERE / 'train.py'), '--joint-timing', '--model', '8B',
           '--overfit-id', selected, '--manifest', str(args.manifest), '--epochs', str(args.epochs),
           '--out', str(run), '--fps', str(args.fps)]
    if args.resume:
        cmd.append('--resume')
    subprocess.run(cmd, check=True)
    report = summarize(run, selected, args.epochs, args.min_f1, args.max_error_seconds)
    write_json(run / 'overfit_report.json', report)
    print('epoch    loss  stage_F1  event_F1  start_err_s  end_err_s   pass')
    def display(value):
        return 'n/a' if value is None else f'{value:.3f}'
    for row in report['epochs']:
        values = [display(row[key]) for key in ('loss', 'stage_f1', 'event_f1', 'median_start_error_seconds',
                                                'median_end_error_seconds')]
        print(f"{row['epoch']:5d} {values[0]:>7} {values[1]:>9} {values[2]:>9} "
              f"{values[3]:>12} {values[4]:>10}   {row['passed']}")
    print(f"Epochs meeting memorization thresholds: {report['passing_epochs']}. Report: {run / 'overfit_report.json'}")


if __name__ == '__main__':
    main()
