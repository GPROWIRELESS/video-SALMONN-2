"""Evaluate full-video generation with one-to-one inclusive-interval matching."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from timeline import EVENTS, OUTPUT, STAGES, TRACKS, read_json, write_json


def iou(a, b):
    start, stop = max(a[0], b[0]), min(a[1], b[1])
    intersection = max(0, stop-start+1)
    return intersection / (a[1]-a[0]+1 + b[1]-b[0]+1 - intersection)


def match_intervals(truth, predicted):
    """Ordered DP: maximize match count, then total IoU. One hand and stage at a time."""
    rows, cols = len(truth), len(predicted)
    best = [[(0, 0.0)]*(cols+1) for _ in range(rows+1)]
    back = {}
    for i in range(1, rows+1):
        for j in range(1, cols+1):
            candidates = [(best[i-1][j], (i-1,j)), (best[i][j-1], (i,j-1))]
            overlap = iou(truth[i-1]['frame_number'], predicted[j-1]['frame_number'])
            if overlap >= 0.5:
                n, total = best[i-1][j-1]
                candidates.append(((n+1, total+overlap), (i-1,j-1)))
            best[i][j], back[i,j] = max(candidates)
    pairs = []
    i, j = rows, cols
    while i and j:
        a, b = back[i,j]
        if a < i and b < j:
            pairs.append((truth[a], predicted[b]))
        i, j = a, b
    return pairs


def counts(reference, prediction, fps):
    stats = Counter()
    start_errors, end_errors = [], []
    for hand in TRACKS:
        for stage in (*STAGES, 'unknown'):
            truth = [r for r in reference[hand] if r['stage'] == stage]
            pred = [r for r in prediction[hand] if r['stage'] == stage]
            matches = match_intervals(truth, pred)
            if stage not in ('none', 'unknown'):
                stats['stage', 'truth'] += len(truth)
                stats['stage', 'pred'] += len(pred)
                stats['stage', 'tp'] += len(matches)
            for key, records in [('truth', truth), ('pred', pred)]:
                for row in records:
                    stats.update((event,key) for event in row['events'] if event not in ('none', 'unknown'))
            for ref, guess in matches:
                if stage not in ('none', 'unknown'):
                    a, b = ref['frame_number']
                    x, y = guess['frame_number']
                    start_errors.append(abs(x-a)/fps)
                    end_errors.append(abs(y-b)/fps)
                for event in set(ref['events']).intersection(guess['events']) - {'none', 'unknown'}:
                    stats[event, 'tp'] += 1
    return stats, start_errors, end_errors


def validation_rank(result):
    return (-result['invalid_recordings'], result['stage']['f1'] or 0.,
            result['event_micro']['f1'] or 0.)


def scores(tp, pred, truth):
    return dict(tp=tp, predicted=pred, support=truth, precision=tp/pred if pred else None,
                recall=tp/truth if truth else None, f1=2*tp/(pred+truth) if pred+truth else None)


def summarize(stats, starts, ends):
    def measure(label):
        return scores(stats[label,'tp'], stats[label,'pred'], stats[label,'truth'])
    events = {e: measure(e) for e in EVENTS if e != 'none'}
    return dict(stage=measure('stage'), events=events,
                event_micro=scores(*(sum(m[k] for m in events.values()) for k in ('tp','predicted','support'))),
                median_start_error_seconds=median(starts) if starts else None,
                median_end_error_seconds=median(ends) if ends else None)


def evaluate(model, data, records, directory, max_tokens, *, window_seconds=None):
    from predict import generate
    total = Counter()
    all_starts, all_ends, rows = [], [], []
    model.eval()
    for row in records:
        pred, error = generate(model, data, row['video'], directory/row['id'], max_tokens, window_seconds=window_seconds)
        stats, starts, ends = counts(row['target'], pred or {'left': [], 'right': []}, row['source_fps'])
        total.update(stats)
        all_starts.extend(starts)
        all_ends.extend(ends)
        rows.append(dict(id=row['id'], error=error, **summarize(stats, starts, ends)))
    result = dict(invalid_recordings=sum(r['error'] is not None for r in rows), recordings=rows,
                  **summarize(total, all_starts, all_ends))
    write_json(directory/'metrics.json', result)
    return result


if __name__ == '__main__':
    import torch
    from model_runtime import load_model
    from predict import inference_data, model_arguments, prediction_window
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--split', choices=('train','val','test'), default='val')
    parser.add_argument('--out', type=Path, default=OUTPUT/'evaluation')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new result directory: {args.out}')
    torch.set_num_threads(4)
    manifest = read_json(args.manifest)
    data = inference_data(args.adapter, args.model, args.fps, args.resolution,
                          include_unknown=manifest.get('include_unknown', False))
    model = load_model(data.model, args.adapter)
    records = [r for r in manifest['recordings'] if r['split'] == args.split]
    if not records:
        parser.error(f'The manifest contains no recordings in {args.split!r}')
    result = evaluate(model, data, records, args.out, args.max_tokens,
                      window_seconds=prediction_window(args, model))
    write_json(args.out/'input_config.json', dict(**data.settings(), split=args.split,
               max_tokens=args.max_tokens, adapter=str(args.adapter.resolve()) if args.adapter else None))
    print(args.out/'metrics.json', result['stage'])
