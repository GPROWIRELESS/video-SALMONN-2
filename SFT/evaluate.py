"""One-to-one segment matching for independent stage and event tracks."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

from joint_data import OUTPUT as JOINT_OUTPUT, STAGES as FRAME_STAGES
from joint_data import load_manifest as load_joint_manifest, validate_target

from visual_cache import CacheLimits
from timeline import EVENTS, OUTPUT, STAGES, TRACKS, UNKNOWN, load_manifest, read_json, write_json


def iou(a, b):
    start, stop = max(a[0], b[0]), min(a[1], b[1])
    intersection = max(0, stop-start+1)
    return intersection / (a[1]-a[0]+1 + b[1]-b[0]+1 - intersection)


def match_intervals(truth, predicted, threshold=.5):
    """Ordered DP: maximize match count, then total IoU. One hand and stage at a time."""
    rows, cols = len(truth), len(predicted)
    best = [[(0, 0.0)]*(cols+1) for _ in range(rows+1)]
    back = {}
    for i in range(1, rows+1):
        for j in range(1, cols+1):
            candidates = [(best[i-1][j], (i-1,j)), (best[i][j-1], (i,j-1))]
            overlap = iou(truth[i-1]['frame_number'], predicted[j-1]['frame_number'])
            if overlap >= threshold:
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
        for stage in STAGES:
            truth = [r for r in reference[hand] if r['stage'] == stage]
            pred = [r for r in prediction[hand] if r['stage'] == stage]
            matches = match_intervals(truth, pred)
            if stage != UNKNOWN:
                stats['stage', 'truth'] += len(truth)
                stats['stage', 'pred'] += len(pred)
                stats['stage', 'tp'] += len(matches)
            for key, records in [('truth', truth), ('pred', pred)]:
                for row in records:
                    stats.update((event,key) for event in row['events'] if event != UNKNOWN)
            for ref, guess in matches:
                if stage != UNKNOWN:
                    a, b = ref['frame_number']
                    x, y = guess['frame_number']
                    start_errors.append(abs(x-a)/fps)
                    end_errors.append(abs(y-b)/fps)
                for event in set(ref['events']).intersection(guess['events']) - {UNKNOWN}:
                    stats[event, 'tp'] += 1
    return stats, start_errors, end_errors


def validation_rank(result, criterion='score'):
    if 'selection' in result:
        return (-result['invalid_recordings'], result['selection'][criterion])
    return (-result['invalid_recordings'], result['stage']['f1'] or 0.,
            result['event_micro']['f1'] or 0.)


def scores(tp, pred, truth):
    return dict(tp=tp, predicted=pred, support=truth, precision=tp/pred if pred else None,
                recall=tp/truth if truth else None, f1=2*tp/(pred+truth) if pred+truth else None)


def summarize(stats, starts, ends):
    def measure(label):
        return scores(stats[label,'tp'], stats[label,'pred'], stats[label,'truth'])
    events = {e: measure(e) for e in EVENTS if e != UNKNOWN}
    return dict(stage=measure('stage'), events=events,
                event_micro=scores(*(sum(m[k] for m in events.values()) for k in ('tp','predicted','support'))),
                median_start_error_seconds=median(starts) if starts else None,
                median_end_error_seconds=median(ends) if ends else None)


def evaluate_legacy(model, data, records, directory, max_tokens, *, window_seconds=None):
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


def interval_metrics(pairs, labels, threshold=.5):
    """Aggregate across recordings and hands without matching across either boundary."""
    counts = Counter()
    errors = {k: [] for k in ('start', 'end', 'duration')}
    for truth, pred in pairs:
        for label in labels:
            refs = [r for r in truth if r['label'] == label]
            guesses = [r for r in pred if r['label'] == label]
            matches = match_intervals(refs, guesses, threshold)
            counts[label, 'support'] += len(refs)
            counts[label, 'pred'] += len(guesses)
            counts[label, 'tp'] += len(matches)
            for ref, guess in matches:
                a, b = ref['frame_number']
                x, y = guess['frame_number']
                errors['start'].append(abs(x-a))
                errors['end'].append(abs(y-b))
                errors['duration'].append(abs((y-x)-(b-a)))

    def combine(keys):
        return scores(*(sum(counts[label, name] for label in keys) for name in ('tp', 'pred', 'support')))

    classes = {k: combine([k]) for k in labels}
    defined = [r['f1'] for r in classes.values() if r['f1'] is not None]
    medians = {f'median_{key}_error_frames': median(values) if values else None
               for key, values in errors.items()}
    return dict(**combine(labels), **medians, per_class=classes, macro_f1=mean(defined) if defined else None)


def frame_metrics(record_pairs, settings):
    """Stage F1 includes unknown. Event F1 excludes unknown and ignores stage matching."""
    def tracks(key):
        return [(ref[h][key], pred[h][key] if pred else [])
                for ref, pred in record_pairs for h in TRACKS]

    stages = {}
    for key in settings.stages:
        pairs = tracks(key)
        stage = interval_metrics(pairs, FRAME_STAGES[key])
        stage['named'] = interval_metrics(pairs, FRAME_STAGES[key][:-1])
        correct = total = 0
        for truth, guesses in pairs:
            for r in truth:
                a, b = r['frame_number']
                total += b-a+1
                for guess in guesses:
                    if guess['label'] == r['label']:
                        x, y = guess['frame_number']
                        correct += max(0, min(y, b)-max(x, a)+1)
        stage['frame_accuracy'] = correct / total
        stages[key] = stage
    selection = {}
    result = dict(stages=stages, selection=selection)
    if stages:
        selection['stage'] = mean(s['f1'] or 0. for s in stages.values())
    if settings.events:
        events = tracks('events')
        by_iou = {str(t): interval_metrics(events, settings.events, t) for t in (.1, .3, .5)}
        handovers = interval_metrics([(p['left']['events'], p['right']['events'])
                                      for _, p in record_pairs if p], ('handover_l_r', 'handover_r_l'))
        result.update(event_micro=by_iou['0.5'], event_by_iou=by_iou, handover_consistency=handovers)
        selection['event'] = by_iou['0.5']['f1'] or 0.
    selection['score'] = (.8 * selection['stage'] + .2 * selection['event']
                          if settings.task_mode == 'joint' else selection[settings.task_mode])
    return result


def event_query_metrics(reference, answers, settings):
    """Measure classification and localization separately, before thresholding and merging."""
    from joint_windows import targets
    import numpy as np
    frames = [row['frame'] for row in answers]
    _, bounds, mask = targets(reference, frames, settings)
    n = len(settings.stages)
    positive = mask[..., n:]
    candidates = [row[h]['events'][event] for row in answers for h in TRACKS for event in settings.events]
    probabilities = np.array([x['probability'] for x in candidates]).reshape(positive.shape)
    predicted = probabilities >= .5
    raw = np.array([x['frame_number'] for x in candidates]).reshape(*positive.shape, 2)
    truth = bounds[..., n:, :][positive]
    center = np.broadcast_to(np.array(frames)[:, None, None], positive.shape)[positive]
    offsets = (raw[positive] - center[:, None]) * [-1., 1.]
    errors = np.abs(raw[positive] - truth)

    def classification(actual, guess):
        return scores(int((actual & guess).sum()), int(guess.sum()), int(actual.sum()))

    return dict(**classification(positive, predicted), questions=int(positive.size),
                per_class={key: classification(positive[..., i], predicted[..., i])
                           for i, key in enumerate(settings.events)},
                mean_positive_probability=float(probabilities[positive].mean()) if positive.any() else None,
                mean_negative_probability=float(probabilities[~positive].mean()) if (~positive).any() else None,
                median_predicted_offsets_frames=np.median(offsets, axis=0).tolist() if len(truth) else None,
                median_boundary_error_frames=np.median(errors, axis=0).tolist() if len(truth) else None,
                single_frame_on_positives=int((np.rint(offsets) <= 0).all(axis=1).sum()))


def evaluate(model, data, records, directory, max_tokens=4096, *, window_seconds=None,
             distributed=False, cache_dir=None, prefetch=False, limits=CacheLimits()):
    """Split whole recordings across replicas, then compute global metrics in manifest order."""
    from predict import generate
    settings = model.frame_heads.settings
    model.eval()
    rank, size = 0, 1
    if distributed:
        import torch.distributed as dist
        rank, size = dist.get_rank(), dist.get_world_size()
        paths = [directory]
        dist.broadcast_object_list(paths, src=0)
        directory = paths[0]
    local = []
    for index in range(rank, len(records), size):
        row = records[index]
        pred, error = generate(model, data, row['video'], directory/row['id'], max_tokens,
                               window_seconds=window_seconds, cache_dir=cache_dir, prefetch=prefetch, limits=limits)
        if pred is not None:
            validate_target(pred, row['frames'], tasks=settings.tasks)
        pair = (row['target'], pred)
        metrics = dict(id=row['id'], error=error, **frame_metrics([pair], settings))
        if settings.events:
            metrics['event_queries'] = None
            if pred is not None:
                answers = read_json(directory/row['id']/'window_answers.json')
                metrics['event_queries'] = event_query_metrics(row['target'], answers, settings)
        local.append((index, pred, metrics))
    if distributed:
        shards = [None] * size
        dist.all_gather_object(shards, local)
        if rank:
            return None
        local = sorted(item for shard in shards for item in shard)
    pairs = [(records[index]['target'], pred) for index, pred, _ in local]
    rows = [metrics for _, _, metrics in local]
    result = dict(invalid_recordings=sum(r['error'] is not None for r in rows), recordings=rows,
                  **frame_metrics(pairs, settings))
    write_json(directory/'metrics.json', result)
    return result


if __name__ == '__main__':
    import torch
    from model_runtime import load_model
    from predict import inference_data, model_arguments, prediction_window
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--split', choices=('train','val','test'), default='val')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    joint = args.adapter and read_json(args.adapter/'input_config.json').get('joint_frames')
    root = JOINT_OUTPUT if joint else OUTPUT
    args.out = args.out or root/'evaluation'
    if args.out.exists():
        parser.error(f'Choose a new result directory: {args.out}')
    torch.set_num_threads(4)
    manifest = (load_joint_manifest if joint else load_manifest)(args.manifest or root/'manifest.json')
    records = [r for r in manifest['recordings'] if r['split'] == args.split]
    if not records:
        parser.error(f'The manifest contains no recordings in {args.split!r}')
    data = inference_data(args.adapter, args.model, args.fps, args.resolution)
    model = load_model(data.model, args.adapter)
    evaluator = evaluate if joint else evaluate_legacy
    result = evaluator(model, data, records, args.out, args.max_tokens,
                       window_seconds=prediction_window(args, model))
    metadata = model.frame_heads.settings.metadata() if joint else {}
    write_json(args.out/'input_config.json', dict(**data.settings(), **metadata, split=args.split,
               max_tokens=args.max_tokens, adapter=str(args.adapter.resolve()) if args.adapter else None))
    print(args.out/'metrics.json', result['selection' if joint else 'stage'])
