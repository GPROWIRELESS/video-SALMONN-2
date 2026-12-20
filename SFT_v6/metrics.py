"""CPU-only interval matching and diagnostics for dual-instrument timelines."""
from collections import Counter
from math import isfinite
from numbers import Real
from statistics import mean, median

from .joint_data import STAGES
from .timeline import TRACKS, UNKNOWN

SHORT_SECONDS = 1.0


def iou(a, b):
    start, stop = max(a[0], b[0]), min(a[1], b[1])
    intersection = max(0, stop-start+1)
    return intersection / (a[1]-a[0]+1 + b[1]-b[0]+1 - intersection)


def match_intervals(truth, predicted, threshold=.5):
    """Maximize match count, then total IoU within a hand and label, preserving order."""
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


def validation_rank(result, criterion='score'):
    if 'selection' in result:
        return (-result['invalid_recordings'], result['selection'][criterion])
    return (-result['invalid_recordings'], result['stage']['f1'] or 0.,
            result['event_micro']['f1'] or 0.)


def scores(tp, pred, truth):
    return dict(tp=tp, predicted=pred, support=truth, precision=tp/pred if pred else None,
                recall=tp/truth if truth else None, f1=2*tp/(pred+truth) if pred+truth else None)


def _short_recall(counts, labels, threshold):
    def summarize(keys):
        tp = sum(counts[k, 'short_tp'] for k in keys)
        support = sum(counts[k, 'short_support'] for k in keys)
        return dict(tp=tp, support=support, recall=tp/support if support else None)

    named = [k for k in labels if k != UNKNOWN]
    return dict(max_duration_seconds=SHORT_SECONDS, iou_threshold=threshold, **summarize(named),
                per_class={k: summarize([k]) for k in named})


def interval_metrics(pairs, labels, threshold=.5, *, track_fps=None):
    """Aggregate across independent tracks, optionally using one source FPS per track."""
    counts = Counter()
    errors = {k: [] for k in ('start', 'end', 'duration')}
    for i, (truth, pred) in enumerate(pairs):
        limit = SHORT_SECONDS * track_fps[i] if track_fps is not None else None
        for label in labels:
            refs = [r for r in truth if r['label'] == label]
            guesses = [r for r in pred if r['label'] == label]
            matches = match_intervals(refs, guesses, threshold)
            counts[label, 'support'] += len(refs)
            counts[label, 'pred'] += len(guesses)
            counts[label, 'tp'] += len(matches)
            # Classify references by inclusive source duration after matching all
            # lengths. A longer prediction may still match a short reference.
            if limit is not None and label != UNKNOWN:
                counts[label, 'short_support'] += sum(
                    r['frame_number'][1] - r['frame_number'][0] + 1 <= limit for r in refs)
            for ref, guess in matches:
                a, b = ref['frame_number']
                x, y = guess['frame_number']
                if limit is not None and label != UNKNOWN and b-a+1 <= limit:
                    counts[label, 'short_tp'] += 1
                errors['start'].append(abs(x-a))
                errors['end'].append(abs(y-b))
                errors['duration'].append(abs((y-x)-(b-a)))

    def combine(keys):
        return scores(*(sum(counts[label, name] for label in keys) for name in ('tp', 'pred', 'support')))

    classes = {k: combine([k]) for k in labels}
    defined = [r['f1'] for r in classes.values() if r['f1'] is not None]
    medians = {f'median_{key}_error_frames': median(values) if values else None
               for key, values in errors.items()}
    result = dict(**combine(labels), **medians, per_class=classes, macro_f1=mean(defined) if defined else None)
    if track_fps is not None:
        result['short_segments'] = _short_recall(counts, labels, threshold)
    return result


def frame_metrics(record_pairs, settings, *, source_fps=None):
    """Stage F1 includes unknown. Event F1 excludes unknown and ignores stage matching.

    Supply one source FPS per recording for named short-segment recall at IoU 0.5.
    This diagnostic does not change checkpoint selection.
    """
    record_pairs = list(record_pairs)
    track_fps = None
    if source_fps is not None:
        rates = list(source_fps)
        if len(rates) != len(record_pairs) or any(
                isinstance(f, bool) or not isinstance(f, Real) or not isfinite(f) or f <= 0 for f in rates):
            raise ValueError('Expected one finite positive source FPS per recording')
        track_fps = [float(f) for f in rates for _ in TRACKS]

    def tracks(key):
        return [(ref[h][key], pred[h][key] if pred else [])
                for ref, pred in record_pairs for h in TRACKS]

    stages = {}
    for key in settings.stages:
        pairs = tracks(key)
        stage = interval_metrics(pairs, STAGES[key], track_fps=track_fps)
        stage['named'] = interval_metrics(pairs, STAGES[key][:-1])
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
        by_iou = {str(t): interval_metrics(events, settings.events, t, track_fps=track_fps if t == .5 else None)
                  for t in (.1, .3, .5)}
        handovers = interval_metrics([(p['left']['events'], p['right']['events'])
                                      for _, p in record_pairs if p], ('handover_l_r', 'handover_r_l'))
        result.update(event_micro=by_iou['0.5'], event_by_iou=by_iou, handover_consistency=handovers)
        selection['event'] = by_iou['0.5']['f1'] or 0.
    selection['score'] = (.8 * selection['stage'] + .2 * selection['event']
                          if settings.task_mode == 'joint' else selection[settings.task_mode])
    return result


def event_query_metrics(reference, answers, settings):
    """Report raw query classification at 0.5 and localization before smoothing or merging."""
    from .joint_windows import targets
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
