"""Decode one recording on CPU, without modifying the original query answers."""
from collections import Counter
from math import isclose, isfinite

from .decode_config import DecodeConfig
from .joint_data import STAGES, interval, validate_target
from .timeline import TRACKS, UNKNOWN


def decode_track(samples, frames):
    """Fuse overlapping proposals by confidence, respecting all queried classes.

    A negative query always separates two instances. Disjoint proposals also
    separate adjacent instances of the same label, even without a negative query.
    """
    runs = []
    active = None
    for i, (q, label, weight, span) in enumerate(samples):
        if label is None:
            active = None
            continue
        left = max(1, min(q, round(span[0])))
        right = min(frames, max(q, round(span[1])))
        if active is None or active['label'] != label or active['last_end'] < left:
            active = dict(label=label, first=i, weight=0., left=0., right=0.)
            runs.append(active)
        active['last_end'] = right
        active['last'] = i
        active['weight'] += weight
        active['left'] += left * weight
        active['right'] += right * weight
    result = []
    for run in runs:
        i, j = run['first'], run['last']
        low = samples[i-1][0]+1 if i else 1
        high = samples[j+1][0]-1 if j+1 < len(samples) else frames
        start = max(low, min(samples[i][0], round(run['left']/run['weight'])))
        end = min(high, max(samples[j][0], round(run['right']/run['weight'])))
        if result and result[-1]['frame_number'][1] >= start:
            previous = result[-1]['frame_number']
            cut = (previous[1] + start - 1) // 2
            previous[1], start = cut, cut+1
        result.append(interval(run['label'], start, end))
    return result


def complete(rows, frames):
    """Fill gaps in the union without splitting overlapping events or joining attempts."""
    result, covered = [], 0
    for row in sorted(rows, key=lambda r: r['frame_number'][0]):
        a, b = row['frame_number']
        if a > covered+1:
            if row['label'] == UNKNOWN:
                row = interval(UNKNOWN, covered+1, b)
            elif result and result[-1]['label'] == UNKNOWN:
                result[-1]['frame_number'][1] = a-1
            else:
                result.append(interval(UNKNOWN, covered+1, a-1))
        result.append(row)
        covered = max(covered, b)
    if covered < frames:
        if result and result[-1]['label'] == UNKNOWN:
            result[-1]['frame_number'][1] = frames
        else:
            result.append(interval(UNKNOWN, covered+1, frames))
    return result


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _check_item(item, field, name):
    p = item.get(field) if isinstance(item, dict) else None
    if not _finite(p) or not 0 <= p <= 1 or (field == 'confidence' and not p):
        raise ValueError(f'{name}: invalid {field}')
    span = item.get('frame_number')
    # The raw regression head may extrapolate past the video or reverse an offset.
    if not isinstance(span, (list, tuple)) or len(span) != 2 or not all(map(_finite, span)):
        raise ValueError(f'{name}: expected two finite frame_number values')


def _check_rows(rows, frames, settings, config):
    if type(frames) is not int or frames < 1 or not rows:
        raise ValueError('Decoding requires a nonempty recording and at least one query')
    last = 0
    for row in rows:
        q = row.get('frame') if isinstance(row, dict) else None
        if type(q) is not int or not last < q <= frames:
            raise ValueError('Query frames must be strictly increasing integers within the video')
        last = q
        for hand in TRACKS:
            obs = row.get(hand)
            if not isinstance(obs, dict):
                raise ValueError(f'Frame {q}: missing {hand} observations')
            for key in settings.stages:
                item = obs.get(key)
                name = f'Frame {q} {hand} {key}'
                _check_item(item, 'confidence', name)
                if item.get('label') not in STAGES[key]:
                    raise ValueError(f'{name}: invalid stage label')
                if 'probabilities' in item or config.stage_method == 'probability':
                    dist = item.get('probabilities')
                    if not isinstance(dist, dict) or dist.keys() != set(STAGES[key]):
                        raise ValueError(f'{name}: expected full stage probabilities. '
                                         'Use vote for top-1-only recordings.')
                    if (not all(_finite(p) and 0 <= p <= 1 for p in dist.values())
                            or not isclose(sum(dist.values()), 1., abs_tol=1e-5)
                            or not isclose(dist[item['label']], max(dist.values()), abs_tol=1e-6)
                            or not isclose(dist[item['label']], item['confidence'], abs_tol=1e-6)):
                        raise ValueError(f'{name}: invalid stage probability distribution')
            if settings.events:
                events = obs.get('events')
                if not isinstance(events, dict):
                    raise ValueError(f'Frame {q}: missing {hand} events')
                for label in settings.events:
                    _check_item(events.get(label), 'probability', f'Frame {q} {hand} {label}')


def _stage_samples(rows, hand, key, radius, method):
    items = [r[hand][key] for r in rows]
    samples = []
    for i, item in enumerate(items):
        label, weight = item['label'], item['confidence']
        if method != 'none' and radius:
            neighbors = items[max(0, i-radius):i+radius+1]
            if method == 'vote':
                # Ties follow time order. Preserve the original endpoint weight
                # when replaying the confidence vote with proposal fusion.
                votes = Counter()
                for other in neighbors:
                    votes[other['label']] += other['confidence']
                label = max(votes, key=votes.get)
            else:
                scores = {k: sum(x['probabilities'][k] for x in neighbors) for k in STAGES[key]}
                label = max(scores, key=scores.get)
                weight = scores[label] / len(neighbors)
        samples.append((rows[i]['frame'], label, weight, item['frame_number']))
    return samples


def _event_samples(rows, hand, label, config):
    on, off = config.thresholds(label)
    items = [r[hand]['events'][label] for r in rows]
    probs = [item['probability'] for item in items]
    active = False
    samples = []
    for i, item in enumerate(items):
        neighbors = probs[max(0, i-config.event_radius):i+config.event_radius+1]
        p = sum(neighbors) / len(neighbors)
        active = p >= (off if active else on)
        samples.append((rows[i]['frame'], label if active else None, p, item['frame_number']))
    return samples


def _hybrid_cut(midpoint, left, right, raw_left, raw_right):
    """Fuse adjacent endpoints only if supported by their own raw classes.

    The last left query predicts an inclusive end, the first right query an
    inclusive start. Both must imply a cut between the two query positions.
    The midpoint has unit weight, each endpoint its original class confidence.
    """
    if left[1] != raw_left['label'] or right[1] != raw_right['label']:
        return midpoint
    end, before = round(left[3][1]), round(right[3][0])-1
    if not (left[0] <= end < right[0] and left[0] <= before < right[0]):
        return midpoint
    a, b = raw_left['confidence'], raw_right['confidence']
    return round((midpoint + a*end + b*before) / (1+a+b))


def _segments(samples, frames, boundary, raw=None):
    if boundary == 'original':
        return decode_track(samples, frames)
    # Changes in the final label sequence define the only boundaries.
    # A negative event query still separates successive positive runs.
    result = []
    start = 1
    for i, left in enumerate(samples):
        label = left[1]
        if i+1 == len(samples):
            end = frames
        else:
            right = samples[i+1]
            if right[1] == label:
                continue
            end = (left[0]+right[0])//2
            if boundary == 'hybrid':
                end = _hybrid_cut(end, left, right, raw[i], raw[i+1])
        if label is not None:
            result.append(interval(label, start, end))
        start = end+1
    return result


def assemble(rows, frames, settings, config=None):
    """Run symmetric filters separately on each hand, stage granularity and event."""
    config = DecodeConfig() if config is None else config
    _check_rows(rows, frames, settings, config)
    radius = round(min(len(rows), config.stage_radius_seconds / settings.prediction_stride))
    result = {}
    for hand in TRACKS:
        tracks = {}
        for key in settings.stages:
            samples = _stage_samples(rows, hand, key, radius, config.stage_method)
            raw = [r[hand][key] for r in rows] if config.stage_boundary == 'hybrid' else None
            tracks[key] = complete(_segments(samples, frames, config.stage_boundary, raw), frames)
        if settings.events:
            events = []
            for label in settings.events:
                samples = _event_samples(rows, hand, label, config)
                events.extend(_segments(samples, frames, config.event_boundary))
            tracks['events'] = complete(events, frames)
        result[hand] = tracks
    validate_target(result, frames, tasks=settings.tasks)
    return result
