"""Decode Event scores in source time. All output intervals use inclusive 1-based frames."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .decode_config import rules
from .joint_data import EVENTS, STAGES, export_annotations, interval, validate_target
from .targets import HANDOVERS
from .timeline import TRACKS, UNKNOWN


def _sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x.astype(float), -60., 60.)))


def _nearest(axis, seconds):
    """Closest frame onset, excluding the terminal timestamp. Earlier wins ties."""
    i = int(np.searchsorted(axis[:-1], seconds))
    if i and (i == len(axis)-1 or seconds-axis[i-1] <= axis[i]-seconds):
        return i
    return i+1


def _weighted_median(values, weights):
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1]/2)]])


@dataclass
class Signals:
    probability: np.ndarray
    start: np.ndarray
    end: np.ndarray
    before: np.ndarray
    after: np.ndarray
    # Each distance/visibility array retains one column per contributing hand.
    distances: tuple
    continuation: tuple
    competing: np.ndarray


def _smooth(probabilities, rule):
    prob = probabilities.astype(float)
    if rule.smoothing == 'mean3':
        # Only actual neighbors count at the two ends, even for a one-frame video.
        padded = np.pad(prob, 1)
        prob = (np.convolve(padded, np.ones(3), 'valid') /
                np.convolve(np.pad(np.ones_like(prob), 1), np.ones(3), 'valid'))
    return prob


def _signals(raw, label, hands, settings):
    a = raw.arrays
    k = EVENTS.index(label)
    prob = _smooth(a['probabilities'][:, hands[0], k], settings[label])
    competing = np.zeros(len(prob), bool)
    if len(hands) == 2:
        # Resolve directions before forming runs. Never bridge across a reversal.
        other = next(c for c in HANDOVERS if c != label)
        # Compare the same smoothed curves that feed hysteresis, including overrides.
        other_prob = _smooth(a['probabilities'][:, 0, EVENTS.index(other)], settings[other])
        competing = (other_prob >= settings[other].off_threshold) & (
            (other_prob > prob) | ((other_prob == prob) & (label == HANDOVERS[1])))
        prob[competing] = 0.

    def field(name):
        return a[name][:, hands, k].astype(float)

    if raw.metadata['legacy']:
        # Legacy distances are implicit in absolute frame predictions.
        zeros = np.zeros((len(prob), 1))
        return Signals(prob, *(zeros[:, 0] for _ in range(4)), (), (zeros, zeros), competing)
    start, end = (_sigmoid(field(f'event_{side}_proximity_logits')).mean(1) for side in ('start', 'end'))
    before, after = (_sigmoid(field(f'event_continues_{side}_visual_window_logits'))
                     for side in ('before', 'after'))
    policy = raw.metadata.get('localization', {})
    if not policy.get('heatmap', True):
        start.fill(0)
        end.fill(0)
    if not policy.get('continuation', True):
        before.fill(0)
        after.fill(0)
    return Signals(prob, start, end, before.mean(1), after.mean(1),
                   (field('seconds_since_start'), field('seconds_until_end')), (before, after), competing)


def _restart_in_gap(s, times, rule, left, right):
    """Only ordered local end/start peaks indicate two attempts across a gap."""
    i, j = left[-1], right[0]

    def peaks(values, lo, hi):
        return [k for k in range(lo, hi) if values[k] >= rule.peak_threshold
                and (k == 0 or values[k] > values[k-1])
                and (k+1 == len(values) or values[k] >= values[k+1])]

    ends, starts = peaks(s.end, i, j), peaks(s.start, i+1, j+1)
    if not ends or not starts or ends[0] > starts[-1]:
        return False
    if ends[0] < starts[-1]:
        return True
    # A single query can represent both endpoints. Only active queries have
    # supervised distances. Look for visible estimates on either side of it.
    if not s.distances or rule.method == 'midpoint':
        return False
    peak = times[ends[0]]
    estimates = []
    for side, run in ((1, left), (0, right)):
        visible = s.continuation[side][run] < rule.continuation_threshold
        proposed = times[run, None] + (1 if side else -1)*s.distances[side][run]
        keep = visible & (abs(proposed-peak) <= rule.search_radius_seconds+1e-9)
        if not keep.any():
            return False
        estimates.append(np.median(proposed[keep]))
    return times[i] <= estimates[0] < estimates[1]-1e-6 <= times[j]


def _candidates(signals, times, rule, stats):
    """Collect low-threshold runs with a seed, retaining only observed active indices."""
    s = signals
    active = np.flatnonzero(s.probability >= rule.off_threshold)
    if not len(active):
        return
    left, right = active[:-1], active[1:]
    split = right > left+1
    if rule.enabled and rule.prevent_boundary_conflict:
        # Separate truly adjacent attempts even if the active curve never falls.
        split |= ((s.end[left] >= rule.peak_threshold) & (s.start[right] >= rule.peak_threshold)
                  & (s.end[left] > s.end[right]) & (s.start[right] > s.start[left]))
        # The last frame of attempt A and first frame of B can share a
        # nearest query. Split this tie only with two visible, ordered estimates.
        if s.distances and rule.method != 'midpoint':
            coincident = np.minimum(s.start, s.end) >= rule.peak_threshold
            visible = ((s.after[left] < rule.continuation_threshold)
                       & (s.before[right] < rule.continuation_threshold))
            stop = times[left] + s.distances[1][left].mean(1)
            restart = times[right] - s.distances[0][right].mean(1)
            split |= (coincident[left] | coincident[right]) & visible & (stop+1e-6 < restart)
    runs = np.split(active, np.flatnonzero(split)+1)
    seeded = [r for r in runs if s.probability[r].max() >= rule.on_threshold]
    stats['seeded_runs'] += len(seeded)
    parts = []
    for run in seeded:
        if parts:
            i, j = parts[-1][-1], run[0]
            # Measure uncovered time between midpoint boundaries, not peak-to-peak distance.
            gap = ((times[j]+times[j-1]) - (times[i]+times[i+1]))/2
            link = (rule.enabled and j > i+1 and gap <= rule.max_gap_seconds+1e-9
                    and (s.after[i] >= rule.continuation_threshold or s.before[j] >= rule.continuation_threshold)
                    and not s.competing[i+1:j].any()
                    and not (rule.prevent_boundary_conflict
                             and _restart_in_gap(s, times, rule, parts[-1], run)))
            if link:
                stats['bridges'] += 1
            else:
                if rule.allow_single_peak or sum(map(len, parts)) > 1:
                    yield np.concatenate(parts)
                parts = []
        parts.append(run)
    if parts and (rule.allow_single_peak or sum(map(len, parts)) > 1):
        yield np.concatenate(parts)


class Decoder:
    def __init__(self, raw, config):
        from .refinement import fused
        self.raw = raw = fused(raw)
        self.rules = rules(config)
        self.stage = raw.metadata.get('stage_timeline') if config['stage']['save_context_metadata'] else None
        if self.stage and 'stage_probabilities' in raw.metadata:
            self.stage_times = raw.times[np.asarray(raw.metadata['stage_query_frames'])-1]
            self.stage_scores = {k: np.asarray(v) for k, v in raw.metadata['stage_probabilities'].items()}
        self.frames = raw.arrays['query_frames']
        self.times = raw.times[self.frames-1]
        self.frames_total = len(raw.times)-1
        self.owners = np.repeat(np.arange(len(raw.windows)),
                                [w['stop_query']-w['first_query'] for w in raw.windows])
        self.limits = [np.array([w[key] for w in raw.windows])[self.owners]
                       for key in ('first_frame', 'last_frame')]
        self.stats = Counter()

    def midpoint(self, index, side):
        neighbor = index + (1 if side else -1)
        if neighbor < 0:
            return 1
        if neighbor == len(self.frames):
            return self.frames_total
        # A midpoint frame belongs to the preceding query.
        midpoint = (self.times[index]+self.times[neighbor])/2
        return int(self.raw.times.searchsorted(midpoint, side='right')) + (1-side)

    def boundary(self, s, rule, indices, side, hand, label):
        cursor = indices[-1 if side else 0]
        fallback = self.midpoint(cursor, side)
        if rule.method == 'midpoint':
            return fallback, 'midpoint'
        axis = self.raw.times
        p = s.probability[indices, None]
        legacy = self.raw.metadata['legacy']
        if legacy:
            bounds = self.raw.arrays['bounds'][indices, hand, EVENTS.index(label), side]
            frames = np.rint(bounds).clip(1, self.frames_total).astype(int)
            self.stats['clipped_legacy_bounds'] += int(((bounds < 1) | (bounds > self.frames_total)).sum())
            frames = (np.maximum if side else np.minimum)(frames, self.frames[indices])
            proposed = axis[frames-1, None]
            weights = p
        else:
            # P3 supervises distances only for endpoints in the FULL visual window.
            visible = s.continuation[side][indices] < rule.continuation_threshold
            proposed = self.times[indices, None] + (1 if side else -1)*s.distances[side][indices]
            first, last = (axis[limit[indices]-1, None] for limit in self.limits)
            invalid = (proposed < first-1e-5) | (proposed > last+1e-5)
            if self.raw.metadata.get('localization', {}).get('mode') == 'full':
                invalid.fill(False)
            self.stats['rejected_distances'] += int((visible & invalid).sum())
            weights = p * visible * ~invalid
        keep = weights > 0
        values, votes = proposed[keep], weights[keep]
        source = 'regression'
        if rule.method == 'hybrid' and not legacy:
            heat = s.end if side else s.start
            radius = rule.search_radius_seconds
            lo = self.times.searchsorted(self.times[cursor]-radius-1e-9)
            hi = self.times.searchsorted(self.times[cursor]+radius+1e-9, side='right')
            local = np.arange(lo, hi)
            peak = local[np.lexsort((abs(local-cursor), -heat[local]))[0]]
            if heat[peak] >= rule.peak_threshold:
                # A heat peak is quantized to a query. Give reliable sub-grid
                # regression a majority vote while allowing the peak to break ties.
                source = 'hybrid' if votes.size else 'heatmap'
                values = np.append(values, self.times[peak])
                votes = np.append(votes, (.5 * votes.sum() if votes.size else 1.) * heat[peak])
        if not len(votes):
            self.stats['midpoint_fallbacks'] += 1
            return fallback, 'midpoint'
        predicted = _nearest(axis, _weighted_median(values, votes))
        return int((max if side else min)(self.frames[cursor], predicted)), source

    def segments(self, labels, hands):
        segments = []
        for label in labels:
            rule = self.rules[label]
            signals = _signals(self.raw, label, hands, self.rules)
            for indices in _candidates(signals, self.times, rule, self.stats):
                endpoints = [self.boundary(signals, rule, indices, side, hands[0], label) for side in (0, 1)]
                i, j = map(int, (indices[0], indices[-1]))
                segments.append(dict(label=label, frame_number=[a for a, _ in endpoints],
                                     boundary_sources=[b for _, b in endpoints],
                                     confidence=float(signals.probability[indices].max()),
                                     query_frame_range=[int(self.frames[i]), int(self.frames[j])],
                                     window_indices=np.unique(self.owners[indices]).tolist()))
        # Only same-label runs or mutually exclusive shared directions compete.
        segments.sort(key=lambda r: r['query_frame_range'][0])
        for prev, curr in zip(segments, segments[1:]):
            a, b = prev['frame_number'], curr['frame_number']
            if a[1] >= b[0]:
                left, right = prev['query_frame_range'][1], curr['query_frame_range'][0]
                cut = min(right-1, max(left, (a[1]+b[0]-1)//2))
                a[1], b[0] = min(a[1], cut), max(b[0], cut+1)
                prev['boundary_sources'][1] += '+split'
                curr['boundary_sources'][0] += '+split'
                self.stats['resolved_overlaps'] += 1
        return segments

    def annotate_stage(self, row, hand):
        start, end = row['frame_number']
        midpoint = (start+end)//2
        meta = self.raw.metadata
        row['stage'] = {}
        row['stage_midpoint_confidence'] = {}
        for mode, series in self.stage[hand].items():
            overlap = [s for s in series if s['frame_number'][0] <= end and s['frame_number'][1] >= start]
            row['stage'][mode] = overlap
            if 'stage_probabilities' in meta:
                label = next(s['label'] for s in overlap if s['frame_number'][0] <= midpoint <= s['frame_number'][1])
                probabilities = self.stage_scores[f'{hand}_{mode}'][:, STAGES[mode].index(label)]
                row['stage_midpoint_confidence'][mode] = float(
                    np.interp(self.raw.times[midpoint-1], self.stage_times, probabilities))
        row['crosses_stage_transition'] = len(row['stage']['all']) > 1

    def run(self):
        shared = not self.raw.metadata['independent_handover']
        paired = self.segments(HANDOVERS, (0, 1)) if shared else []
        details, tracks = {}, {}
        for h, hand in enumerate(TRACKS):
            named = [dict(r) for r in paired]
            for label in EVENTS:
                if not shared or label not in HANDOVERS:
                    named.extend(self.segments((label,), (h,)))
            details[hand] = sorted(named, key=lambda r: r['frame_number'][0])
            rows, covered = [], 0
            for r in details[hand]:
                a, b = r['frame_number']
                if a > covered+1:
                    rows.append(interval(UNKNOWN, covered+1, a-1))
                rows.append(interval(r['label'], a, b))
                covered = max(b, covered)
                if self.stage:
                    self.annotate_stage(r, hand)
            if covered < self.frames_total:
                rows.append(interval(UNKNOWN, covered+1, self.frames_total))
            tracks[hand] = dict(events=rows)
        validate_target(tracks, self.frames_total, tasks=('events',))
        stats = dict(self.stats, queries=len(self.frames), windows=len(self.raw.windows),
                     frames=self.frames_total, named_segments=sum(map(len, details.values())),
                     recording_id=self.raw.metadata['recording_id'])
        if 'refinement_indices' in self.raw.metadata:
            stats['refinement_windows'] = len(self.raw.metadata['refinement_indices'])
        return details, export_annotations(tracks, 'events'), stats


def decode(raw, config):
    return Decoder(raw, config).run()
