"""Build a deterministic training epoch without changing the inference grid."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from random import Random

import numpy as np

from . import joint_windows
from .joint_data import EVENTS
from .targets import HANDOVERS
from .timeline import TRACKS
from .windows import EventWindow, make_window, regular_windows


@dataclass(frozen=True)
class SamplingConfig:
    positive_fraction: float = .45
    class_balance: str = 'sqrt'
    max_anchors_per_instance: int = 16
    budget: int | None = None  # default: one pass worth of regular windows
    jitter: bool = False
    strategy: str | None = None
    balance_handover: bool = False
    hard_negative_weight: float = 1.
    hard_negative_fraction: float = 0.
    hard_negative_manifest: str | None = None
    max_repeats_per_negative: int = 3

    def __post_init__(self):
        if self.strategy not in (None, 'instance', 'legacy') or not 1 <= self.hard_negative_weight < float('inf'):
            raise ValueError('Invalid strategy or hard negative weight')
        if type(self.balance_handover) is not bool or type(self.jitter) is not bool:
            raise ValueError("jitter and balance_handover must be boolean")
        if not 0 <= self.positive_fraction <= 1 or self.class_balance not in ('natural', 'sqrt', 'uniform'):
            raise ValueError('Invalid positive fraction or class balance')
        if (not 0 <= self.hard_negative_fraction <= 1-self.positive_fraction
                or bool(self.hard_negative_fraction) != bool(self.hard_negative_manifest)):
            raise ValueError('Specify both a valid hard negative fraction and a manifest')
        for value in [self.max_anchors_per_instance, self.max_repeats_per_negative] + ([] if self.budget is None else [self.budget]):
            if type(value) is not int or value < 1:
                raise ValueError('Budget and anchor cap must be positive integers')


@dataclass(frozen=True)
class Sample:
    recording_id: str
    window: EventWindow
    sample_type: str
    instance_id: int = 0
    anchor_type: str = ''
    supplemented: bool = False
    hard_label: str = ''
    hard_hand: str = ''
    hard_frame: int = 0
    fine: bool = False


def _check_train(records):
    if not records or any(r['split'] != 'train' for r in records):
        raise ValueError('Only training recordings may enter the sampler')


def _anchor_order(instances, count, settings, rng):
    """Guarantee coverage, then fill remaining slots by balanced class quotas."""
    groups = defaultdict(list)
    for rid, events in instances.items():
        for event in events:
            groups[event.label].append((rid, event))
    minimum = sum(map(len, groups.values()))
    if count < minimum:
        raise ValueError(f'Positive budget {count} cannot cover {minimum} instances')
    if count > minimum*settings.max_anchors_per_instance:
        raise ValueError(f'Positive budget {count} exceeds anchor cap for {minimum} instances')
    exponent = {'natural': 1., 'sqrt': .5, 'uniform': 0.}[settings.class_balance]
    weights = {c: len(pool)**exponent for c, pool in groups.items()}
    quotas = {c: len(pool) for c, pool in groups.items()}
    for _ in range(count-minimum):
        choices = [c for c in groups if quotas[c] < len(groups[c])*settings.max_anchors_per_instance]
        # Weighted fair allocation, subject to coverage and per-instance limits.
        c = min(choices, key=lambda label: (quotas[label]+1)/weights[label])
        quotas[c] += 1
    if settings.balance_handover and all(c in groups for c in HANDOVERS):
        # The rare direction can already be at its repeat cap. Move any excess
        # to the other seven labels without reducing instance coverage.
        others = [c for c in groups if c not in HANDOVERS]
        limit = settings.max_anchors_per_instance
        remaining = sum(len(groups[c]) for c in others)
        lower = max(max(len(groups[c]) for c in HANDOVERS), (count-remaining*limit+1)//2)
        upper = min(min(len(groups[c])*limit for c in HANDOVERS), (count-remaining)//2)
        if lower <= upper:
            target = min(upper, max(lower, sum(quotas[c] for c in HANDOVERS)//2))
            quotas.update(dict.fromkeys(HANDOVERS, target))
            while sum(quotas.values()) < count:
                choices = [c for c in others if quotas[c] < len(groups[c])*limit]
                quotas[min(choices, key=lambda c: (quotas[c]+1)/weights[c])] += 1
            while sum(quotas.values()) > count:
                choices = [c for c in others if quotas[c] > len(groups[c])]
                quotas[max(choices, key=lambda c: quotas[c]/weights[c])] -= 1
        else:
            # Odd handover-only budgets and mandatory coverage can prevent equality.
            a, b = sorted(HANDOVERS, key=quotas.get)
            while (quotas[b] > quotas[a]+1 and quotas[b] > len(groups[b])
                   and quotas[a] < len(groups[a])*limit):
                quotas[a] += 1
                quotas[b] -= 1
    for label, pool in groups.items():
        for index in range(quotas[label]):
            if index % len(pool) == 0:
                rng.shuffle(pool)
            rid, event = pool[index % len(pool)]
            yield rid, event, index//len(pool)


def _positive(rid, event, windows, rng, view, supplemented):
    kind = ('start', 'middle', 'end', 'random')[view % 4]
    if kind == 'random':
        window = rng.choice(windows)
    elif kind == 'middle':
        window = windows[len(windows)//2]
    else:
        window = windows[0 if kind == 'start' else -1]
    return Sample(rid, window, 'positive', event.instance_id, kind, supplemented)


def _supplement(axis, config, event, windows):
    """Only for instances missed by the entire grid. Keep the normal query count."""
    q = (event.start_frame + event.end_frame)//2
    t = axis[q-1]
    for w in windows:
        if w.core_start_seconds <= t < w.core_end_seconds:
            queries = list(w.query_frames)
            nearest = min(range(len(queries)), key=lambda i: abs(queries[i]-q))
            queries[nearest] = q
            return replace(w, query_frames=tuple(sorted(queries)))
    # Extremely slow sources can have a core with no distinct query frame.
    start = int(t/config.core_seconds)*config.core_seconds
    return make_window(axis, config, start, min(start+config.core_seconds, axis[-1]), [q])


def _grid(axis, config, events, phase):
    """Assign queries before selecting examples, including when jitter is enabled."""
    grid = regular_windows(axis, config)
    if phase == .5:
        return grid, grid
    shifted = regular_windows(axis, config, phase=phase)
    # Preserve the mined core IDs and never turn an already covered event into
    # a training-only exception. Fall back for the whole recording, all classes.
    if [w.core_start_seconds for w in shifted] != [w.core_start_seconds for w in grid]:
        return grid, grid

    def coverage(windows):
        frames = np.array([q for w in windows for q in w.query_frames])
        return {e.instance_id for e in events if
                frames.searchsorted(e.start_frame) < frames.searchsorted(e.end_frame, side='right')}

    return grid, shifted if coverage(grid) <= coverage(shifted) else grid


def safe_background(start, end, spans, margin):
    return not any(a < end+margin and b > start-margin for a, b in spans)


TARGETABLE = ('background', 'other_class', 'reverse', 'opposite_only')


def hard_cores(records, config, manifest):
    info = manifest['provenance']
    if (manifest['schema'] != 1 or info['split'] != 'train' or
            sorted(r['id'] for r in records) != info['recordings'] or
            not info['sources'] or any(s['window'] != asdict(config) for s in info['sources'])):
        raise ValueError('Hard negative split or window mismatch')
    margin = manifest['mining']['margin_seconds']
    if not 0 <= margin < float('inf'):
        raise ValueError('Invalid negative margin')
    cores = {}
    for row in manifest['samples']:
        key = row['recording'], row['core_index']
        targeted = manifest['mining'].get('class_aware', False)
        if (key in cores or (not targeted and row['reason'] != 'background') or
                (targeted and (row['reason'] not in TARGETABLE or row.get('label') not in EVENTS
                 or row.get('hand') not in TRACKS or not row.get('targeted'))) or
                (manifest['mining'].get('match_stage') and not row.get('matched_positive'))):
            raise ValueError('Invalid or duplicate hard negative')
        cores[key] = row, targeted
    return cores, margin


def training_schedule(records, times, instances, config, settings=SamplingConfig(), *, seed=0, epoch=0, negatives=None):
    """Return a fixed-size list. A background core has no annotated event, even between queries."""
    _check_train(records)
    if set(instances) != {r['id'] for r in records}:
        raise ValueError('Instance IDs must correspond to the training set')
    rng = Random(f'{seed}:{epoch}')
    phase = rng.uniform(.1, .9) if settings.jitter else .5
    background, hard = [], []
    positives = defaultdict(list)
    supplemented = set()
    if bool(settings.hard_negative_fraction) != (negatives is not None):
        raise ValueError('Missing or unexpected hard negatives')
    cores, margin = hard_cores(records, config, negatives) if negatives is not None else ({}, 0.)
    regular_count = 0
    for record in records:
        rid = record['id']
        axis = times[rid]
        spans = [(axis[e.start_frame-1], axis[e.end_frame]) for e in instances[rid]]
        original, regular = _grid(axis, config, instances[rid], phase)
        regular_count += len(regular)
        for index, window in enumerate(regular):
            hits = [e for e in instances[rid] if any(
                e.start_frame <= q <= e.end_frame for q in window.query_frames)]
            for e in hits:
                positives[rid, e.instance_id].append(window)
            if (rid, index) in cores:
                row, targeted = cores.pop((rid, index))
                frame = row['query_frame']
                label = row['label'] if targeted else ''
                hand = row['hand'] if targeted else ''
                protected = [s for e,s in zip(instances[rid], spans) if not targeted or e.label == label]
                lo, hi = window.core_start_seconds, window.core_end_seconds
                if targeted:
                    if not 1 <= row['start'] <= frame <= row['end'] < len(axis):
                        raise ValueError('Invalid hard negative bounds')
                    lo, hi = min(lo, axis[row['start']-1]), max(hi, axis[row['end']])
                if (frame not in original[index].query_frames or any(not targeted or e.label == label for e in hits)
                        or not safe_background(lo, hi, protected, margin)):
                    raise ValueError('Unsafe or misaligned hard negative')
                hard.append(Sample(rid, window, 'hard_negative', hard_label=label,
                                   hard_hand=hand, hard_frame=frame))
            elif not hits and safe_background(window.core_start_seconds, window.core_end_seconds, spans, 0.):
                background.append(Sample(rid, window, 'background'))
        for e in instances[rid]:
            key = rid, e.instance_id
            if not positives[key]:
                positives[key].append(_supplement(axis, config, e, regular))
                supplemented.add(key)
    budget = settings.budget or regular_count
    n_positive = round(budget*settings.positive_fraction)
    if cores:
        raise ValueError('Unknown hard negative recording or window')
    n_hard = min(round(budget*settings.hard_negative_fraction),
                 len(hard)*settings.max_repeats_per_negative, budget-n_positive)
    if budget > n_positive+n_hard and not background:
        raise ValueError('No background cores available for requested negative budget')
    schedule = [_positive(rid, event, positives[rid, event.instance_id], rng, index+epoch,
                          (rid, event.instance_id) in supplemented)
                for rid, event, index in _anchor_order(instances, n_positive, settings, rng)]
    while len(schedule) < n_positive+n_hard:
        rng.shuffle(hard)
        schedule.extend(hard[:n_positive+n_hard-len(schedule)])
    while len(schedule) < budget:
        rng.shuffle(background)
        schedule.extend(background[:budget-len(schedule)])
    rng.shuffle(schedule)
    return schedule


def positive_query_counts(schedule, instances):
    """Count actual supervised hand-query positions, including incidental positives."""
    counts = defaultdict(Counter)
    for sample in schedule:
        rid, queries = sample.recording_id, sample.window.query_frames
        for event in instances[rid]:
            if queries[-1] < event.start_frame or queries[0] > event.end_frame:
                continue
            hits = sum(event.start_frame <= q <= event.end_frame for q in queries)
            counts[rid][event.instance_id] += hits*len(event.hands)
    return counts


def legacy_schedule(records, times, config, settings, seed, epoch, positive_fraction, *, train):
    """Reuse the v5 positive-window repeat policy for E02 controls."""
    spans = {rid: np.column_stack((t[:-1], t[1:])) for rid, t in times.items()}
    if train:
        _check_train(records)
        plan, _, _ = joint_windows.training_schedule(records, spans, settings, Random(seed+epoch),
                                                      positive_fraction)
    else:
        plan = {rid: joint_windows.windows(axis, settings) for rid, axis in spans.items()}
    samples = []
    for rid, items in plan.items():
        axis = times[rid]
        for item in items:
            # V5 used the first and last source frame, then integer linspace.
            q = item.queries[0]
            core = int(axis[q-1]/config.core_seconds)*config.core_seconds
            a, b = axis[item.first], axis[item.stop]
            n = min(item.stop-item.first, max(2, round((b-a)*config.visual_fps)))
            ids = np.linspace(item.first+1, item.stop, n, dtype=np.int64)
            window = EventWindow(float(a), float(b), core, min(float(axis[-1]), core+config.core_seconds),
                                 item.first+1, item.stop, tuple(ids.tolist()), tuple(item.queries))
            samples.append(Sample(rid, window, 'legacy'))
    return samples
