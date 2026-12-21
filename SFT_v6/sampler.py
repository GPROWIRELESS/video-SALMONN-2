"""Build a deterministic training epoch without changing the inference grid."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from random import Random

import numpy as np

from . import joint_windows
from .windows import EventWindow, regular_windows, training_window


@dataclass(frozen=True)
class SamplingConfig:
    positive_fraction: float = .45
    class_balance: str = 'sqrt'
    max_anchors_per_instance: int = 16
    budget: int | None = None  # default: one pass worth of regular windows
    jitter: bool = True
    hard_negative_fraction: float = 0.
    hard_negative_manifest: str | None = None
    max_repeats_per_negative: int = 3

    def __post_init__(self):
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
    for label, pool in groups.items():
        for index in range(quotas[label]):
            if index % len(pool) == 0:
                rng.shuffle(pool)
            rid, event = pool[index % len(pool)]
            yield rid, event, index//len(pool)


def _positive(rid, event, times, config, rng, view, jitter):
    a, b = event.start_frame, event.end_frame
    kind = ('start', 'middle', 'end', 'random')[view % 4]
    if kind == 'random':
        anchor = rng.randint(a, b)
    elif kind == 'middle':
        anchor = int(np.searchsorted(times, (times[a-1]+times[b])/2, side='right'))
    else:
        anchor = a if kind == 'start' else b
    window = training_window(times, config, anchor, rng, jitter)
    missed = not any(a <= q <= b for q in window.query_frames)
    if missed:
        window = replace(window, query_frames=tuple(sorted((*window.query_frames, anchor))))
    return Sample(rid, window, 'positive', event.instance_id, kind, missed)


def safe_background(start, end, spans, margin):
    return not any(a < end+margin and b > start-margin for a, b in spans)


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
        if row['reason'] != 'background' or key in cores:
            raise ValueError('Expected unique background negatives')
        cores[key] = row['query_frame']
    return cores, margin


def training_schedule(records, times, instances, config, settings=SamplingConfig(), *, seed=0, epoch=0, negatives=None):
    """Return a fixed-size list. A background core has no annotated event, even between queries."""
    _check_train(records)
    if set(instances) != {r['id'] for r in records}:
        raise ValueError('Instance IDs must correspond to the training set')
    rng = Random(f'{seed}:{epoch}')
    background, hard = [], []
    if bool(settings.hard_negative_fraction) != (negatives is not None):
        raise ValueError('Missing or unexpected hard negatives')
    cores, margin = hard_cores(records, config, negatives) if negatives is not None else ({}, 0.)
    regular_count = 0
    for record in records:
        rid = record['id']
        axis = times[rid]
        spans = [(axis[e.start_frame-1], axis[e.end_frame]) for e in instances[rid]]
        regular = regular_windows(axis, config)
        regular_count += len(regular)
        for index, window in enumerate(regular):
            if (rid, index) in cores:
                frame = cores.pop((rid, index))
                if (frame not in window.query_frames or
                        not safe_background(window.core_start_seconds, window.core_end_seconds, spans, margin)):
                    raise ValueError('Unsafe or misaligned hard negative')
                hard.append(Sample(rid, window, 'hard_negative'))
            elif safe_background(window.core_start_seconds, window.core_end_seconds, spans, 0.):
                background.append(Sample(rid, window, 'background'))
    budget = settings.budget or regular_count
    n_positive = round(budget*settings.positive_fraction)
    if cores:
        raise ValueError('Unknown hard negative recording or window')
    n_hard = min(round(budget*settings.hard_negative_fraction),
                 len(hard)*settings.max_repeats_per_negative, budget-n_positive)
    if budget > n_positive+n_hard and not background:
        raise ValueError('No background cores available for requested negative budget')
    schedule = [_positive(rid, event, times[rid], config, rng, index+epoch, settings.jitter)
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
