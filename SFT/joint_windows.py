"""Only window placement uses timestamps. Queries and targets use global source frame IDs."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np

from joint_data import EVENTS, SCHEMA, STAGES, stage_keys
from prompt_loader import PROMPTS, legacy_prompt, load_prompt, prompt_hash, render_prompt, validate_prompt
from timeline import TRACKS, UNKNOWN

TASK_MODES = ('joint', 'stage', 'event')


@dataclass(frozen=True)
class Settings:
    stage_mode: str = 'both'
    window_seconds: float = 4.
    window_step: float = 2.
    prediction_stride: float = .5
    event_regression: str = 'linear'
    task_mode: str = 'joint'
    prompt_config: dict | None = None

    def __post_init__(self):
        if self.task_mode not in TASK_MODES:
            raise ValueError('Unknown task mode')
        stage_keys(self.stage_mode)
        prompt = (load_prompt(PROMPTS / f'{self.task_mode}.yaml') if self.prompt_config is None
                  else deepcopy(self.prompt_config))
        validate_prompt(prompt, self.stages, self.events)
        object.__setattr__(self, 'prompt_config', prompt)
        if self.event_regression not in ('linear', 'softplus'):
            raise ValueError('Unknown event regression mode')
        if (not all(math.isfinite(x) for x in (self.window_seconds, self.window_step, self.prediction_stride))
                or not 0 < self.prediction_stride <= self.window_step <= self.window_seconds):
            raise ValueError('Expected 0 < prediction stride <= window step <= window seconds')

    @property
    def stages(self):
        return () if self.task_mode == 'event' else stage_keys(self.stage_mode)

    @property
    def events(self):
        return () if self.task_mode == 'stage' else EVENTS

    @property
    def tasks(self):
        return (*self.stages, 'events') if self.events else self.stages

    @property
    def prompt(self):
        return render_prompt(self.prompt_config, self.stages)

    def question(self, hand, item):
        return self.prompt_config['questions'][item].format(hand=hand)

    def metadata(self):
        return dict(**asdict(self), prompt_sha256=prompt_hash(self.prompt_config),
                    schema_version=SCHEMA, joint_frames=True,
                    stage_labels={k: list(STAGES[k]) for k in self.stages}, event_labels=list(self.events),
                    frame_head_config=dict(tasks=list(self.tasks), units='source_frames', beta=1,
                                           normalization='window_frames', inclusive=True))

    @classmethod
    def from_config(cls, config):
        config = {'task_mode': 'joint', 'event_regression': 'softplus', **config}
        try:
            if 'prompt_config' not in config and 'prompt_sha256' not in config:
                config['prompt_config'] = legacy_prompt(config)
                config['prompt_sha256'] = prompt_hash(config['prompt_config'])
            if not isinstance(config['prompt_config'], dict):
                raise ValueError('Missing prompt snapshot')
            obj = cls(**{key: config[key] for key in cls.__dataclass_fields__})
        except (KeyError, ValueError) as exc:
            raise ValueError(f'Incompatible joint frame checkpoint: {exc}') from exc
        if (config.get('prompt', obj.prompt) != obj.prompt or
                any(config.get(key) != value for key, value in obj.metadata().items())):
            raise ValueError('Incompatible joint frame checkpoint')
        return obj


def window_arguments(parser):
    parser.add_argument('--prompt-file', type=Path, help='Joint frame YAML (default: SFT/prompts/v4/<task>.yaml)')
    parser.add_argument('--task-mode', choices=TASK_MODES, default=Settings.task_mode,
                        help='Train both tasks (default), stage only, or event only')
    parser.add_argument('--stage-mode', choices=(*STAGES, 'both'), default=Settings.stage_mode,
                        help='Stage granularity, ignored in event mode')
    for name in ('window_seconds', 'window_step', 'prediction_stride'):
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=getattr(Settings, name))


def settings_from_args(args, previous=None):
    stage_mode = 'both' if args.task_mode == 'event' else args.stage_mode
    prompt = load_prompt(args.prompt_file) if args.prompt_file else None
    if previous is not None:
        saved = Settings.from_config(previous)
        if (args.task_mode, stage_mode) != (saved.task_mode, saved.stage_mode):
            raise ValueError('Resume requires the original task and stage modes')
        if prompt is not None:
            validate_prompt(prompt, saved.stages, saved.events)
            if 'prompt_config' in previous:
                matches = prompt == saved.prompt_config
            else:
                # Legacy runs stored the stage options already expanded.
                expanded = dict(prompt, user_prompt=render_prompt(prompt, saved.stages))
                expanded.pop('stage_choices', None)
                expanded['questions'] = {k: prompt['questions'][k] for k in (*saved.stages, *saved.events)}
                matches = expanded == saved.prompt_config
            if not matches:
                raise ValueError('Resume requires the original prompt. Use a new run for changed prompts.')
        prompt = saved.prompt_config
    return Settings(stage_mode, args.window_seconds, args.window_step, args.prediction_stride,
                    task_mode=args.task_mode, prompt_config=prompt)


@dataclass(frozen=True)
class Window:
    first: int  # zero-based, inclusive Decord index
    stop: int   # exclusive
    queries: tuple  # one-based global source frames


def source_spans(reader, expected=None):
    if expected is not None and len(reader) != expected:
        raise ValueError(f'Source frame count changed from {expected} to {len(reader)}')
    spans = np.array(reader.get_frame_timestamp(np.arange(len(reader))), dtype=np.float64)
    spans -= spans[0, 0].copy()
    if (not np.isfinite(spans).all() or (np.diff(spans[:, 0]) < 0).any() or
            (spans[:, 1] < spans[:, 0]).any() or spans[-1, 1] <= 0):
        raise ValueError('Invalid source timestamps')
    return spans


def make_window(spans, center, length, queries):
    # Shift at the ends of the video to retain the full available context.
    start = max(0., min(center - length / 2, spans[-1, 1] - length))
    first, stop = np.searchsorted(spans[:, 0], [start, start + length]).tolist()
    return Window(min(first, queries[0]-1), max(stop, queries[-1]), tuple(queries))


def windows(spans, settings):
    duration, stride, step = spans[-1, 1], settings.prediction_stride, settings.window_step
    # Group a single global prediction grid by core window, without resetting its phase.
    starts = np.arange(0, duration, stride)
    times = (starts + np.minimum(starts + stride, duration)) / 2
    frames = np.searchsorted(spans[:, 0], times, side='right')
    groups = {}
    last = None
    for time, frame in zip(times, frames.tolist()):
        if frame != last:
            groups.setdefault(int(time / step), []).append(frame)
            last = frame
    return [make_window(spans, (i + .5) * step, settings.window_seconds, queries)
            for i, queries in groups.items()]


def missed(rows, queries):
    for row in rows:
        a, b = row['frame_number']
        index = np.searchsorted(queries, a)
        if index == len(queries) or queries[index] > b:
            yield row


def supplement(spans, settings, regular, target, rng):
    """Training only. Every named event receives at least one positive query."""
    if not settings.events:
        return []
    queries = np.array([q for w in regular for q in w.queries])
    extra = []
    for tracks in target.values():
        for row in missed(tracks['events'], queries):
            a, b = row['frame_number']
            if row['label'] != UNKNOWN and not any(a <= q <= b for q in extra):
                extra.append(rng.randint(a, b))
    return [make_window(spans, spans[q-1].mean(), settings.window_seconds, [q]) for q in extra]


def targets(target, queries, settings):
    """Return query × hand × question arrays and one pair of global frame IDs per question."""
    shape = (len(queries), len(TRACKS), len(settings.stages) + len(settings.events))
    labels = np.zeros(shape, dtype=np.int64)
    bounds = np.zeros((*shape, 2), dtype=np.int64)
    points = np.asarray(queries)
    for i, hand in enumerate(TRACKS):
        for j, key in enumerate(settings.tasks):
            for row in target[hand][key]:
                label = row['label']
                a, b = row['frame_number']
                if key == 'events':
                    if label == UNKNOWN:
                        continue
                    column, value = j + settings.events.index(label), 1
                else:
                    column, value = j, STAGES[key].index(label)
                selected = (a <= points) & (points <= b)
                labels[selected, i, column] = value
                bounds[selected, i, column] = [a, b]
    mask = bounds[..., 0] > 0
    if not mask[:, :, :len(settings.stages)].all():
        raise ValueError('Each query must have a stage interval, including unknown')
    return labels, bounds, mask


def event_training_arguments(parser):
    parser.add_argument('--event-frame-lr', type=float, default=1e-4)
    parser.add_argument('--event-positive-fraction', type=float, default=.5,
                        help='Minimum training fraction of windows with an active event, 0 disables repeats')


def event_sampling_counts(rows, schedules, settings):
    """Count every actual Y/N question once across both hands, including repeats."""
    positives = np.zeros(len(settings.events), dtype=np.int64)
    total = 0
    for row in rows:
        queries = [q for w in schedules[row['id']] for q in w.queries]
        labels, _, _ = targets(row['target'], queries, settings)
        positives += labels[..., len(settings.stages):].sum(axis=(0, 1))
        total += len(queries) * len(TRACKS)
    result = {}
    for key, pos in zip(settings.events, positives.tolist()):
        neg = total - pos
        # With no positives the weight is unused. Every negative still carries weight 1.
        result[key] = dict(positive=pos, negative=neg, weight=min(10., math.sqrt(neg/pos)) if pos else 1.)
    return result


def training_schedule(rows, spans_by_id, settings, rng, positive_fraction):
    """Build one seeded epoch before computing weights, using only selected training rows."""
    if not settings.events:
        positive_fraction = 0.
    if not 0 <= positive_fraction < 1:
        raise ValueError('Event positive fraction must be in [0, 1)')
    schedules, supplements, pool = {}, {}, []
    for row in rows:
        if row['split'] != 'train':
            raise ValueError('Training schedule cannot include held-out records')
        name = row['id']
        spans = spans_by_id[name]
        regular = windows(spans, settings)
        extra = supplement(spans, settings, regular, row['target'], rng)
        supplements[name] = len(extra)
        schedule = regular + extra
        schedules[name] = schedule
        if not settings.events:
            continue
        queries = [q for w in schedule for q in w.queries]
        labels, _, _ = targets(row['target'], queries, settings)
        active = labels[..., len(settings.stages):].any(axis=(1, 2))
        start = 0
        for w in schedule:
            stop = start + len(w.queries)
            if active[start:stop].any():
                pool.append((name, w))
            start = stop
    initial = sum(map(len, schedules.values()))
    negative = initial - len(pool)
    # Retain every window. Cycle through shuffled positives before repeating any again.
    repeats = max(0, math.ceil(positive_fraction * negative / (1 - positive_fraction)) - len(pool)) if pool else 0
    for i in range(repeats):
        if i % len(pool) == 0:
            rng.shuffle(pool)
        name, w = pool[i % len(pool)]
        schedules[name].append(w)
    for schedule in schedules.values():
        rng.shuffle(schedule)
    stats = dict(regular_windows=initial-sum(supplements.values()), supplemental_windows=sum(supplements.values()),
                 repeated_windows=repeats, total_windows=initial+repeats)
    if settings.events:
        stats.update(positive_windows=len(pool)+repeats, events=event_sampling_counts(rows, schedules, settings))
    return schedules, supplements, stats
