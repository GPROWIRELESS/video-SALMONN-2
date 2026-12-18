"""Paired All Stage / Combined Stage annotations, shared events and source frames."""
from collections import Counter
from pathlib import Path

from .timeline import ROOT, TRACKS, UNKNOWN, read_json

OUTPUT = ROOT / 'output' / 'joint_sft_v5'
SCHEMA = 2
STAGES = {
    'all': ('reach ring', 'grab ring', 'transfer ring', 'place ring', UNKNOWN),
    'combined': ('reach and grab ring', 'transfer and place ring', UNKNOWN),
}
EVENTS = ('drop ring', 'handover_l_r', 'handover_r_l', 'PSM out of view', 'PSM hit spikes',
          'PSM hit PSM', 'PSM hit ECM', 'wrong spikes', 'ring bounce')
SEPARATE_RECORDINGS = (
    'recording_20261204T055153422Z_26856_1',
    'recording_20261204T060040506Z_26856_2',
    'recording_20261204T061715161Z_16404_0',
)


def stage_keys(mode):
    if mode == 'both':
        return tuple(STAGES)
    if mode not in STAGES:
        raise ValueError(f'Unexpected stage mode {mode!r}')
    return (mode,)


def interval(label, start, end):
    return dict(label=label, frame_number=[start, end])


def validate_track(rows, frames, key):
    """Require full coverage. Only distinct named events may overlap."""
    events = key == 'events'
    valid = (*EVENTS, UNKNOWN) if events else STAGES[key]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{key}: expected a nonempty list')
    previous_start, covered = 0, 0
    ends = {}
    for index, row in enumerate(rows):
        where = f'{key}[{index}]'
        if not isinstance(row, dict) or set(row) != {'frame_number', 'label'}:
            raise ValueError(f'{where}: expected label and frame_number')
        label, span = row['label'], row['frame_number']
        if label not in valid:
            raise ValueError(f'{where}: invalid label {label!r}')
        if (not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span)
                or not 1 <= span[0] <= span[1] <= frames):
            raise ValueError(f'{where}: invalid source frames {span}')
        start, end = span
        if start < previous_start or start > covered + 1:
            raise ValueError(f'{where}: unordered or missing frames before {start}')
        if start <= covered and (not events or label == UNKNOWN or
                                 max(ends.get(label, 0), ends.get(UNKNOWN, 0)) >= start):
            raise ValueError(f'{where}: conflicting labels at frame {start}')
        previous_start, covered = start, max(covered, end)
        ends[label] = end
    if covered != frames:
        raise ValueError(f'{key}: expected last source frame {frames}, got {covered}')


def validate_target(target, frames, mode='both', *, tasks=None):
    """Require full paired labels for manifests and exactly the enabled tracks for predictions."""
    if not isinstance(target, dict) or set(target) != set(TRACKS):
        raise ValueError('Expected exactly left and right instruments')
    keys = (*stage_keys(mode), 'events') if tasks is None else tasks
    for hand, tracks in target.items():
        if not isinstance(tracks, dict) or set(tracks) != set(keys):
            raise ValueError(f'{hand}: expected tracks {keys}')
        for key in keys:
            try:
                validate_track(tracks[key], frames, key)
            except ValueError as exc:
                raise ValueError(f'{hand} {exc}') from exc


def parse_pair(annotations, frames):
    result = {h: {} for h in TRACKS}
    for mode in STAGES:
        data = annotations[mode]
        if not isinstance(data, dict) or set(data) != set(TRACKS):
            raise ValueError(f'{mode}: expected left and right')
        for hand, track in data.items():
            if not isinstance(track, list):
                raise ValueError(f'{mode} {hand}: expected array')
            stages, events = [], []
            for i, row in enumerate(track):
                where = f'{mode} {hand}[{i}]'
                if not isinstance(row, dict) or set(row) not in (
                        {'frame_number', 'stage'}, {'frame_number', 'events'}):
                    raise ValueError(f'{where}: expected frame_number and either stage or events')
                stage = 'stage' in row
                labels = row['stage' if stage else 'events']
                if (not isinstance(labels, list) or not labels or (stage and len(labels) != 1)
                        or not all(isinstance(label, str) for label in labels)):
                    raise ValueError(f'{where}: invalid labels {labels!r}')
                for label in labels:
                    (stages if stage else events).append(dict(label=label, frame_number=row['frame_number']))
            validate_track(stages, frames, mode)
            validate_track(events, frames, 'events')
            result[hand][mode] = stages
            if result[hand].setdefault('events', events) != events:
                raise ValueError(f'{hand}: event annotations differ between all and combined')
    return result


def export_annotations(target, mode, *, include_events=True):
    """Keep individual event instances even if multiple events share endpoints."""
    data = {}
    for hand, tracks in target.items():
        rows = []
        if mode != 'events':
            rows.extend(dict(frame_number=r['frame_number'], stage=[r['label']]) for r in tracks[mode])
        if mode == 'events' or (include_events and 'events' in tracks):
            rows.extend(dict(frame_number=r['frame_number'], events=[r['label']]) for r in tracks['events'])
        data[hand] = sorted(rows, key=lambda r: r['frame_number'][0])
    return data


def stage_differences(target):
    reach_grab, transfer_place, _ = STAGES['combined']
    mapping = {'reach ring': reach_grab, 'grab ring': reach_grab,
               'transfer ring': transfer_place, 'place ring': transfer_place, UNKNOWN: UNKNOWN}
    for hand, tracks in target.items():
        for a in tracks['all']:
            for b in tracks['combined']:
                start = max(a['frame_number'][0], b['frame_number'][0])
                end = min(a['frame_number'][1], b['frame_number'][1])
                if start <= end and mapping[a['label']] != b['label']:
                    yield dict(hand=hand, frame_number=[start, end], all=a['label'], combined=b['label'])


def summary(records):
    return dict(recordings=len(records), **{
        key: Counter(row['label'] for record in records for tracks in record['target'].values()
                     for row in tracks[key]) for key in (*STAGES, 'events')})


def validate_manifest(manifest):
    if manifest.get('schema_version') != SCHEMA:
        raise ValueError('Expected a joint frame manifest. Run SFT_v5/run.sh prepare_data first.')
    splits, groups = {}, {}
    for r in manifest['recordings']:
        name, split = r['id'], r['split']
        if name in splits or split not in ('train', 'val', 'test') or (manifest['all_train'] and split != 'train'):
            raise ValueError(f'Invalid recording or split for {name}: {split}')
        if groups.setdefault(r['group'], split) != split:
            raise ValueError(f'{name}: group in multiple splits')
        splits[name] = split
        try:
            validate_target(r['target'], r['frames'])
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
    if manifest.get('oof') is True:
        if manifest['all_train'] or set(splits.values()) != {'train', 'val'}:
            raise ValueError('An inner fold must include only training and validation recordings')
    elif not manifest['all_train']:
        missing = set(SEPARATE_RECORDINGS) - splits.keys()
        if missing:
            raise ValueError(f'Missing required recordings: {sorted(missing)}')
        if {splits[name] for name in SEPARATE_RECORDINGS} != {'train', 'val', 'test'}:
            raise ValueError('Required recordings must occupy three different splits')
    if not splits:
        raise ValueError('Empty manifest')
    return manifest


def load_manifest(path):
    return validate_manifest(read_json(Path(path)))
