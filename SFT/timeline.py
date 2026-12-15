"""Annotation contract and file locations shared by SFT commands."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / 'output' / 'whole_video_sft'
TRACKS = ('left', 'right')
UNKNOWN = 'unknown'
STAGES = ('reach and grab ring', 'transfer and place ring', UNKNOWN)
EVENTS = ('drop ring', 'handover ring', 'PSM out of view', 'PSM hit spikes',
          'PSM hit PSM', 'PSM hit ECM', 'wrong spikes', 'ring bounce', UNKNOWN)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique_keys)


def load_manifest(path):
    manifest = read_json(path)
    if 'schema_version' in manifest:
        from joint_data import validate_manifest
        return validate_manifest(manifest)
    for row in manifest['recordings']:
        try:
            validate(row['target'], row['frames'])
        except ValueError as exc:
            raise ValueError(f"{path}, recording {row['id']}: {exc}") from exc
    return manifest


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key {key!r}')
        result[key] = value
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    os.replace(stream.name, path)


def validate_labels(stage, events, where):
    if stage not in STAGES:
        raise ValueError(f'{where}: invalid stage label {stage!r}; expected one of {STAGES}')
    if not isinstance(events, list) or not events:
        raise ValueError(f'{where}: events must be a nonempty array')
    for event in events:
        if event not in EVENTS:
            raise ValueError(f'{where}: invalid event label {event!r}; expected one of {EVENTS}')
    if len(events) != len(set(events)) or (UNKNOWN in events and len(events) != 1):
        raise ValueError(f'{where}: events must be distinct and {UNKNOWN!r} must appear alone')


def validate(timeline, frames):
    if not isinstance(timeline, dict) or set(timeline) != set(TRACKS):
        raise ValueError('Expected exactly left and right tracks')
    shared = []
    for hand in TRACKS:
        previous = None
        if not isinstance(timeline[hand], list):
            raise ValueError(f'{hand} must contain an array')
        for i, row in enumerate(timeline[hand]):
            where = f'{hand}[{i}]'
            if not isinstance(row, dict) or set(row) != {'frame_number', 'stage', 'events'}:
                raise ValueError(f'{where}: expected frame_number, stage and events')
            span = row['frame_number']
            if (not isinstance(span, list) or len(span) != 2 or
                    any(type(n) is not int for n in span) or not 1 <= span[0] <= span[1] <= frames):
                raise ValueError(f'{where}: invalid inclusive source frame interval {span}')
            if previous:
                if span[0] < previous[1] or span == previous:
                    raise ValueError(f'{where}: overlaps or precedes the previous interval')
                if span[0] == previous[1]:
                    shared.append({'hand': hand, 'frame': span[0]})
            previous = span
            validate_labels(row['stage'], row['events'], where)
    return shared
