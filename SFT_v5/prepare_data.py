"""Pair independent stage and event tracks, then freeze a recording-level split."""
import argparse
from pathlib import Path
import random

from .joint_data import (OUTPUT, SCHEMA, SEPARATE_RECORDINGS, STAGES, parse_pair, stage_differences,
                        summary, validate_manifest)
from .timeline import ROOT, read_json, write_json


def assign_splits(records, seed, all_train):
    if all_train:
        for row in records:
            row['split'] = 'train'
        return
    ids = {r['id']: r['group'] for r in records}
    missing = set(SEPARATE_RECORDINGS) - ids.keys()
    if missing:
        raise ValueError(f'Missing required recordings: {sorted(missing)}')
    groups = sorted(set(ids.values()))
    rng = random.Random(seed)
    separate = [ids[name] for name in SEPARATE_RECORDINGS]
    if len(set(separate)) != len(separate):
        raise ValueError('Group map places required recordings in the same group')
    rng.shuffle(separate)
    assigned = dict(zip(separate, ('train', 'test', 'val')))
    remaining = [g for g in groups if g not in assigned]
    rng.shuffle(remaining)
    holdout = max(1, round(len(groups) * .125))
    for split in ('test', 'val'):
        for _ in range(holdout - 1):
            assigned[remaining.pop()] = split
    for r in records:
        r['split'] = assigned.get(r['group'], 'train')


def prepare(source, seed, group_map=None, all_train=False):
    from decord import VideoReader
    records = []
    directories = {p.parent for mode in STAGES for p in source.glob(f'recording_*/stage_vlm_{mode}.json')}
    for directory in sorted(directories):
        video = directory / 'left.mp4'
        files = {k: directory / f'stage_vlm_{k}.json' for k in STAGES}
        reader = VideoReader(str(video), num_threads=1, width=64, height=64)
        frames, fps = len(reader), float(reader.get_avg_fps())
        del reader
        try:
            target = parse_pair({k: read_json(path) for k, path in files.items()}, frames)
        except ValueError as exc:
            raise ValueError(f'{directory}: {exc}') from exc
        name = directory.name
        records.append(dict(id=name, group=group_map[name] if group_map is not None else name,
                            video=str(video.resolve()), frames=frames, source_fps=fps, target=target,
                            stage_differences=list(stage_differences(target))))
    if not records:
        raise ValueError(f'No paired stage_vlm_all / stage_vlm_combined annotations in {source}')
    assign_splits(records, seed, all_train)
    counts = {s: summary([r for r in records if r['split'] == s]) for s in ('train', 'val', 'test')}
    return validate_manifest(dict(schema_version=SCHEMA, all_train=all_train, seed=seed,
                                  grouping='provided' if group_map is not None else 'recording',
                                  summary=counts, recordings=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'Error_dataset')
    parser.add_argument('--group-map', type=Path, help='JSON mapping every recording ID to a group ID')
    parser.add_argument('--seed', type=int, default=838265108)
    parser.add_argument('--all-train', action='store_true', help='Explicitly disable validation/test holdouts')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    path = args.output or OUTPUT / ('manifest_all12.json' if args.all_train else 'manifest.json')
    if path.exists():
        parser.error(f'Choose a new manifest path: {path}')
    manifest = prepare(args.source, args.seed, read_json(args.group_map) if args.group_map else None,
                       all_train=args.all_train)
    write_json(path, manifest)
    print(path, manifest['summary'])
