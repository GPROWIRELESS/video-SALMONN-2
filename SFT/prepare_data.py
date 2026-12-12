"""Pair complete camera recordings with reference timelines and freeze the split."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import random

from timeline import OUTPUT, ROOT, TRACKS, read_json, validate, write_json


def complete_unknown_tracks(record):
    """Normalize old labels and fill gaps only when the frame CSV confirms them."""
    gaps = {}
    for hand in TRACKS:
        track = []
        gaps[hand] = bytearray(record['frames'])
        next_frame = 1
        for row in record['target'][hand]:
            start, end = row['frame_number']
            if next_frame < start:
                gaps[hand][next_frame-1:start-1] = bytes([1]) * (start-next_frame)
                track.append(dict(frame_number=[next_frame, start-1], stage='unknown', events=['unknown']))
            track.append(dict(row, stage='unknown' if row['stage'] == 'none' else row['stage'],
                              events=['unknown'] if row['events'] == ['none'] else row['events']))
            next_frame = end + 1
        if next_frame <= record['frames']:
            gaps[hand][next_frame-1:] = bytes([1]) * (record['frames']-next_frame+1)
            track.append(dict(frame_number=[next_frame, record['frames']], stage='unknown', events=['unknown']))
        record['target'][hand] = track
    if not any(any(mask) for mask in gaps.values()):
        return
    csv_path = Path(record['video']).with_name('stage.csv')
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        frame = 0
        for frame, labels in enumerate(csv.DictReader(stream), 1):
            if frame > record['frames'] or int(labels['Frame_Number']) != frame:
                raise ValueError(f'{csv_path}: expected contiguous source frame {frame}')
            for hand, suffix in [('left', 'l'), ('right', 'r')]:
                if gaps[hand][frame-1] and (labels['stage_'+suffix], labels['event_'+suffix]) != ('none', 'none'):
                    raise ValueError(f'{csv_path}: cannot fill {hand} gap at frame {frame}')
        if frame != record['frames']:
            raise ValueError(f'{csv_path}: expected {record["frames"]} frames, read {frame}')


def prepare(source, seed, group_map=None, all_train=False):
    from decord import VideoReader
    records = []
    for annotation in sorted(source.glob('recording_*/stage_vlm.json')):
        video = annotation.with_name('left.mp4')
        reader = VideoReader(str(video), num_threads=1, width=64, height=64)
        count = len(reader)
        fps = float(reader.get_avg_fps())
        del reader
        target = read_json(annotation)
        shared = validate(target, count)
        name = annotation.parent.name
        records.append(dict(id=name, group=group_map[name] if group_map is not None else name,
                            video=str(video.resolve()), target=target, frames=count, source_fps=fps,
                            shared_endpoints=shared))
    groups = sorted({r['group'] for r in records})
    if not records:
        raise ValueError(f'No labeled recordings in {source}')
    if len(groups) < 3 and not all_train:
        raise ValueError('At least three labeled recording groups required for train/val/test')
    include_unknown = any(row['stage'] == 'unknown' or 'unknown' in row['events']
                          for r in records for track in r['target'].values() for row in track)
    if include_unknown:
        for record in records:
            complete_unknown_tracks(record)
            record['shared_endpoints'] = validate(record['target'], record['frames'])
    random.Random(seed).shuffle(groups)
    # Prefer holdouts that leave at least one training group for each event.
    labels = {g: set() for g in groups}
    for r in records:
        for hand in TRACKS:
            for row in r['target'][hand]:
                labels[r['group']].update(set(row['events']) - {'none', 'unknown'})
    available = Counter(e for events in labels.values() for e in events)
    holdout = 0 if all_train else max(1, round(len(groups) * 0.125))
    held = []
    for _ in range(2 * holdout):
        group = min((g for g in groups if g not in held),
                    key=lambda g: sum(available[e] == 1 for e in labels[g]))
        held.append(group)
        available.subtract(labels[group])
    for r in records:
        r['split'] = ('test' if r['group'] in held[:holdout] else
                      'val' if r['group'] in held[holdout:] else 'train')
    summary = {}
    for split in ('train', 'val', 'test'):
        selected = [r for r in records if r['split'] == split]
        rows = [row for r in selected for hand in TRACKS for row in r['target'][hand]]
        summary[split] = dict(recordings=len(selected), intervals=len(rows),
                              stages=Counter(row['stage'] for row in rows),
                              events=Counter(e for row in rows for e in row['events']))
    return dict(seed=seed, grouping='provided' if group_map is not None else 'recording',
                summary=summary, recordings=records, include_unknown=include_unknown)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'VLM_dataset')
    parser.add_argument('--group-map', type=Path, help='JSON mapping every recording ID to a group ID')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--all-train', action='store_true', help='Assign every recording to training')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'manifest.json')
    args = parser.parse_args()
    manifest = prepare(args.source, args.seed, read_json(args.group_map) if args.group_map else None,
                       all_train=args.all_train)
    write_json(args.output, manifest)
    print(args.output, manifest['summary'])
