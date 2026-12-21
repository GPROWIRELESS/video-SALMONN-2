"""Check saved predictions, or explicitly test decoding of ideal P2 labels on train/val."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .decode import decode
from .decode_config import DEFAULT, load_config
from .event_dataset import EventDataset
from .joint_data import EVENTS
from .prediction_io import Predictions, V6_SHAPES
from .replay import archives
from .targets import HANDOVERS, event_instances, event_targets
from .timeline import TRACKS, read_json, write_json
from .windows import WindowConfig


def ideal_predictions(axis, instances, config=WindowConfig(), rid='ideal'):
    """Test fixture only. No input files or model used. Never report as model scores."""
    ds = EventDataset([dict(id=rid)], 'inference', config, times_by_id={rid: axis})
    windows = [s.window for s in ds.samples]
    frames = np.array([q for w in windows for q in w.query_frames])
    arrays = {k: np.empty((len(frames), *shape), np.float32) for k, shape in V6_SHAPES.items()}
    arrays['query_frames'] = frames
    single = [EVENTS.index(c) for c in EVENTS if c not in HANDOVERS]
    paired = [EVENTS.index(c) for c in HANDOVERS]
    offset = 0

    def logit(x):
        p = np.clip(x.astype(float), 1e-7, 1.-1e-7)
        return np.log(p/(1-p))

    for w in windows:
        rows = slice(offset, offset+len(w.query_frames))
        t = event_targets(axis, w, instances)
        active = t['is_query_inside_event']
        arrays['probabilities'][rows] = active
        arrays['non_handover_event_logits'][rows] = logit(active[..., single])
        arrays['per_hand_handover_direction_logits'][rows] = logit(active[..., paired])
        arrays['shared_handover_direction_logits'][rows] = logit(np.eye(3)[t['handover_direction']])
        for side in ('start', 'end'):
            arrays[f'event_{side}_proximity_logits'][rows] = logit(t[f'event_{side}_proximity_score'])
        for side in ('before', 'after'):
            arrays[f'event_continues_{side}_visual_window_logits'][rows] = logit(
                t[f'event_continues_{side}_window'])
        arrays['seconds_since_start'][rows] = t['seconds_since_event_start']
        arrays['seconds_until_end'][rows] = t['seconds_until_event_end']
        offset = rows.stop
    return Predictions.from_dataset(ds, arrays, ideal_targets=True)


def ideal_refinement(raw, instances, policy):
    from .refinement import fine_config, select_windows
    from .windows import regular_windows
    grid = regular_windows(raw.times, fine_config(policy))
    indices = select_windows(raw, grid, policy)
    raw.metadata.update(refinement=policy, refinement_indices=indices, refinement_seconds=0., scan_seconds=0.)
    full = ideal_predictions(raw.times, instances, fine_config(policy))
    chosen = set(indices)
    keep = np.concatenate([np.full(len(w.query_frames), i in chosen) for i,w in enumerate(grid)])
    raw.refined = {key:values[keep] for key,values in full.arrays.items()}
    raw.validate()


def check_labels(manifest, config, *, refinement=False):
    from .event_dataset import open_video, video_times
    report = dict(source='ideal_targets_only', recordings=[], counts={})
    for rec in read_json(manifest)['recordings']:
        split = rec['split']
        if split not in ('train', 'val'):
            continue
        axis = video_times(open_video(rec['video']), rec['frames'])
        instances = event_instances(rec['target'])
        raw = ideal_predictions(axis, instances, rid=rec['id'])
        if refinement:
            from .experiment_config import resolve
            from .refinement import fused
            ideal_refinement(raw, instances, resolve(experiment='E07r')['refinement'])
            raw = fused(raw)
        details, _, diagnostics = decode(raw, config)
        expected = Counter((hand, e.label, e.start_frame, e.end_frame) for e in instances for hand in e.hands)
        actual = Counter((hand, r['label'], *r['frame_number']) for hand in TRACKS for r in details[hand])
        q = raw.arrays['query_frames']
        uncovered = [row for row in expected if not ((q >= row[2]) & (q <= row[3])).any()]
        counts = report['counts'].setdefault(split, Counter())
        counts.update(recordings=1, queries=len(q), labels=sum(expected.values()),
                      predicted=sum(actual.values()), exact=sum((expected & actual).values()),
                      no_query=len(uncovered))
        report['recordings'].append(dict(split=split, **diagnostics, no_query=uncovered,
                                         unmatched=list((expected-actual).elements()),
                                         extra=list((actual-expected).elements())))
    if not report['recordings']:
        raise ValueError('Need train or val recordings')
    return report


def check_archive(path):
    raw = Predictions.load(path)
    details, events, stats = decode(raw, load_config(path/'decoder_config.yaml'))
    if raw.refined is not None:
        from .refinement import fused
        if fused(raw).windows != read_json(path/'fused_window_index.json'):
            raise ValueError('Inconsistent refinement window index')
    for file, result in [('events.json', events), ('event_segments.json', details), ('diagnostics.json', stats)]:
        if result != read_json(path/file):
            raise ValueError(f'Inconsistent replay for {path/file}')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path)
    source.add_argument('--ideal-manifest', type=Path)
    parser.add_argument('--ideal-refinement', action='store_true')
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error('Choose a new report file')
    if args.input:
        if args.ideal_refinement:
            parser.error('--ideal-refinement requires --ideal-manifest')
        report = dict(recordings=[check_archive(p) for p in archives(args.input)])
    else:
        report = check_labels(args.ideal_manifest, load_config(args.decoder), refinement=args.ideal_refinement)
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report.get('counts', report), indent=2))


if __name__ == '__main__':
    main()
