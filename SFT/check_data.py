"""Check joint labels, query coverage, visual grids and context lengths without training."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch

from joint_data import OUTPUT, load_manifest, stage_differences
from joint_frames import FrameQueries
from joint_windows import (missed, settings_from_args, source_spans, supplement, targets,
                           window_arguments, windows)
from timeline import UNKNOWN, write_json
from timeline_data import VideoInput


def coverage(target, schedule, settings):
    points = np.array(sorted(q for window in schedule for q in window.queries))
    report = {}
    for key in settings.tasks:
        rows = [r for tracks in target.values() for r in tracks[key]
                if key != 'events' or r['label'] != UNKNOWN]
        lost = list(missed(rows, points))
        report[key] = dict(total=len(rows), hit=len(rows)-len(lost), missed=lost)
    return report


def check(data, manifest, settings, decode):
    report = []
    queries = FrameQueries(data.tokenizer, settings)
    for row in manifest['recordings']:
        reader = data.open_video(row['video'])
        spans = source_spans(reader, row['frames'])
        regular = windows(spans, settings)
        extra = (supplement(spans, settings, regular, row['target'], random.Random(manifest['seed']))
                 if row['split'] == 'train' else [])
        stats = []
        for w in regular + extra:
            _, _, detail = queries.encode(data, reader, w, decode=decode)
            targets(row['target'], w.queries, settings)
            stats.append(detail)
        result = dict(id=row['id'], split=row['split'], frames=len(reader), regular_windows=len(regular),
                      supplemental_windows=len(extra), max_tokens=max(x['total_tokens'] for x in stats),
                      questions=sum(x['supervised_tokens'] for x in stats),
                      regular=coverage(row['target'], regular, settings),
                      with_supplements=coverage(row['target'], regular + extra, settings))
        if len(settings.stages) == 2:
            result['stage_differences'] = list(stage_differences(row['target']))
        print(row['id'], result['split'], len(regular), '+', len(extra), 'windows,',
              result['max_tokens'], 'max tokens', flush=True)
        report.append(result)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--model', default='8B')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--resolution', nargs=2, type=int, default=[256, 192])
    parser.add_argument('--decode', action='store_true', help='Decode and check every video window')
    parser.add_argument('--output', type=Path, default=OUTPUT/'data_check.json')
    window_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = load_manifest(args.manifest)
    settings = settings_from_args(args)
    data = VideoInput(args.model, args.fps, args.resolution, prompt=settings.prompt)
    report = check(data, manifest, settings, args.decode)
    write_json(args.output, dict(settings={**data.settings(), **settings.metadata()},
                                  decoded=args.decode, recordings=report))
