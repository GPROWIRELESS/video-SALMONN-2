"""Mine training-only background or class-specific negatives. Keep ambiguous errors for review."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .decode_config import DEFAULT, load_config
from .evaluate import settings
from .evaluation_io import MANIFEST, csv_table, load_split, output_directory
from .event_metrics import EventMetrics
from .joint_data import EVENTS
from .provenance import decoder_lineage, require_formal
from .prompt_loader import load_prompt, prompt_hash
from .sampler import TARGETABLE, safe_background
from .stage_context import require
from .targets import event_instances
from .timeline import HERE, TRACKS, write_json

CONFIG = HERE/'configs/p5_mining.yaml'


def candidates(pairs, decoder, config):
    minimum, review_at = config['min_confidence'], config['review_confidence']
    margin, limit = config['margin_seconds'], config['max_per_recording_label_stage']
    require(0 <= minimum <= review_at <= 1 and 0 <= margin < float('inf')
            and type(limit) is int and limit > 0, 'Invalid mining configuration')
    targeted, match = config.get('class_aware', False), config.get('match_stage', False)
    pairs = list(pairs)
    support = {}
    for record, raw in pairs:
        require(record['split'] == 'train' and record['id'] == raw.metadata['recording_id']
                and 'stage_ablation' not in raw.metadata and 'refinement' not in raw.metadata,
                'Mining requires original training scans')
        if match:
            require('stage_timeline' in raw.metadata and
                    raw.metadata['stage_metadata']['prediction_source'] == 'oof',
                    'Stage matching requires out-of-fold predicted Stage')
            for e in event_instances(record['target']):
                for hand in e.hands:
                    q = (e.start_frame+e.end_frame)//2
                    stage = next(s['label'] for s in raw.metadata['stage_timeline'][hand]['all']
                                 if s['frame_number'][0] <= q <= s['frame_number'][1])
                    support.setdefault((e.label, hand, stage), dict(recording=record['id'], frame=q))
    selected, review = [], []
    counts = Counter()
    for record, raw in pairs:
        stats = EventMetrics(decoder, settings())
        stats.add(record, raw)
        instances = event_instances(record['target'])
        spans = [(raw.times[e.start_frame-1], raw.times[e.end_frame]) for e in instances]
        used = set()
        for p in sorted(stats.predictions, key=lambda x: -x['confidence']):
            if p['reason'] == 'TP' or p['confidence'] < minimum:
                continue
            q = raw.arrays['query_frames']
            lo, hi = q.searchsorted([p['start'], p['end']+1])
            if lo == hi:
                review.append(dict(p, exclusion='no_query'))
                continue
            probs = raw.arrays['probabilities'][lo:hi, TRACKS.index(p['hand']), EVENTS.index(p['label'])]
            peak = int(lo + np.argmax(probs))
            index = next(i for i, w in enumerate(raw.windows) if w['first_query'] <= peak < w['stop_query'])
            w = raw.windows[index]
            item = dict(p, core_index=index, query_frame=int(q[peak]))
            key = p['recording'], p['label'], p.get('stage')
            protected = spans
            if targeted:
                item['targeted'] = True
                protected = [s for e,s in zip(instances, spans) if e.label == p['label']]
            if match:
                item['matched_positive'] = support.get((p['label'], p['hand'], p['stage']))
            if p['reason'] not in (TARGETABLE if targeted else ('background',)):
                reason = p['reason']
            elif p['confidence'] >= review_at:
                reason = 'possible_missing_label'
            elif not safe_background(min(w['core_start_seconds'], raw.times[p['start']-1]),
                                     max(w['core_end_seconds'], raw.times[p['end']]), protected, margin):
                reason = 'near_annotation'
            elif match and not item['matched_positive']:
                reason = 'no_same_stage_positive'
            elif index in used or counts[key] >= limit:
                reason = 'duplicate_or_cap'
            else:
                selected.append(item)
                used.add(index)
                counts[key] += 1
                continue
            review.append(dict(item, exclusion=reason))
    return selected, review


def mine(directory, out, manifest=MANIFEST, *, folds_dir=None, decoder=DEFAULT, config=CONFIG):
    pairs, info = load_split(directory, manifest, 'train', folds_dir=folds_dir)
    grid, cfg = load_prompt(config), load_config(decoder)
    info['decoder_lineage'] = decoder_lineage(decoder, cfg)
    require_formal(info['decoder_lineage'], prompt_hash(cfg), info['manifest_sha256'])
    selected, review = candidates(pairs, cfg, grid)
    summary = dict(selected=len(selected), review=len(review), reasons=Counter(p['exclusion'] for p in review),
                   source='oof' if folds_dir else 'in_sample')
    with output_directory(out) as work:
        write_json(work/'hard_negatives.json', dict(schema=1, provenance=info, mining=grid,
                   decoder_hash=prompt_hash(cfg), samples=selected))
        csv_table(work/'review_candidates.csv', review, ('recording', 'hand', 'label', 'exclusion'))
        write_json(work/'mining_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--folds-dir', type=Path)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args()
    print(mine(args.input, args.out, args.manifest, folds_dir=args.folds_dir,
               decoder=args.decoder, config=args.config))


if __name__ == '__main__':
    main()
