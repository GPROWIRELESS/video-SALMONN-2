"""Two-pass P4 grid search. Validation sweeps are diagnostic only."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .decode import Decoder
from .decode_config import DEFAULT, load_config, rules
from .evaluation_io import MANIFEST, csv_table, load_split, output_directory
from .event_metrics import metrics
from .joint_data import EVENTS
from .metrics import match_intervals
from .provenance import calibration_step, decoder_lineage, require_formal
from .prompt_loader import load_prompt, prompt_hash, save_prompt
from .stage_context import require
from .targets import HANDOVERS, event_instances
from .timeline import HERE, TRACKS, write_json

CONFIG = HERE/'configs/p5_calibration.yaml'
KEYS = ('on_threshold', 'off_threshold', 'max_gap_seconds', 'allow_single_peak')


def precision_recall(pairs):
    """All distinct raw score cutoffs, merging ties before reporting precision."""
    from .refinement import fused
    pairs = [(r, fused(raw)) for r, raw in pairs]
    for k, label in enumerate(EVENTS):
        scores, targets = [], []
        for r, raw in pairs:
            frames = raw.arrays['query_frames']
            for h, hand in enumerate(TRACKS):
                mask = np.zeros(len(frames), bool)
                for ref in r['target'][hand]['events']:
                    if ref['label'] == label:
                        a, b = ref['frame_number']
                        mask |= (a <= frames) & (frames <= b)
                scores.append(raw.arrays['probabilities'][:, h, k])
                targets.append(mask)
        values, flags = np.concatenate(scores), np.concatenate(targets)
        order = np.argsort(-values, kind='stable')
        values = values[order]
        hits = flags[order].cumsum()
        for i in np.flatnonzero(np.r_[np.diff(values) != 0, True]):
            yield dict(label=label, threshold=float(values[i]), precision=hits[i]/(i+1),
                       recall=hits[i]/hits[-1] if hits[-1] else None, count=i+1)


def score(pairs, config, labels):
    """Recompute only affected tracks. Both shared directions always compete in P4."""
    tp = predicted = support = 0
    for rec, raw in pairs:
        decoder = Decoder(raw, config)
        shared = not raw.metadata['independent_handover'] and bool(set(labels).intersection(HANDOVERS))
        paired = decoder.segments(HANDOVERS, (0, 1)) if shared else []
        for h, hand in enumerate(TRACKS):
            for label in labels:
                refs = [r for r in rec['target'][hand]['events'] if r['label'] == label]
                preds = ([p for p in paired if p['label'] == label] if shared and label in HANDOVERS
                         else decoder.segments((label,), (h,)))
                tp += len(match_intervals(refs, preds))
                predicted += len(preds)
                support += len(refs)
    return metrics(tp, predicted, support, sum(raw.times[-1] for _, raw in pairs))


def search(pairs, initial, grid):
    for k in ('min_instances', 'min_recordings'):
        require(type(grid[k]) is int and grid[k] > 0, f'Invalid {k}')
    for k in KEYS:
        require(grid[k], f'Empty grid for {k}')
    by_video = [event_instances(rec['target']) for rec, _ in pairs]
    groups, rare, counts = [], [], {}
    for c in EVENTS:
        n = [sum(e.label == c for e in instances) for instances in by_video]
        counts[c] = dict(instances=sum(n), recordings=sum(x > 0 for x in n))
        if sum(n) < grid['min_instances'] or counts[c]['recordings'] < grid['min_recordings']:
            rare.append(c)
        else:
            groups.append([c])
    if rare:
        groups.append(rare)
    chosen, history = deepcopy(initial), []
    defaults = rules(initial)
    # Optimizing a shared direction can change its competitor's segments.
    for group in groups:
        support = sum(counts[c]['instances'] for c in group)
        if not support:
            continue
        affected = list(group)
        if any(c in HANDOVERS for c in group):
            affected += [c for c in HANDOVERS if c not in group]
        for phase, keys in [('thresholds', KEYS[:2]), ('linking', KEYS[2:])]:
            candidates = [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]
            best = None
            for change in [{}, *candidates]:
                if phase == 'thresholds' and change and change['off_threshold'] > change['on_threshold']:
                    continue
                trial = deepcopy(chosen)
                for label in group:
                    trial['per_class'].setdefault(label, {}).update(change)
                result = score(pairs, trial, affected)
                if not change:
                    minimum = result['tp']
                resolved = rules(trial)
                distance = sum(abs(getattr(resolved[c], k)-getattr(defaults[c], k))
                               for c in group for k in KEYS)
                row = dict(labels='|'.join(group), affected='|'.join(affected), phase=phase,
                           baseline=not change, **{k: getattr(resolved[group[0]], k) for k in KEYS},
                           **result, eligible=result['tp'] >= minimum, selected=False)
                history.append(row)
                priority = (-result['fp_per_minute'], result['f1'] or 0, -distance)
                if row['eligible'] and (best is None or priority > best[0]):
                    best = priority, trial, row
            _, chosen, winner = best
            winner['selected'] = True
    return chosen, history, dict(support=counts, shared_labels=rare)


def calibrate(directory, out, manifest=MANIFEST, *, folds_dir=None, exploratory=False,
              decoder=DEFAULT, config=CONFIG):
    require(exploratory == (folds_dir is None), 'Choose either --folds-dir or --exploratory-val')
    pairs, meta = load_split(directory, manifest, 'val' if exploratory else 'train', folds_dir=folds_dir)
    # Materialize the aligned grid once for all threshold combinations.
    from .refinement import fused
    pairs = [(r, fused(raw)) for r, raw in pairs]
    initial, grid = load_config(decoder), load_prompt(config)
    parents = decoder_lineage(decoder, initial)
    if not exploratory:
        require_formal(parents, prompt_hash(initial), meta['manifest_sha256'])
    selected, rows, support = search(pairs, initial, grid)
    meta.update(support, grid=grid, decoder_hash=prompt_hash(selected), exploratory=exploratory,
                baseline=score(pairs, initial, EVENTS), calibrated=score(pairs, selected, EVENTS))
    meta['decoder_lineage'] = [*parents, calibration_step(meta, parents)]
    with output_directory(out) as work:
        csv_table(work/'search_results.csv', rows)
        csv_table(work/'precision_recall.csv', precision_recall(pairs),
                  ('label', 'threshold', 'precision', 'recall', 'count'))
        save_prompt(work/'calibrated_decoder.yaml', selected)
        write_json(work/'calibration_metadata.json', meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--folds-dir', type=Path)
    group.add_argument('--exploratory-val', action='store_true')
    args = parser.parse_args()
    result = calibrate(args.input, args.out, args.manifest, folds_dir=args.folds_dir,
                       exploratory=args.exploratory_val, decoder=args.decoder, config=args.config)
    print('Exploratory' if result['exploratory'] else 'Out of fold', result['calibrated'])


if __name__ == '__main__':
    main()
