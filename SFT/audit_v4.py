"""Read-only replay for the v4 report. Uses saved validation answers, never the test videos."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np

from evaluate import interval_metrics
from joint_data import EVENTS, STAGES, interval, load_manifest
from joint_decode import complete, decode_track
from joint_windows import Settings, source_spans, targets, training_schedule
from timeline import ROOT, TRACKS, UNKNOWN, read_json


def compact(score):
    return {k: score[k] for k in ('tp', 'predicted', 'support', 'f1')}


def check_replay(computed, saved):
    if compact(computed) != compact(saved):
        raise ValueError(f'Saved scores differ from replay: {compact(saved)} vs {compact(computed)}')


def middle(samples, frames):
    """Give each query its nearest frames, then merge contiguous equal labels."""
    segments = []
    for i, (q, label, _, _) in enumerate(samples):
        if label is None:
            continue
        a = (samples[i-1][0]+q)//2+1 if i else 1
        b = (q+samples[i+1][0])//2 if i+1 < len(samples) else frames
        if segments and segments[-1]['label'] == label and segments[-1]['frame_number'][1]+1 == a:
            segments[-1]['frame_number'][1] = b
        else:
            segments.append(interval(label, a, b))
    return segments


def vote(samples, radius):
    voted = []
    for i, (q, _, weight, span) in enumerate(samples):
        votes = Counter()
        for _, label, p, _ in samples[max(0, i-radius):i+radius+1]:
            votes[label] += p
        voted.append((q, votes.most_common(1)[0][0], weight, span))
    return voted


def stage_replay(data, metrics, radius):
    scores = defaultdict(dict)
    errors = Counter()
    diagnostics = Counter()
    for key, labels in STAGES.items():
        pairs = defaultdict(list)
        for record, rows in data:
            for hand in TRACKS:
                refs = record['target'][hand][key]
                frames = record['frames']
                samples = []
                for r in rows:
                    q, item = r['frame'], r[hand][key]
                    samples.append((q, item['label'], item['confidence'], item['frame_number']))
                    ref = next(t for t in refs if t['frame_number'][0] <= q <= t['frame_number'][1])
                    # Per-query contribution, before any window or recording averages.
                    diff = np.abs(np.subtract(item['frame_number'], ref['frame_number']))
                    loss = np.where(diff < 1, diff**2 / 2, diff - .5).mean()
                    errors[key, ref['label'] == UNKNOWN] += loss/(r['window'][1]-r['window'][0]+1)
                    if key == 'all':
                        diagnostics['queries'] += 1
                        mapped = STAGES['combined'][labels.index(item['label'])//2]
                        diagnostics['pred_conflicts'] += int(mapped != r[hand]['combined']['label'])
                        true_coarse = STAGES['combined'][labels.index(ref['label'])//2]
                        coarse = record['target'][hand]['combined']
                        gt = next(t for t in coarse if t['frame_number'][0] <= q <= t['frame_number'][1])
                        diagnostics['gt_conflicts'] += int(true_coarse != gt['label'])
                for prefix, series in [('base', samples), ('vote', vote(samples, radius))]:
                    pred = complete(decode_track(series, frames), frames)
                    pairs[prefix].append((refs, pred))
                    pairs[prefix+'_mid'].append((refs, middle(series, frames)))
        diagnostics[key+'_unknown_loss_share'] = errors[key, True]/(errors[key, False]+errors[key, True])
        for name, tracks in pairs.items():
            m = interval_metrics(tracks, labels)
            if name == 'base':
                check_replay(m, metrics['stages'][key])
            scores[name][key] = dict(**compact(m), named=interval_metrics(tracks, labels[:-1])['f1'],
                                     by_record=[interval_metrics(tracks[i:i+2], labels)['f1']
                                                for i in range(0, len(tracks), 2)],
                                     classes={k: v['f1'] for k, v in m['per_class'].items()})
    for details in scores.values():
        details['score'] = mean(details[key]['f1'] for key in STAGES)
    return dict(radius=radius, diagnostics=diagnostics, scores=scores)


def direction_from_stage(segment, stage):
    if not segment['label'].startswith('handover_'):
        return segment
    a, b = segment['frame_number']
    left, right = [sum(r[h]['combined']['confidence'] for r in stage if a <= r['frame'] <= b
                       and r[h]['combined']['label'] == 'transfer and place ring') for h in TRACKS]
    if left == right:
        return segment
    return interval('handover_l_r' if left > right else 'handover_r_l', a, b)


def query_ranking(chunks):
    """Average precision at distinct probability thresholds, with tied scores grouped."""
    scores, labels = np.concatenate(chunks, axis=1)
    order = np.argsort(-scores)
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = labels[order].cumsum()[ends]
    ap = float(np.dot(np.diff(np.r_[0, tp]), tp / (ends+1)) / tp[-1]) if tp[-1] else None
    return dict(ap=ap, prevalence=float(labels.mean()), tp=int(labels[scores >= .5].sum()),
                predicted=int((scores >= .5).sum()), support=int(labels.sum()))


def event_replay(data, metrics, stage_rows, settings):
    pairs = defaultdict(list)
    counts = Counter()
    touches = Counter()
    rankings = defaultdict(list)
    grid = (.001, .01, .03, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9)
    for record, rows in data:
        q = np.array([r['frame'] for r in rows])
        _, bounds, active = targets(record['target'], q, settings)
        for h, hand in enumerate(TRACKS):
            refs = record['target'][hand]['events']
            predictions = defaultdict(list)
            for j, label in enumerate(EVENTS):
                answers = [r[hand]['events'][label] for r in rows]
                probs = np.array([x['probability'] for x in answers])
                spans = np.array([x['frame_number'] for x in answers])
                positive = active[:, h, j]
                rankings[label].append(np.stack([probs, positive]))
                counts['questions'] += len(q)
                counts['positive'] += int(positive.sum())
                counts['predicted'] += int((probs >= .5).sum())
                counts['tp'] += int((positive & (probs >= .5)).sum())
                if label == 'handover_l_r':
                    reverse = active[:, h, EVENTS.index('handover_r_l')]
                    counts['reverse_as_forward'] += int((reverse & (probs >= .5)).sum())
                for ref in refs:
                    if ref['label'] == label:
                        a, b = ref['frame_number']
                        selected = (q >= a) & (q <= b)
                        counts['covered'] += int(selected.any())
                        touches[label] += int((probs[selected] >= .5).any())

                def replay(name, p, threshold, raw):
                    samples = [(int(t), label if w >= threshold else None, float(w), s)
                               for t, w, s in zip(q, p, raw)]
                    predictions[name].extend(decode_track(samples, record['frames']))
                    if name == 'p0.5':
                        predictions['midpoint'].extend(middle(samples, record['frames']))

                for threshold in grid:
                    replay(f'p{threshold}', probs, threshold, spans)
                replay('oracle_labels', positive.astype(float), .5, spans)
                replay('fix_true_positive_bounds', probs, .5, np.where(positive[:, None], bounds[:, h, j], spans))
                smoothed = np.convolve(probs, np.ones(3), 'same')/np.convolve(np.ones(len(q)), np.ones(3), 'same')
                for threshold in (.5, .03):
                    replay(f'mean3_p{threshold}', smoothed, threshold, spans)
            stage = stage_rows[record['id']]
            predictions['stage_direction'] = [direction_from_stage(s, stage) for s in predictions['p0.5']]
            for name, pred in predictions.items():
                pairs[name].append((refs, sorted(pred, key=lambda r: r['frame_number'][0])))
    scores = {name: compact(interval_metrics(ps, EVENTS)) for name, ps in pairs.items()}
    check_replay(scores['p0.5'], metrics['event_micro'])
    per_record = {name: [compact(interval_metrics(pairs[name][i:i+2], EVENTS))
                         for i in range(0, len(pairs[name]), 2)]
                  for name in ('p0.5', 'mean3_p0.5', 'mean3_p0.03', 'stage_direction')}
    return dict(queries=counts, triggered_intervals=touches, scores=scores, by_record=per_record,
                ranking={label: query_ranking(chunks) for label, chunks in rankings.items()})


def training_audit(train, spans, config, checkpoint, settings):
    rng = random.Random(config['seed'] + int(checkpoint.name.split('-')[1]))
    order = train.copy()
    rng.shuffle(order)
    plan, _, stats = training_schedule(order, spans, settings, rng, config.get('event_positive_fraction', 0))
    if stats != read_json(checkpoint/'sampling.json'):
        raise ValueError('Sampling replay differs from checkpoint')
    steps = read_json(checkpoint/'steps.json')
    weights = [len(plan[s['id']]) for s in steps]
    means = {k: float(np.average([s[k] for s in steps], weights=weights))
             for k in steps[0] if k.endswith(('_ce', 'loss', 'preclip_grad_norm', 'step_fraction'))}
    visibility = defaultdict(Counter)
    instances = Counter()
    for r in train:
        q, a, b = np.array([(t, w.first+1, w.stop) for w in plan[r['id']] for t in w.queries]).T
        labels, bounds, mask = targets(r['target'], q, settings)
        for j, key in enumerate(settings.tasks):
            cols = slice(j, None if key == 'events' else j+1)
            left = bounds[..., cols, 0] < a[:, None, None]
            right = bounds[..., cols, 1] > b[:, None, None]
            groups = {key: mask[..., cols]}
            if key in STAGES:
                groups[key+'_named'] = labels[..., cols] != STAGES[key].index(UNKNOWN)
            else:
                for i, h, k in np.argwhere(mask):
                    instances[EVENTS[k], r['id'], TRACKS[h], *bounds[i, h, k].tolist()] += 1
            for name, valid in groups.items():
                visibility[name].update(total=int(valid.sum()), outside=int(((left | right) & valid).sum()),
                                        both_outside=int((left & right & valid).sum()))
    return dict(visibility=visibility, most_repeated=instances.most_common(1), window_means=means)


def handovers(records):
    stats = Counter()
    for r in records:
        tracks = r['target']
        for event in ('handover_l_r', 'handover_r_l'):
            left, right = [[t for t in tracks[h]['events'] if t['label'] == event] for h in TRACKS]
            if left != right:
                raise ValueError(f"Unpaired {event} in {r['id']}")
            stats[event] += len(left)
            for t in left:
                q = sum(t['frame_number'])//2
                giver, receiver = TRACKS if event == 'handover_l_r' else TRACKS[::-1]
                for role, h in [('giver', giver), ('receiver', receiver)]:
                    stage = next(x['label'] for x in tracks[h]['all'] if x['frame_number'][0] <= q <= x['frame_number'][1])
                    stats[role+'_'+stage] += 1
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'output/joint_sft_v4')
    parser.add_argument('--training-windows', action='store_true', help='Read training video timestamps with Decord')
    args = parser.parse_args()
    manifest = args.root/'manifest.json'
    records = load_manifest(manifest)['recordings']
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'val']
    spans = {}
    if args.training_windows:
        from decord import VideoReader
        for r in train:
            reader = VideoReader(r['video'], width=256, height=192, num_threads=2)
            spans[r['id']] = source_spans(reader, r['frames'])
    c1 = args.root/'v4c1_stage_30fps/checkpoints/epoch-8/validation'
    stage_rows = {r['id']: read_json(c1/r['id']/'window_answers.json') for r in val}
    result = dict(validation_ids=[r['id'] for r in val], runs={},
                  handovers=dict(train=handovers(train), val=handovers(val)))
    v3 = args.root.parent/'joint_sft_v3/stage_only_sft_8b_train/checkpoints/epoch-10/validation'
    if (v3/'metrics.json').is_file():
        v3_config = read_json(v3.parent/'input_config.json')
        if (v3.parent.parent/'manifest.json').read_bytes() != manifest.read_bytes():
            raise ValueError('v3 and v4 splits differ')
        v3_data = [(r, read_json(v3/r['id']/'window_answers.json')) for r in val]
        result['v3_stage_epoch10'] = stage_replay(v3_data, read_json(v3/'metrics.json'),
                                                 round(1/v3_config['prediction_stride']))
    for run in sorted(args.root.glob('v4*/checkpoints')):
        config = read_json(run/'config.json')
        if config['manifest_sha256'] != sha256(manifest.read_bytes()).hexdigest():
            raise ValueError(f'Different manifest for {run}')
        settings = Settings.from_config(config)
        best = Path(read_json(run/'best.json')['checkpoint']).name
        epochs = {}
        result['runs'][run.parent.name] = dict(best=best, epochs=epochs)
        for cp in sorted(run.glob('epoch-*'), key=lambda p: int(p.name.split('-')[1])):
            metrics = read_json(cp/'validation/metrics.json')
            if metrics['invalid_recordings']:
                raise ValueError(f'Invalid validation recordings in {cp}')
            timing = read_json(cp/'timing.json')
            row = dict(score=metrics['selection']['score'], windows=timing['windows'],
                       seconds=timing['epoch_seconds'])
            epochs[cp.name] = row
            if args.training_windows:
                row['training'] = training_audit(train, spans, config, cp, settings)
            if settings.events and cp.name != best:
                continue
            data = [(r, read_json(cp/'validation'/r['id']/'window_answers.json')) for r in val]
            if settings.events:
                row['event'] = event_replay(data, metrics, stage_rows, settings)
            else:
                row['stage'] = stage_replay(data, metrics, round(1/settings.prediction_stride))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
