"""Offline Event audit for v4, v5 and compatible validation exports."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .build_stage_context import inspect_run, stage_run
from .joint_data import EVENTS, OUTPUT, load_manifest, validate_track
from .metrics import iou, match_intervals, scores
from .stage_context import STAGE_FPS, require
from .timeline import TRACKS, UNKNOWN, read_json, write_json


def save(out, name, rows):
    with (out/name).open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def context(track, q, fps):
    i = next(i for i, r in enumerate(track) if r['frame_number'][0] <= q <= r['frame_number'][1])
    labels = [r['label'] if 'label' in r else r['stage'][0] for r in track]
    dist = min((abs(r['frame_number'][0]-q) for r in track[1:]), default=float('inf'))
    gap = round(dist/fps, 5) if len(track) > 1 else None
    return labels[i], '>'.join((['-']+labels+['-'])[i:i+3]), gap


def diagnose(pred, refs, other, matched):
    if id(pred) in matched:
        return 'TP'
    def overlaps(rows):
        return [r['label'] for r in rows if r['label'] != 'unknown'
                and iou(pred['frame_number'], r['frame_number']) > 0]
    same, opposite = overlaps(refs), overlaps(other)
    label = pred['label']
    if label in same:
        return 'low_iou' if best_iou(pred, refs) < .5 else 'duplicate'
    if label in opposite:
        return 'other_hand'
    if label.startswith('handover') and any(c.startswith('handover') for c in same):
        return 'reverse'
    return 'other_class' if same else 'opposite_only' if opposite else 'background'


def best_iou(pred, refs):
    return max((iou(pred['frame_number'], r['frame_number'])
                for r in refs if r['label'] == pred['label']), default=0)



def average_precision(queries):
    """Non-interpolated AP, with tied scores treated as one threshold."""
    if not queries:
        return None
    prob, positive = np.array(queries).T
    if not positive.sum():
        return None
    order = np.argsort(-prob)
    ends = np.flatnonzero(np.r_[np.diff(prob[order]) != 0, True])
    hits = positive[order].cumsum()[ends]
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / (ends+1)) / hits[-1])


def duration_bin(seconds):
    return ('<=0.25', '(0.25,0.5]', '(0.5,1]', '(1,2]', '(2,4]', '>4')[
        sum(seconds > x for x in (.25, .5, 1., 2., 4.))]


def replay(tracks, gap, threshold):
    tp = pred = short = support = 0
    for refs, guesses, fps in tracks:
        merged = []
        for r in guesses:
            a, b = r['frame_number']
            if gap and merged and a-merged[-1]['frame_number'][1]-1 <= gap:
                merged[-1]['frame_number'][1] = b
            else:
                merged.append(dict(frame_number=[a, b]))
        matches = match_intervals(refs, merged, threshold)
        tp += len(matches)
        support += len(refs)
        pred += len(merged)
        short += sum(b-a+1 <= fps for (a, b) in (r['frame_number'] for r, _ in matches))
    return dict(gap_frames=gap, iou=threshold, short_tp=short, **scores(tp, pred, support))


def read_export(folder, record, mode, primary):
    rid = record['id']
    base = folder/rid
    meta = read_json(base/'generation.json')
    require(meta['error'] is None and meta['frames'] == record['frames']
            and meta['video'] == record['video'] and meta['task_mode'] in ('event', 'joint'),
            f'{rid}: inconsistent Event export')
    raw = read_json(base/'window_answers.json')
    frames = [r['frame'] for r in raw]
    require(frames and len(frames) == meta['query_frames'] and frames == sorted(set(frames))
            and 1 <= frames[0] <= frames[-1] <= record['frames'], f'{rid}: invalid queries')
    exported = read_json((base if primary == mode else base/mode)/'events.json')
    tracks = {}
    for h in TRACKS:
        rows = [dict(label=c, frame_number=r['frame_number']) for r in exported[h] for c in r['events']]
        validate_track(rows, record['frames'], 'events')
        tracks[h] = [r for r in rows if r['label'] != UNKNOWN]
    return raw, tracks


def describe(record, hand, stages, row):
    a, b = row['frame_number']
    q = (a+b)//2
    fps = record['source_fps']
    gt, seq, dist = context(record['target'][hand]['all'], q, fps)
    stage, _, gap = context(stages[hand], q, fps) if stages else ('', '', '')
    return dict(recording=record['id'], hand=hand, label=row['label'], start=a, end=b,
                seconds=(b-a+1)/fps, stage=gt, neighbors=seq, gt_gap=dist,
                predicted_stage=stage, predicted_gap=gap)


class Audit:
    def __init__(self):
        self.refs = []
        self.preds = []
        self.queries = []
        self.tracks = []
        self.minutes = {}

    def add(self, record, raw, exported, stages=None):
        rid, fps = record['id'], record['source_fps']
        self.minutes[rid] = record['frames']/fps/60
        for h, other in zip(TRACKS, reversed(TRACKS)):
            same = record['target'][h]['events']
            opposite = record['target'][other]['events']
            for label in EVENTS:
                refs = [r for r in same if r['label'] == label]
                guesses = [p for p in exported[h] if p['label'] == label]
                self.tracks.append((refs, guesses, fps))
                pairs = match_intervals(refs, guesses)
                matched = {id(p) for r, p in pairs}
                by_ref = {id(r): p for r, p in pairs}
                probs = [(x['frame'], x[h]['events'][label]['probability']) for x in raw]
                for q, p in probs:
                    require(0 <= p <= 1, f'{rid}: invalid probability')
                    actual = any(r['frame_number'][0] <= q <= r['frame_number'][1] for r in refs)
                    self.queries.append((rid, label, p, actual))
                for r in refs:
                    a, b = r['frame_number']
                    peak = max((p for q, p in probs if a <= q <= b), default=None)
                    match = by_ref.get(id(r))
                    errors = [None]*3
                    if match:
                        x, y = match['frame_number']
                        errors = [1000*d/fps for d in (x-a, y-b, y-x-(b-a))]
                    self.refs.append(dict(**describe(record, h, stages, r), peak=peak,
                                          triggered=int(peak is not None and peak >= .5),
                                          tp=int(bool(match)), start_error_ms=errors[0],
                                          end_error_ms=errors[1], duration_error_ms=errors[2],
                                          fragments=sum(iou([a, b], p['frame_number']) > 0
                                                        for p in guesses)))
                for p in guesses:
                    self.preds.append(dict(**describe(record, h, stages, p), best_iou=best_iou(p, refs),
                                           result=diagnose(p, same, opposite, matched)))

    def stats(self, recording=None, label=None):
        def keep(r):
            return (not recording or recording == r['recording']) and (not label or label == r['label'])
        refs = list(filter(keep, self.refs))
        preds = list(filter(keep, self.preds))
        tp = sum(r['tp'] for r in refs)
        mins = self.minutes[recording] if recording else sum(self.minutes.values())
        ap = average_precision([(p, y) for rid, c, p, y in self.queries
                                if (not recording or recording == rid) and (not label or c == label)])
        hits = sum(r['triggered'] for r in refs)
        result = dict(**scores(tp, len(preds), len(refs)), fp=len(preds)-tp, fn=len(refs)-tp,
                      fp_per_minute=(len(preds)-tp)/mins, query_ap=ap, triggered=hits,
                      trigger_recall=hits/len(refs) if refs else None,
                      covered=sum(r['peak'] is not None for r in refs),
                      fragmented=sum(r['fragments'] > 1 for r in refs),
                      reverse=sum(p['result'] == 'reverse' for p in preds))
        for name in ('start', 'end', 'duration'):
            values = [abs(r[name+'_error_ms']) for r in refs if r['tp']]
            result['median_abs_'+name+'_ms'] = float(np.median(values)) if values else None
        return result

    def report(self, out, info, actual):
        result = self.stats()
        for name in ('tp', 'predicted', 'support'):
            require(result[name] == actual[name], f'Audit disagrees with metrics for {name}')
        out.mkdir(parents=True, exist_ok=True)
        replayed = [replay(self.tracks, gap, t) for gap in (0, 6, 15, 30) for t in (.1, .3, .5, .7)]
        summary = dict(status='complete', **info, **result, errors=Counter(p['result'] for p in self.preds),
                       by_iou=[r for r in replayed if not r['gap_frames']])
        bins = []
        for name in map(duration_bin, (.25, .5, 1, 2, 4, 5)):
            refs = [r for r in self.refs if duration_bin(r['seconds']) == name]
            tp = sum(r['tp'] for r in refs)
            bins.append(dict(seconds=name, support=len(refs), triggered=sum(r['triggered'] for r in refs),
                             tp=tp, recall=tp/len(refs) if refs else None))
        counts = Counter((p['stage'], p['predicted_stage'], p['label'], p['result'])
                         for p in self.preds if p['result'] != 'TP')
        save(out, 'stage_errors.csv', [dict(stage=g, predicted_stage=s, label=c, result=e, count=n)
                                      for (g, s, c, e), n in sorted(counts.items())])
        save(out, 'instances.csv', self.refs)
        save(out, 'predictions.csv', self.preds)
        save(out, 'per_class.csv', [dict(label=c, **self.stats(label=c)) for c in EVENTS])
        save(out, 'per_recording.csv', [dict(recording=r, **self.stats(recording=r)) for r in self.minutes])
        save(out, 'duration_bins.csv', bins)
        save(out, 'replay.csv', replayed)
        write_json(out/'summary.json', summary)
        (out/'report.md').write_text(
            f"# Event 验证审计 · {info['epoch']} · {info['decoder']}\n\n"
            f"按录像、手和类别匹配，时间交并比至少为 0.5。共 {result['support']} 段标注，"
            f"预测 {result['predicted']} 段，命中 {result['tp']} 段，误报 {result['fp']} 段，"
            f"漏报 {result['fn']} 段。F1（精确率和召回率的调和平均数）为 {result['f1'] or 0:.2%}。\n\n"
            f"原始分数达到 0.5 的标注有 {result['triggered']} 段。每分钟误报 {result['fp_per_minute']:.2f} 次。"
            f"交接方向相反的误报有 {result['reverse']} 段。\n\n"
            "[逐类指标](per_class.csv) · [时长分桶](duration_bins.csv) · [误报明细](stage_errors.csv) · "
            "[边界误差](instances.csv) · [解码回放](replay.csv)\n", encoding='utf-8')
        return summary


def resolve_epochs(checkpoints, epoch):
    if epoch == 'best':
        pointer = checkpoints/'best_event.json'
        if not pointer.exists():
            return []
        name = Path(read_json(pointer)['checkpoint']).name
        require(name.startswith('epoch-') and name[6:].isdigit(), 'Invalid best checkpoint pointer')
        return [name]
    if epoch == 'all':
        return sorted((p.name for p in checkpoints.glob('epoch-[0-9]*') if p.is_dir()),
                      key=lambda name: int(name.split('-')[1]))
    require(epoch.isdigit() and int(epoch) >= 1, 'Choose best, all, or a positive epoch number')
    return ['epoch-'+epoch]


def audit(run, out, epoch='best', decoder='both', manifest=OUTPUT/'manifest.json', stage_fps=None):
    checkpoints = run if run.name == 'checkpoints' else run/'checkpoints'
    primary_manifest = load_manifest(manifest)
    require(not primary_manifest.get('oof') and not primary_manifest['all_train']
            and load_manifest(checkpoints/'manifest.json') == primary_manifest, 'Event split mismatch')
    config = read_json(checkpoints/'config.json')
    require(config['task_mode'] in ('event', 'joint'), 'Expected Event predictions')
    epochs = resolve_epochs(checkpoints, epoch)
    info = dict(run=str(run), split='val', fps=config['fps'], window_seconds=config['window_seconds'],
                prediction_stride=config['prediction_stride'], prompt_sha256=config.get('prompt_sha256'),
                init_adapter=config.get('init_adapter'), stage_fps=stage_fps)
    if not epochs:
        require(not (checkpoints/'final.json').exists(), 'Completed run lacks Event checkpoint')
        require(not any(checkpoints.glob('epoch-*/validation/metrics.json')),
                'Validation exists but the best Event pointer is missing. Select an epoch explicitly.')
        pending = dict(status='pending', reason='Waiting for validation', results=[], **info)
        write_json(out/'status.json', pending)
        return pending
    records = [r for r in primary_manifest['recordings'] if r['split'] == 'val']
    stages = {}
    if stage_fps:
        run_dir = stage_run(stage_fps)
        header, _, done = inspect_run(run_dir, stage_fps, primary_manifest)
        info['stage_checkpoint'] = header['checkpoint']
        for rec in records:
            rid = rec['id']
            meta = read_json(run_dir/'prediction_details'/rid/'generation.json')
            require(rid in done and meta['checkpoint'] == header['checkpoint'] and meta['error'] is None
                    and meta['split'] == 'val' and meta['frames'] == rec['frames'], 'Stage run mismatch')
            stages[rid] = read_json(run_dir/rid/'stage_vlm_all.json')
    results = []
    for name in epochs:
        folder = checkpoints/name/'validation'
        metrics = read_json(folder/'metrics.json')
        require(not metrics['invalid_recordings'] and
                {r['id'] for r in metrics['recordings']} == {r['id'] for r in records},
                f'{name}: incomplete validation')
        primary = metrics.get('decoder_mode', 'original')
        modes = ['original', 'temporal'] if 'decoder_mode' in metrics else ['original']
        require(decoder == 'both' or decoder in modes, 'Requested decoder was not exported')
        for mode in modes if decoder == 'both' else [decoder]:
            actual = metrics if mode == primary else read_json(folder/f'metrics_{mode}.json')
            analysis = Audit()
            for record in records:
                raw, exported = read_export(folder, record, mode, primary)
                analysis.add(record, raw, exported, stages.get(record['id']))
            summary = analysis.report(out/name/mode, dict(**info, epoch=name, decoder=mode),
                                      actual['event_micro'])
            results.append({k: summary[k] for k in ('epoch', 'decoder', 'tp', 'predicted', 'support', 'f1')})
    status = dict(status='complete', **info, results=results)
    write_json(out/'status.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--split', choices=('val',), default='val')
    parser.add_argument('--epoch', default='best', help='best, all, or an epoch number')
    parser.add_argument('--decoder', choices=('both', 'original', 'temporal'), default='both')
    parser.add_argument('--stage-fps', type=int, choices=STAGE_FPS,
                        help='Annotate errors with an existing Stage prediction, offline only')
    args = parser.parse_args()
    result = audit(args.run, args.out, args.epoch, args.decoder, args.manifest, args.stage_fps)
    print(result['status'], result['results'])


if __name__ == '__main__':
    main()
