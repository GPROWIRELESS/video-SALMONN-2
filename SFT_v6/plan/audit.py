"""Run python3 -m SFT_v6.audit from the project root. No video decoding."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from SFT_v5.joint_data import EVENTS
from SFT_v5.metrics import iou, match_intervals

ROOT = Path('output')
V5 = ROOT / 'joint_sft_v5'
STAGE = V5 / 'p02a_32b_8fps/stage_15s_8fps_retry/checkpoints/epoch-4/validation'
RUNS = {
    'A': ('v4/v4a_ddp_1epoch', 3, False),
    'B': ('v4/v4b_ddp', 2, False),
    'V5raw': ('v5/v5_0_event_ddp', 3, True),
    'V5': ('v5/v5_0_event_ddp', 3, False),
}


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with Path(__file__).with_name(name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(max(rows, key=len)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def context(track, q, fps):
    i = next(i for i, r in enumerate(track) if r['frame_number'][0] <= q <= r['frame_number'][1])
    labels = [r['label'] if 'label' in r else r['stage'][0] for r in track]
    dist = min((abs(r['frame_number'][0]-q) for r in track[1:]), default=float('inf'))
    return labels[i], '>'.join((['-']+labels+['-'])[i:i+3]), round(dist/fps, 5)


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


def replay(instances, guesses):
    """Join same-class fragments across short gaps. Re-match after each change."""
    summary = []
    for run in RUNS:
        for gap in (0, 6, 15, 30):
            pred, tp, short = 0, 0, 0
            for rid in sorted({d['recording'] for d in guesses} |
                              {d['recording'] for d in instances if d['split'] == 'val'}):
                for hand in ('left', 'right'):
                    for label in EVENTS:
                        def belongs(row):
                            return (row['recording'], row['hand'], row['label']) == (rid, hand, label)
                        refs = [dict(frame_number=[r['start'], r['end']], seconds=r['seconds'])
                                for r in instances if belongs(r)]
                        merged = []
                        for row in guesses:
                            if row['run'] != run or not belongs(row):
                                continue
                            if gap and merged and row['start']-merged[-1]['frame_number'][1]-1 <= gap:
                                merged[-1]['frame_number'][1] = row['end']
                            else:
                                merged.append(dict(frame_number=[row['start'], row['end']]))
                        matches = match_intervals(refs, merged)
                        pred += len(merged)
                        tp += len(matches)
                        short += sum(r['seconds'] <= 1 for r, _ in matches)
            support = sum(d['split'] == 'val' for d in instances)
            summary.append(dict(run=run, gap_frames=gap, predictions=pred, tp=tp, short_tp=short,
                                support=support, f1=round(2*tp/(pred+support), 6)))
    save('replay.csv', summary)


def main():
    assert (V5/'manifest.json').read_bytes() == (ROOT/'joint_sft_v4/manifest.json').read_bytes()
    instances, guesses = [], []
    for rec in read(V5/'manifest.json')['recordings']:
        if rec['split'] not in ('train', 'val'):
            continue
        rid, fps = rec['id'], rec['source_fps']
        val = rec['split'] == 'val'
        stages = read(STAGE/rid/'stage_vlm_all.json') if val else {}
        for hand, second in [('left', 'right'), ('right', 'left')]:
            track = rec['target'][hand]
            refs = track['events']
            other = rec['target'][second]['events']

            def describe(row):
                a, b = row['frame_number']
                q = (a+b)//2
                gt, seq, dist = context(track['all'], q, fps)
                stage, _, gap = context(stages[hand], q, fps) if val else ('', '', '')
                return dict(split=rec['split'], recording=rid, hand=hand, label=row['label'],
                            start=a, end=b, seconds=round((b-a+1)/fps, 5), stage=gt,
                            neighbors=seq, gt_gap=dist, predicted_stage=stage, predicted_gap=gap)

            named = [(r, describe(r)) for r in refs if r['label'] != 'unknown']
            instances.extend(d for _, d in named)
            if not val:
                continue
            for run, (path, epoch, raw) in RUNS.items():
                folder = ROOT/('joint_sft_'+path)/'checkpoints'/f'epoch-{epoch}'/'validation'/rid
                answers = read(folder/'window_answers.json')
                exported = read((folder/'original' if raw else folder)/'events.json')[hand]
                preds = [dict(label=c, frame_number=p['frame_number'])
                         for p in exported for c in p['events'] if c != 'unknown']
                pairs = [pair for c in EVENTS for pair in match_intervals(
                    [r for r, _ in named if r['label'] == c], [p for p in preds if p['label'] == c])]
                matched = {id(p): r for r, p in pairs}
                for r, d in named:
                    a, b = r['frame_number']
                    probs = [x[hand]['events'][r['label']]['probability']
                             for x in answers if a <= x['frame'] <= b]
                    d[run+'_peak'] = max(probs, default=-1)
                    d[run+'_tp'] = int(any(t is r for t, _ in pairs))
                for p in preds:
                    guesses.append(dict(run=run, **describe(p), best_iou=best_iou(p, refs),
                                        result=diagnose(p, refs, other, matched)))
    replay(instances, guesses)
    save('instances.csv', instances)
    save('predictions.csv', guesses)
    for c in (*EVENTS, 'total'):
        for split in ('train', 'val'):
            rows = [d for d in instances if d['split'] == split and c in ('total', d['label'])]
            times = [d['seconds'] for d in rows]
            print(c, split, len(rows), round(median(times), 3) if times else '-',
                  sum(t <= 1 for t in times), Counter(d['stage'] for d in rows).most_common(1))
    for run in RUNS:
        print(run, Counter(p['result'] for p in guesses if p['run'] == run))


if __name__ == '__main__':
    main()
