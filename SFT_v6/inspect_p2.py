"""CPU-only checks for the Event data pipeline. Never train or load model weights."""
import argparse
import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .event_dataset import EventDataset, open_video, read_frames, video_times
from .joint_data import EVENTS, OUTPUT, load_manifest
from .sampler import SamplingConfig
from .sampling_diagnostics import sampling_diagnostics
from .targets import HANDOVERS
from .timeline import write_json
from .windows import WindowConfig

# These names specify window geometry only. No model is evaluated.
CONFIGS = {
    'Legacy': WindowConfig(4, 60, 1, .25), 'E00': WindowConfig(4, 24),
    'E02a': WindowConfig(2, 24), 'E02b': WindowConfig(4, 60),
    'E02c': WindowConfig(), 'E02d': WindowConfig(2, 60, 1, .25),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def decode_example(reader, recording_id, times):
    """Check an actual middle window against independent 1-based frame lookups."""
    ds = EventDataset([dict(id=recording_id)], 'inference', times_by_id={recording_id: times})
    i = len(ds)//2
    item = ds[i]['inputs']
    ids = item['visual']['frame_ids']
    frames = ds.decode(i, reader)
    require(frames.shape == (len(ids), 192, 256, 3), 'Unexpected video shape')
    checks = sorted({0, len(ids)//2, len(ids)-1})
    for k in checks:
        require(np.array_equal(frames[k], reader[int(ids[k])-1].asnumpy()),
                f'{recording_id}: decoded pixels differ at frame {ids[k]}')
    return dict(recording_id=recording_id, window=item['window'], visual_ids=ids.tolist(),
                valid_frames=int(item['visual']['valid_mask'].sum()), checked_ids=ids[checks].tolist(),
                queries=item['queries']['frame_ids'].tolist())


def check_targets(t):
    for key in ('seconds_since_event_start', 'seconds_until_event_end'):
        require(np.isfinite(t[key]).all() and (t[key] >= 0).all(), 'Invalid endpoint distance')
    active = t['is_query_inside_event']
    for side, flag, distance in (
            ('start', 'before', 'seconds_since_event_start'),
            ('end', 'after', 'seconds_until_event_end')):
        visible = t[f'event_{side}_in_visual_window']
        mask = t['loss_mask'][side+'_distance']
        require(np.array_equal(active, visible ^ t[f'event_continues_{flag}_window']) and
                np.array_equal(mask, visible) and not t[distance][~mask].any(),
                'Inconsistent visibility or unmasked distance')


def grid_statistics(ds, name, split, window_rows):
    rid, axis = next(iter(ds.times.items()))
    prefix = dict(config=name, split=split, recording_id=rid)
    events = ds.instances[rid]
    queries, samples, padding, padded_queries = [], 0, 0, 0
    seconds = 0.
    hits, windows, visibility = Counter(), Counter(), Counter()
    sampled, errors = Counter(), {}
    for index, sample in enumerate(ds.samples):
        window = sample.window
        item = ds[index]
        inputs, t = item['inputs'], item['targets']
        check_targets(t)
        visual = inputs['visual']
        ids = visual['frame_ids'][visual['valid_mask']]
        q = inputs['queries']['frame_ids']
        require(1 <= ids[0] <= ids[-1] < len(axis) and (np.diff(ids) > 0).all(),
                f'{rid}: invalid visual frames')
        require(1 <= q[0] <= q[-1] < len(axis), f'{rid}: query outside recording')
        queries.extend(q.tolist())
        samples += len(ids)
        padding += len(visual['frame_ids'])-len(ids)
        padded_queries += int((~inputs['queries']['valid_mask']).sum())
        seconds += window.end_seconds-window.start_seconds
        window_rows.append(dict(**prefix, index=index, **inputs['window'], queries=len(q),
                                valid_visual_frames=len(ids), pair_padding=len(visual['frame_ids'])-len(ids),
                                effective_fps=round(len(ids)/(window.end_seconds-window.start_seconds), 4),
                                positive_hand_queries=int(t['is_query_inside_event'].sum())))
        for e in events:
            if e.end_frame < q[0] or e.start_frame > q[-1]:
                continue
            i = e.instance_id
            count = int(((q >= e.start_frame) & (q <= e.end_frame)).sum())
            if not count:
                continue
            hits[i] += count
            windows[i] += 1
            for key, f in [('start', e.start_frame), ('end', e.end_frame)]:
                if window.first_frame <= f <= window.last_frame:
                    sampled[i, key] += int(f in ids)
                    err = float(1000*np.min(np.abs(axis[ids-1]-axis[f-1])))
                    errors[i, key] = min(errors.get((i, key), float('inf')), err)
        active = t['is_query_inside_event']
        start, end = t['event_start_in_visual_window'], t['event_end_in_visual_window']
        for key, mask in [('both', start & end), ('start_only', start & ~end),
                          ('end_only', ~start & end), ('neither', active & ~start & ~end)]:
            visibility[key] += int(mask.sum())
    expected = np.arange(0, axis[-1], ds.config.prediction_stride)
    midpoints = (expected+np.minimum(expected+ds.config.prediction_stride, axis[-1]))/2
    grid = np.unique(np.searchsorted(axis, midpoints, side='right').clip(1, len(axis)-1))
    require(np.array_equal(queries, grid), f'{rid}: missing or duplicate main query')
    coverage = []
    for e in events:
        i = e.instance_id
        coverage.append(dict(**prefix, **asdict(e), duration_s=float(axis[e.end_frame]-axis[e.start_frame-1]),
                             hand_count=len(e.hands), positive_queries=hits[i], positive_cores=windows[i],
                             start_sampled_windows=sampled[i, 'start'], end_sampled_windows=sampled[i, 'end'],
                             closest_start_ms=errors.get((i, 'start')), closest_end_ms=errors.get((i, 'end'))))
    positive = sum(hits[e.instance_id]*len(e.hands) for e in events)
    require(positive == sum(visibility.values()), 'Active label count mismatch')
    stats = dict(**prefix, windows=len(ds), queries=len(queries), valid_visual_frames=samples,
                 effective_fps=round(samples/seconds, 4), pair_padding=padding,
                 padding_fraction=padding/(samples+padding), padded_queries=padded_queries,
                 positive_hand_queries=positive, hand_events=sum(len(e.hands) for e in events),
                 covered=sum(len(e.hands) for e in events if hits[e.instance_id]))
    return stats, coverage, dict(**stats, **visibility)


def sampling_statistics(ds):
    anchors, occurrences, weights = Counter(), Counter(), Counter()
    class_queries, anchor_classes, views = Counter(), Counter(), Counter()
    for index, sample in enumerate(ds.samples):
        rid = sample.recording_id
        t = ds[index]['targets']
        check_targets(t)
        ids = t['instance_id']
        if sample.instance_id:
            require((ids == sample.instance_id).any(), 'Positive core missed anchor')
            anchors[rid, sample.instance_id] += 1
            views[sample.anchor_type] += 1
            anchor_classes[ds.instances[rid][sample.instance_id-1].label] += 1
        elif sample.hard_label:
            require(not t['is_query_inside_event'][..., EVENTS.index(sample.hard_label)].any(),
                    'Targeted negative contains a positive of the mined class')
        else:
            require(not ids.any(), 'Background contains positives')
        for i in np.unique(ids[ids > 0]):
            occurrences[rid, i] += 1
            weights[rid, i] += float(t['instance_positive_weight'][ids == i].sum())
        class_queries.update(dict(zip(EVENTS, map(int, t['is_query_inside_event'].sum(axis=(0, 1))))))
    rows = []
    for rid, events in ds.instances.items():
        for e in events:
            key = rid, e.instance_id
            require(anchors[key] and abs(weights[key]-1.) < 1e-5, 'Missing event or invalid normalization')
            rows.append(dict(recording_id=rid, **asdict(e), anchors=anchors[key],
                             windows_including_incidental=occurrences[key],
                             supervised_positives=ds.counts[rid][e.instance_id], weight_sum=weights[key]))
    positives = sum(anchors.values())
    answers = sum(len(s.window.query_frames) for s in ds.samples)*2*len(EVENTS)
    summary = dict(budget=len(ds), positive=positives, background=len(ds)-positives,
                   positive_fraction=positives/len(ds), instances=len(rows), covered=len(anchors),
                   supplemented=sum(s.supplemented for s in ds.samples), by_anchor_type=views,
                   anchors_by_class=anchor_classes, positive_queries_by_class=class_queries,
                   positive_queries=sum(class_queries.values()), total_questions=answers,
                   anchor_p50_p90_max=np.percentile(list(anchors.values()), [50, 90, 100]).tolist())
    return rows, summary


def inspect(records, times, out, examples, seed, sampling):
    stats, coverage, visibility, comparison = [], [], [], []
    for name, config in CONFIGS.items():
        for split in ('train', 'val'):
            rows = []
            for record in records:
                if record['split'] != split:
                    continue
                mode = 'validation' if split == 'val' else 'grid'
                ds = EventDataset([record], mode, config, times_by_id=times)
                row, events, visible = grid_statistics(ds, name, split, stats)
                rows.append(row)
                coverage.extend(events)
                visibility.append(visible)
            counts = {key: sum(r[key] for r in rows) for key in
                      ('windows', 'queries', 'valid_visual_frames', 'pair_padding', 'hand_events',
                       'covered', 'positive_hand_queries')}
            comparison.append(dict(config=name, split=split, **asdict(config), **counts))
    train = [r for r in records if r['split'] == 'train']
    ds = EventDataset(train, 'train', times_by_id=times, sampling=sampling, seed=seed)
    instance_rows, summary = sampling_statistics(ds)
    val = EventDataset([r for r in records if r["split"] == "val"], "validation", times_by_id=times)
    write_json(out/"query_features.json", dict(train=sampling_diagnostics(ds), val=sampling_diagnostics(val)))
    pairs = [dict(**r, paired=r['hand_count'] == 2) for r in coverage
             if r['config'] == 'E02c' and r['label'] in HANDOVERS]
    for filename, data in [('comparison', comparison), ('window_statistics', stats),
                           ('event_coverage', coverage), ('boundary_visibility', visibility),
                           ('instance_sampling', instance_rows), ('handover_pairs', pairs)]:
        write_table(out/f'{filename}.csv', data)
    write_json(out/'examples.json', examples)
    write_json(out/'config.json', dict(configs={k: asdict(v) for k, v in CONFIGS.items()},
                                       seed=seed, epoch=0, sampling=asdict(sampling),
                                       resolution=[256, 192], boundary_sigma=.05))
    write_json(out/'sampling_summary.json', summary)
    lines = ['# P2 · Event 数据检查', '',
             '六组均使用 P2 规则网格，名称仅指窗口参数。覆盖按手统计，未补样。未运行模型。',
             f'共 {len(examples)} 条录像，每条抽一个窗口解码，逐一比对首、中、末三个位置的像素。', '',
             '|配置|集合|窗口|查询|有效视觉帧|覆盖 / 标注|',
             '|---|---|---:|---:|---:|---:|']
    for r in comparison:
        lines.append('|{config}|{split}|{windows}|{queries}|{valid_visual_frames}|{covered} / {hand_events}|'.format(**r))
    lines.extend(['', '## 实例采样模拟', '',
                  '2 秒、60 FPS（每秒帧数），抽取 {budget} 窗，正窗 {positive}，背景 {background}，'
                  '覆盖 {covered}/{instances} 个物理实例，补查询 {supplemented} 次。'
                  '正分类位置为 {positive_queries}/{total_questions}。'.format(**summary),
                  f"交接共 {len(pairs)} 个物理实例，其中 {sum(not r['paired'] for r in pairs)} 个未配对。",
                  '', '## 端点可见性', '', '按规则网格上正查询的手和类别计数。', '',
                  '|配置|集合|两端|仅起点|仅终点|均不可见|', '|---|---|---:|---:|---:|---:|'])
    for row in comparison:
        values = [sum(v[k] for v in visibility if (v['config'], v['split']) == (row['config'], row['split']))
                  for k in ('both', 'start_only', 'end_only', 'neither')]
        lines.append('|{config}|{split}|'.format(**row)+'|'.join(map(str, values))+'|')
    lines.extend(['', '## 按时长统计查询覆盖', '', '固定 2 秒窗、60 FPS，每格为覆盖段数 / 按手标注段数。',
                  '', '|集合|查询间隔|≤0.5 秒|(0.5,1] 秒|(1,2] 秒|(2,4] 秒|>4 秒|',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for name in ('E02c', 'E02d'):
        for split in ('train', 'val'):
            values = []
            for lo, hi in zip((0, .5, 1, 2, 4), (.5, 1, 2, 4, float('inf'))):
                group = [r for r in coverage if r['config'] == name and r['split'] == split and
                         lo < r['duration_s'] <= hi]
                total = sum(r['hand_count'] for r in group)
                hits = sum(r['hand_count'] for r in group if r['positive_queries'])
                values.append(f'{hits}/{total}')
            lines.append(f'|{split}|{CONFIGS[name].prediction_stride} 秒|'+'|'.join(values)+'|')
    lines.extend(['', '## 按类统计训练采样', '', '主采样次数按物理事件计，正查询包括同窗其他事件，按手计。',
                  '', '|类别|物理实例|主采样次数|正查询|', '|---|---:|---:|---:|'])
    for label in EVENTS:
        count = sum(r['label'] == label for r in instance_rows)
        lines.append(f"|{label}|{count}|{summary['anchors_by_class'][label]}|"
                     f"{summary['positive_queries_by_class'][label]}|")
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, default=OUTPUT/'p2')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--max-anchors', type=int, default=16)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused output directory')
    records = [r for r in load_manifest(args.manifest)['recordings'] if r['split'] in ('train', 'val')]
    require({r['split'] for r in records} == {'train', 'val'}, 'Expected train and val recordings')
    times, examples = {}, []
    for record in records:
        rid = record['id']
        reader = open_video(record['video'])
        times[rid] = video_times(reader, record['frames'])
        examples.append(decode_example(reader, rid, times[rid]))
        del reader
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp)/'p2'
        out.mkdir()
        inspect(records, times, out, examples, args.seed,
                SamplingConfig(budget=args.budget, max_anchors_per_instance=args.max_anchors))
        out.rename(args.out)


if __name__ == '__main__':
    main()
