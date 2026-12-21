"""Evaluate a complete P4 split. Only fixed or OOF-calibrated decoders may rank."""
import argparse
import math
from pathlib import Path

from .decode_config import DEFAULT, load_config
from .evaluation_io import MANIFEST, csv_table, load_split, output_directory
from .event_metrics import EventMetrics, funnel, stage_report
from .joint_data import EVENTS
from .provenance import decoder_lineage, lineage_mode, require_formal, save_lineage
from .prompt_loader import load_prompt, prompt_hash, save_prompt
from .stage_context import require
from .timeline import HERE, read_json, write_json

CONFIG = HERE/'configs/p5_evaluation.yaml'


def settings(path=CONFIG):
    cfg = load_prompt(path)
    for k in ('iou_thresholds', 'duration_edges', 'transition_edges'):
        v = cfg[k]
        require(v and sorted(set(v)) == v and all(math.isfinite(x) and x > 0 for x in v),
                f'Invalid {k}')
    require({.1, .3, .5, .7} <= set(cfg['iou_thresholds']) and cfg['iou_thresholds'][-1] <= 1
            and cfg['short_seconds'] == 1., 'Missing standard metrics')
    return cfg


def write_report(out, data, info):
    result = data.results()
    result.update(provenance=info, settings=data.config, decoder_hash=prompt_hash(data.decoder))
    write_json(out/'metrics.json', result)
    save_prompt(out/'decoder_config.yaml', data.decoder)
    if 'decoder_lineage' in info:
        save_lineage(out, info['decoder_lineage'])
    classes = []
    for c in EVENTS:
        refs = [r for r in data.instances if r['label'] == c]
        classes.append(dict(label=c, **result['per_class'][c]) |
                       {f'query_{k}': v for k, v in result['queries'][c].items()} |
                       {f'instance_{k}': v for k, v in funnel(refs).items()} |
                       {f'short_{k}': v for k, v in result['short_per_class'][c].items()})
    csv_table(out/'per_class.csv', classes)
    csv_table(out/'per_recording.csv', [dict(recording=k, **v) for k, v in result['per_recording'].items()])
    csv_table(out/'duration_metrics.csv', data.duration_rows())
    common = ('recording', 'hand', 'label', 'start', 'end')
    csv_table(out/'temporal_errors.csv', data.errors, (*common, 'threshold', 'iou'))
    csv_table(out/'event_instances.csv', data.instances, common)
    csv_table(out/'predictions.csv', data.predictions, (*common, 'reason'))
    csv_table(out/'false_positives.csv', [p for p in data.predictions if p['reason'] != 'TP'],
              (*common, 'reason'))
    csv_table(out/'false_negatives.csv', [r for r in data.instances if not r['matched']], (*common, 'reason'))
    csv_table(out/'stage_analysis.csv', stage_report(data.instances, data.predictions),
              ('label', 'dimension', 'value', 'support', 'fp'))

    def pct(value):
        return '—' if value is None else f'{value:.2%}'

    m, f, short = result['event_micro'], result['funnel'], result['short']
    lines = [f"# Event 评估 · {info['split']} · {info['mode']}", '',
             f"按手和类别匹配，时间交并比至少为 0.5。命中 {m['tp']} 段，误报 {m['fp']} 段，漏报 {m['fn']} 段。",
             f"微平均 F1 为 {pct(m['f1'])}，每分钟误报 {m['fp_per_minute']:.3f} 次。",
             f"共 {f['support']} 个标注。查询覆盖 {f['covered']} 个，原始触发 {f['triggered']} 个，"
             f"候选重叠 {f['candidate']} 个。各项独立统计。",
             f"不超过 1 秒的 Event 命中 {short['matched']}/{short['support']}。", '',
             '|Event|标注|命中|精确率|召回率|F1|', '|---|---:|---:|---:|---:|---:|']
    for c in classes:
        lines.append(f"|`{c['label']}`|{c['support']}|{c['tp']}|{pct(c['precision'])}|"
                     f"{pct(c['recall'])}|{pct(c['f1'])}|")
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


def decoder_mode(path, decoder, info):
    info['decoder_lineage'] = decoder_lineage(path, decoder)
    return lineage_mode(info['decoder_lineage'], prompt_hash(decoder), info['manifest_sha256'])


def check_lock(path, info, decoder):
    require(path is not None, 'Test requires a locked best_event.json')
    locked = read_json(path)
    mode = require_formal(info.get('decoder_lineage'), prompt_hash(decoder), info['manifest_sha256'])
    require(locked.get('decoder_lineage') == info['decoder_lineage'] and locked['mode'] == mode
            and locked['split'] == 'val' and locked['mode'] in ('fixed', 'oof')
            and locked['manifest_sha256'] == info['manifest_sha256']
            and locked['decoder_hash'] == prompt_hash(decoder)
            and locked['source'] == info['sources'][0], 'Selection or decoder mismatch')


def refinement_comparison(pairs, data):
    from .refinement import first_pass
    base = EventMetrics(data.decoder, data.config)
    for record, raw in pairs:
        base.add(record, first_pass(raw))
    before, after = base.summary(), data.summary()
    changes = {k:after[k]-before[k] for k in ('tp','fp','fn','fp_per_minute')}
    windows = sum(len(raw.metadata['refinement_indices']) for _, raw in pairs)
    return dict(first=before, refined=after, delta=changes, windows=windows,
                per_minute=windows*60/before['video_seconds'],
                scan_seconds=sum(raw.metadata['scan_seconds'] for _, raw in pairs),
                refinement_seconds=sum(raw.metadata['refinement_seconds'] for _, raw in pairs),
                added_candidates=sum(not a['candidate'] and b['candidate']
                                     for a,b in zip(base.instances, data.instances)),
                first_funnel=funnel(base.instances), refined_funnel=funnel(data.instances))


def evaluate(directory, out, manifest=MANIFEST, decoder_path=DEFAULT, config=CONFIG, split='val', best=None):
    require(split in ('val', 'test'), 'Use validation or locked test only')
    if split == 'test':
        require(best is not None, 'Specify --best to evaluate test')
    pairs, info = load_split(directory, manifest, split, allow_diagnostics=split == 'val')
    decoder = load_config(decoder_path)
    info['mode'] = decoder_mode(decoder_path, decoder, info)
    if any('stage_ablation' in s for s in info['sources']):
        info['mode'] = 'exploratory'
    if split == 'test':
        check_lock(best, info, decoder)
        info['mode'] = 'locked'
    data = EventMetrics(decoder, settings(config))
    for record, raw in pairs:
        data.add(record, raw)
    with output_directory(out) as work:
        if split == 'val' and 'refinement' in info['sources'][0]:
            write_json(work/'refinement_comparison.json', refinement_comparison(pairs, data))
        return write_report(work, data, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--best', type=Path)
    args = parser.parse_args()
    result = evaluate(args.input, args.out, args.manifest, args.decoder, args.config, args.split, args.best)
    print(result['provenance']['mode'], result['event_micro'])


if __name__ == '__main__':
    main()
