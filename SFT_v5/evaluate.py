"""Evaluate both decoders on a single set of video observations."""
import argparse
from pathlib import Path

from .decode_config import MODES, Decoding
from .joint_data import OUTPUT, load_manifest, validate_target
from .metrics import event_query_metrics, frame_metrics
from .predict import generate, inference_arguments, load_inference, save_inputs
from .timeline import write_json


def score_one(record, predictions, rows, settings, error=None):
    """Return small CPU objects for DDP gathering. Never gather the full answers."""
    by_mode = {}
    for mode in MODES:
        pred = predictions[mode] if predictions else None
        if pred is not None:
            validate_target(pred, record['frames'], tasks=settings.tasks)
        result = frame_metrics([(record['target'], pred)], settings, source_fps=[record['source_fps']])
        by_mode[mode] = dict(id=record['id'], error=error, **result)
    if settings.events:
        raw = event_query_metrics(record['target'], rows, settings) if predictions else None
        for mode in MODES:
            by_mode[mode]['event_queries'] = raw
    return predictions, by_mode


def summary(result):
    """Side-by-side comparison, including recall for named short segments only."""
    def interval_stats(metrics):
        short = metrics['short_segments']
        return dict(**{k: metrics[k] for k in ('tp', 'predicted', 'support', 'f1')},
                    short={k: short[k] for k in ('tp', 'support', 'recall')})

    data = dict(selection=result['selection'],
                stages={key: interval_stats(stage) for key, stage in result['stages'].items()})
    if 'event_micro' in result:
        data['event_micro'] = interval_stats(result['event_micro'])
    return data


def aggregate(records, scored, settings, decoding):
    if not records or len(records) != len(scored):
        raise ValueError('Need one pair of predictions per recording')
    results = {}
    for mode in MODES:
        pairs = [(r['target'], pred[mode] if pred else None)
                 for r, (pred, _) in zip(records, scored)]
        rows = [by_mode[mode] for _, by_mode in scored]
        if [r['id'] for r in rows] != [r['id'] for r in records]:
            raise ValueError('Evaluation order differs from the manifest')
        results[mode] = dict(invalid_recordings=sum(r['error'] is not None for r in rows),
                             recordings=rows, decoder_mode=mode,
                             decode_config=decoding.metadata()['decode_config'],
                             **frame_metrics(pairs, settings, source_fps=[r['source_fps'] for r in records]))
    return results


def save_metrics(results, directory, decoding):
    primary = results[decoding.mode]
    selected = dict(**primary, comparison={mode: summary(result) for mode, result in results.items()})
    for mode in MODES:
        if mode != decoding.mode:
            write_json(directory/f'metrics_{mode}.json', results[mode])
    write_json(directory/'metrics.json', selected)
    return selected


def evaluate(model, data, records, directory, *, decoding=None, distributed=False,
             cache_dir=None, prefetch=False, limits=None):
    """Shard by recording, keeping both hands and the whole query sequence together."""
    settings = model.frame_heads.settings
    decoding = decoding or Decoding()
    model.eval()
    rank, size = 0, 1
    if distributed:
        import torch.distributed as dist
        rank, size = dist.get_rank(), dist.get_world_size()
        paths = [directory]
        dist.broadcast_object_list(paths, src=0)
        directory = paths[0]
    local = []
    for i in range(rank, len(records), size):
        record = records[i]
        predictions, rows, error = generate(model, data, record['video'], directory/record['id'], decoding,
                                            cache_dir=cache_dir, prefetch=prefetch, limits=limits)
        local.append((i, score_one(record, predictions, rows, settings, error)))
    if distributed:
        shards = [None] * size
        dist.all_gather_object(shards, local)
        if rank:
            return None
        local = sorted(item for shard in shards for item in shard)
    results = aggregate(records, [item for _, item in local], settings, decoding)
    return save_metrics(results, directory, decoding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_arguments(parser)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    args = parser.parse_args()
    dest = args.out or OUTPUT/'evaluation'
    if dest.exists():
        parser.error(f'Choose a new result directory: {dest}')
    records = [r for r in load_manifest(args.manifest)['recordings'] if r['split'] == args.split]
    if not records:
        parser.error(f'No recordings in {args.split}')
    model, data, decoding, metadata = load_inference(args)
    dest.mkdir(parents=True)
    save_inputs(dest, dict(**metadata, split=args.split), decoding)
    result = evaluate(model, data, records, dest, decoding=decoding)
    print(dest/'metrics.json', result['selection'])
    if result['invalid_recordings']:
        raise SystemExit('One or more recordings failed. See metrics.json for details.')


if __name__ == '__main__':
    main()
