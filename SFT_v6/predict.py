"""Full-recording inference from one P3 checkpoint. Only explicit validation oracle diagnostics read Stage labels."""
import argparse
from pathlib import Path

import torch

from .context_ablation import DIAGNOSTICS, ablation_sources
from .decode_config import DEFAULT, load_config
from .inference_runtime import load_model, predict_record
from .replay import write_results
from .timeline import read_json


def recordings(args):
    if args.video:
        if args.split:
            raise ValueError('--split requires --manifest')
        rid = args.recording_id or (args.video.parent.name if args.video.stem == 'left' else args.video.stem)
        records = [dict(id=rid or args.video.stem, video=str(args.video))]
    else:
        if args.recording_id:
            raise ValueError('--recording-id is for a single --video')
        split = args.split or 'val'
        records = [{k: r[k] for k in ('id', 'video', 'frames', 'split') if k in r}
                   for r in read_json(args.manifest)['recordings'] if r['split'] == split]
    ids = [r['id'] for r in records]
    if (not ids or len(ids) != len(set(ids))
            or any(not x or x in ('.', '..') or Path(x).name != x for x in ids)):
        raise ValueError('Expected unique, valid recording IDs')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--video', type=Path)
    inputs.add_argument('--manifest', type=Path)
    parser.add_argument('--recording-id')
    parser.add_argument('--split', choices=('val', 'train', 'test'))
    parser.add_argument('--stage-cache', type=Path, action='append', default=[])
    parser.add_argument('--stage-ablation', choices=('predicted', *DIAGNOSTICS))
    parser.add_argument('--refine', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config = load_config(args.decoder)
    records = recordings(args)
    mode = args.stage_ablation if args.stage_ablation != 'predicted' else None
    sources = ablation_sources(records, mode, read_json(args.manifest) if args.manifest and mode == 'oracle' else None)
    if args.out.exists():
        parser.error('Choose a new output directory')
    model, cfg, provenance = load_model(args.checkpoint, torch.device(args.device))
    if args.stage_ablation and cfg['stage']['mode'] != 'predicted':
        parser.error('Stage interventions require a model trained with predicted Stage inputs')
    args.out.mkdir(parents=True, exist_ok=False)
    for record in records:
        raw = predict_record(model, cfg, provenance, record, args.stage_cache, ablation=mode,
                             donor=sources.get(record['id']), refine=args.refine)
        print(write_results(raw, config, args.out/record['id'], save_raw=True), flush=True)


if __name__ == '__main__':
    main()
