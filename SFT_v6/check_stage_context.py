"""Check existing Stage exports (default) or a cache built explicitly by the user."""
import argparse
from pathlib import Path

import numpy as np

from .build_stage_context import arguments, inspect_run, process, select_records, stage_run
from .joint_data import load_manifest
from .make_folds import validate_folds
from .stage_context import StageContext, digest, require, source_times
from .timeline import read_json, write_json


def check_cache(directory, args):
    header = read_json(directory/'metadata.json')
    records, training = select_records(load_manifest(args.manifest), args.splits, args.folds_dir, args.fold, final_test=args.final_test)
    run = stage_run(args.fps, args.stage_run or header['stage_run'])
    expected, _, _ = inspect_run(run, args.fps, training, args.stage_epoch)
    expected.update(manifest_sha256=digest(args.manifest), splits=sorted(set(args.splits)))
    require(all(header[k] == v for k, v in expected.items()), 'Mismatched Stage run or manifest')
    require(set(read_json(directory/'index.json')) == {r['id'] for r in records},
            'Cache does not cover the requested split')
    for r in records:
        source = 'oof' if args.fold else ('in_sample' if r['split'] == 'train' else 'held_out')
        ctx = StageContext.load(directory, r['id'], fps=args.fps, source=source)
        m = ctx.metadata
        require(all(m[k] == v for k, v in expected.items()) and m['dataset_split'] == r['split']
                and m['stage_model_trained_on_recording'] == (source == 'in_sample')
                and m['frames'] == r['frames'] and m['source_fps'] == r['source_fps']
                and digest(r['video']) == m['video_sha256']
                and np.array_equal(source_times(r), ctx.times), f"Invalid source for {r['id']}")
    return dict(status='validated', recordings=len(records), **header)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument('--cache', type=Path, help='Existing cache. Omit to check source files only.')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.folds_dir.exists() or args.fold is not None:
        folds = [load_manifest(f) for f in sorted(args.folds_dir.glob('fold-*.json'))]
        validate_folds(load_manifest(args.manifest), folds)
    run = stage_run(args.fps, args.stage_run)
    if args.cache:
        result = check_cache(args.cache, args)
    elif (run/'status.txt').exists() and 'TRAINING' in (run/'status.txt').read_text() and not (
            run/'prediction_status.json').exists():
        result = dict(status='pending', fps=args.fps, stage_run=str(run),
                      reason='Training has not produced complete Stage exports yet')
    else:
        result = process(run, args.fps, args.manifest, args.splits, args.folds_dir, args.fold,
                         final_test=args.final_test, stage_epoch=args.stage_epoch)
    if args.report:
        write_json(args.report, result)
    print(result)


if __name__ == '__main__':
    main()
