"""Prepare grouped training-only manifests for out-of-fold event calibration."""
import argparse
from pathlib import Path
import random

from .joint_data import OUTPUT, load_manifest, summary, validate_manifest
from .timeline import write_json


def make_folds(manifest, count):
    validate_manifest(manifest)
    if manifest.get('oof') or manifest['all_train']:
        raise ValueError('Start from the primary train/val/test manifest')
    train = [r for r in manifest['recordings'] if r['split'] == 'train']
    groups = sorted({r['group'] for r in train})
    if not 2 <= count <= len(groups):
        raise ValueError(f'Expected between 2 and {len(groups)} folds')
    seed = manifest.get('seed', 2025)
    random.Random(seed).shuffle(groups)
    folds = []
    for i in range(count):
        held = set(groups[i::count])
        rows = [dict(r, split='val' if r['group'] in held else 'train') for r in train]
        counts = {s: summary([r for r in rows if r['split'] == s]) for s in ('train', 'val')}
        folds.append(validate_manifest(dict(
            schema_version=manifest['schema_version'], seed=seed, grouping=manifest.get('grouping'),
            all_train=False, oof=True, fold=i+1, folds=count, summary=counts, recordings=rows)))
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--out', type=Path, default=OUTPUT/'folds')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new directory: {args.out}')
    try:
        folds = make_folds(load_manifest(args.manifest), args.count)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True)
    for fold in folds:
        path = args.out/f"fold-{fold['fold']}.json"
        write_json(path, fold)
        print(path, {k: v['recordings'] for k, v in fold['summary'].items()})


if __name__ == '__main__':
    main()
