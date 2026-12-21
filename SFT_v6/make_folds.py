"""Prepare grouped training-only manifests for out-of-fold event calibration."""
import argparse
from pathlib import Path
import random

from .joint_data import OUTPUT, load_manifest, summary, validate_manifest
from .prompt_loader import prompt_hash
from .timeline import write_json


def parent_fields(manifest):
    if manifest['all_train'] or 'parent_fold' in manifest:
        raise ValueError('Expected primary manifest or one outer fold')
    if manifest.get('oof'):
        return dict(parent_fold=manifest['fold'], parent_manifest_hash=prompt_hash(manifest))
    return {}


def make_folds(manifest, count):
    validate_manifest(manifest)
    parent = parent_fields(manifest)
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
            all_train=False, oof=True, fold=i+1, folds=count, summary=counts, recordings=rows, **parent)))
    return folds


def validate_folds(primary, folds):
    """Check the complete partition against the original, unmodified recordings."""
    validate_manifest(primary)
    parent = parent_fields(primary)
    train = {r['id']: r for r in primary['recordings'] if r['split'] == 'train'}
    held, numbers = set(), set()
    for fold in folds:
        validate_manifest(fold)
        if not fold.get('oof') or fold['folds'] != len(folds):
            raise ValueError('Incomplete fold set')
        if {k: fold[k] for k in ('parent_fold', 'parent_manifest_hash') if k in fold} != parent:
            raise ValueError('Wrong parent fold or manifest')
        numbers.add(fold['fold'])
        records = {r['id']: dict(r, split='train') for r in fold['recordings']}
        if records != train:
            raise ValueError('A fold contains changed, missing or non-training recordings')
        ids = {r['id'] for r in fold['recordings'] if r['split'] == 'val'}
        if held & ids:
            raise ValueError('Duplicate held-out recordings')
        held.update(ids)
    if numbers != set(range(1, len(folds)+1)) or held != set(train):
        raise ValueError('Incomplete fold coverage')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--out', type=Path, default=OUTPUT/'folds')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new directory: {args.out}')
    try:
        manifest = load_manifest(args.manifest)
        folds = make_folds(manifest, args.count)
        validate_folds(manifest, folds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True)
    for fold in folds:
        path = args.out/f"fold-{fold['fold']}.json"
        write_json(path, fold)
        print(path, {k: v['recordings'] for k, v in fold['summary'].items()})


if __name__ == '__main__':
    main()
