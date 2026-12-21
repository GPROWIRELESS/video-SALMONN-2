"""Rank P5 validation reports using a single manifest and decoder."""
import argparse
from pathlib import Path

from .decode_config import load_config
from .evaluation_io import MANIFEST, csv_table, output_directory
from .joint_data import load_manifest
from .prompt_loader import prompt_hash, save_prompt
from .stage_context import require, digest
from .timeline import read_json, write_json


def rank(row):
    return (row['micro_f1'] or 0., row['short_recall'] or 0., -row['fp_per_minute'],
            row['macro_f1'] or 0., -row['epoch'])


def select(reports, out, manifest=MANIFEST):
    expected = sorted(r['id'] for r in load_manifest(manifest)['recordings'] if r['split'] == 'val')
    rows = []
    compare = None
    for folder in reports:
        report = read_json(folder/'metrics.json')
        info = report['provenance']
        require(info['split'] == 'val' and not info['oof'] and info['mode'] in ('fixed', 'oof')
                and info['manifest_sha256'] == digest(manifest) and expected
                and expected == info['recordings'] == sorted(report['per_recording']),
                'Not a complete, eligible validation result')
        source, = info['sources']
        checkpoint = Path(source['checkpoint'])
        decoder = load_config(folder/'decoder_config.yaml')
        key = (info['mode'], prompt_hash(decoder), report['settings'], checkpoint.parent,
               source['config_sha256'], source['prompt_hash'], source.get('stage_input'))
        require(key[1] == report['decoder_hash'] and (compare is None or key == compare),
                'Cannot compare different runs, decoders or evaluation settings')
        compare = key
        require(checkpoint.name.startswith('epoch-') and checkpoint.is_dir(), 'Missing checkpoint')
        epoch = int(checkpoint.name.removeprefix('epoch-'))
        require(not any(r['epoch'] == epoch for r in rows), 'Duplicate epoch')
        micro = report['event_micro']
        rows.append(dict(epoch=epoch, checkpoint=str(checkpoint), report=str(folder.resolve()),
                         micro_f1=micro['f1'], short_recall=report['short']['recall'],
                         fp_per_minute=micro['fp_per_minute'], macro_f1=report['macro_f1']))
    require(rows, 'No candidate reports')
    rows.sort(key=rank, reverse=True)
    chosen = rows[0]
    info = read_json(Path(chosen['report'])/'metrics.json')['provenance']
    best = dict(**chosen, split='val', mode=info['mode'], manifest_sha256=info['manifest_sha256'],
                source=info['sources'][0], decoder_hash=prompt_hash(decoder))
    with output_directory(out) as work:
        csv_table(work/'checkpoint_ranking.csv', rows)
        save_prompt(work/'decoder_config.yaml', decoder)
        write_json(work/'best_event.json', best)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, nargs='+', required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(select(args.reports, args.out, args.manifest)['checkpoint'])


if __name__ == '__main__':
    main()
