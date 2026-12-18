"""Replay saved queries on CPU, either for one video or a labeled evaluation."""
import argparse
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

from .decode_config import Decoding, decoder_arguments
from .evaluate import aggregate, save_metrics, score_one, summary
from .joint_data import OUTPUT, load_manifest
from .joint_decode import decode_both, prediction_files, save_both
from .joint_windows import Settings
from .metrics import frame_metrics
from .predict import checkpoint_path, save_inputs
from .temporal_decode import assemble
from .timeline import read_json, write_json

RADII = (.25, .5, .75, 1.)


def resolve_source(source):
    """Accept an epoch, a best pointer, an evaluation or an individual prediction."""
    path = source.resolve()
    if path.name == 'window_answers.json':
        path = path.parent
    if path.is_file():
        path = checkpoint_path(path)
    raw = path/'validation' if (path/'validation').is_dir() else path
    for parent in (raw, raw.parent, raw.parent.parent):
        if (parent/'input_config.json').is_file():
            return raw, read_json(parent/'input_config.json')
    raise ValueError('Replay needs the corresponding input_config.json')


def read_answers(folder, settings, record=None):
    stats = read_json(folder/'generation.json')
    if stats.get('error'):
        raise ValueError(f"{folder}: saved video failed: {stats['error']}")
    if record is not None and (record['frames'] != stats['frames'] or
                               Path(stats['video']).resolve() != Path(record['video']).resolve()):
        raise ValueError(f'Video or frame count mismatch for {folder}')
    for k in ('window_seconds', 'window_step', 'prediction_stride', 'task_mode', 'stage_mode'):
        if k in stats and stats[k] != getattr(settings, k):
            raise ValueError(f'{folder}: inconsistent {k}')
    if 'prompt_sha256' in stats and stats['prompt_sha256'] != settings.metadata()['prompt_sha256']:
        raise ValueError(f'{folder}: inconsistent prompt snapshot')
    rows = read_json(folder/'window_answers.json')
    if not isinstance(rows, list) or len(rows) != stats['query_frames']:
        raise ValueError(f'Incomplete query file in {folder}')
    return rows, stats


def verify_export(folder, target, settings, stats):
    reference = folder/'original' if stats.get('decoder_mode') == 'temporal' else folder
    for key, pred in prediction_files(target, settings).items():
        name = 'events.json' if key == 'events' else f'stage_vlm_{key}.json'
        if read_json(reference/name) != pred:
            raise ValueError(f'Original decoder differs from {reference/name}')


def replay(args):
    raw, config = resolve_source(args.source)
    settings = Settings.from_config(config)
    decoding = Decoding.from_args(args, config)
    single = (raw/'window_answers.json').is_file()
    if single and args.sweep:
        raise ValueError('A sweep requires a labeled evaluation')
    if args.sweep and (not settings.stages or settings.prediction_stride != .25):
        raise ValueError('The four-radius sweep requires Stage queries at 0.25 s')
    split = config.get('split', 'val')
    if args.sweep and split == 'test':
        raise ValueError('Use validation or training data to compare smoothing radii')
    if single:
        records = [None]
    else:
        manifest = load_manifest(args.manifest)
        records = [r for r in manifest['recordings'] if r['split'] == split]
        if not records:
            raise ValueError(f'Empty {split} split')
        if (raw/'metrics.json').is_file():
            recorded = read_json(raw/'metrics.json')['recordings']
            if [r['id'] for r in records] != [r['id'] for r in recorded]:
                raise ValueError('Manifest recording IDs or order differ from the saved evaluation')

    scored = []
    sweep = {radius: [] for radius in RADII} if args.sweep else {}
    for record in records:
        folder = raw if single else raw/record['id']
        rows, stats = read_answers(folder, settings, record)
        predictions = decode_both(rows, stats['frames'], settings, decoding)
        if args.verify_original:
            verify_export(folder, predictions['original'], settings, stats)
        if not single:
            scored.append(score_one(record, predictions, rows, settings))
            for radius, pairs in sweep.items():
                variant = replace(decoding.temporal, stage_radius_seconds=radius)
                pred = assemble(rows, stats['frames'], settings, variant)
                pairs.append((record['target'], pred))

        dest = args.out if single else args.out/record['id']
        dest.mkdir(parents=True)
        copyfile(folder/'window_answers.json', dest/'window_answers.json')
        save_both(dest, predictions, settings, decoding)
        write_json(dest/'generation.json', {**stats, **settings.metadata(), **decoding.metadata()})

    metadata = {**config, **settings.metadata(), **decoding.metadata(),
                'replay_source': str(raw), 'original_verified': args.verify_original}
    save_inputs(args.out, metadata, decoding)
    if single:
        return None
    results = aggregate(records, scored, settings, decoding)
    if sweep:
        rates = [r['source_fps'] for r in records]
        write_json(args.out/'stage_sweep.json', {
            str(radius): summary(frame_metrics(pairs, settings, source_fps=rates))
            for radius, pairs in sweep.items()})
    return save_metrics(results, args.out, decoding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='Epoch, best*.json, evaluation directory or window_answers.json')
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify-original', action='store_true', help='Require equality to the saved raw exports')
    parser.add_argument('--sweep', action='store_true', help='Compare 0.25, 0.5, 0.75, 1.0 s stage radii')
    decoder_arguments(parser)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new output directory: {args.out}')
    try:
        result = replay(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if result:
        print({name: row['selection'] for name, row in result['comparison'].items()})
    print(args.out)


if __name__ == '__main__':
    main()
