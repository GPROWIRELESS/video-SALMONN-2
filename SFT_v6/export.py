"""Combine P4 predictions with frozen Stage tracks. Never use manifest labels as Stage."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .decode import decode
from .decode_config import DEFAULT, load_config
from .evaluate import check_lock
from .evaluation_io import MANIFEST, load_split, output_directory
from .joint_data import STAGES, export_annotations, interval, parse_pair
from .provenance import decoder_lineage, save_lineage
from .prompt_loader import prompt_hash, save_prompt
from .stage_context import StageContext, digest, require
from .timeline import TRACKS, read_json, write_json


def export_record(raw, decoder, directory, context=None):
    meta = raw.metadata
    require('stage_ablation' not in meta, 'Stage diagnostics cannot be exported')
    rid = meta['recording_id']
    timeline = meta.get('stage_timeline')
    stage = meta.get('stage_metadata')
    if context is not None:
        require(context.metadata['recording_id'] == rid and np.array_equal(context.times, raw.times),
                'Mismatched Stage context')
        require(timeline is None or (timeline == context.timeline and stage == context.metadata),
                'Conflicting Stage predictions')
        evidence = context.prediction_metadata()
        require(all(k not in meta or meta[k] == v for k, v in evidence.items()), 'Conflicting Stage evidence')
        raw = replace(raw, metadata={**meta, **evidence})
        timeline, stage = context.timeline, context.metadata
    require(timeline is not None and stage is not None, 'Stage predictions required')
    details, events, _ = decode(raw, decoder)
    combined = {hand: dict(timeline[hand], events=[interval(c, *row['frame_number'])
                for row in events[hand] for c in row['events']]) for hand in TRACKS}
    paths = {mode: directory/f'stage_vlm_{mode}.json' for mode in STAGES}
    for mode, path in paths.items():
        write_json(path, export_annotations(combined, mode))
    restored = parse_pair({k: read_json(v) for k, v in paths.items()}, meta['frames'])
    require(restored == combined, 'Export changed Stage or Event intervals')
    if raw.refined is not None:
        from .refinement import fused
        write_json(directory/'fused_window_index.json', fused(raw).windows)
    write_json(directory/'event_segments.json', details)
    write_json(directory/'export_metadata.json', dict(recording_id=rid, stage=stage,
               checkpoint=meta['checkpoint'], weights_sha256=meta['weights_sha256'],
               stage_mode=meta['stage_mode'], decoder_hash=prompt_hash(decoder)))


def export(directory, out, manifest=MANIFEST, decoder_path=DEFAULT, split='val', best=None, cache=None):
    require(split in ('val', 'test') and (split != 'test' or best), 'Test export requires --best')
    pairs, info = load_split(directory, manifest, split)
    decoder = load_config(decoder_path)
    info['decoder_lineage'] = decoder_lineage(decoder_path, decoder)
    if best:
        check_lock(best, info, decoder)
    with output_directory(out) as work:
        save_prompt(work/'decoder_config.yaml', decoder)
        save_lineage(work, info['decoder_lineage'])
        for record, raw in pairs:
            rid = record['id']
            ctx = StageContext.load(cache, rid, source='held_out') if cache else None
            if ctx:
                require(ctx.metadata['dataset_split'] == split
                        and ctx.metadata['manifest_sha256'] == info['manifest_sha256']
                        and ctx.metadata['video_sha256'] == digest(record['video']), 'Wrong Stage cache')
            export_record(raw, decoder, work/rid, ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    parser.add_argument('--stage-cache', type=Path)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--best', type=Path)
    args = parser.parse_args()
    export(args.input, args.out, args.manifest, args.decoder, args.split, args.best, args.stage_cache)


if __name__ == '__main__':
    main()
