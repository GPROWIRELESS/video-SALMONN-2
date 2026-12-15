"""Check complete tokenized answers and visual grids against the local checkpoint."""
import argparse
from pathlib import Path
import torch
from timeline import OUTPUT, load_manifest, write_json
from timeline_data import VideoInput


def check(data, records, decode):
    report = []
    for row in records:
        _, stats = data.encode(row['video'], row['target'], decode=decode)
        if stats['frames'] != row['frames']:
            raise ValueError(f"Source frame count changed for {row['id']}")
        print(row['id'], stats, flush=True)
        report.append(dict(id=row['id'], split=row['split'], **stats))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--model', default='8B')
    parser.add_argument('--fps', type=float, default=4.0)
    parser.add_argument('--resolution', nargs=2, type=int, default=[256, 192])
    parser.add_argument('--decode', action='store_true', help='Also decode and process every sampled frame')
    parser.add_argument('--output', type=Path, default=OUTPUT/'data_check.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = load_manifest(args.manifest)
    data = VideoInput(args.model, args.fps, args.resolution)
    report = check(data, manifest['recordings'], args.decode)
    write_json(args.output, dict(settings=data.settings(), decoded=args.decode, recordings=report))
