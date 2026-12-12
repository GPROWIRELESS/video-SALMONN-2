"""Disposable forward/backward/optimizer step on the longest complete sequence."""
import argparse
from pathlib import Path
import torch

from model_runtime import load_model, train_step
from timeline import OUTPUT, read_json, write_json
from timeline_data import VideoInput


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--model', default='8B')
    parser.add_argument('--fps', type=float, default=4.0)
    parser.add_argument('--resolution', nargs=2, type=int, default=[256, 192])
    parser.add_argument('--output', type=Path, default=OUTPUT/'smoke.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2025)
    manifest = read_json(args.manifest)
    data = VideoInput(args.model, args.fps, args.resolution,
                      include_unknown=manifest.get('include_unknown', False))
    records = manifest['recordings']
    def length(row):
        return data.encode(row['video'], row['target'], decode=False)[1]['total_tokens']
    row = max(records, key=length)
    print('Decoding', row['id'], flush=True)
    inputs, stats = data.encode(row['video'], row['target'])
    print('Loading model for', stats, flush=True)
    model = load_model(args.model, training=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    metrics = train_step(model, optimizer, inputs)
    write_json(args.output, dict(id=row['id'], settings=data.settings(), **stats, **metrics))
    print(metrics, flush=True)
