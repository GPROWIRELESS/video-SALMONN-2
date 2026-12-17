"""One disposable joint frame update with gradient and adapter reload checks."""
import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from joint_data import OUTPUT, load_manifest
from joint_frames import HEAD_FILE, FrameQueries, make_optimizer, train_window
from joint_windows import (event_training_arguments, settings_from_args, source_spans, targets,
                           training_schedule, window_arguments)
from model_runtime import init_adapter_info, initialize_lora, load_model
from timeline import write_json
from timeline_data import VideoInput


def grad_norm(module):
    grads = [p.grad.detach().float().norm().item() for p in module.parameters() if p.grad is not None]
    norm = sum(x*x for x in grads) ** .5
    if not 0 < norm < float('inf'):
        raise ValueError(f'Missing or invalid gradient in {type(module).__name__}')
    return norm


def smoke(args):
    settings = settings_from_args(args)
    data = VideoInput(args.model, args.fps, args.resolution, prompt=settings.prompt)
    source = init_adapter_info(args.init_adapter, data.model) if args.init_adapter else None
    manifest = load_manifest(args.manifest)
    # Only the event head requires a window with a positive event.
    rows = [r for r in manifest['recordings'] if r['split'] == 'train']
    spans = {r['id']: source_spans(data.open_video(r['video']), r['frames']) for r in rows}
    schedules, _, sampling = training_schedule(rows, spans, settings, random.Random(2025),
                                              args.event_positive_fraction)
    weights = {}
    if settings.stages:
        weights['stage_frame'] = 1.
    if settings.events:
        weights.update(event_ce=1., event_frame=1.,
                       event_positive={k: v['weight'] for k, v in sampling['events'].items()})
    for row in rows:
        reader = data.open_video(row['video'])
        schedule = schedules[row['id']]
        w = next((w for w in schedule if not settings.events or
                  targets(row['target'], w.queries, settings)[2][:, :, len(settings.stages):].any()), None)
        if w:
            break
    else:
        raise ValueError('No suitable training window for all enabled heads')
    queries = FrameQueries(data.tokenizer, settings)
    model = load_model(data.model, training=True, settings=settings)
    if source:
        initialize_lora(model, source)
    optimizer = make_optimizer(model, 2e-5, 1e-3, args.event_frame_lr)
    metrics = train_window(model, optimizer, queries, data, reader, w, row['target'], weights, 1.)
    norms = dict(lora=grad_norm(model.get_base_model()))
    norms.update({key: grad_norm(head) for key, head in model.frame_heads.heads.items()})
    config = {**data.settings(), **settings.metadata()}
    if source:
        config['init_adapter'] = source
    model.eval()
    with TemporaryDirectory() as temp:
        model.save_pretrained(temp)
        torch.save(model.frame_heads.state_dict(), Path(temp)/HEAD_FILE)
        write_json(Path(temp)/'input_config.json', config)
        with torch.no_grad():
            expected = queries.forward(model, data, reader, w)
        del optimizer, model
        torch.cuda.empty_cache()
        restored = load_model(data.model, temp)
        with torch.no_grad():
            actual = queries.forward(restored, data, reader, w)
        for x, y in zip(expected, actual):
            torch.testing.assert_close(x, y)
    return dict(settings=config, sampling=sampling, id=row['id'], query_frames=w.queries, gradient_norms=norms,
                metrics=metrics, reload_verified=True,
                peak_gpu_gib=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--model', default='8B')
    parser.add_argument('--init-adapter', type=Path, help='Initialize LoRA only from an epoch or selection JSON')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--resolution', nargs=2, type=int, default=[256, 192])
    parser.add_argument('--output', type=Path, default=OUTPUT/'smoke.json')
    window_arguments(parser)
    event_training_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2025)
    result = smoke(args)
    write_json(args.output, result)
    print(args.output, result)
