"""Event SFT. Run from the repository root with python -m SFT_v6.train."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint
from .context_encoder import condition
from .event_dataset import EventDataset, open_video
from .event_loss import event_loss
from .event_model import EventModel
from .joint_data import OUTPUT, load_manifest
from .legacy_event import legacy_loss, legacy_weights
from .model_runtime import init_adapter_info, load_backbone, resolve_model
from .prompt_loader import load_prompt, save_prompt
from .sampler import SamplingConfig, positive_query_counts
from .stage_context import StageContext, digest
from .timeline import HERE, read_json, write_json
from .video_processor import VideoProcessor
from .visual_cache import VisualCache, identity
from .windows import WindowConfig


def configuration(path, *, init_adapter=None, base=False):
    config = load_prompt(HERE/'configs/p3_event_32b.yaml')
    overridden = load_prompt(path)
    if set(overridden)-set(config):
        raise ValueError(f'Unknown settings: {set(overridden)-set(config)}')
    for key, value in overridden.items():
        if isinstance(config[key], dict):
            config[key].update(value)
        else:
            config[key] = value
    if base:
        config.update(initialization='base', init_adapter=None)
    elif init_adapter:
        config.update(initialization='stage', init_adapter=str(init_adapter))
    if config['initialization'] not in ('stage', 'base'):
        raise ValueError('Unknown initialization')
    config['model'] = resolve_model(config['model'])
    if config['initialization'] == 'stage':
        config['init_adapter'] = init_adapter_info(config['init_adapter'], config['model'],
                                                   config['rank'], config['alpha'])
    else:
        config['init_adapter'] = None
    stage = config['stage']
    if (stage['mode'] not in ('none', 'predicted', 'shuffled') or not 0 <= stage['dropout'] <= 1
            or stage['jitter'] < 0 or (stage['mode'] != 'none' and
            (not stage['caches'] or not (stage['text'] or stage['numeric'])))):
        raise ValueError('Stage conditioning requires cache directories and text or numeric features')
    if set(config['visual_context']) != {'temporal', 'historical', 'global'}:
        raise ValueError('Configure local FPS in window.visual_fps. Unknown additional view')
    sampling = SamplingConfig(**config['sampling'])
    if sampling.hard_negative_fraction and (config['legacy'] or config['fixed_windows']):
        raise ValueError('Hard negatives require regular Event training')
    if config['legacy'] and (stage['mode'] != 'none' or config['fixed_windows'] or
                             any(v['enabled'] for v in config['visual_context'].values())):
        raise ValueError('Legacy controls use local video, original sampling and no Stage context')
    if config['fixed_windows'] and not 8 <= config['fixed_windows'] <= 16:
        raise ValueError('Choose 8 to 16 fixed windows, or 0 for regular training')
    if config['accumulation'] < 1 or config['clip'] <= 0:
        raise ValueError('Invalid training configuration')
    return config


def load_contexts(records, stage, source='oof'):
    if stage['mode'] == 'none':
        return {}
    contexts = {}
    wanted = {r['id'] for r in records}
    for folder in stage['caches']:
        for rid in wanted.intersection(read_json(Path(folder)/'index.json')):
            if rid in contexts:
                raise ValueError(f'Duplicate Stage context {rid}')
            contexts[rid] = StageContext.load(folder, rid, source=source)
    if set(contexts) != wanted or len({c.metadata['fps'] for c in contexts.values()}) != 1:
        raise ValueError('Missing Stage contexts or inconsistent FPS')
    return contexts


def dataset(config, records, contexts, epoch, times=None):
    sampling = SamplingConfig(**config['sampling'])
    if sampling.hard_negative_fraction and digest(sampling.hard_negative_manifest) != config['hard_negative_sha256']:
        raise ValueError('Hard negative file changed during training')
    fixed = config['fixed_windows']
    ds = EventDataset(records, 'grid' if fixed else 'train', WindowConfig(**config['window']),
                      seed=config['seed'], sampling=sampling, epoch=epoch, times_by_id=times,
                      stage_contexts=contexts, legacy=config['legacy'], visual_context=config['visual_context'])
    if fixed:
        # Select from the complete grid. The training sampler requires coverage of
        # every physical instance, incompatible with a tiny fixed budget.
        groups = defaultdict(list)
        for i, sample in enumerate(ds.samples):
            target = ds[i]['targets']
            active = target['is_query_inside_event']
            visible = target['loss_mask']['temporal_iou']
            groups['short' if visible.any() else 'long' if active.any() else 'negative'].append(sample)
        rng = random.Random(config['seed'])
        for group in groups.values():
            rng.shuffle(group)
        if len(ds) < fixed or not groups['negative'] or not (groups['short'] or groups['long']):
            raise ValueError('Fixed check needs enough windows and both positive and negative examples')
        selected = []
        while len(selected) < fixed:
            for key in ('short', 'negative', 'long', 'negative'):
                if groups[key] and len(selected) < fixed:
                    selected.append(groups[key].pop())
        ds.samples = selected
        ds.counts = positive_query_counts(selected, ds.instances)
    return ds


def build(config, prompt, device, resume=False):
    processor = VideoProcessor(config['model'], config['resolution'], prompt, config['legacy'])
    backbone = load_backbone(config, device, None if resume else config['init_adapter'])
    stage = config['stage']
    return EventModel(backbone, processor, cache=VisualCache(**config['cache']),
                      numeric=stage['mode'] != 'none' and stage['numeric'],
                      independent_handover=config['independent_handover'])


def optimization(model, config, total):
    groups = []
    for name, module in [('lora', model.backbone), ('heads', model.heads), ('context', model.context)]:
        if module is not None:
            groups.append(dict(params=[p for p in module.parameters() if p.requires_grad],
                               lr=config[name+'_lr'], name=name))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    return optimizer, scheduler


def sample_indices(count, rank, size, epoch):
    # Rotate the handful of repeated tail samples needed for equal rank lengths.
    padded = math.ceil(count/size)*size
    return [i if i < count else (i-count+epoch) % count for i in range(rank, padded, size)]


def train_epoch(model, ds, config, optimizer, scheduler, step, epoch, rank=0, size=1, log=None):
    model.train()
    indices = sample_indices(len(ds), rank, size, epoch)
    accum = config['accumulation']
    stage_options = {k: v for k, v in config['stage'].items() if k != 'caches'}
    weights = legacy_weights(ds) if ds.legacy else None
    counts = [c for row in ds.counts.values() for c in row.values() if c > 0]
    scale = sum(counts)/len(counts) if counts else 1.
    readers, identities = {}, {}
    for start in range(0, len(indices), accum):
        batch = indices[start:start+accum]
        optimizer.zero_grad(set_to_none=True)
        values = []
        for i, index in enumerate(batch):
            item = ds[index]
            rid, inputs = item['recording_id'], item['inputs']
            if rid not in readers:
                readers[rid] = open_video(ds.videos[rid], config['resolution'])
                identities[rid] = identity(ds.videos[rid])
            text, numeric = condition(ds.stage_contexts.get(rid), inputs['queries']['timestamps'],
                                      training=True, rng=random, **stage_options)
            sync = model.no_sync() if size > 1 and i+1 < len(batch) else nullcontext()
            with sync:
                out = model(inputs, readers[rid], identities[rid], text, numeric)
                if ds.legacy:
                    losses = legacy_loss(out, item['targets'], weights, inputs['window']['frame_count'])
                else:
                    losses = event_loss(out, item['targets'], inputs['queries'], instance_scale=scale,
                                        independent_handover=config['independent_handover'])
                (losses['total']/len(batch)).backward()
                values.append(torch.stack([v.detach() for v in losses.values()]))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        stats = torch.stack(values).mean(0)
        if size > 1:
            dist.all_reduce(stats)
            stats /= size
        if log:
            log(step, dict(zip(losses, stats.tolist()), grad_norm=float(norm), lr=scheduler.get_last_lr()[0]))
    return step


@torch.no_grad()
def fixed_metrics(model, ds, config):
    """Evaluate the fixed training windows without augmentation or interval decoding."""
    model.eval()
    options = {k: v for k, v in config['stage'].items() if k != 'caches'}
    rid = ds.samples[0].recording_id
    reader = open_video(ds.videos[rid], config['resolution'])
    video = identity(ds.videos[rid])
    sums = defaultdict(float)
    counts = defaultdict(int)

    def collect(name, values, mask):
        selected = values[mask]
        counts[name] += selected.numel()
        sums[name] += selected.sum().item()

    for item in ds:
        t, x = item['targets'], item['inputs']
        text, values = condition(ds.stage_contexts.get(rid), x['queries']['timestamps'], **options)
        out = model(x, reader, video, text, values)
        probs = out['probabilities']
        inside = torch.as_tensor(t['is_query_inside_event'], device=probs.device)
        collect('positive_probability', probs, inside)
        collect('negative_probability', probs, ~inside)
        for key, field, valid in [('seconds_since_start', 'seconds_since_event_start', 'start_distance'),
                                   ('seconds_until_end', 'seconds_until_event_end', 'end_distance')]:
            error = (out[key] - torch.as_tensor(t[field], device=probs.device)).abs()
            collect(valid+'_mae_seconds', error, torch.as_tensor(t['loss_mask'][valid], device=probs.device))
        for key, flag in [('event_continues_before_visual_window_logits', 'event_continues_before_window'),
                          ('event_continues_after_visual_window_logits', 'event_continues_after_window')]:
            label = torch.as_tensor(t[flag], device=probs.device)
            collect('continuation_accuracy', ((out[key] >= 0) == label).float(), inside)
    model.train()
    return {key: sums[key]/n for key, n in counts.items() if n}


def run(args, device, rank=0, size=1):
    from torch.utils.tensorboard import SummaryWriter
    config = configuration(args.config, init_adapter=args.init_adapter, base=args.base)
    config.update(epochs=args.epochs, world_size=size, manifest_sha256=digest(args.manifest))
    manifest = load_manifest(args.manifest)
    if manifest.get('oof'):
        config['training_fold'] = manifest['fold']
    negatives = config['sampling'].get('hard_negative_manifest')
    if negatives:
        if read_json(negatives)['provenance']['manifest_sha256'] != config['manifest_sha256']:
            raise ValueError('Different training manifest for hard negatives')
        config['hard_negative_sha256'] = digest(negatives)
    records = [r for r in manifest['recordings'] if r['split'] == 'train']
    if config['fixed_windows']:
        records = [next(r for r in records if r['id'] == args.recording)] if args.recording else records[:1]
        config['recording'] = records[0]['id']
    elif args.recording:
        raise ValueError('--recording is for fixed-window checks only')
    stage = config['stage']
    contexts = load_contexts(records, stage)
    config['stage_files'] = {rid: ctx.metadata for rid, ctx in contexts.items()}
    prompt_path = args.prompt or HERE/'prompts'/('v5_32b' if config['legacy'] else 'v6_32b')/'event.yaml'
    prompt = load_prompt(prompt_path)
    config['prompt_sha256'] = digest(prompt_path)
    out = args.out
    root = out/'checkpoints'
    last = checkpoint.latest(root) if args.resume else None
    if args.resume:
        if last is None or config != read_json(out/'config.json'):
            raise ValueError('Resume requires a complete checkpoint and identical configuration')
    elif rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/'config.json', config)
        write_json(out/'manifest.json', manifest)
        write_json(out/'stage_reference.json', dict(initialization=config['init_adapter'],
                                                   stage=stage, predictions=config['stage_files']))
        save_prompt(out/'prompt.yaml', prompt)
    if size > 1:
        dist.barrier()
    if last and read_json(last/'training_state.json')['epoch'] >= args.epochs:
        return
    random.seed(config['seed']+rank)
    torch.manual_seed(config['seed']+rank)
    ds = dataset(config, records, contexts, 0)
    steps = math.ceil(len(ds)/(size*config['accumulation']))
    model = build(config, prompt, device, resume=bool(last))
    optimizer, scheduler = optimization(model, config, steps*args.epochs)
    start, step = checkpoint.restore(last, model, optimizer, scheduler, device, rank, size) if last else (0, 0)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None) if size > 1 else model
    writer = SummaryWriter(str(out/'tensorboard'), purge_step=step+1) if rank == 0 else None

    def log(index, stats):
        if device.type == 'cuda':
            stats['peak_gib'] = torch.cuda.max_memory_allocated(device)/1024**3
        stats.update(cache_hits=model.cache.hits, cache_misses=model.cache.misses)
        for key, value in stats.items():
            writer.add_scalar('train/'+key, value, index)
        with (out/'training.log').open('a') as stream:
            stream.write(json.dumps(dict(step=index, epoch=epoch+1, **stats))+'\n')

    def diagnose(index):
        if config['fixed_windows'] and rank == 0:
            stats = fixed_metrics(model, ds, config)
            write_json(out/f'fixed-{index}.json', stats)
            for key, value in stats.items():
                writer.add_scalar('fixed/'+key, value, index)

    try:
        if not start:
            diagnose(0)
        for epoch in range(start, args.epochs):
            if epoch:
                ds = dataset(config, records, contexts, epoch, ds.times)
            if rank == 0 and config['sampling'].get('hard_negative_fraction'):
                counts = Counter(sample.sample_type for sample in ds.samples)
                write_json(out/f'sampling-{epoch+1}.json',
                           dict(total=len(ds), counts=counts,
                                fractions={k: n/len(ds) for k, n in counts.items()}))
            step = train_epoch(wrapped, ds, config, optimizer, scheduler, step, epoch, rank, size,
                               log if writer else None)
            diagnose(epoch+1)
            local = checkpoint.rng_state(device)
            states = [local]*size
            if size > 1:
                dist.all_gather_object(states, local)
            if rank == 0:
                checkpoint.save(root, model, optimizer, scheduler, epoch+1, step, states)
                writer.flush()
            if size > 1:
                dist.barrier()
    finally:
        if writer:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'configs/p3_event_32b.yaml')
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--recording')
    parser.add_argument('--prompt', type=Path)
    parser.add_argument('--resume', action='store_true')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--base', action='store_true')
    source.add_argument('--init-adapter', type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or not torch.cuda.is_available():
        parser.error('Expected positive epochs and an available CUDA device')
    rank, size = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.getenv('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group('nccl')
    try:
        run(args, device, rank, size)
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
