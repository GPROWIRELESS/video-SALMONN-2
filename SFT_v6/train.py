"""Event SFT. Run from the repository root with python -m SFT_v6.train."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint
from .context_encoder import condition_item
from .event_dataset import EventDataset, open_video
from .event_loss import event_loss
from .event_model import EventModel
from .joint_data import OUTPUT
from .legacy_event import legacy_loss, legacy_weights
from .loss_normalization import EpochNormalization, validate_fractions
from .model_runtime import init_adapter_info, load_backbone, placement, resolve_model
from .preflight import load_contexts, prepare
from .prompt_loader import load_prompt, prompt_hash, save_prompt
from .sampler import SamplingConfig, positive_query_counts
from .stage_context import digest
from .timeline import HERE, read_json, write_json
from .video_processor import VideoProcessor
from .visual_cache import VisualCache, identity
from .windows import WindowConfig


def configuration(path, *, init_adapter=None, base=False, experiment=None, max_updates=None):
    from .experiment_config import resolve
    config = resolve(path, experiment, max_updates)
    if base:
        config.update(initialization='base', init_adapter=None)
    elif init_adapter:
        config.update(initialization='stage', init_adapter=str(init_adapter))
    if config['initialization'] not in ('stage', 'base'):
        raise ValueError('Unknown initialization')
    config['model'] = resolve_model(config['model'])
    if config['initialization'] == 'stage':
        source = Path(config['init_adapter'])
        config['init_adapter'] = init_adapter_info(source, config['model'], config['rank'], config['alpha'])
        config['init_adapter']['selection_pointer'] = source.is_file()
    else:
        config['init_adapter'] = None
    stage = config['stage']
    if (stage['mode'] not in ('none', 'predicted', 'shuffled') or not 0 <= stage['dropout'] <= 1
            or stage['jitter'] < 0 or (stage['mode'] != 'none' and
            (not stage['caches'] or not (stage['text'] or stage['numeric'])))):
        raise ValueError('Stage conditioning requires cache directories and text or numeric features')
    if set(config['visual_context']) != {'temporal', 'historical', 'global'}:
        raise ValueError('Configure local FPS in window.visual_fps. Unknown additional view')
    validate_fractions(config['loss_positive_fraction'])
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


def dataset(config, records, contexts, epoch, times=None):
    sampling = SamplingConfig(**config['sampling'])
    if sampling.hard_negative_fraction and digest(sampling.hard_negative_manifest) != config.get('hard_negative_sha256'):
        raise ValueError('Hard negative file changed during training')
    fixed = config['fixed_windows']
    ds = EventDataset(records, 'grid' if fixed else 'train', WindowConfig(**config['window']),
                      seed=config['seed'], sampling=sampling, epoch=epoch, times_by_id=times,
                      stage_contexts=contexts, legacy=config['legacy'], visual_context=config['visual_context'],
                      localization=config['localization'], refinement=config['refinement'])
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
                      local_radius=stage.get('local_radius', 0.),
                      numeric=stage['mode'] != 'none' and stage['numeric'],
                      independent_handover=config['independent_handover'])


def optimization(model, config, total):
    groups = []
    for name, module in [('lora', model.backbone), ('heads', model.heads), ('context', model.context)]:
        if module is not None:
            groups.append(dict(params=[p for p in module.parameters() if p.requires_grad],
                               lr=config[name+'_lr'], name=name))
    policy = config['training']
    optimizer = torch.optim.AdamW(groups, weight_decay=policy['weight_decay'])
    if policy['scheduler'] == 'constant':
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    return optimizer, scheduler


def sample_indices(count, rank, size, epoch):
    # Rotate the handful of repeated tail samples needed for equal rank lengths.
    padded = math.ceil(count/size)*size
    return [i if i < count else (i-count+epoch) % count for i in range(rank, padded, size)]


def epoch_subset(ds, config, step, epoch, size):
    maximum, accum = config['training']['max_updates'], config['accumulation']
    if maximum is not None and (maximum-step)*size*accum < len(ds):
        # Normalize only over the global samples used in this partial epoch.
        from copy import copy
        ds = copy(ds)
        if ds.legacy and config['sampling'].get('strategy') == 'legacy':
            # V5 groups windows by recording, so truncating the prefix biases the last epoch.
            ds.samples = list(ds.samples)
            random.Random(config['seed']+epoch).shuffle(ds.samples)
        ds.samples = ds.samples[:(maximum-step)*size*accum]
        if ds.counts:
            ds.counts = positive_query_counts(ds.samples, ds.instances)
    return ds


def sampling_report(ds):
    counts = Counter(s.sample_type for s in ds.samples)
    anchors = Counter(ds.instances[s.recording_id][s.instance_id-1].label for s in ds.samples if s.instance_id)
    covered = {(s.recording_id, s.instance_id) for s in ds.samples if s.instance_id}
    return dict(total=len(ds), counts=counts, fine=sum(s.fine for s in ds.samples),
                covered_anchors=len(covered), anchors_by_class=anchors,
                hard_by_class=Counter(s.hard_label for s in ds.samples if s.hard_label),
                fractions={k: n/len(ds) for k, n in counts.items()})


def train_epoch(model, ds, config, optimizer, scheduler, step, epoch, rank=0, size=1, log=None,
                normalization_log=None):
    model.train()
    accum = config['accumulation']
    maximum = config['training']['max_updates']
    if maximum is not None and step >= maximum:
        return step
    ds = epoch_subset(ds, config, step, epoch, size)
    indices = sample_indices(len(ds), rank, size, epoch)
    weights = legacy_weights(ds) if ds.legacy else None
    if not ds.legacy:
        normalization = EpochNormalization.from_dataset(
            ds, independent=config['independent_handover'], fractions=config['loss_positive_fraction'])
        if normalization_log:
            normalization_log(normalization.stats)
        # DDP averages ranks. The mean over optimizer steps must recover the
        # unpadded global objective, including a partially filled final step.
        scale = size * math.ceil(len(indices)/accum)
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
            text, numeric = condition_item(ds, item, config, training=True, rng=random)
            sync = model.no_sync() if size > 1 and i+1 < len(batch) else nullcontext()
            with sync:
                out = model(inputs, readers[rid], identities[rid], text, numeric)
                if ds.legacy:
                    losses = legacy_loss(out, item['targets'], weights, inputs['window']['frame_count'])
                    actual = min(size*len(batch), len(ds)-start*size)
                    factor = size/actual if rank+(start+i)*size < len(ds) else 0.
                else:
                    losses = event_loss(out, item['targets'], inputs['queries'], normalization=normalization,
                                        recording_id=rid, localization=config['localization'],
                                        independent_handover=config['independent_handover'])
                    # Repeated tail indices keep ranks in sync but carry no gradient.
                    factor = scale if rank + (start+i)*size < len(ds) else 0.
                (losses['total']*factor).backward()
                values.append(torch.stack([v.detach() for v in losses.values()])*factor)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        stats = torch.stack(values).sum(0)
        if size > 1:
            dist.all_reduce(stats)
            stats /= size
        if log:
            log(step, dict(zip(losses, stats.tolist()), grad_norm=float(norm), lr=scheduler.get_last_lr()[0]))
    return step


@torch.no_grad()
def fixed_metrics(model, ds, config):
    """Evaluate the fixed training windows without augmentation or interval decoding."""
    from .audit import average_precision
    model.eval()
    rid = ds.samples[0].recording_id
    reader = open_video(ds.videos[rid], config['resolution'])
    video = identity(ds.videos[rid])
    sums = defaultdict(float)
    counts = defaultdict(int)
    queries = []

    def collect(name, values, mask):
        selected = values[mask]
        counts[name] += selected.numel()
        sums[name] += selected.sum().item()

    for item in ds:
        t, x = item['targets'], item['inputs']
        text, values = condition_item(ds, item, config)
        out = model(x, reader, video, text, values)
        probs = out['probabilities']
        inside = torch.as_tensor(t['is_query_inside_event'], device=probs.device)
        collect('positive_probability', probs, inside)
        collect('negative_probability', probs, ~inside)
        queries.extend(zip(probs.flatten().tolist(), inside.flatten().tolist()))
        for key, field, valid in [('seconds_since_start', 'seconds_since_event_start', 'start_distance'),
                                   ('seconds_until_end', 'seconds_until_event_end', 'end_distance')]:
            error = (out[key] - torch.as_tensor(t[field], device=probs.device)).abs()
            collect(valid+'_mae_seconds', error, torch.as_tensor(t['loss_mask'][valid], device=probs.device))
        for key, flag in [('event_continues_before_visual_window_logits', 'event_continues_before_window'),
                          ('event_continues_after_visual_window_logits', 'event_continues_after_window')]:
            label = torch.as_tensor(t[flag], device=probs.device)
            collect('continuation_accuracy', ((out[key] >= 0) == label).float(), inside)
    model.train()
    stats = {key: sums[key]/n for key, n in counts.items() if n}
    # These count hand/class queries on the fixed windows, not decoded intervals.
    stats.update(query_tp=sum(p >= .5 and y for p, y in queries),
                 query_predicted=sum(p >= .5 for p, _ in queries),
                 query_support=counts['positive_probability'])
    if stats['query_support']:
        stats['query_ap'] = average_precision(queries)
    return stats


def run(args, device, rank=0, size=1):
    from torch.utils.tensorboard import SummaryWriter
    config = configuration(args.config, init_adapter=args.init_adapter, base=args.base,
                           experiment=getattr(args, 'experiment', None), max_updates=getattr(args, 'max_updates', None))
    config.update(epochs=args.epochs, world_size=size)
    manifest, records, contexts = prepare(config, args.manifest, args.recording)
    if device.type == 'cuda' and config['model_parallel_gpus'] == 2:
        placement(config, device)  # Fail before creating a run directory for an invalid launch.
    stage = config['stage']
    prompt_path = args.prompt or HERE/'prompts'/('v5_32b' if config['legacy'] else 'v6_32b')/'event.yaml'
    prompt = load_prompt(prompt_path)
    config['prompt_sha256'] = prompt_hash(prompt)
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
    maximum = config['training']['max_updates']
    if last:
        state = read_json(last/'training_state.json')
        if state['epoch'] >= args.epochs or (maximum and state['step'] >= maximum):
            return
    random.seed(config['seed']+rank)
    torch.manual_seed(config['seed']+rank)
    ds = dataset(config, records, contexts, 0)
    steps = math.ceil(len(ds)/(size*config['accumulation']))
    if maximum and maximum > steps*args.epochs:
        raise ValueError('Increase --epochs to reach --max-updates')
    model = build(config, prompt, device, resume=bool(last))
    optimizer, scheduler = optimization(model, config, maximum or steps*args.epochs)
    start, step = checkpoint.restore(last, model, optimizer, scheduler, device, rank, size) if last else (0, 0)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None) if size > 1 else model
    writer = SummaryWriter(str(out/'tensorboard'), purge_step=step+1) if rank == 0 else None

    def log(index, stats):
        if device.type == 'cuda':
            stats['peak_gib'] = torch.cuda.max_memory_allocated(device)/1024**3
            if index == 1 or config['fixed_windows']:
                stats['head_grad_norm'] = torch.stack([p.grad.norm() for p in model.heads.parameters()
                                                       if p.grad is not None]).norm().item()
            if config.get('model_parallel_gpus') == 2:
                for gpu in (0, 1):
                    stats[f'peak_gib_gpu{gpu}'] = torch.cuda.max_memory_allocated(gpu)/1024**3
                    if index == 1 or config['fixed_windows']:
                        grads = [p.grad.norm() for p in model.backbone.parameters()
                                 if p.device.index == gpu and p.grad is not None]
                        stats[f'lora_grad_norm_gpu{gpu}'] = torch.stack(grads).norm().item()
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
            if maximum and step >= maximum:
                break
            if epoch:
                ds = dataset(config, records, contexts, epoch, ds.times)
            if rank == 0:
                actual = epoch_subset(ds, config, step, epoch, size)
                write_json(out/f'sampling-{epoch+1}.json', sampling_report(actual))
            begin = perf_counter()
            step = train_epoch(wrapped, ds, config, optimizer, scheduler, step, epoch, rank, size,
                               log if writer else None,
                               normalization_log=(lambda stats: write_json(
                                   out/f'normalization-{epoch+1}.json', stats)) if rank == 0 else None)
            if rank == 0:
                elapsed = perf_counter() - begin
                write_json(out/f'timing-{epoch+1}.json', dict(training_seconds=elapsed,
                           windows=len(actual), windows_per_second=len(actual)/elapsed))
            diagnose(epoch+1)
            local = checkpoint.rng_state(device, config.get('model_parallel_gpus', 1))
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
    parser.add_argument('--experiment', help='Named recipe in configs/experiments.yaml')
    parser.add_argument('--max-updates', type=int)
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
