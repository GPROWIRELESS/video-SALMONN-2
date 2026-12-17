"""Train stage, event, or joint classifiers and source frame heads, one window per replica."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime, timedelta
import hashlib
import logging
import math
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from statistics import mean
from time import monotonic

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from evaluate import evaluate, validation_rank
from joint_data import OUTPUT, load_manifest
from joint_frames import HEAD_FILE, WindowModel, make_optimizer, train_record
from joint_windows import (event_training_arguments, settings_from_args, source_spans, training_schedule,
                           window_arguments)
from model_runtime import init_adapter_info, initialize_lora, load_model
from prompt_loader import save_prompt
from tb_metrics import epoch_scalars, lr_scalars, record_scalars, training_writer, write_scalars
from timeline import ROOT, read_json, write_json
from timeline_data import VideoInput
from visual_cache import CacheLimits, FeatureLRU, feature_root


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--link-manifest', action='store_true', help='Reference a shared manifest by symlink')
    parser.add_argument('--stdout-only', action='store_true', help='Let the launcher capture the training log')
    tb = parser.add_mutually_exclusive_group()
    tb.add_argument('--tensorboard-dir', type=Path, help='TensorBoard run directory (default: OUT/tensorboard)')
    tb.add_argument('--no-tensorboard', action='store_true', help='Disable TensorBoard event logging')
    parser.add_argument('--out', type=Path, help='Defaults to joint_sft/pro8b or pro32b with a suffix for single tasks')
    parser.add_argument('--model', default='8B', help='8B, 32B, or a local snapshot')
    parser.add_argument('--fps', type=float, default=10.0)
    parser.add_argument('--resolution', type=int, nargs=2, default=[256, 192])
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--lr-scheduler', choices=['constant', 'plateau'], default='constant',
                        help='plateau halves all learning rates after two validations without improvement')
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--early-stop-patience', type=int, default=0,
                        help='Stop after N validations without a new best selection score (0 disables)')
    parser.add_argument('--joint-timing', action='store_true', help='Compatibility flag, joint frames are the default')
    parser.add_argument('--ddp', action='store_true', help='One full model per GPU via single-node torchrun')
    parser.add_argument('--checkpoint-layers', type=int, help='Checkpoint only the first N decoder layers, 0 disables')
    parser.add_argument('--visual-cache', type=Path, help='Persistent directory for frozen window features')
    parser.add_argument('--ram-cache-gib', type=int, default=0, help='Total LRU capacity across all workers')
    parser.add_argument('--disk-cache-gib', type=int, default=0, help='Shared feature cache cap, zero means unlimited')
    parser.add_argument('--scratch-reserve-gib', type=int, default=0,
                        help='Minimum free space for both Pioneer group quota and scratch filesystem')
    parser.add_argument('--prefetch', action='store_true', help='Prepare one window ahead per GPU on the CPU')
    parser.add_argument('--vision-batch-size', type=int, default=1, help='Independent time slices per vision SDPA call')
    window_arguments(parser)
    event_training_arguments(parser)
    parser.add_argument('--frame-lr', '--timing-lr', type=float, default=1e-3)
    parser.add_argument('--timing-weight', type=float, default=1., help='Shared frame loss multiplier')
    parser.add_argument('--event-ce-weight', type=float, default=1.)
    parser.add_argument('--stage-frame-weight', type=float, default=1.)
    parser.add_argument('--event-frame-weight', type=float, default=1.)
    parser.add_argument('--grad-clip', type=float, default=1., help='Joint gradient norm clipping threshold')
    parser.add_argument('--max-tokens', type=int, default=4096, help='Validation and test generation budget')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--overfit-id', help='Train and generate on just this training recording')
    parser.add_argument('--test-video', type=Path, help='After training, predict the timeline of this video using the best checkpoint')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--resume', action='store_true', help='Continue from the last completed epoch in --out')
    start.add_argument('--init-adapter', type=Path,
                       help='New run from LoRA weights only (epoch directory or best_stage.json)')
    args = parser.parse_args()
    if args.ddp and (int(os.environ.get('WORLD_SIZE', 1)) < 2 or
                     os.environ.get('LOCAL_WORLD_SIZE') != os.environ.get('WORLD_SIZE')):
        parser.error('--ddp requires single-node torchrun with at least two processes')
    if args.ddp and args.test_video:
        parser.error('Use predict_timeline.py after distributed training for --test-video')
    if args.out is None:
        name = 'pro32b' if args.model == '32B' else 'pro8b'
        args.out = OUTPUT / (name if args.task_mode == 'joint' else f'{name}_{args.task_mode}')
    options = [args.timing_weight, args.grad_clip]
    if args.task_mode != 'event':
        options.extend([args.frame_lr, args.stage_frame_weight])
    if args.task_mode != 'stage':
        if not 0 <= args.event_positive_fraction < 1:
            parser.error('--event-positive-fraction must be in [0, 1)')
        options.extend([args.event_frame_lr, args.event_ce_weight, args.event_frame_weight])
    if not all(math.isfinite(v) and v > 0 for v in options):
        parser.error('Active training settings must be finite and positive')
    if args.test_video is not None and not args.test_video.is_file():
        parser.error(f'Test video does not exist: {args.test_video}')
    if min(args.ram_cache_gib, args.disk_cache_gib, args.scratch_reserve_gib) < 0:
        parser.error('Cache capacities must be nonnegative')
    if (args.ram_cache_gib or args.disk_cache_gib or args.scratch_reserve_gib) and not args.visual_cache:
        parser.error('Cache limits require --visual-cache')
    if args.vision_batch_size < 1:
        parser.error('--vision-batch-size must be positive')
    if args.early_stop_patience < 0:
        parser.error('--early-stop-patience must be nonnegative')
    if min(args.epochs, args.rank, args.alpha, args.max_tokens) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Epochs, LoRA parameters, output budget and learning rate must be positive')
    return args


def main():
    args = arguments()
    log_dir = OUTPUT / 'logs'
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    prefix = f'train-{args.out.resolve().name}-{stamp}-'
    log = nullcontext()
    if not args.stdout_only:
        log_dir.mkdir(parents=True, exist_ok=True)
        log = NamedTemporaryFile(mode='w', encoding='utf-8', dir=log_dir, prefix=prefix,
                                 suffix='.log', delete=False)
    with log as stream:
        logger = logging.Logger('sft.train', level=logging.INFO)
        for dest in ([sys.stdout, stream] if stream else [sys.stdout]):
            handler = logging.StreamHandler(dest)
            handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            logger.addHandler(handler)
        if stream:
            logger.info('Training log: %s', stream.name)
        logger.info('Run directory: %s | manifest: %s | model: %s | epochs: %d | resume: %s',
                    args.out.resolve(), args.manifest.resolve(), args.model, args.epochs, args.resume)
        try:
            if args.ddp:
                device = int(os.environ['LOCAL_RANK'])
                torch.cuda.set_device(device)
                dist.init_process_group('nccl', device_id=torch.device('cuda', device),
                                        timeout=timedelta(hours=2))
                if dist.get_rank():
                    logger.disabled = True
            try:
                train(args, logger)
            finally:
                if args.ddp and dist.is_initialized():
                    dist.destroy_process_group()
        except (Exception, KeyboardInterrupt):
            logger.exception('Training stopped')
            raise
        logger.info('Training complete: %s', args.out.resolve())
        if args.test_video is None:
            return
        adapter = read_json(args.out/'best.json')['checkpoint']
        prediction = Path(stream.name).with_suffix('.prediction') if stream else args.out/f'{stamp}.prediction'
        logger.info('Testing %s with %s; prediction file: %s', args.test_video, adapter, prediction)
    # Release the training process and its CUDA allocations before loading the adapter for inference.
    os.execv(sys.executable, [sys.executable, '-u', str(ROOT/'SFT/predict_timeline.py'),
                             '--adapter', adapter, '--video', str(args.test_video),
                             '--output', str(prediction), '--max-tokens', str(args.max_tokens)])


def train(args, logger):
    with ExitStack() as resources:
        _train(args, logger, resources)


def _train(args, logger, resources):
    torch.set_num_threads(4)
    rank = dist.get_rank() if args.ddp else 0
    torch.manual_seed(args.seed)
    manifest = load_manifest(args.manifest)
    run = args.out
    previous = read_json(run/'config.json') if args.resume else None
    settings = settings_from_args(args, previous) if rank == 0 else None
    if args.ddp:
        # Read the YAML only once, even if it is edited while workers are starting.
        shared = [settings]
        dist.broadcast_object_list(shared, src=0)
        settings = shared[0]
    data = VideoInput(args.model, args.fps, args.resolution, prompt=settings.prompt)
    train_rows = [r for r in manifest['recordings'] if r['split'] == 'train']
    val_rows = [r for r in manifest['recordings'] if r['split'] == 'val']
    if args.overfit_id:
        train_rows = [r for r in train_rows if r['id'] == args.overfit_id]
        val_rows = train_rows
    if not train_rows:
        raise ValueError('Need training examples; --overfit-id must name a training recording')
    if (args.early_stop_patience or args.lr_scheduler == 'plateau') and (not val_rows or args.overfit_id):
        raise ValueError('Early stopping and plateau scheduling require a held-out validation split')
    logger.info('%d training recordings, %d validation recordings | fps=%g resolution=%s '
                'lr=%g rank=%d alpha=%d', len(train_rows), len(val_rows), args.fps,
                args.resolution, args.lr, args.rank, args.alpha)
    weights = {}
    inputs_config = dict(**data.settings(), **settings.metadata())
    if args.vision_batch_size != 1:
        inputs_config['vision_batch_size'] = args.vision_batch_size
    if settings.stages:
        weights['stage_frame'] = args.timing_weight * args.stage_frame_weight
    if settings.events:
        weights.update(event_ce=args.event_ce_weight, event_frame=args.timing_weight * args.event_frame_weight)
        inputs_config.update(event_ce='weighted_ny', event_weight_rule='min(10,sqrt(negative/positive))',
                             event_frame_lr=args.event_frame_lr, event_positive_fraction=args.event_positive_fraction)
    inputs_config['loss_weights'] = weights
    logger.info('Task mode %s | tracks %s | weights %s', settings.task_mode, settings.tasks, weights)
    config = dict(**inputs_config, grad_clip=args.grad_clip,
                  rank=args.rank, alpha=args.alpha, lr=args.lr, seed=args.seed,
                  max_tokens=args.max_tokens, overfit_id=args.overfit_id,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  gpu_count=torch.cuda.device_count())
    if args.ddp:
        config['ddp_world_size'] = dist.get_world_size()
    if args.checkpoint_layers is not None:
        config['checkpoint_layers'] = args.checkpoint_layers
    if args.visual_cache:
        config['visual_cache'] = 'persistent_windows_v1'
    if settings.stages:
        config['frame_lr'] = args.frame_lr
    if args.lr_scheduler == 'plateau':
        config['lr_scheduler'] = dict(mode='max', factor=.5, patience=1, threshold=0., threshold_mode='abs')
    logger.info('Prompt SHA-256: %s', config['prompt_sha256'])
    if args.resume:
        previous.setdefault('task_mode', 'joint')
        if 'prompt_config' not in previous:
            # settings_from_args has restored the historical prompt from this run.
            previous.pop('spike_question', None)
            previous['prompt_config'] = config['prompt_config']
            previous['prompt_sha256'] = config['prompt_sha256']
        migrate_cache = previous.get('visual_cache') == 'repeated_windows' and args.visual_cache is not None
        if migrate_cache:
            # A legacy interrupted run with no checkpoint can start using batched attention.
            previous['visual_cache'] = config['visual_cache']
            if not any(run.glob('epoch-*/state.pt')) and args.vision_batch_size != 1:
                previous['vision_batch_size'] = args.vision_batch_size
        if 'init_adapter' in previous:
            config['init_adapter'] = previous['init_adapter']
        if previous != config:
            raise ValueError('Resume requires the original training and input settings')
        if migrate_cache and rank == 0:
            write_json(run/'config.json', config)
    else:
        if args.init_adapter:
            config['init_adapter'] = init_adapter_info(args.init_adapter, data.model, args.rank, args.alpha)
        if rank == 0:
            run.mkdir(parents=True, exist_ok=False)
            experiment = run.parent if run.name == 'checkpoints' else run
            save_prompt(experiment/'prompt.yaml', settings.prompt_config)
            write_json(run/'config.json', config)
            if args.link_manifest:
                (run/'manifest.json').symlink_to(args.manifest.resolve())
            else:
                write_json(run/'manifest.json', manifest)
    if args.ddp:
        dist.barrier()
    if 'init_adapter' in config:
        inputs_config['init_adapter'] = config['init_adapter']
    checkpoints = sorted(run.glob('epoch-[0-9]*'), key=lambda p: int(p.name.split('-')[1]))
    last = checkpoints[-1] if checkpoints else None
    completed = int(last.name.split('-')[1]) if last else 0
    if last:
        # Reconstruct patience from published epochs, including runs predating early stopping.
        if finish_if_due(args, checkpoints, bool(val_rows), logger):
            return
        logger.info('Restoring checkpoint: %s', last)
    model = load_model(data.model, last, training=True, rank=args.rank, alpha=args.alpha,
                       settings=settings, replica_device=rank if args.ddp else None,
                       checkpoint_layers=args.checkpoint_layers)
    # An interruption before epoch 1 leaves only the pinned source in config.json.
    if not last and 'init_adapter' in config:
        logger.info('Initializing LoRA only, with fresh heads and optimizer: %s', config['init_adapter'])
        initialize_lora(model, config['init_adapter'])
    model.get_base_model().model.visual.frame_batch_size = args.vision_batch_size
    cache_dir = feature_root(args.visual_cache, data, args.vision_batch_size) if args.visual_cache else None
    workers = dist.get_world_size() if args.ddp else 1
    limits = CacheLimits(args.ram_cache_gib * 2**30 // workers, args.disk_cache_gib * 2**30,
                         scratch_reserve=args.scratch_reserve_gib * 2**30)
    logger.info('Persistent feature directory %s | CPU prefetch %s | RAM cache %.2f GiB per worker | disk cap %s GiB',
                cache_dir, args.prefetch, limits.ram_bytes / 2**30, args.disk_cache_gib or 'unlimited')
    if limits.scratch_reserve:
        logger.info('Keeping %d GiB free on scratch and within the group quota', args.scratch_reserve_gib)
    validation_limits = limits
    if settings.task_mode == 'stage' and val_rows and limits.ram_bytes:
        # Stage training has no oversampling. Keep validation windows on the
        # same worker across epochs instead of allocating an LRU per recording.
        validation_limits = replace(limits, ram_bytes=0, retained=FeatureLRU(limits.ram_bytes))
        limits = replace(limits, ram_bytes=0)
        logger.info('Reserving the stage RAM cache for repeated validation passes')
    replica = None
    if args.ddp:
        replica = DistributedDataParallel(WindowModel(model), device_ids=[rank], broadcast_buffers=False)
        torch.cuda.manual_seed(args.seed + rank)
        logger.info('DDP ready | world size %d | checkpoint layers %s | visual cache %s',
                    dist.get_world_size(), args.checkpoint_layers, args.visual_cache)
    optimizer = make_optimizer(model, args.lr, args.frame_lr, args.event_frame_lr)
    scheduler = None
    if args.lr_scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **config['lr_scheduler'])
    spans = {r['id']: source_spans(data.open_video(r['video']), r['frames']) for r in train_rows}
    if last:
        state = torch.load(last/'state.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(state['lr_scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        if args.ddp:
            torch.cuda.set_rng_state(state['gpu_rng'][rank])
        else:
            torch.cuda.set_rng_state_all(state['gpu_rng'])
        del state
    update = read_json(last/'steps.json')[-1]['step'] if last else 0
    writer = None
    if rank == 0 and not args.no_tensorboard:
        logdir = args.tensorboard_dir or run/'tensorboard'
        writer = resources.enter_context(training_writer(logdir, update, args.resume, logger))
    for epoch in range(completed+1, args.epochs+1):
        started = monotonic()
        rates = [group['lr'] for group in optimizer.param_groups]
        logger.info('Epoch %d learning rates %s', epoch, rates)
        if writer:
            write_scalars(writer, update + 1, lr_scalars(rates, settings.task_mode))
        model.train()
        model.get_base_model().model.visual.eval()
        order = train_rows.copy()
        rng = random.Random(args.seed + epoch)
        rng.shuffle(order)
        schedules, supplements, sampling = training_schedule(order, spans, settings, rng, args.event_positive_fraction)
        epoch_weights = weights.copy()
        epoch_config = inputs_config.copy()
        if settings.events:
            positive = {k: v['weight'] for k, v in sampling['events'].items()}
            epoch_weights['event_positive'] = positive
            epoch_config['event_positive_weights'] = positive
        logger.info('Epoch %d sampling %s', epoch, sampling)
        steps = []
        for row in order:
            metrics = train_record(model, optimizer, data, row, schedules[row['id']],
                                   supplements=supplements[row['id']], weights=epoch_weights, grad_clip=args.grad_clip,
                                   replica=replica, cache_dir=cache_dir, prefetch=args.prefetch, limits=limits,
                                   logger=logger if args.ddp else None, writer=writer, start_step=update)
            update += metrics['optimizer_steps']
            steps.append(dict(id=row['id'], step=update, frames=row['frames'], **metrics))
            if writer:
                write_scalars(writer, update, record_scalars(metrics))
            logger.info("Epoch %d, update %d, %s: %s", epoch, update, row['id'], metrics)
        train_seconds = monotonic() - started
        logger.info('Epoch %d training %.1f min | %.3f windows/s | %d cache hits', epoch,
                    train_seconds / 60, sampling['total_windows'] / train_seconds,
                    sum(step.get('cache_hits', 0) for step in steps))
        if args.ddp:
            gpu_rng = [None] * dist.get_world_size()
            dist.all_gather_object(gpu_rng, torch.cuda.get_rng_state())
        # Rank zero owns the temporary checkpoint. All replicas validate in it
        # before its atomic rename makes the epoch visible for resume.
        with TemporaryDirectory(prefix='.epoch-', dir=run) if rank == 0 else nullcontext() as tmp:
            if rank == 0:
                directory = Path(tmp)/'checkpoint'
                model.save_pretrained(directory)
                torch.save(model.frame_heads.state_dict(), directory/HEAD_FILE)
                write_json(directory/'input_config.json', epoch_config)
                write_json(directory/'sampling.json', sampling)
                write_json(directory/'steps.json', steps)
            validation_seconds = 0.
            scores = None
            if val_rows:
                logger.info('Epoch %d training complete, validating %d recordings on %d replicas',
                            epoch, len(val_rows), dist.get_world_size() if args.ddp else 1)
                validation_started = monotonic()
                scores = evaluate(model, data, val_rows, directory/'validation' if rank == 0 else None,
                                  args.max_tokens, distributed=args.ddp, cache_dir=cache_dir,
                                  prefetch=args.prefetch, limits=validation_limits)
                validation_seconds = monotonic() - validation_started
                logger.info('Validation took %.1f min', validation_seconds / 60)
                if validation_limits.retained is not None:
                    logger.info('Validation RAM cache on rank 0: %.2f GiB', validation_limits.retained.used / 2**30)
                if scheduler is not None:
                    step_plateau(scheduler, scores, args.ddp)
            if rank == 0:
                state = dict(optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                             gpu_rng=gpu_rng if args.ddp else torch.cuda.get_rng_state_all())
                if scheduler is not None:
                    state['lr_scheduler'] = scheduler.state_dict()
                    if rates != scheduler.get_last_lr():
                        logger.info('Validation plateau, next learning rates %s', scheduler.get_last_lr())
                torch.save(state, directory/'state.pt')
                del state
                timing = dict(
                    learning_rates=rates, next_learning_rates=[g['lr'] for g in optimizer.param_groups],
                    training_seconds=train_seconds, validation_seconds=validation_seconds,
                    epoch_seconds=monotonic() - started, windows=sampling['total_windows'],
                    windows_per_second=sampling['total_windows']/train_seconds,
                    ram_cache_gib=args.ram_cache_gib, disk_cache_gib=args.disk_cache_gib,
                    scratch_reserve_gib=args.scratch_reserve_gib,
                    ram_hits=sum(x.get('ram_hits', 0) for x in steps),
                    disk_hits=sum(x.get('disk_hits', 0) for x in steps))
                write_json(directory/'timing.json', timing)
                checkpoint = run/f'epoch-{epoch}'
                directory.rename(checkpoint)
                checkpoints.append(checkpoint)
                logger.info('Saved %s', checkpoint)
                if writer:
                    write_scalars(writer, update, epoch_scalars(epoch, steps, timing, scores))
                    writer.flush()
                if val_rows:
                    f1 = {k: v['f1'] for k, v in scores['stages'].items()}
                    if settings.events:
                        f1['events'] = scores['event_micro']['f1']
                    logger.info('Validation F1 %s | selection %s', f1, scores['selection'])
        finished = finish_if_due(args, checkpoints, bool(val_rows), logger)
        logger.info('Epoch %d including validation and checkpointing took %.1f min',
                    epoch, (monotonic() - started) / 60)
        if finished:
            break


def step_plateau(scheduler, scores, distributed):
    """Use the same global validation ranking on every replica before saving state."""
    metric = [None]
    if not distributed or dist.get_rank() == 0:
        # F1 lies in [0, 1]. Fewer invalid recordings always outrank any F1 gain.
        validity, f1 = validation_rank(scores)
        metric[0] = 2 * validity + f1
    if distributed:
        dist.broadcast_object_list(metric, src=0)
    scheduler.step(metric[0])


def finish_if_due(args, checkpoints, validation, logger):
    """Publish best and final pointers on rank zero, then stop or continue together."""
    finished = [False]
    if not args.ddp or dist.get_rank() == 0:
        last = checkpoints[-1]
        completed = int(last.name.split('-')[1])
        at_limit = completed >= args.epochs
        patience = args.early_stop_patience
        if validation or at_limit:
            best = save_best(args.out, checkpoints, validation)
            stale = len(checkpoints) - 1 - checkpoints.index(best) if validation else 0
            if patience:
                logger.info('Best validation checkpoint %s | %d/%d epochs without improvement',
                            best.name, stale, patience)
            if at_limit or (patience and stale >= patience):
                reason = 'max_epochs' if at_limit else 'early_stopping'
                write_json(args.out/'final.json', dict(
                    checkpoint=str(last.resolve()), best_checkpoint=str(best.resolve()),
                    completed_epochs=completed, requested_epochs=args.epochs, stop_reason=reason,
                    early_stop_patience=patience, epochs_without_improvement=stale))
                logger.info('Finished at epoch %d (%s) | best checkpoint %s', completed, reason, best)
                finished[0] = True
    if args.ddp:
        dist.broadcast_object_list(finished, src=0)
    return finished[0]


def save_best(run, checkpoints, validation):
    if validation:
        results = {p: read_json(p/'validation/metrics.json') for p in checkpoints}
        # Chronological order keeps the earlier checkpoint on a tie.
        overall = max(checkpoints, key=lambda p: validation_rank(results[p]))
        for criterion, name in [('score', 'best'), ('stage', 'best_stage'), ('event', 'best_event')]:
            if criterion not in results[checkpoints[0]]['selection']:
                continue
            best = overall if criterion == 'score' else max(
                checkpoints, key=lambda p: validation_rank(results[p], criterion))
            write_json(run/f'{name}.json', dict(checkpoint=str(best.resolve()), criterion=criterion,
                                                selection=results[best]['selection']))
        return overall
    best = min(checkpoints, key=lambda p: mean(s['loss'] for s in read_json(p/'steps.json')))
    write_json(run/'best.json', dict(checkpoint=str(best.resolve()), criterion='lowest mean training loss'))
    return best


if __name__ == '__main__':
    main()
