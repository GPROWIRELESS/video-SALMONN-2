"""Train joint stage and event classifiers and source frame heads, one update per window."""
import argparse
from datetime import datetime
import hashlib
import logging
import math
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from statistics import mean

import torch

from evaluate import evaluate, validation_rank
from joint_data import OUTPUT, load_manifest
from joint_frames import HEAD_FILE, make_optimizer, train_record
from joint_windows import (event_training_arguments, settings_from_args, source_spans, training_schedule,
                           window_arguments)
from model_runtime import load_model
from timeline import ROOT, read_json, write_json
from timeline_data import VideoInput


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, help='Defaults to joint_sft/pro8b or joint_sft/pro32b')
    parser.add_argument('--model', default='8B', help='8B, 32B, or a local snapshot')
    parser.add_argument('--fps', type=float, default=10.0)
    parser.add_argument('--resolution', type=int, nargs=2, default=[256, 192])
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--joint-timing', action='store_true', help='Compatibility flag, joint frames are the default')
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
    parser.add_argument('--resume', action='store_true', help='Continue from the last completed epoch in --out')
    args = parser.parse_args()
    if args.out is None:
        args.out = OUTPUT / ('pro32b' if args.model == '32B' else 'pro8b')
    if not 0 <= args.event_positive_fraction < 1:
        parser.error('--event-positive-fraction must be in [0, 1)')
    joint_options = (args.frame_lr, args.event_frame_lr, args.timing_weight, args.grad_clip, args.event_ce_weight,
                     args.stage_frame_weight, args.event_frame_weight)
    if not all(math.isfinite(v) and v > 0 for v in joint_options):
        parser.error('Joint training settings must be finite and positive')
    if args.test_video is not None and not args.test_video.is_file():
        parser.error(f'Test video does not exist: {args.test_video}')
    if min(args.epochs, args.rank, args.alpha, args.max_tokens) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Epochs, LoRA parameters, output budget and learning rate must be positive')
    return args


def main():
    args = arguments()
    log_dir = OUTPUT / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    prefix = f'train-{args.out.resolve().name}-{stamp}-'
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=log_dir, prefix=prefix,
                            suffix='.log', delete=False) as stream:
        logger = logging.Logger('sft.train', level=logging.INFO)
        for dest in (sys.stdout, stream):
            handler = logging.StreamHandler(dest)
            handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            logger.addHandler(handler)
        logger.info('Training log: %s', stream.name)
        logger.info('Run directory: %s | manifest: %s | model: %s | epochs: %d | resume: %s',
                    args.out.resolve(), args.manifest.resolve(), args.model, args.epochs, args.resume)
        try:
            train(args, logger)
        except (Exception, KeyboardInterrupt):
            logger.exception('Training stopped')
            raise
        logger.info('Training complete: %s', args.out.resolve())
        if args.test_video is None:
            return
        adapter = read_json(args.out/'best.json')['checkpoint']
        prediction = Path(stream.name).with_suffix('.prediction')
        logger.info('Testing %s with %s; prediction file: %s', args.test_video, adapter, prediction)
    # Release the training process and its CUDA allocations before loading the adapter for inference.
    os.execv(sys.executable, [sys.executable, '-u', str(ROOT/'SFT/predict_timeline.py'),
                             '--adapter', adapter, '--video', str(args.test_video),
                             '--output', str(prediction), '--max-tokens', str(args.max_tokens)])


def train(args, logger):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    manifest = load_manifest(args.manifest)
    settings = settings_from_args(args)
    data = VideoInput(args.model, args.fps, args.resolution, prompt=settings.prompt)
    train_rows = [r for r in manifest['recordings'] if r['split'] == 'train']
    val_rows = [r for r in manifest['recordings'] if r['split'] == 'val']
    if args.overfit_id:
        train_rows = [r for r in train_rows if r['id'] == args.overfit_id]
        val_rows = train_rows
    if not train_rows:
        raise ValueError('Need training examples; --overfit-id must name a training recording')
    logger.info('%d training recordings, %d validation recordings | fps=%g resolution=%s '
                'lr=%g rank=%d alpha=%d', len(train_rows), len(val_rows), args.fps,
                args.resolution, args.lr, args.rank, args.alpha)
    weights = dict(event_ce=args.event_ce_weight, stage_frame=args.timing_weight * args.stage_frame_weight,
                   event_frame=args.timing_weight * args.event_frame_weight)
    inputs_config = dict(**data.settings(), **settings.metadata(), loss_weights=weights,
                         event_ce='weighted_ny', event_weight_rule='min(10,sqrt(negative/positive))',
                         event_frame_lr=args.event_frame_lr, event_positive_fraction=args.event_positive_fraction)
    logger.info('Joint frames %s | weights %s', settings, weights)
    config = dict(**inputs_config, frame_lr=args.frame_lr, grad_clip=args.grad_clip,
                  rank=args.rank, alpha=args.alpha, lr=args.lr, seed=args.seed,
                  max_tokens=args.max_tokens, overfit_id=args.overfit_id,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  gpu_count=torch.cuda.device_count())
    run = args.out
    if args.resume:
        previous = read_json(run/'config.json')
        if previous != config:
            raise ValueError('Resume requires the original training and input settings')
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run/'config.json', config)
        write_json(run/'manifest.json', manifest)
    checkpoints = sorted(run.glob('epoch-[0-9]*'), key=lambda p: int(p.name.split('-')[1]))
    last = checkpoints[-1] if checkpoints else None
    completed = int(last.name.split('-')[1]) if last else 0
    if last:
        logger.info('Restoring checkpoint: %s', last)
    model = load_model(data.model, last, training=True, rank=args.rank, alpha=args.alpha,
                       settings=settings)
    optimizer = make_optimizer(model, args.lr, args.frame_lr, args.event_frame_lr)
    spans = {r['id']: source_spans(data.open_video(r['video']), r['frames']) for r in train_rows}
    if last:
        state = torch.load(last/'state.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state_all(state['gpu_rng'])
        del state
    update = read_json(last/'steps.json')[-1]['step'] if last else 0
    for epoch in range(completed+1, args.epochs+1):
        model.train()
        model.get_base_model().model.visual.eval()
        order = train_rows.copy()
        rng = random.Random(args.seed + epoch)
        rng.shuffle(order)
        schedules, supplements, sampling = training_schedule(order, spans, settings, rng, args.event_positive_fraction)
        positive = {k: v['weight'] for k, v in sampling['events'].items()}
        epoch_weights = dict(**weights, event_positive=positive)
        logger.info('Epoch %d sampling %s', epoch, sampling)
        steps = []
        for row in order:
            metrics = train_record(model, optimizer, data, row, schedules[row['id']],
                                   supplements=supplements[row['id']], weights=epoch_weights, grad_clip=args.grad_clip)
            update += metrics['optimizer_steps']
            steps.append(dict(id=row['id'], step=update, frames=row['frames'], **metrics))
            logger.info("Epoch %d, update %d, %s: %s", epoch, update, row['id'], metrics)
        # Publish the checkpoint only when its optimizer state and evaluation are complete.
        with TemporaryDirectory(prefix='.epoch-', dir=run) as tmp:
            directory = Path(tmp)/'checkpoint'
            model.save_pretrained(directory)
            torch.save(model.frame_heads.state_dict(), directory/HEAD_FILE)
            write_json(directory/'input_config.json', dict(**inputs_config, event_positive_weights=positive))
            write_json(directory/'sampling.json', sampling)
            write_json(directory/'steps.json', steps)
            if val_rows:
                scores = evaluate(model, data, val_rows, directory/'validation', args.max_tokens)
            torch.save(dict(optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                            gpu_rng=torch.cuda.get_rng_state_all()), directory/'state.pt')
            checkpoint = run/f'epoch-{epoch}'
            directory.rename(checkpoint)
        checkpoints.append(checkpoint)
        logger.info('Saved %s', checkpoint)
        if val_rows:
            logger.info('Validation %s | selection %s', {k: v['f1'] for k, v in scores['stages'].items()},
                        scores['selection'])
            save_best(run, checkpoints, validation=True)
    if checkpoints:
        write_json(run/'final.json', {'checkpoint': str(checkpoints[-1].resolve())})
        save_best(run, checkpoints, validation=bool(val_rows))


def save_best(run, checkpoints, validation):
    if validation:
        results = {p: read_json(p/'validation/metrics.json') for p in checkpoints}
        for criterion, name in [('score', 'best'), ('stage', 'best_stage'), ('event', 'best_event')]:
            best = max(checkpoints, key=lambda p: validation_rank(results[p], criterion))
            write_json(run/f'{name}.json', dict(checkpoint=str(best.resolve()), criterion=criterion,
                                                selection=results[best]['selection']))
    else:
        best = min(checkpoints, key=lambda p: mean(s['loss'] for s in read_json(p/'steps.json')))
        write_json(run/'best.json', dict(checkpoint=str(best.resolve()), criterion='lowest mean training loss'))


if __name__ == '__main__':
    main()
