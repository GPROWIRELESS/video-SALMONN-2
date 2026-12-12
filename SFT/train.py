"""Train a language LoRA on complete two-hand timelines, one recording per step."""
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
from joint_timing import HEAD_FILE, PROMPT, WINDOW_SECONDS, train_record
from model_runtime import load_model, train_step
from timeline import OUTPUT, ROOT, read_json, write_json
from timeline_data import VideoInput


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path, default=OUTPUT/'pro8b')
    parser.add_argument('--model', default='8B', help='8B, 32B, or a local snapshot')
    parser.add_argument('--fps', type=float, default=4.0)
    parser.add_argument('--resolution', type=int, nargs=2, default=[256, 192])
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--joint-timing', action='store_true',
                        help='Jointly train language LoRA and numeric stage boundaries on video windows')
    parser.add_argument('--window-seconds', type=float, default=WINDOW_SECONDS,
                        help='Joint training window duration (default %(default)s seconds)')
    parser.add_argument('--timing-lr', type=float, default=1e-3, help='Joint timing head learning rate')
    parser.add_argument('--timing-weight', type=float, default=1., help='Joint numeric timing loss weight')
    parser.add_argument('--grad-clip', type=float, default=1., help='Joint gradient norm clipping threshold')
    parser.add_argument('--max-tokens', type=int, default=4096, help='Validation and test generation budget')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--overfit-id', help='Train and generate on just this training recording')
    parser.add_argument('--test-video', type=Path, help='After training, predict the timeline of this video using the best checkpoint')
    parser.add_argument('--resume', action='store_true', help='Continue from the last completed epoch in --out')
    args = parser.parse_args()
    joint_options = (args.timing_lr, args.timing_weight, args.grad_clip, args.window_seconds)
    if not all(math.isfinite(v) and v > 0 for v in joint_options):
        parser.error('Joint training settings must be finite and positive')
    if not args.joint_timing and joint_options != (1e-3, 1., 1., WINDOW_SECONDS):
        parser.error('--timing-lr, --timing-weight, --grad-clip and --window-seconds require --joint-timing')
    if args.test_video is not None and not args.test_video.is_file():
        parser.error(f'Test video does not exist: {args.test_video}')
    if min(args.epochs, args.rank, args.alpha, args.max_tokens) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Epochs, LoRA parameters, output budget and learning rate must be positive')
    return args


def main():
    args = arguments()
    log_dir = ROOT / 'output'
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
        prediction = Path(stream.name).with_suffix('.stage_vlm.json')
        logger.info('Testing %s with %s; prediction file: %s', args.test_video, adapter, prediction)
    # Release the training process and its CUDA allocations before loading the adapter for inference.
    os.execv(sys.executable, [sys.executable, '-u', str(ROOT/'SFT/predict_timeline.py'),
                             '--adapter', adapter, '--video', str(args.test_video),
                             '--output', str(prediction), '--max-tokens', str(args.max_tokens)])


def train(args, logger):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    manifest = read_json(args.manifest)
    data = VideoInput(args.model, args.fps, args.resolution, prompt=PROMPT if args.joint_timing else None,
                      include_unknown=manifest.get('include_unknown', False))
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
    config = dict(**data.settings(), rank=args.rank, alpha=args.alpha, lr=args.lr, seed=args.seed,
                  max_tokens=args.max_tokens, overfit_id=args.overfit_id,
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  gpu_count=torch.cuda.device_count())
    run = args.out
    inputs_config = data.settings()
    if args.joint_timing:
        inputs_config.update(joint_timing=True, window_seconds=args.window_seconds)
        config.update(joint_timing=True, timing_lr=args.timing_lr, timing_weight=args.timing_weight,
                      grad_clip=args.grad_clip, window_seconds=args.window_seconds)
    if args.resume:
        previous = read_json(run/'config.json')
        if previous.get('joint_timing'):
            previous.setdefault('timing_weight', 1.)
            previous.setdefault('grad_clip', 1.)
            previous.setdefault('window_seconds', WINDOW_SECONDS)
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
                       joint_timing=args.joint_timing, window_seconds=args.window_seconds)
    if args.joint_timing:
        params = [dict(params=[p for p in model.get_base_model().parameters() if p.requires_grad]),
                  dict(params=model.timing_head.parameters(), lr=config['timing_lr'])]
    else:
        params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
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
        steps = []
        for row in order:
            if args.joint_timing:
                details = dict(frames=row['frames'])
                metrics = train_record(model, optimizer, data, row, rng,
                                       timing_weight=args.timing_weight, grad_clip=args.grad_clip)
            else:
                inputs, details = data.encode(row['video'], row['target'])
                if details['frames'] != row['frames']:
                    raise ValueError(f"Source frame count changed: {row['id']}")
                metrics = train_step(model, optimizer, inputs)
                del inputs
            update += metrics.get('optimizer_steps', 1)
            steps.append(dict(id=row['id'], step=update, **details, **metrics))
            logger.info("Epoch %d, update %d, %s: %s", epoch, update, row['id'], metrics)
        # Publish the checkpoint only when its optimizer state and evaluation are complete.
        with TemporaryDirectory(prefix='.epoch-', dir=run) as tmp:
            directory = Path(tmp)/'checkpoint'
            model.save_pretrained(directory)
            if args.joint_timing:
                torch.save(model.timing_head.state_dict(), directory/HEAD_FILE)
            write_json(directory/'input_config.json', inputs_config)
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
            logger.info('Validation segment F1=%s', scores['stage']['f1'])
            save_best(run, checkpoints, validation=True)
    if checkpoints:
        write_json(run/'final.json', {'checkpoint': str(checkpoints[-1].resolve())})
        save_best(run, checkpoints, validation=bool(val_rows))


def save_best(run, checkpoints, validation):
    # Prefer valid full timelines, then segment F1, then event attribution.
    def quality(path):
        result = read_json(path/'validation/metrics.json')
        return validation_rank(result)
    if validation:
        best = max(checkpoints, key=quality)
        criterion = 'validation timeline metrics'
    else:
        best = min(checkpoints, key=lambda p: mean(s['loss'] for s in read_json(p/'steps.json')))
        criterion = 'lowest mean training loss'
    write_json(run/'best.json', {'checkpoint': str(best.resolve()), 'criterion': criterion})


if __name__ == '__main__':
    main()
