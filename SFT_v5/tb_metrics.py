"""Scalar definitions for training and paired decoder evaluation."""
from contextlib import contextmanager
import math


def record_scalars(metrics):
    # train_record has already gathered all real windows across DDP ranks.
    values = {f'train/{k}': v for k, v in metrics.items()
              if k in ('loss', 'mean_preclip_grad_norm', 'clipped_step_fraction')
              or k.endswith(('_ce', '_frame_loss'))}
    for name, value in metrics.get('median_postclip_grad_norm', {}).items():
        values[f'gradients/{name}'] = value
    return values


def lr_scalars(rates, task):
    names = ['lora']
    if task != 'event':
        names.append('stage_head')
    if task != 'stage':
        names.append('event_head')
    return {f'lr/{key}': value for key, value in zip(names, rates)}


def epoch_scalars(epoch, steps, timing, scores):
    count = sum(s['optimizer_steps'] for s in steps)
    values = {'epoch/number': epoch,
              'epoch/loss': sum(s['loss'] * s['optimizer_steps'] for s in steps) / count}
    for key in ('training_seconds', 'validation_seconds', 'epoch_seconds', 'windows_per_second'):
        if key in timing:
            values[f'performance/{key}'] = timing[key]
    if timing.get('windows') and 'cache_hits' in steps[0]:
        for name in ('ram', 'disk'):
            values[f'cache/{name}_hit_rate'] = timing[f'{name}_hits'] / timing['windows']
        values['cache/hit_rate'] = values['cache/ram_hit_rate'] + values['cache/disk_hit_rate']
    if scores:
        values['val/invalid_recordings'] = scores['invalid_recordings']
        for mode, result in scores['comparison'].items():
            for key, value in result['selection'].items():
                values[f'decode/{mode}/{key}'] = value
            tracks = dict(result['stages'])
            if 'event_micro' in result:
                tracks['events'] = result['event_micro']
            for key, stats in tracks.items():
                values[f'decode/{mode}/{key}_short_recall'] = stats['short']['recall']
                values[f'decode/{mode}/{key}_segments'] = stats['predicted']
        for name, value in scores['selection'].items():
            values['val/score' if name == 'score' else f'val/{name}_f1'] = value
        for name, metrics in scores['stages'].items():
            for key in ('f1', 'precision', 'recall', 'frame_accuracy'):
                values[f'stage/{name}_{key}'] = metrics.get(key)
            values[f'stage/{name}_named_f1'] = metrics['named']['f1']
        for threshold, metrics in scores.get('event_by_iou', {}).items():
            values[f'event/f1_iou_{threshold}'] = metrics['f1']
        if 'event_micro' in scores:
            for key in ('precision', 'recall', 'tp', 'predicted', 'support'):
                values[f'event/{key}'] = scores['event_micro'].get(key)
            for label, metrics in scores['event_micro'].get('per_class', {}).items():
                values[f'event_class_f1/{label}'] = metrics['f1']
    return values


def progress_scalars(loss, speed, peak_gib):
    return {'live/rank0_loss': loss, 'live/windows_per_second': speed, 'live/rank0_peak_vram_gib': peak_gib}


def write_scalars(writer, step, values, walltime=None):
    from tensorboard.compat.proto.summary_pb2 import Summary

    # One event per group instead of a separate network filesystem write per tag.
    scalars = [Summary.Value(tag=k, simple_value=v) for k, v in values.items()
               if v is not None and math.isfinite(v)]
    if scalars:
        writer.file_writer.add_summary(Summary(value=scalars), step, walltime)
    return [v.tag for v in scalars]


@contextmanager
def training_writer(directory, update, resume, logger):
    from torch.utils.tensorboard import SummaryWriter

    # Retain the completed checkpoint's last update. Discard only uncommitted
    # points from the interrupted epoch when TensorBoard reads the event stream.
    with SummaryWriter(str(directory), flush_secs=10, filename_suffix='.sft',
                       purge_step=update + 1 if resume else None) as writer:
        logger.info('TensorBoard: %s', directory.resolve())
        yield writer
