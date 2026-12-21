"""Restore a P3 Event run without reading the training manifest or the Stage adapter."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .checkpoint import load_for_inference
from .context_encoder import condition_item
from .context_ablation import DIAGNOSTICS, oracle_context
from .refinement import fine_config, select_windows
from .stage_summary import StageView
from .sampler import SamplingConfig
from .event_dataset import EventDataset, open_video, video_times
from .prediction_io import Predictions
from .prompt_loader import load_prompt, prompt_hash
from .stage_context import StageContext, digest
from .timeline import read_json
from .train import build
from .visual_cache import identity
from .windows import WindowConfig


def load_model(checkpoint, device):
    path = Path(checkpoint).resolve()
    root = path.parent.parent
    cfg = read_json(root/'config.json')
    prompt = load_prompt(root/'prompt.yaml')
    if cfg.get('prompt_sha256') != prompt_hash(prompt):
        raise ValueError('Event prompt differs from training')
    adapter = read_json(path/'adapter_config.json')
    base = adapter.get('base_model_name_or_path')
    if (adapter['r'] != cfg['rank'] or adapter['lora_alpha'] != cfg['alpha']
            or (base and Path(base).resolve() != Path(cfg['model']).resolve())):
        raise ValueError('Event adapter and run configuration disagree')
    # Reuse P3 construction but never re-apply its initialization adapter.
    cfg.update(gradient_checkpointing=False, init_adapter=None)
    if device.type == 'cuda':
        device = torch.device('cuda', device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.set_device(device)
    model = load_for_inference(path, build(cfg, prompt, device, resume=True))
    files = ['adapter_model.safetensors', 'event_heads.pt', 'adapter_config.json']
    if model.context is not None:
        files.append('context_encoder.pt')
    provenance = dict(checkpoint=str(path), model=cfg['model'], prompt_hash=prompt_hash(prompt),
                      config_sha256=digest(root/'config.json'),
                      training_manifest_sha256=cfg.get('manifest_sha256'),
                      initialization=cfg.get('initialization'),
                      weights_sha256={name: digest(path/name) for name in files})
    return model, cfg, provenance


def stage_for_record(record, cfg, caches):
    stage = cfg['stage']
    if not caches and stage['mode'] == 'none':
        return None
    rid = record['id']
    options = [Path(d) for d in caches if rid in read_json(Path(d)/'index.json')]
    if len(options) != 1:
        raise ValueError(f'{rid}: expected exactly one matching Stage cache')
    rates = {c['fps'] for c in cfg.get('stage_files', {}).values()}
    if len(rates) > 1:
        raise ValueError('Inconsistent training Stage rates')
    # Outer validation in a P3 fold is still part of the primary training partition.
    outer = cfg.get('training_fold') if record.get('split') == 'val' else None
    source = 'oof' if record.get('split') == 'train' or outer else 'held_out'
    ctx = StageContext.load(options[0], rid, source=source, fps=next(iter(rates), None))
    if outer and (ctx.metadata.get('fold') != outer or
                  ctx.metadata.get('parent_fold') != cfg.get('training_parent_fold')):
        raise ValueError(f'{rid}: expected Stage context from outer fold {outer}')
    if source == 'oof':
        epoch = ctx.metadata.get('fixed_epoch')
        if (type(epoch) is not int or epoch < 1 or Path(ctx.metadata['checkpoint']).name != f'epoch-{epoch}'
                or rid in ctx.metadata.get('training_ids', [rid])):
            raise ValueError(f'{rid}: invalid fixed Stage epoch or training records')
    if not outer and 'manifest_sha256' in cfg and ctx.metadata.get('manifest_sha256') != cfg['manifest_sha256']:
        raise ValueError(f'{rid}: wrong Stage cache manifest')
    ctx.verify_video(record['video'])
    return ctx


def _collect(model, ds, reader, video_id, config, mode, source):
    chunks = []
    for item in ds:
        inputs = item['inputs']
        q = inputs['queries']
        text, values = condition_item(ds, item, config, mode=mode, source=source)
        out = model(inputs, reader, video_id, text, values)
        if any(len(t) != len(q['frame_ids']) for t in out.values()):
            raise ValueError('Wrong number of model readouts')
        chunks.append(dict(query_frames=q['frame_ids'],
                           **{name: t.float().cpu().numpy() for name, t in out.items()}))
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


@torch.inference_mode()
def predict_record(model, config, provenance, record, caches=(), *, ablation=None, donor=None, refine=None):
    """Run one full scan and optionally rescore selected cores with the same weights."""
    if model.training:
        raise ValueError('Inference requires eval mode')
    rid, video = record['id'], record['video']
    mode = config['stage']['mode']
    if ablation is not None and (ablation not in DIAGNOSTICS or mode != 'predicted'
                                  or record.get('split') != 'val' or config.get('training_fold')):
        raise ValueError('Stage interventions require primary validation and predicted Stage training')
    policy = config.get('refinement', {})
    if refine and not policy.get('enabled'):
        raise ValueError('Refinement requires mixed-window training')
    reader = open_video(video, config['resolution'])
    axis = video_times(reader, record.get('frames'))
    ctx = None if ablation in ('oracle', 'empty') else stage_for_record(record, config, caches)
    if ctx and (ctx.metadata['recording_id'] != rid or not np.array_equal(ctx.times, axis)):
        raise ValueError('Stage recording or source times mismatch')
    source = ctx
    stage_info = ctx.prediction_metadata() if ctx else {}
    if ablation:
        stage_info['stage_ablation'] = ablation
    if ablation == 'shuffled_video':
        if not donor or donor.get('split') != 'val' or donor['id'] == rid:
            raise ValueError('Expected another validation recording')
        source = stage_for_record(donor, config, caches)
        stage_info['stage_donor'] = donor['id']
    elif ablation == 'oracle':
        source = oracle_context(donor, axis, rid)
    if 'localization' in config:
        stage_info['localization'] = config['localization']

    def dataset(window):
        return EventDataset([dict(id=rid, video=video)], 'inference', window,
                            times_by_id={rid: axis}, legacy=config['legacy'],
                            sampling=SamplingConfig(strategy=config.get('sampling', {}).get('strategy')),
                            visual_context=config['visual_context'])

    video_id = identity(video)
    start = perf_counter()
    ds = dataset(WindowConfig(**config['window']))
    arrays = _collect(model, ds, reader, video_id, config, ablation, source)
    raw = Predictions.from_dataset(ds, arrays, independent_handover=config['independent_handover'],
                                   video=video_id, stage_mode=mode, resolution=config['resolution'],
                                   visual_context=config['visual_context'], **stage_info, **provenance)
    if policy.get('enabled') and refine is not False:
        begin = perf_counter()
        fine = dataset(fine_config(policy))
        cuts = ()
        if source and mode != 'none':
            shifted = (ablation or mode) in ('shuffled_time', 'shuffled')
            cuts = StageView(source, axis[-1], axis[-1]/2 if shifted else 0., shifted).transition_times
        indices = select_windows(raw, [s.window for s in fine.samples], policy, cuts)
        fine.samples = [fine.samples[i] for i in indices]
        raw.refined = (_collect(model, fine, reader, video_id, config, ablation, source)
                       if indices else {k:v[:0] for k,v in arrays.items()})
        raw.metadata.update(refinement=policy, refinement_indices=indices,
                            refinement_seconds=perf_counter()-begin, scan_seconds=begin-start)
        raw.validate(ds)
    return raw
