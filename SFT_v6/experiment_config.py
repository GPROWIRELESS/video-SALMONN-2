"""Resolve a reproducible experiment recipe without reading model weights."""
from math import isfinite
from pathlib import Path

from .prompt_loader import load_prompt
from .timeline import HERE
from .windows import WindowConfig

DEFAULT = HERE/'configs/p3_event_32b.yaml'
EXPERIMENTS = HERE/'configs/experiments.yaml'


def merge(base, changes):
    for key, value in changes.items():
        if isinstance(base.get(key), dict):
            if not isinstance(value, dict):
                raise ValueError(f'Expected settings for {key}')
            merge(base[key], value)
        else:
            base[key] = value


def resolve(path=DEFAULT, experiment=None, max_updates=None):
    cfg = load_prompt(DEFAULT)
    cfg['refinement'] = load_prompt(HERE/'configs/refinement.yaml')
    if experiment:
        presets = load_prompt(EXPERIMENTS)
        chain = []
        name = experiment
        while name:
            if name not in presets or name in chain:
                raise ValueError(f'Invalid experiment: {name}')
            chain.append(name)
            name = presets[name].get('extends')
        for name in reversed(chain):
            merge(cfg, {k: v for k, v in presets[name].items() if k != 'extends'})
    if Path(path).resolve() != DEFAULT.resolve():
        override = load_prompt(path)
        if set(override) - set(cfg):
            raise ValueError(f'Unknown settings: {set(override)-set(cfg)}')
        merge(cfg, override)
    if experiment:
        cfg['experiment'] = experiment
    if type(cfg['model_parallel_gpus']) is not int or cfg['model_parallel_gpus'] not in (1, 2):
        raise ValueError('model_parallel_gpus must be 1 or 2')
    train = cfg['training']
    if max_updates is not None:
        train['max_updates'] = max_updates
    maximum = train['max_updates']
    if (set(train) != {'max_updates','weight_decay','scheduler'} or
            (maximum is not None and (type(maximum) is not int or maximum < 1))
            or train['scheduler'] not in ('constant','cosine')
            or not isfinite(train['weight_decay']) or train['weight_decay'] < 0):
        raise ValueError('Invalid training budget or optimizer')
    WindowConfig(**cfg['window'])
    legacy = cfg['legacy']
    sample = cfg['sampling']
    sample.setdefault('strategy', 'legacy' if legacy else 'instance')
    loc = cfg['localization']
    if (type(legacy) is not bool or type(cfg['independent_handover']) is not bool or
            set(loc) != {'mode','heatmap','continuation','temporal_iou'} or
            loc['mode'] not in ('full','visible') or
            any(type(v) is not bool for k,v in loc.items() if k != 'mode')):
        raise ValueError('Invalid localization or classifier policy')
    if legacy:
        if loc != load_prompt(DEFAULT)['localization']:
            raise ValueError('Legacy heads use the original regression only')
        cfg['localization'] = dict(mode='legacy', heatmap=False, continuation=False, temporal_iou=False)
    elif loc['mode']=='full' and loc['continuation']:
        raise ValueError('Continuation needs visible endpoint supervision')
    if sample['strategy']=='legacy' and not legacy:
        raise ValueError('Legacy grid requires legacy heads. Use instance sampling with either head.')
    stage = cfg['stage']
    if (not 0 <= stage.get('local_radius',0) <= 60 or
            (stage.get('global_summary') or stage.get('local_radius')) and
            (stage['mode']=='none' or not stage['text'])):
        raise ValueError('Stage summaries require Stage text')
    g = cfg['visual_context']['global']
    n = g.get('transition_frames',0)
    if (type(n) is not int or not 0 <= n < g['max_frames'] or
            (n and (stage['mode']=='none' or not g['enabled']))):
        raise ValueError('Transition frames require Stage and a global view with uniform frames')
    ref = cfg['refinement']
    if set(ref) != set(load_prompt(HERE/'configs/refinement.yaml')) or type(ref['enabled']) is not bool:
        raise ValueError('Invalid refinement options')
    if ref['enabled']:
        WindowConfig(**{k: ref[k] for k in vars(WindowConfig())})
        if (legacy or cfg['fixed_windows'] or sample.get('jitter') or
                not 0 < ref['training_fraction'] < 1 or not 0 < ref['fusion_weight'] < 1 or
                not 0 < ref['candidate_threshold'] <= ref['active_threshold'] <= 1 or
                ref['prediction_stride'] >= cfg['window']['prediction_stride']):
            raise ValueError('Refinement needs regular dedicated training and a denser grid')
    return cfg
