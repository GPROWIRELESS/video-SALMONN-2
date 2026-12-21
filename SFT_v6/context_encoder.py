"""Convert Stage predictions into synchronized text and numeric conditioning."""
import math

import numpy as np
import torch
from torch import nn

from .joint_data import STAGES
from .timeline import TRACKS
from .stage_summary import StageView

WIDTH = len(TRACKS)*sum(len(labels)+5 for labels in STAGES.values())


def feature_width(radius):
    if not radius:
        return WIDTH
    posterior_width = 1 + len(TRACKS)*sum(map(len, STAGES.values()))
    return WIDTH + (2*round(radius*4)+1)*posterior_width + len(TRACKS)*len(STAGES)


def condition(ctx, timestamps, *, mode='predicted', text=True, numeric=True,
              training=False, dropout=.2, jitter=.25, rng=None, local_radius=0.,
              global_summary=False, inputs=None, axis=None, visual_context=None):
    if mode not in ('none','predicted','shuffled','shuffled_time','shuffled_video','empty','oracle'):
        raise ValueError('Invalid Stage mode')
    if mode in ('none','empty') or ctx is None or (training and rng.random() < dropout):
        return '', None
    duration = float(axis[-1]) if axis is not None else ctx.duration
    offset = rng.uniform(-jitter, jitter) if training else 0.
    shuffled = mode in ('shuffled','shuffled_time')
    view = StageView(ctx, duration, offset + (duration/2 if shuffled else 0.), shuffled)
    global_opts = (visual_context or {}).get('global', {})
    if global_opts.get('enabled') and global_opts.get('transition_frames'):
        from .multiscale import global_view
        inputs['views']['global'] = global_view(axis, global_opts, view)
    rows, descriptions = [], []
    if text and (local_radius or global_summary):
        center = (timestamps[0]+timestamps[-1])/2
        descriptions.append(view.text(center, local_radius, global_summary))
    previous = None
    for t in timestamps:
        stage = view.at(t)
        fields, summary = [], []
        for h in TRACKS:
            for name, labels in STAGES.items():
                s = stage[h][name]
                fields.extend(s['probabilities'][label] for label in labels)
                fields.extend((s['confidence'], s['entropy'], math.log1p(s['elapsed_seconds']),
                               math.log1p(s['remaining_seconds']), math.log1p(s['duration_seconds'])))
                if local_radius:
                    gap = s['nearest_transition_seconds']
                    fields.append(-1. if gap is None else math.log1p(gap))
            s = stage[h]['all']
            summary.append(f"{h}: {s['previous_stage']} -> {s['label']} ({s['confidence']:.2f}) -> {s['next_stage']}")
        rows.append(fields)
        key = tuple(stage[h]['all']['label'] for h in TRACKS)
        if text and key != previous:
            descriptions.append(f"{t:.3f}s " + ' | '.join(summary))
        previous = key
    prompt = ('Predicted Stage (uncertain):\n'+'\n'.join(descriptions)) if descriptions else ''
    if numeric and local_radius:
        rows = np.concatenate([rows, view.probabilities(timestamps, local_radius)], axis=1)
    return prompt, torch.tensor(rows, dtype=torch.float32) if numeric else None


def condition_item(ds, item, config, *, training=False, rng=None, mode=None, source=None):
    # Use exactly one decision for dropout, jitter, summaries and keyframe selection.
    rid, x = item['recording_id'], item['inputs']
    # Never leave the unmodified diagnostic copy on a dropped or shuffled input.
    x.pop('stage', None)
    options = {k:v for k,v in config['stage'].items() if k != 'caches'}
    if mode:
        options['mode'] = mode
    ctx = source if source is not None else ds.stage_contexts.get(rid)
    return condition(ctx, x['queries']['timestamps'], inputs=x, axis=ds.times[rid],
                     visual_context=config.get('visual_context'), training=training, rng=rng, **options)


class ContextEncoder(nn.Module):
    def __init__(self, width, hidden=128, local_radius=0.):
        super().__init__()
        self.input_width = feature_width(local_radius)
        self.encoder = nn.Sequential(nn.Linear(self.input_width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.gate = nn.Linear(2*width, 1)

    def forward(self, states, context):
        # Keep the same trainable graph on all DDP ranks even when Stage drops out.
        available = context is not None
        if not available:
            context = states.new_zeros(len(states), self.input_width)
        z = self.encoder(context.to(states))[:, None, :].expand_as(states)
        gate = self.gate(torch.cat((states, z), dim=-1)).sigmoid()
        return states + (gate * z) * float(available)
