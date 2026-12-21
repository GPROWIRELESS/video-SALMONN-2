"""Convert Stage predictions into synchronized text and numeric conditioning."""
import math

import torch
from torch import nn

from .joint_data import STAGES
from .timeline import TRACKS

WIDTH = len(TRACKS)*sum(len(labels)+5 for labels in STAGES.values())


def condition(ctx, timestamps, *, mode='predicted', text=True, numeric=True,
              training=False, dropout=.2, jitter=.25, rng=None):
    if mode not in ('none', 'predicted', 'shuffled'):
        raise ValueError('Invalid Stage mode')
    if mode == 'none' or ctx is None or (training and rng.random() < dropout):
        return '', None
    offset = rng.uniform(-jitter, jitter) if training else 0.
    if mode == 'shuffled':
        offset += ctx.duration/2
    rows, descriptions = [], []
    previous = None
    for t in timestamps:
        shifted = t + offset
        if mode == 'shuffled':
            shifted %= ctx.duration
        frame = min(len(ctx.times)-1, max(1, int(ctx.times.searchsorted(shifted, side='right'))))
        stage = ctx.at_frame(frame, 'both')
        fields, summary = [], []
        for h in TRACKS:
            for name, labels in STAGES.items():
                s = stage[h][name]
                fields.extend(s['probabilities'][label] for label in labels)
                fields.extend((s['confidence'], s['entropy'], math.log1p(s['elapsed_seconds']),
                               math.log1p(s['remaining_seconds']), math.log1p(s['duration_seconds'])))
            s = stage[h]['all']
            summary.append(f"{h}: {s['previous_stage']} -> {s['label']} ({s['confidence']:.2f}) -> {s['next_stage']}")
        rows.append(fields)
        key = tuple(stage[h]['all']['label'] for h in TRACKS)
        if text and key != previous:
            descriptions.append(f"{t:.3f}s " + ' | '.join(summary))
        previous = key
    prompt = ('Predicted Stage (uncertain):\n'+'\n'.join(descriptions)) if descriptions else ''
    return prompt, torch.tensor(rows, dtype=torch.float32) if numeric else None


class ContextEncoder(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(WIDTH, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.gate = nn.Linear(2*width, 1)

    def forward(self, states, context):
        # Keep the same trainable graph on all DDP ranks even when Stage drops out.
        available = context is not None
        if not available:
            context = states.new_zeros(len(states), WIDTH)
        z = self.encoder(context.to(states))[:, None, :].expand_as(states)
        gate = self.gate(torch.cat((states, z), dim=-1)).sigmoid()
        return states + (gate * z) * float(available)
