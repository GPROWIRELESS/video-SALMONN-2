"""V5 Event-only control: same questions, N/Y candidate logits and frame offsets."""
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from .joint_data import EVENTS
from .joint_windows import Settings, event_sampling_counts
from .timeline import TRACKS


def legacy_weights(dataset):
    schedule = defaultdict(list)
    for sample in dataset.samples:
        schedule[sample.recording_id].append(sample.window)
    records = [dict(id=k, target=v) for k, v in dataset.legacy_targets.items() if k in schedule]
    # V5 windows expose .queries, P2 windows expose .query_frames.
    from types import SimpleNamespace
    windows = {r: [SimpleNamespace(queries=w.query_frames) for w in ws] for r, ws in schedule.items()}
    counts = event_sampling_counts(records, windows, dataset.legacy)
    return [counts[k]['weight'] for k in EVENTS]


def legacy_prompt(prompt):
    settings = Settings(task_mode='event', prompt_config=prompt)
    questions = [prompt['query_prompt'].format(question=settings.question(hand, label),
                                               answer=prompt['answer_prompt'])
                 for hand in TRACKS for label in EVENTS]
    return settings.prompt, questions


class LegacyHeads(nn.Module):
    def __init__(self, width, choices):
        super().__init__()
        self.regressor = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 2))
        self.register_buffer('choices', torch.tensor(choices))

    def forward(self, states, lm_head, frame_ids, window_frames):
        states = states.reshape(len(frame_ids), 2, len(EVENTS), -1)
        # Project just two vocabulary rows to avoid materializing full logits.
        logits = F.linear(states, lm_head.weight.index_select(0, self.choices)).float()
        delta = self.regressor(states.float()) * window_frames
        origin = delta.new_tensor(frame_ids).view(-1, 1, 1, 1)
        return dict(logits=logits, probabilities=logits.softmax(-1)[..., 1],
                    bounds=origin + delta * delta.new_tensor([-1, 1]))


def legacy_loss(out, targets, weights, window_frames):
    logits = out['logits']
    labels = torch.as_tensor(targets['is_query_inside_event'], device=logits.device).long()
    factors = torch.where(labels.bool(), logits.new_tensor(weights), 1.)
    ce = F.cross_entropy(logits.flatten(0, 2), labels.flatten(), reduction='none').view_as(labels)
    cls = (ce*factors).sum()/factors.sum().clamp_min(1)
    mask = torch.as_tensor(targets['boundary_mask'], device=logits.device)
    truth = torch.as_tensor(targets['source_frame_bounds'], device=logits.device).float()
    errors = F.smooth_l1_loss(out['bounds'], truth, reduction='none').mean(-1)
    distance = (errors*mask).sum()/mask.sum().clamp_min(1)/window_frames
    return dict(total=cls+distance, classification=cls, distance=distance)
