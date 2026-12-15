"""Next-token classification and independent global source frame regression."""
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

from joint_data import EVENTS, STAGES
from joint_windows import targets
from timeline import TRACKS

HEAD_FILE = 'joint_frames.pt'


class FrameHeads(nn.Module):
    """Separate All Stage and Combined Stage heads and one shared event head."""
    def __init__(self, width, settings):
        super().__init__()
        self.settings = settings
        self.heads = nn.ModuleDict({
            key: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 2))
            for key in settings.tasks
        })

    def forward(self, states, queries, window_frames):
        # states: query x hand x question x hidden. Keep the historical stage transform.
        n = len(self.settings.stages)
        offsets = [F.softplus(self.heads[k](states[:, :, j:j+1].float()))
                   for j, k in enumerate(self.settings.stages)]
        event = self.heads['events'](states[:, :, n:].float())
        # The decoder constrains the endpoints to contain the query. A negative
        # raw offset must still have a gradient during training.
        offsets.append(F.softplus(event) if self.settings.event_regression == 'softplus' else event)
        distance = torch.cat(offsets, dim=2) * window_frames
        origin = distance.new_tensor(queries).view(-1, 1, 1, 1)
        return origin + distance * distance.new_tensor([-1., 1.])


def attach_heads(model, settings, checkpoint=None):
    base = model.get_base_model()
    heads = FrameHeads(base.config.text_config.hidden_size, settings).to(base.lm_head.weight.device)
    if checkpoint:
        heads.load_state_dict(torch.load(Path(checkpoint) / HEAD_FILE, map_location='cpu', weights_only=True))
    model.add_module('frame_heads', heads)


class FrameQueries:
    """Fixed prefixes ask each question without teacher forcing the other answers."""
    def __init__(self, tokenizer, settings):
        self.settings = settings
        self.tokenizer = tokenizer
        items = [f'{key.title()} Stage' for key in settings.stages] + list(EVENTS)
        self.questions = [tokenizer.encode(f'\n{settings.question(hand, item)} Answer:', add_special_tokens=False)
                          for hand in TRACKS for item in items]
        self.choices = []
        options = ['ABCDE'[:len(STAGES[k])] for k in settings.stages] + ['NY'] * len(EVENTS)
        for letters in options:
            ids = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
            if any(len(x) != 1 for x in ids):
                raise ValueError('Every classification answer must be a single token')
            self.choices.append([x[0] for x in ids])

    def encode(self, data, reader, window, decode=True):
        suffix, positions = [], []
        for q in window.queries:
            suffix.extend(self.tokenizer.encode(f'\nSource frame {q}:', add_special_tokens=False))
            for question in self.questions:
                suffix.extend(question)
                positions.append(len(suffix) - 1)
        inputs, stats = data.encode_frames(reader, window.first, window.stop, global_ids=True,
                                           question=data.prompt, reserve=len(suffix), decode=decode)
        ids = inputs['input_ids']
        positions = [ids.shape[1] + i for i in positions]
        inputs['input_ids'] = torch.cat([ids, ids.new_tensor([suffix])], dim=1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        stats.update(total_tokens=inputs['input_ids'].shape[1], supervised_tokens=len(positions))
        return inputs, positions, stats

    def forward(self, model, data, reader, window):
        from model_runtime import gpu_inputs
        inputs, positions, _ = self.encode(data, reader, window)
        base = model.get_base_model()
        hidden = base.model(**gpu_inputs(inputs, model), use_cache=False).last_hidden_state[0, positions]
        states = hidden.reshape(len(window.queries), len(TRACKS), len(self.choices), -1)
        return base.lm_head(states).float(), model.frame_heads(states, window.queries, window.stop-window.first)

    def losses(self, logits, predicted, truth, window_frames, weights):
        labels, bounds, mask = (torch.as_tensor(x, device=logits.device) for x in truth)
        n = len(self.settings.stages)
        result = {}
        for j, key in enumerate(self.settings.stages):
            # Keep the ordinary full-vocabulary next-token CE for both stage tasks.
            ids = labels.new_tensor(self.choices[j])[labels[..., j]]
            result[key + '_ce'] = F.cross_entropy(logits[:, :, j].flatten(0, 1), ids.flatten())

        # Match the decoder's binary N/Y candidate distribution. Weight only Y,
        # then use the weighted CE mean across all event questions in the window.
        yn = logits[:, :, n:, self.choices[n]]
        event_labels = labels[..., n:]
        ce = F.cross_entropy(yn.flatten(0, 2), event_labels.flatten(), reduction='none').view_as(event_labels)
        pos = ce.new_tensor([weights['event_positive'][k] for k in EVENTS])
        factors = torch.where(event_labels.bool(), pos, 1.)
        result['events_ce'] = (ce * factors).sum() / factors.sum().clamp_min(1.)
        frame_errors = F.smooth_l1_loss(predicted, bounds.float(), reduction='none', beta=1.).mean(-1)
        for j, key in enumerate(self.settings.tasks):
            cols = slice(j, None if key == 'events' else j+1)
            valid = mask[..., cols]
            result[key + '_frame_loss'] = ((frame_errors[..., cols] * valid).sum()
                                             / valid.sum().clamp_min(1) / window_frames)

        def stage_mean(suffix):
            return torch.stack([result[k+suffix] for k in self.settings.stages]).mean()

        result['loss'] = (stage_mean('_ce') + weights['event_ce'] * result['events_ce']
                          + weights['stage_frame'] * stage_mean('_frame_loss')
                          + weights['event_frame'] * result['events_frame_loss'])
        return result


def make_optimizer(model, lr, frame_lr, event_frame_lr=1e-4):
    params = [p for p in model.get_base_model().parameters() if p.requires_grad]
    heads = model.frame_heads.heads
    stages = [p for key in model.frame_heads.settings.stages for p in heads[key].parameters()]
    return torch.optim.AdamW([dict(params=params), dict(params=stages, lr=frame_lr),
                              dict(params=heads['events'].parameters(), lr=event_frame_lr)],
                             lr=lr, weight_decay=0.)


def train_window(model, optimizer, queries, data, reader, window, target, weights, grad_clip):
    optimizer.zero_grad(set_to_none=True)
    truth = targets(target, window.queries, queries.settings)
    logits, frames = queries.forward(model, data, reader, window)
    losses = queries.losses(logits, frames, truth, window.stop-window.first, weights)
    if not torch.isfinite(losses['loss']):
        raise FloatingPointError('Nonfinite joint frame loss')
    losses['loss'].backward()
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True).item()
    metrics = {}
    for key, head in model.frame_heads.heads.items():
        if key == 'events' and not truth[2][..., len(queries.settings.stages):].any():
            continue
        grads = [p.grad.detach().norm() for p in head.parameters() if p.grad is not None]
        metrics[key + '_grad_norm'] = torch.stack(grads).norm().item() if grads else 0.
    optimizer.step()
    return dict(**{k: v.item() for k, v in losses.items()}, **metrics,
                mean_preclip_grad_norm=norm, clipped_step_fraction=float(norm > grad_clip))


def train_record(model, optimizer, data, row, order, *, supplements, weights, grad_clip):
    settings = model.frame_heads.settings
    reader = data.open_video(row['video'])
    if len(reader) != row['frames']:
        raise ValueError(f"Source frame count changed for {row['id']}")
    queries = FrameQueries(data.tokenizer, settings)
    totals = Counter()
    norms = {key + '_grad_norm': [] for key in settings.tasks}
    for window in order:
        values = train_window(model, optimizer, queries, data, reader, window, row['target'],
                              weights, grad_clip)
        for key, series in norms.items():
            if key in values:
                series.append(values.pop(key))
        totals.update(values)
    return dict(**{k: v/len(order) for k, v in totals.items()}, optimizer_steps=len(order),
                median_postclip_grad_norm={k: median(v) if v else None for k, v in norms.items()},
                positive_windows=len(norms['events_grad_norm']), supplemental_windows=supplements,
                query_frames=sum(len(w.queries) for w in order))
