"""Next-token classification and independent global source frame regression."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic

import torch.distributed as dist

import torch
from torch import nn
from torch.nn import functional as F

from .prompt_loader import answer_tokens
from .joint_windows import targets
from .tb_metrics import progress_scalars, write_scalars
from .timeline import TRACKS
from .visual_cache import CacheLimits, WindowIO, move_features, recording_cache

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
        if self.settings.events:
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
        items = (*settings.stages, *settings.events)
        self.prompt = settings.prompt_config
        self.questions = []
        for hand in TRACKS:
            for item in items:
                text = self.prompt['query_prompt'].format(question=settings.question(hand, item),
                                                        answer=self.prompt['answer_prompt'])
                self.questions.append(tokenizer.encode('\n' + text, add_special_tokens=False))
        self.choices = []
        for tokens in answer_tokens(self.prompt, settings.stages, settings.events):
            ids = [tokenizer.encode(c, add_special_tokens=False) for c in tokens]
            if any(len(x) != 1 for x in ids):
                raise ValueError(f'Every classification answer must be a single token: {tokens}')
            group = [x[0] for x in ids]
            if len(set(group)) != len(group) or set(group).intersection(tokenizer.all_special_ids):
                raise ValueError(f'Expected distinct non-special answer tokens: {tokens}')
            self.choices.append(group)

    def encode(self, data, reader, window, decode=True):
        suffix, positions = [], []
        for q in window.queries:
            frame = self.prompt['frame_prompt'].format(frame=q)
            suffix.extend(self.tokenizer.encode(f'\n{frame}', add_special_tokens=False))
            for question in self.questions:
                suffix.extend(question)
                positions.append(len(suffix) - 1)
        inputs, stats = data.encode_frames(reader, window.first, window.stop, reserve=len(suffix), decode=decode,
                                           frame_prompts=self.prompt)
        ids = inputs['input_ids']
        positions = [ids.shape[1] + i for i in positions]
        inputs['input_ids'] = torch.cat([ids, ids.new_tensor([suffix])], dim=1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        stats.update(total_tokens=inputs['input_ids'].shape[1], supervised_tokens=len(positions))
        return inputs, positions, stats

    def forward(self, model, data, reader, window, prepared=None, io=None):
        hidden, positions = self.hidden_states(model, data, reader, window, prepared, io)
        return self.project(model, window, hidden, positions)

    def hidden_states(self, model, data, reader, window, prepared=None, io=None):
        from .model_runtime import gpu_inputs
        if prepared is None:
            inputs, positions, _ = self.encode(data, reader, window)
        else:
            inputs, positions = prepared.inputs, prepared.positions
        base = model.get_base_model()
        inputs = gpu_inputs(inputs, model)
        if prepared is not None and prepared.path is not None:
            visual = base.model.visual
            if visual.training or any(p.requires_grad for p in visual.parameters()):
                raise RuntimeError('Caching requires a frozen visual encoder in eval mode')
            if prepared.features is not None:
                features = move_features(prepared.features, inputs['input_ids'].device)
            else:
                with torch.no_grad():
                    features = base.model.get_video_features(inputs.pop('pixel_values_videos'), inputs['video_grid_thw'])
                io.store(prepared.path, features)
            inputs['cached_video_features'] = features
        return base.model(**inputs, use_cache=False).last_hidden_state, positions

    def project(self, model, window, hidden, positions):
        base = model.get_base_model()
        hidden = hidden[0, positions]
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

        if self.settings.events:
            # Match the decoder's binary candidate distribution. Weight only positives,
            # then use the weighted CE mean across all event questions in the window.
            yn = logits[:, :, n:, self.choices[n]]
            event_labels = labels[..., n:]
            ce = F.cross_entropy(yn.flatten(0, 2), event_labels.flatten(), reduction='none').view_as(event_labels)
            pos = ce.new_tensor([weights['event_positive'][k] for k in self.settings.events])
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

        terms = []
        if self.settings.stages:
            terms.append(stage_mean('_ce'))
        if self.settings.events:
            terms.append(weights['event_ce'] * result['events_ce'])
        if self.settings.stages:
            terms.append(weights['stage_frame'] * stage_mean('_frame_loss'))
        if self.settings.events:
            terms.append(weights['event_frame'] * result['events_frame_loss'])
        result['loss'] = sum(terms)
        return result


def make_optimizer(model, lr, frame_lr, event_frame_lr=1e-4):
    params = [p for p in model.get_base_model().parameters() if p.requires_grad]
    heads = model.frame_heads.heads
    stages = [p for key in model.frame_heads.settings.stages for p in heads[key].parameters()]
    groups = [dict(params=params)]
    if stages:
        groups.append(dict(params=stages, lr=frame_lr))
    if 'events' in heads:
        groups.append(dict(params=heads['events'].parameters(), lr=event_frame_lr))
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.)


class WindowModel(nn.Module):
    """Expose the complete trainable forward (including frame heads) to DDP."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, queries, data, reader, window, prepared, io):
        return queries.forward(self.model, data, reader, window, prepared, io)


def train_window(model, optimizer, queries, data, reader, window, target, weights, grad_clip,
                 *, replica=None, scale=1., prepared=None, io=None):
    optimizer.zero_grad(set_to_none=True)
    truth = targets(target, window.queries, queries.settings)
    if replica is None:
        logits, frames = queries.forward(model, data, reader, window, prepared, io)
    else:
        logits, frames = replica(queries, data, reader, window, prepared, io)
    losses = queries.losses(logits, frames, truth, window.stop-window.first, weights)
    if not torch.isfinite(losses['loss']):
        raise FloatingPointError('Nonfinite joint frame loss')
    (losses['loss'] * scale).backward()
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


def replica_windows(order, size, rank):
    """Each real window contributes once. A short final batch needs padding for DDP."""
    for start in range(0, len(order), size):
        count = min(size, len(order)-start)
        # DDP divides gradients by world size, even in a short batch.
        yield (order[start+rank], size/count) if rank < count else (order[start], 0.)


def train_record(model, optimizer, data, row, order, *, supplements, weights, grad_clip,
                 replica=None, cache_dir=None, prefetch=False, limits=CacheLimits(), logger=None,
                 writer=None, start_step=0):
    settings = model.frame_heads.settings
    reader = data.open_video(row['video'])
    if len(reader) != row['frames']:
        raise ValueError(f"Source frame count changed for {row['id']}")
    queries = FrameQueries(data.tokenizer, settings)
    rank, size = (dist.get_rank(), dist.get_world_size()) if replica is not None else (0, 1)
    steps = (len(order) + size - 1) // size
    history = []
    start = monotonic()
    tasks = list(replica_windows(order, size, rank))
    io = WindowIO(queries, data, reader, recording_cache(cache_dir, row['video']), prefetch, limits)
    with io.prepare(w for w, _ in tasks) as prepared:
        for step, ((window, scale), item) in enumerate(zip(tasks, prepared, strict=True), 1):
            values = train_window(model, optimizer, queries, data, reader, window, row['target'],
                                  weights, grad_clip, replica=replica, scale=scale, prepared=item, io=io)
            if scale:
                history.append((values, item.source))
            if (logger or writer) and (step in (1, 5, 10, 16) or step % 25 == 0):
                speed = min(step * size, len(order)) / (monotonic() - start)
                peak = torch.cuda.max_memory_allocated() / 2**30
                if writer:
                    write_scalars(writer, start_step + step, progress_scalars(values['loss'], speed, peak))
                if not logger:
                    continue
                sources = Counter(source for _, source in history)
                logger.info('Record %s update %d/%d | %.2f windows/s | local loss %.4f | '
                            'local hits RAM %d disk %d | LRU %.2f GiB | peak VRAM %.2f GiB', row['id'], step, steps,
                            speed, values['loss'], sources['ram'], sources['disk'], io.ram.used/2**30, peak)
    if replica is not None:
        gathered = [None] * size
        dist.all_gather_object(gathered, history)
        history = [entry for shard in gathered for entry in shard]
    totals = Counter()
    norms = {key + '_grad_norm': [] for key in settings.tasks}
    for values, _ in history:
        for key, series in norms.items():
            if key in values:
                series.append(values.pop(key))
        totals.update(values)
    metrics = dict(**{k: v/len(order) for k, v in totals.items()}, optimizer_steps=steps,
                   median_postclip_grad_norm={k: median(v) if v else None for k, v in norms.items()},
                   supplemental_windows=supplements, query_frames=sum(len(w.queries) for w in order))
    if cache_dir:
        sources = Counter(source for _, source in history)
        metrics.update(cache_hits=sources['ram'] + sources['disk'], ram_hits=sources['ram'],
                       disk_hits=sources['disk'])
    if settings.events:
        metrics['positive_windows'] = len(norms['events_grad_norm'])
    return metrics
