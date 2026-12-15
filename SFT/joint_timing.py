"""Legacy second-based joint checkpoints. New training and inference use joint_frames and joint_decode."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from timeline import EVENTS, STAGES, TRACKS, UNKNOWN, validate, validate_labels

WINDOW_SECONDS = 2.0
HEAD_FILE = 'joint_timing.pt'
PROMPT = ('Watch the center of this clip. For each instrument, identify its stage: '
          'A = reaching for or grasping a ring, B = transferring or placing a ring, '
          'C = neither. For each named event answer Y if it belongs to that hand\'s '
          'current interval, N otherwise.')


class BoundaryHead(nn.Sequential):
    def __init__(self, width, window_seconds=WINDOW_SECONDS):
        super().__init__(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 2))
        self.window_seconds = window_seconds

    def forward(self, states):
        return self.window_seconds * super().forward(states.float()).sigmoid()


def attach_head(model, checkpoint=None, *, window_seconds=WINDOW_SECONDS):
    base = model.get_base_model()
    head = BoundaryHead(base.config.text_config.hidden_size, window_seconds).to(base.lm_head.weight.device)
    if checkpoint is not None:
        head.load_state_dict(torch.load(Path(checkpoint) / HEAD_FILE, weights_only=True, map_location='cpu'))
    model.add_module('timing_head', head)


def windows(reader, window_seconds=WINDOW_SECONDS):
    spans = np.asarray(reader.get_frame_timestamp(np.arange(len(reader))), dtype=np.float64)
    spans -= spans[0, 0].copy()
    if not np.isfinite(spans).all() or (np.diff(spans[:, 0]) < 0).any() or (spans[:, 1] < spans[:, 0]).any():
        raise ValueError('Expected finite, ordered source timestamps')
    ranges = []
    first = 0
    while first < len(spans):
        stop = max(first + 1, int(np.searchsorted(spans[:, 0], spans[first, 0] + window_seconds)))
        ranges.append((first, stop))
        first = stop
    return spans, ranges


def targets(target, spans, center, window_seconds=WINDOW_SECONDS):
    """Durations are positive seconds from the center to the two annotated edges."""
    frame = np.searchsorted(spans[:, 0], center, side='right')  # one-based source frame
    labels, distances, active = [], [], []
    for hand in TRACKS:
        stage, events, bounds = UNKNOWN, [], [0., 0.]
        for row in target[hand]:
            a, b = row['frame_number']
            if a <= frame <= b:
                stage, events = row['stage'], row['events']
                bounds = [center - spans[a - 1, 0], spans[b - 1, 1] - center]
        labels.append(STAGES.index(stage))
        labels.extend(int(e in events) for e in EVENTS[:-1])
        active.append(stage in STAGES[:2] or any(e in EVENTS[:-1] for e in events))
        distances.append(np.clip(bounds, 0., window_seconds))
    return labels, np.array(distances), active


class WindowQueries:
    """Each fixed answer prefix queries the next token without feeding other answers back."""
    def __init__(self, tokenizer):
        self.suffix, self.positions = [], []
        for hand in TRACKS:
            for item in ('stage', *EVENTS[:-1]):
                self.suffix.extend(tokenizer.encode(f'\n{hand} {item}? Answer:', add_special_tokens=False))
                self.positions.append(len(self.suffix) - 1)
        self.choices = []
        for letters in ('ABC', *(['NY'] * (len(EVENTS) - 1))):
            ids = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
            if any(len(i) != 1 for i in ids):
                raise ValueError('Expected a single vocabulary token for each answer')
            self.choices.append([i[0] for i in ids])

    def forward(self, model, data, reader, first, stop):
        from model_runtime import gpu_inputs
        inputs, _ = data.encode_frames(reader, first, stop, question=PROMPT, reserve=len(self.suffix))
        ids = inputs['input_ids']
        positions = [ids.shape[1] + i for i in self.positions]
        inputs['input_ids'] = torch.cat([ids, ids.new_tensor([self.suffix])], dim=-1)
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
        base = model.get_base_model()
        # PEFT installs the trainable Q/K/V layers inside this backbone. Both losses
        # use its final states without detaching or retaining every decoder layer.
        states = base.model(**gpu_inputs(inputs, model), use_cache=False).last_hidden_state[0, positions]
        logits = base.lm_head(states).float()
        distances = model.timing_head(states[::len(self.choices)])
        return logits, distances


def assemble(observations, spans):
    """Merge stage runs and convert continuous boundaries into inclusive source frames."""
    midpoints = spans.mean(axis=1)
    result = {hand: [] for hand in TRACKS}
    for hand in TRACKS:
        runs = []
        for obs in observations:
            center = obs['center_seconds']
            stage, events, distances = (obs[hand][k] for k in ('stage', 'events', 'distances'))
            validate_labels(stage, events, f'{hand} observation at {center:g}s')
            start, end = center - distances[0], center + distances[1]
            if stage == UNKNOWN and events == [UNKNOWN]:
                start, end = obs['window_seconds']
            if runs and runs[-1]['stage'] == stage and (stage != UNKNOWN or runs[-1]['events'] == set(events)):
                runs[-1].update(end=end, last=center)
                runs[-1]['events'].update(events)
            else:
                runs.append(dict(stage=stage, events=set(events), start=start, end=end,
                                 first=center, last=center))
        for prev, curr in zip(runs, runs[1:]):
            if prev['end'] > curr['start']:
                cut = np.clip((prev['end'] + curr['start']) / 2, prev['last'], curr['first'])
                prev['end'], curr['start'] = cut, cut
        for run in runs:
            events = [e for e in EVENTS[:-1] if e in run['events']] or [UNKNOWN]
            a, b = np.searchsorted(midpoints, [run['start'], run['end']])
            if a < b:
                result[hand].append(dict(frame_number=[int(a + 1), int(b)], stage=run['stage'], events=events))
    validate(result, len(spans))
    return result


@torch.inference_mode()
def predict_joint(model, data, video, window_seconds):
    trained_window = model.timing_head.window_seconds
    if window_seconds not in (None, trained_window):
        raise ValueError(f'Joint checkpoint uses {trained_window:g}-second windows')
    reader = data.open_video(video)
    spans, ranges = windows(reader, trained_window)
    queries = WindowQueries(data.tokenizer)
    observations = []
    for first, stop in ranges:
        logits, distances = queries.forward(model, data, reader, first, stop)
        scores = logits.cpu()
        boundaries = distances.tolist()
        a, b = spans[first, 0], spans[stop - 1, 1]
        obs = dict(center_seconds=(a + b) / 2, window_seconds=[a, b])
        for index, hand in enumerate(TRACKS):
            choices = [scores[index * len(queries.choices) + j, options].argmax().item()
                       for j, options in enumerate(queries.choices)]
            stage = STAGES[choices[0]]
            events = [e for e, yes in zip(EVENTS[:-1], choices[1:]) if yes] or [UNKNOWN]
            obs[hand] = dict(stage=stage, events=events, distances=boundaries[index])
        observations.append(obs)
    return (assemble(observations, spans), observations,
            dict(decoder='joint_numeric_timing', video=str(video), frames=len(spans), sampling_fps=data.fps,
                 windows=len(ranges),
                 duration_seconds=spans[-1, 1], window_seconds=trained_window))
