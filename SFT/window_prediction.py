"""Classify visible actions locally and use decoded source frames as interval bounds."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from model_runtime import gpu_inputs
from timeline import EVENTS, STAGES, TRACKS, validate
from timeline_decoder import WindowEventDecoder

WINDOW_SECONDS = 2.0
SCENE_QUESTION = 'Which scene is visible?'
SCENE_OPTIONS = ('The scene shows the robotic ring-transfer task and instruments.',
                'Only a menu, instructions, results screen, or other scene is visible.')
STAGE_QUESTION = ('Look only at the robotic gripper entering from the {hand} side of the image. '
                  'What best describes its action in this short clip?')
STAGE_OPTIONS = ('Approaching or grasping a loose ring.',
                 'Carrying a grasped ring, positioning it on a spike, handing it over, or releasing it.',
                 'Idle, out of view, or no visible ring-directed action by this gripper.')


class IncompleteEventList(ValueError):
    def __init__(self, hand, first, stop, raw):
        super().__init__(f'{hand} event list exhausted its token budget at source frames {first+1}–{stop}')
        self.raw = raw


def add_window(track, first, last, stage, events, idle):
    if stage == 'none' and events == ['none']:
        return
    if track and track[-1]['frame_number'][1] == first - 1 and track[-1]['stage'] == stage:
        row = track[-1]
        if stage != idle or row['events'] == events:
            row['frame_number'][1] = last
            seen = set(row['events'] + events)
            row['events'] = [e for e in EVENTS[:-1] if e in seen] or [idle]
            return
    track.append(dict(frame_number=[first, last], stage=stage, events=events))


def classify(model, data, reader, first, stop, question, options, pixels=None):
    """Rotate option order so a preference for an answer letter cannot decide the class."""
    letters = 'ABC'[:len(options)]
    token_ids = [data.tokenizer.convert_tokens_to_ids(c) for c in letters]
    scores = None
    for offset in range(len(options)):
        ordered = options[offset:] + options[:offset]
        lines = [f'{c}. {label}' for c, label in zip(letters, ordered)]
        prompt = '\n'.join([question, *lines, 'Answer with the letter.'])
        inputs, _ = data.encode_frames(reader, first, stop, question=prompt, decode=pixels is None, reserve=1)
        if pixels is None:
            pixels = inputs['pixel_values_videos']
        inputs['pixel_values_videos'] = pixels
        logits = model(**gpu_inputs(inputs, model), use_cache=False, logits_to_keep=1).logits[0, -1]
        aligned = logits[token_ids].float().roll(offset)
        scores = aligned if scores is None else scores + aligned
    return scores.argmax().item(), pixels


def predict_events(model, data, reader, first, stop, hand, stage, pixels, max_tokens):
    # Supply the known row prefix in the checkpoint's training format. The adapter
    # only has to complete the event list for the observed hand and stage.
    frames = stop - first
    opening = '{"left":[{' if hand == 'left' else '{"left":[],"right":[{'
    prefix = opening + f'"frame_number":[1,{frames}],"stage":{json.dumps(stage)},"events'
    tokenizer = data.tokenizer
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    budget = min(max_tokens, 128)
    inputs, _ = data.encode_frames(reader, first, stop, decode=False, reserve=budget + len(prefix_ids))
    ids = inputs['input_ids']
    inputs['input_ids'] = torch.cat([ids, ids.new_tensor([prefix_ids])], dim=1)
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
    inputs['pixel_values_videos'] = pixels
    decoder = WindowEventDecoder(tokenizer, frames, data.include_unknown)
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    result = model.generate(**gpu_inputs(inputs, model), max_new_tokens=budget, do_sample=False,
                            temperature=None, top_p=None, top_k=None, use_cache=True, logits_to_keep=1,
                            prefix_allowed_tokens_fn=decoder, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    answer = result[0, inputs['input_ids'].shape[1]:].tolist()
    if answer[-1] != eos:
        raise IncompleteEventList(hand, first, stop, tokenizer.decode(answer))
    suffix = tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False)
    return json.loads('{"events' + suffix + '}')['events']


@torch.inference_mode()
def predict_windows(model, data, video, max_tokens, window_seconds=WINDOW_SECONDS):
    if not math.isfinite(window_seconds) or window_seconds <= 0 or max_tokens < 1:
        raise ValueError('Window duration and generation budget must be positive')
    reader = data.open_video(video)
    frames = len(reader)
    if frames < 1:
        raise ValueError(f'Empty video: {video}')
    timestamps = reader.get_frame_timestamp(np.arange(frames))
    starts = timestamps[:, 0].astype(float)
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(starts) < 0):
        raise ValueError('Expected finite, ordered video timestamps')
    idle = 'unknown' if data.include_unknown else 'none'
    stages = (*STAGES[:2], idle)
    timeline = {hand: [] for hand in TRACKS}
    answers = []
    first = 0
    while first < frames:
        stop = max(first + 1, int(np.searchsorted(starts, starts[first] + window_seconds)))
        scene, pixels = classify(model, data, reader, first, stop, SCENE_QUESTION, SCENE_OPTIONS)
        workspace_visible = scene == 0
        report = dict(frame_number=[first + 1, stop], workspace_visible=workspace_visible)
        for hand in TRACKS:
            stage, events = idle, []
            if workspace_visible:
                choice, _ = classify(model, data, reader, first, stop, STAGE_QUESTION.format(hand=hand),
                                     STAGE_OPTIONS, pixels)
                stage = stages[choice]
                events = predict_events(model, data, reader, first, stop, hand, stage, pixels, max_tokens)
            events = events or [idle]
            report[hand] = dict(stage=stage, events=events)
            add_window(timeline[hand], first+1, stop, stage, events, idle)
        answers.append(report)
        first = stop
    validate(timeline, frames)
    metadata = dict(video=str(Path(video).resolve()), frames=frames, source_fps=float(reader.get_avg_fps()),
                    duration_seconds=float(timestamps[-1, 1] - starts[0]), decoder='window_labels',
                    window_seconds=window_seconds, windows=len(answers), scene_question=SCENE_QUESTION,
                    scene_options=SCENE_OPTIONS, stage_question=STAGE_QUESTION, stage_options=STAGE_OPTIONS,
                    event_decoder='checkpoint_event_list')
    return timeline, answers, metadata
