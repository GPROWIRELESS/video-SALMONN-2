"""Editable joint frame prompts and self-contained checkpoint snapshots."""
import hashlib
import json
from pathlib import Path
from string import Formatter

import yaml

from .joint_data import EVENTS, STAGES
from .timeline import HERE, TRACKS, read_json

PROMPTS = HERE / 'prompts'


def default_prompt_path(task, model='8B'):
    if model not in ('8B', '32B'):
        # Local SALMONN Pro snapshots can be named by their revision hash.
        config = read_json(Path(model) / 'config.json')['text_config']
        shape = (config.get('hidden_size'), config.get('num_hidden_layers'))
        model = {(4096, 36): '8B', (5120, 64): '32B'}.get(shape)
        if model is None:
            raise ValueError('Unknown model size. Specify --prompt-file for this snapshot.')
    return PROMPTS / f'v5_{model.lower()}' / f'{task}.yaml'


class PromptLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f'Duplicate prompt key near line {node.start_mark.line + 1}')
        return mapping


def load_prompt(path):
    with Path(path).open(encoding='utf-8') as stream:
        prompt = yaml.load(stream, Loader=PromptLoader)
    if not isinstance(prompt, dict):
        raise ValueError(f'{path}: expected a YAML mapping of prompt fields')
    return prompt


def prompt_hash(prompt):
    content = json.dumps(prompt, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def check_template(name, text, *fields):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'Expected nonempty prompt text for {name}')
    required = set(fields)
    found = set()
    for _, key, spec, conversion in Formatter().parse(text):
        if key is not None:
            if spec or conversion or key not in required:
                raise ValueError(f'Invalid placeholder {{{key}}} in {name}')
            if key in ('events', 'stage_choices') and key in found:
                raise ValueError(f'Duplicate placeholder {{{key}}} in {name}')
            found.add(key)
    if found != required:
        raise ValueError(f'Missing placeholders {sorted(required-found)} in {name}')


def _keys(name, obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f'Expected {name} keys {sorted(expected)}')


def _token(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f'Invalid answer token {value!r}')


def stage_options(prompt, key):
    """Map YAML tokens to dataset class indices, independent of YAML key order."""
    block = prompt['stage_choices'][key]
    _keys(key, block, ('title', 'options'))
    check_template(f'{key}.title', block['title'])
    options = block['options']
    if not isinstance(options, dict):
        raise ValueError(f'Expected {key}.options mapping')
    by_label = {}
    for token, item in options.items():
        _token(token)
        _keys(f'{key}.{token}', item, ('label', 'description'))
        label = item['label']
        if label not in STAGES[key] or label in by_label:
            raise ValueError(f'Invalid or duplicate {key} label {label!r}')
        if item['description'] != '':
            check_template(f'{key}.{token}.description', item['description'])
        by_label[label] = (token, item)
    _keys(f'{key} labels', by_label, STAGES[key])
    return [by_label[label] for label in STAGES[key]]


# Event targets have binary indices 0 and 1. The answer text comes from YAML.
EVENT_STATES = ('inactive', 'active')


def answer_tokens(prompt, stages, events):
    groups = [[token for token, _ in stage_options(prompt, k)] for k in stages]
    if events:
        binary = [prompt['event_choices'][k] for k in EVENT_STATES]
        groups.extend(binary for _ in events)
    return groups


def validate_prompt(prompt, stages, events):
    required = {'system_prompt', 'user_prompt', 'video_frame_prompt', 'frame_prompt',
                'answer_prompt', 'query_prompt', 'hands'}
    fields = []
    if stages:
        required.update(('stage_choices', 'stage_format', 'questions'))
        fields.append('stage_choices')
    if events:
        required.update(('event_choices', 'event_format', 'events'))
        fields.extend((*EVENT_STATES, 'events'))
    _keys('prompt', prompt, required)
    check_template('system_prompt', prompt['system_prompt'])
    check_template('video_frame_prompt', prompt['video_frame_prompt'], 'ids')
    check_template('frame_prompt', prompt['frame_prompt'], 'frame')
    check_template('answer_prompt', prompt['answer_prompt'])
    check_template('query_prompt', prompt['query_prompt'], 'question', 'answer')
    check_template('user_prompt', prompt['user_prompt'], *fields)
    _keys('hands', prompt['hands'], TRACKS)
    for hand, text in prompt['hands'].items():
        check_template(hand, text)
    if len(set(prompt['hands'].values())) != len(TRACKS):
        raise ValueError('Hand names must be distinct')
    if stages:
        fmt = prompt['stage_format']
        _keys('stage_format', fmt, ('section', 'option', 'option_separator', 'section_separator'))
        check_template('section', fmt['section'], 'title', 'options')
        check_template('option', fmt['option'], 'token', 'label', 'description')
        if not all(isinstance(fmt[key], str) for key in ('option_separator', 'section_separator')):
            raise ValueError('Expected text separators')
    choices = prompt.get('stage_choices', {})
    if not isinstance(choices, dict) or not set(stages) <= choices.keys() <= STAGES.keys():
        raise ValueError(f'Expected stage choices for {stages}')
    for key in choices:
        stage_options(prompt, key)
    if stages:
        _keys('questions', prompt['questions'], choices)
        for key, text in prompt['questions'].items():
            check_template(f'questions.{key}', text, 'hand')
    if events:
        binary = prompt['event_choices']
        _keys('event_choices', binary, EVENT_STATES)
        for token in binary.values():
            _token(token)
        if len(set(binary.values())) != len(EVENT_STATES):
            raise ValueError('Event tokens must be distinct')
        fmt = prompt['event_format']
        _keys('event_format', fmt, ('entry', 'separator'))
        check_template('event_format.entry', fmt['entry'], 'label', 'description', 'exclude')
        if not isinstance(fmt['separator'], str):
            raise ValueError('Expected text separator for events')
        _keys('events', prompt['events'], events)
        for key, item in prompt['events'].items():
            _keys(key, item, ('label', 'description', 'exclude', 'question'))
            if item['label'] != key:
                raise ValueError(f'Expected event label {key!r}')
            if not item['description'] and item['exclude']:
                raise ValueError(f'Expected a description for {key!r} before exclusions')
            for field in ('description', 'exclude'):
                if item[field] != '':
                    check_template(f'events.{key}.{field}', item[field])
            check_template(f'events.{key}.question', item['question'], 'hand')


def render_prompt(prompt, stages):
    values = dict(prompt.get('event_choices', {}))
    if 'events' in prompt:
        fmt = prompt['event_format']
        entries = (prompt['events'][key] for key in EVENTS)
        values['events'] = fmt['separator'].join(
            fmt['entry'].format(**item) for item in entries if item['description'])
    if stages:
        fmt = prompt['stage_format']
        sections = []
        for key in stages:
            options = [fmt['option'].format(token=token, **item)
                       for token, item in stage_options(prompt, key)]
            sections.append(fmt['section'].format(title=prompt['stage_choices'][key]['title'],
                                                  options=fmt['option_separator'].join(options)))
        values['stage_choices'] = fmt['section_separator'].join(sections)
    return prompt['user_prompt'].format(**values)


def save_prompt(path, prompt):
    with Path(path).open('x', encoding='utf-8') as stream:
        yaml.safe_dump(prompt, stream, sort_keys=False, allow_unicode=True, width=120)
