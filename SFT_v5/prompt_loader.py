"""Editable joint frame prompts and self-contained checkpoint snapshots."""
import hashlib
import json
from functools import cache
from pathlib import Path
from string import Formatter

import yaml

from .joint_data import STAGES
from .timeline import HERE

PROMPTS = HERE / 'prompts' / 'v5'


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


@cache
def legacy_defaults():
    return load_prompt(HERE / 'prompts' / 'legacy_joint.yaml')


def legacy_prompt(config):
    # Old adapters stored only the rendered main instruction and (sometimes) the spike question.
    prompt = dict(legacy_defaults(), user_prompt=config['prompt'])
    active = set(config['stage_labels']) | set(config['event_labels'])
    prompt['questions'] = {k: v for k, v in prompt['questions'].items() if k in active}
    if 'spike_question' in config and 'PSM hit spikes' in active:
        prompt['questions']['PSM hit spikes'] = config['spike_question']
    return prompt


def prompt_hash(prompt):
    content = json.dumps(prompt, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def check_template(name, text, field=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'Expected nonempty prompt text for {name}')
    required = {field} if field else set()
    found = set()
    for _, key, spec, conversion in Formatter().parse(text):
        if key is not None:
            if spec or conversion or key not in required:
                raise ValueError(f'Invalid placeholder {{{key}}} in {name}')
            found.add(key)
    if found != required:
        raise ValueError(f'Missing {{{field}}} in {name}')


def validate_prompt(prompt, stages, events):
    required = {'system_prompt', 'user_prompt', 'video_frame_prompt', 'frame_prompt', 'questions', 'answer_prompt'}
    if not isinstance(prompt, dict) or set(prompt) - {'stage_choices'} != required:
        raise ValueError(f'Expected prompt keys {sorted(required)} and optional stage_choices')
    check_template('system_prompt', prompt['system_prompt'])
    check_template('video_frame_prompt', prompt['video_frame_prompt'], 'ids')
    check_template('frame_prompt', prompt['frame_prompt'], 'frame')
    check_template('answer_prompt', prompt['answer_prompt'])
    questions = prompt['questions']
    active = set(stages) | set(events)
    allowed = (set(STAGES) if stages else set()) | set(events)
    if not isinstance(questions, dict) or not active <= questions.keys() <= allowed:
        raise ValueError(f'Expected questions for {sorted(active)}')
    for key, text in questions.items():
        check_template(f'questions.{key}', text, 'hand')
    choices = prompt.get('stage_choices', {})
    if 'stage_choices' in prompt:
        if not stages or not isinstance(choices, dict) or not set(stages) <= choices.keys() <= STAGES.keys():
            raise ValueError(f'Expected stage_choices for {stages}')
        for key, text in choices.items():
            check_template(f'stage_choices.{key}', text, 'choices')
    check_template('user_prompt', prompt['user_prompt'], 'stage_choices' if choices else None)


def render_prompt(prompt, stages):
    options = []
    if 'stage_choices' in prompt:
        for key in stages:
            labels = ', '.join(f'{chr(65+i)} = {label}' for i, label in enumerate(STAGES[key]))
            options.append(prompt['stage_choices'][key].format(choices=labels))
    return prompt['user_prompt'].format(stage_choices=' '.join(options))


def save_prompt(path, prompt):
    with Path(path).open('x', encoding='utf-8') as stream:
        yaml.safe_dump(prompt, stream, sort_keys=False, allow_unicode=True, width=120)
