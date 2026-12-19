"""Prompt snapshots, answer mapping and query order without loading model weights."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

from ..joint_data import EVENTS, STAGES
from ..joint_frames import FrameQueries
from ..joint_windows import Settings, Window, settings_from_args, window_arguments
from ..prompt_loader import answer_tokens, default_prompt_path, load_prompt, prompt_hash, save_prompt
from ..prompt_preview import save_previews
from ..timeline import TRACKS


class PromptTests(unittest.TestCase):
    def test_defaults_and_snapshot(self):
        for task in ('stage', 'event', 'joint'):
            with self.subTest(task=task):
                settings = Settings(task_mode=task)
                template = load_prompt(default_prompt_path(task))
                self.assertEqual(settings.prompt_config, template)
                metadata = settings.metadata()
                self.assertEqual(metadata['prompt_sha256'], prompt_hash(template))
                self.assertEqual(Settings.from_config(metadata), settings)
                self.assertNotIn('{', settings.prompt)
                self.assertNotIn('}', settings.prompt)

    def test_model_specific_templates_and_local_snapshots(self):
        parser = argparse.ArgumentParser()
        window_arguments(parser)
        for size, width, layers in [('8B', 4096, 36), ('32B', 5120, 64)]:
            with TemporaryDirectory() as tmp:
                shape = dict(hidden_size=width, num_hidden_layers=layers)
                (Path(tmp)/'config.json').write_text(json.dumps(dict(text_config=shape)))
                for task in ('stage', 'event', 'joint'):
                    path = default_prompt_path(task, size)
                    self.assertEqual(path.parent.name, 'v5_' + size.lower())
                    self.assertEqual(default_prompt_path(task, tmp), path)
                    args = parser.parse_args(['--model', size, '--task-mode', task])
                    with patch('SFT_v5.joint_windows.load_prompt', wraps=load_prompt) as loader:
                        settings = settings_from_args(args)
                        loader.assert_called_once_with(path)
                    self.assertEqual(settings.prompt_config, load_prompt(path))
                    self.assertEqual(Settings.from_config(settings.metadata()), settings)

    def test_event_definitions_render_once_in_dataset_order(self):
        for task in ('event', 'joint'):
            settings = Settings(task_mode=task)
            template = load_prompt(default_prompt_path(task))
            items = template['events']
            for key in EVENTS:
                item = items[key]
                entry = template['event_format']['entry'].format(**item)
                self.assertEqual(settings.prompt.count(entry), 1)
                self.assertIn(item['description'], entry)
                self.assertIn(item['exclude'], entry)
                self.assertEqual(settings.question('left', key),
                                 item['question'].format(hand=template['hands']['left']))
            template['events'] = dict(reversed(items.items()))
            self.assertEqual(Settings(task_mode=task, prompt_config=template).prompt, settings.prompt)
            self.assertEqual(prompt_hash(template), prompt_hash(settings.prompt_config))

    def test_event_schema_rejects_invalid_fields_and_duplicate_definitions(self):
        for bad in [dict(label=EVENTS[1]), dict(question='Missing hand'), dict(description=None),
                    dict(exclude='{unknown}'), dict(extra=True)]:
            template = load_prompt(default_prompt_path('event'))
            template['events'][EVENTS[0]].update(bad)
            with self.assertRaises(ValueError):
                Settings(task_mode='event', prompt_config=template)
        template = load_prompt(default_prompt_path('event'))
        template['user_prompt'] += '{events}'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            Settings(task_mode='event', prompt_config=template)
        template = load_prompt(default_prompt_path('event'))
        template['events'].pop(EVENTS[-1])
        with self.assertRaises(ValueError):
            Settings(task_mode='event', prompt_config=template)

    def test_requires_complete_snapshot(self):
        saved = Settings().metadata()
        for key in ('prompt_config', 'prompt_sha256'):
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                Settings.from_config({k: v for k, v in saved.items() if k != key})

    def test_preview_uses_training_queries_without_decoding_pixels(self):
        settings = Settings(task_mode='joint')
        template = settings.prompt_config
        data = MagicMock()
        reader = data.open_video.return_value
        reader.__len__.return_value = 1
        reader.get_frame_timestamp.return_value = [[0., .25]]
        data.tokenizer.all_special_ids = []
        data.tokenizer.encode.side_effect = lambda s, **kw: list(map(ord, s))
        data.tokenizer.decode.side_effect = lambda ids, **kw: ''.join(map(chr, ids))
        data.encode_frames.return_value = ({'input_ids': torch.tensor([[ord('*')]])}, {})
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            save_previews(directory, settings, data, dict(video='sample', frames=1))
            self.assertFalse(data.encode_frames.call_args.kwargs['decode'])
            self.assertEqual((directory/'prompt_rendered.txt').read_text(),
                             template['system_prompt'] + '\n\n' + settings.prompt + '\n')
            lines = ['*', template['frame_prompt'].format(frame=1)]
            for hand in TRACKS:
                for item in (*settings.stages, *settings.events):
                    lines.append(template['query_prompt'].format(
                        question=settings.question(hand, item), answer=template['answer_prompt']))
            self.assertEqual((directory/'prompt_example.txt').read_text().splitlines(), lines)

    def test_choice_mapping_uses_config_tokens_in_dataset_order(self):
        template = load_prompt(default_prompt_path('joint'))
        template['event_choices'] = dict(active='1', inactive='0')
        template['hands']['right'] = 'R'
        template['user_prompt'] = '{events}{stage_choices}\n{active}/{inactive}'
        template['questions']['all'] = '{hand} Q'
        block = template['stage_choices']['all']
        by_label = {v['label']: v for v in block['options'].values()}
        options = {str(i): by_label[label] for i, label in enumerate(STAGES['all'])}
        first = options.pop('0')
        first['description'] = 'Start moving.'
        options['Z'] = first
        block['options'] = options
        template['stage_format']['option'] = '{token}/{label}/{description}'
        template['query_prompt'] = '{question} -> {answer}'
        settings = Settings(prompt_config=template)
        self.assertIn(f"Z/{first['label']}/{first['description']}", settings.prompt)
        self.assertTrue(settings.prompt.endswith('1/0'))
        self.assertEqual(settings.question('right', 'all'), 'R Q')
        tokens = answer_tokens(template, settings.stages, settings.events)
        self.assertEqual(tokens[0], list('Z1234'))
        self.assertEqual(tokens[2:], [['0', '1']] * len(EVENTS))
        tokenizer = Mock(all_special_ids=[])
        tokenizer.encode.side_effect = lambda s, **kw: list(map(ord, s))
        queries = FrameQueries(tokenizer, settings)
        self.assertEqual(queries.choices, [list(map(ord, t)) for t in tokens])
        self.assertIn(' -> ', ''.join(map(chr, queries.questions[0])))
        reverse = dict(reversed(options.items()))
        block['options'] = reverse
        self.assertEqual(Settings(prompt_config=template).prompt, settings.prompt)
        self.assertEqual(prompt_hash(template), prompt_hash(settings.prompt_config))

    def test_single_stage_and_invalid_options(self):
        for key, other in [('all', 'combined'), ('combined', 'all')]:
            settings = Settings(task_mode='stage', stage_mode=key)
            choices = settings.prompt_config['stage_choices']
            self.assertIn(choices[key]['title'], settings.prompt)
            self.assertNotIn(choices[other]['title'], settings.prompt)
        for bad in ['invalid', STAGES['all'][1]]:
            source = load_prompt(default_prompt_path('stage'))
            options = source['stage_choices']['all']['options']
            next(v for v in options.values() if v['label'] == STAGES['all'][0])['label'] = bad
            with self.assertRaises(ValueError):
                Settings(task_mode='stage', prompt_config=source)
        source = load_prompt(default_prompt_path('stage'))
        source['stage_choices']['all']['options'].popitem()
        with self.assertRaises(ValueError):
            Settings(task_mode='stage', prompt_config=source)

    def test_reject_bad_event_and_token_ids(self):
        for bad in [dict(active='1', inactive='1'), dict(active=1, inactive=0), dict(active='1')]:
            source = load_prompt(default_prompt_path('event'))
            source['event_choices'] = bad
            with self.assertRaises(ValueError):
                Settings(task_mode='event', prompt_config=source)
        for ids in ([42], [1, 2], []):
            tokenizer = Mock(all_special_ids=[])
            tokenizer.encode.return_value = ids
            with self.assertRaises(ValueError):
                FrameQueries(tokenizer, Settings())

    def test_custom_yaml_and_resume(self):
        parser = argparse.ArgumentParser()
        window_arguments(parser)
        template = load_prompt(default_prompt_path('event'))
        template.update(system_prompt='System.', user_prompt='{events} Line {active}.\nLine {inactive}.',
                        frame_prompt='Q {frame}', answer_prompt='A')
        template['events']['drop ring']['question'] = 'Drop {hand}?'
        template['events'] = dict(reversed(template['events'].items()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'prompt.yaml'
            save_prompt(path, template)
            args = parser.parse_args(['--task-mode', 'event', '--prompt-file', str(path)])
            settings = settings_from_args(args)
            saved = dict(settings.metadata(), prompt=settings.prompt)
            self.assertEqual(settings_from_args(args, saved), settings)
            path.write_bytes(default_prompt_path('event').read_bytes())
            with self.assertRaisesRegex(ValueError, 'original prompt'):
                settings_from_args(args, saved)
            path.unlink()
            args.prompt_file = None
            self.assertEqual(settings_from_args(args, saved), settings)
            saved['prompt_config']['answer_prompt'] = 'tampered'
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                Settings.from_config(saved)

        # Reordering YAML keys must leave the classifier indices and hand order intact.
        tokenizer = Mock(all_special_ids=[])
        tokenizer.encode.side_effect = lambda s, **kw: [ord(s[0])]
        queries = FrameQueries(tokenizer, settings)
        self.assertEqual(tokenizer.encode.call_args_list[0].args[0], '\nDrop left? A')
        data = Mock()
        data.encode_frames.return_value = ({'input_ids': torch.tensor([[0]])}, {})
        _, positions, _ = queries.encode(data, None, Window(0, 10, (7,)), decode=False)
        tokenizer.encode.assert_called_with('\nQ 7', add_special_tokens=False)
        self.assertEqual(data.encode_frames.call_args.kwargs['frame_prompts'], template)
        self.assertEqual(positions, list(range(2, 2+len(TRACKS)*len(EVENTS))))

    def test_reject_invalid_templates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'prompt.yaml'
            path.write_text('questions: {}\nquestions: {}')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_prompt(path)
        template = load_prompt(default_prompt_path('stage'))
        for override in [dict(questions={}), dict(frame_prompt='Frame {id}'),
                         dict(video_frame_prompt='Missing ids'), dict(answer_prompt=''),
                         dict(user_prompt='Missing choices')]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                Settings(task_mode='stage', prompt_config={**template, **override})
