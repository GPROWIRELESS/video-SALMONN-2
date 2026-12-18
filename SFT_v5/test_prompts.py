"""Prompt snapshots, compatibility and query order without loading model weights."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from .joint_data import EVENTS
from .joint_frames import FrameQueries
from .joint_windows import Settings, Window, settings_from_args, window_arguments
from .prompt_loader import PROMPTS, legacy_defaults, load_prompt, prompt_hash, save_prompt
from .timeline import TRACKS


class PromptTests(unittest.TestCase):
    def test_defaults_and_snapshot(self):
        for task in ('stage', 'event', 'joint'):
            with self.subTest(task=task):
                settings = Settings(task_mode=task)
                template = load_prompt(PROMPTS/f'{task}.yaml')
                self.assertEqual(settings.prompt_config, template)
                metadata = settings.metadata()
                self.assertEqual(metadata['prompt_sha256'], prompt_hash(template))
                self.assertEqual(Settings.from_config(metadata), settings)
                if not settings.stages:
                    self.assertEqual(settings.prompt, template['user_prompt'])

    def test_restore_historical_questions(self):
        # A historical checkpoint stored the main instruction and optionally a spike question.
        for task in ('stage', 'event', 'joint'):
            with self.subTest(task=task):
                saved = Settings(task_mode=task).metadata()
                del saved['prompt_sha256'], saved['prompt_config']
                saved.update(prompt='Historical instruction.', spike_question='Spike {hand}?')
                restored = Settings.from_config(saved)
                self.assertEqual(restored.prompt, saved['prompt'])
                self.assertEqual(Settings.from_config(restored.metadata()), restored)
                if restored.events:
                    self.assertEqual(restored.question('right', 'PSM hit spikes'), 'Spike right?')
                    self.assertEqual(restored.prompt_config['questions']['ring bounce'],
                                     legacy_defaults()['questions']['ring bounce'])

    def test_custom_yaml_and_resume(self):
        parser = argparse.ArgumentParser()
        window_arguments(parser)
        template = load_prompt(PROMPTS/'event.yaml')
        template.update(system_prompt='System.', user_prompt='Line 1.\nLine 2.',
                        frame_prompt='Q {frame}', answer_prompt='A')
        template['questions']['drop ring'] = 'Drop {hand}?'
        template['questions'] = dict(reversed(template['questions'].items()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'prompt.yaml'
            save_prompt(path, template)
            args = parser.parse_args(['--task-mode', 'event', '--prompt-file', str(path)])
            settings = settings_from_args(args)
            saved = dict(settings.metadata(), prompt=settings.prompt)
            self.assertEqual(settings_from_args(args, saved), settings)
            path.write_bytes((PROMPTS/'event.yaml').read_bytes())
            with self.assertRaisesRegex(ValueError, 'original prompt'):
                settings_from_args(args, saved)
            path.unlink()
            args.prompt_file = None
            self.assertEqual(settings_from_args(args, saved), settings)
            saved['prompt_config']['answer_prompt'] = 'tampered'
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                Settings.from_config(saved)

        # Reordering YAML keys must leave the classifier indices and hand order intact.
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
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
        template = load_prompt(PROMPTS/'stage.yaml')
        for override in [dict(questions={}), dict(frame_prompt='Frame {id}'),
                         dict(video_frame_prompt='Missing ids'), dict(answer_prompt=''),
                         dict(user_prompt='Missing choices')]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                Settings(task_mode='stage', prompt_config={**template, **override})
