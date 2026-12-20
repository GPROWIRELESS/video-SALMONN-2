"""Exercise V5 export, evaluation, ranking and replay without video or model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from ..decode_config import DecodeConfig, Decoding
from ..evaluate import evaluate
from ..joint_data import STAGES, interval
from ..joint_decode import _pipeline_rows, observations
from ..joint_windows import Settings, Window
from ..replay import replay
from ..tb_metrics import epoch_scalars
from ..timeline import TRACKS, UNKNOWN, read_json, write_json
from ..train import save_best


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = Settings(task_mode='joint')
        self.model = SimpleNamespace(frame_heads=SimpleNamespace(settings=self.settings), eval=Mock())
        self.decoding = Decoding('temporal', DecodeConfig(
            stage_method='probability', event_thresholds={'ring bounce': [.7, .4]}))
        self.window = Window(0, 20, (2, 6, 10, 14, 18))
        choices = [list(range(len(STAGES[k]))) for k in self.settings.stages]
        choices.extend([[0, 1]] * len(self.settings.events))
        self.queries = SimpleNamespace(settings=self.settings, choices=choices)
        self.logits = torch.zeros(5, 2, len(choices), 5)
        self.logits[..., 0] = 8.
        # A one-query class switch and one isolated event on the left hand.
        self.logits[2, 0, [0, -1], 1] = 16.
        self.bounds = torch.tensor([1., 20.]).expand(5, 2, len(choices), 2)
        target = {h: {k: [interval(STAGES[k][0], 1, 20)] for k in self.settings.stages}
                  for h in TRACKS}
        for h in TRACKS:
            target[h]['events'] = [interval(UNKNOWN, 1, 20)]
        self.record = dict(id='clip', frames=20, source_fps=16., video='clip.mp4', target=target)

    def collect(self):
        rows = list(observations(self.queries, self.window, self.logits, self.bounds))
        stats = dict(**self.settings.metadata(), video='clip.mp4', frames=20, query_frames=len(rows))
        return rows, stats

    def test_pipeline_overlaps_windows_and_drains_in_order(self):
        from threading import Event
        second_started = Event()
        second = Window(20, 40, (22, 26, 30, 34, 38))

        def hidden(model, data, reader, window, item, io):
            self.assertIs(window, item)
            if window is second:
                second_started.set()
            return self.logits, self.bounds

        def project(model, window, logits, bounds):
            self.assertTrue(torch.is_inference_mode_enabled())
            if window is self.window:
                self.assertTrue(second_started.wait(5))
            return logits, bounds

        self.queries.hidden_states = hidden
        self.queries.project = project
        schedule = [self.window, second]
        rows = list(_pipeline_rows(self.model, self.queries, None, None, schedule, iter(schedule), None))
        expected = [row for w in schedule for row in observations(self.queries, w, self.logits, self.bounds)]
        self.assertEqual(rows, expected)

    def test_pipeline_reports_last_window_error(self):
        self.queries.hidden_states = Mock(return_value=(self.logits, self.bounds))
        self.queries.project = Mock(side_effect=ValueError('invalid window'))
        with self.assertRaisesRegex(ValueError, 'invalid window'):
            list(_pipeline_rows(self.model, self.queries, None, None, [self.window], [None], None))

    def test_dual_eval_one_pass_and_replay(self):
        run = self.root/'checkpoints'
        epoch = run/'epoch-1'
        dest = epoch/'validation'
        write_json(epoch/'input_config.json', {**self.settings.metadata(), **self.decoding.metadata()})
        rows, stats = self.collect()
        with patch('SFT_v5.predict.collect_queries', return_value=(rows, stats)) as forward:
            metrics = evaluate(self.model, None, [self.record], dest, decoding=self.decoding)
        forward.assert_called_once()
        self.assertEqual(metrics['invalid_recordings'], 0)
        self.assertEqual(metrics['selection']['stage'], 1.)
        self.assertEqual(metrics['event_micro']['predicted'], 0)
        original = read_json(dest/'metrics_original.json')
        self.assertLess(original['selection']['stage'], 1.)
        self.assertEqual(original['event_micro']['predicted'], 1)
        self.assertEqual(metrics['recordings'][0]['event_queries'], original['recordings'][0]['event_queries'])
        self.assertEqual(metrics['recordings'][0]['event_queries']['predicted'], 1)
        values = epoch_scalars(1, [dict(optimizer_steps=1, loss=1.)], {}, metrics)
        self.assertEqual(values['decode/temporal/stage'], 1.)
        self.assertEqual(values['decode/original/events_segments'], 1)
        self.assertEqual(save_best(run, [epoch], True), epoch)
        for pointer in ('best', 'best_stage', 'best_event'):
            self.assertEqual(read_json(run/f'{pointer}.json')['decoder_mode'], 'temporal')
        clip = dest/'clip'
        saved = read_json(clip/'window_answers.json')
        self.assertEqual(saved, rows)
        for row in saved:
            for hand in TRACKS:
                for stage in self.settings.stages:
                    obs = row[hand][stage]
                    dist = obs['probabilities']
                    self.assertEqual(set(dist), set(STAGES[stage]))
                    self.assertAlmostEqual(sum(dist.values()), 1., places=5)
                    self.assertEqual(dist[obs['label']], obs['confidence'])
        self.assertEqual(saved[2]['left']['all']['label'], STAGES['all'][1])
        self.assertGreater(saved[2]['left']['events']['ring bounce']['probability'], .99)
        out = self.root/'replay'
        args = SimpleNamespace(source=clip/'window_answers.json', out=out, verify_original=True,
                               decoder='original', decoder_file=None, sweep=False)
        replay(args)
        self.assertEqual(DecodeConfig.load(out/'decoder.yaml'), self.decoding.temporal)
        self.assertEqual(Settings.from_config(read_json(out/'input_config.json')), self.settings)
        for key in self.settings.stages:
            name = f'stage_vlm_{key}.json'
            self.assertEqual(read_json(out/name), read_json(clip/'original'/name))
            self.assertEqual(read_json(out/'temporal'/name), read_json(clip/name))

    def test_invalid_recordings_are_penalized_in_both_modes(self):
        with patch('SFT_v5.predict.collect_queries', side_effect=ValueError('video error')):
            scores = evaluate(self.model, None, [self.record], self.root, decoding=Decoding('original'))
        self.assertEqual(scores['invalid_recordings'], 1)
        self.assertEqual(read_json(self.root/'metrics_temporal.json')['invalid_recordings'], 1)
        for result in scores['comparison'].values():
            self.assertEqual(result['selection']['score'], 0.)
        self.assertEqual(read_json(self.root/'clip/generation.json')['error'], 'video error')
        self.logits[1, 0, 1, 1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.collect()

    def test_saved_decoder_and_overrides(self):
        saved = self.decoding.metadata()
        args = SimpleNamespace(decoder=None, decoder_file=None)
        self.assertEqual(Decoding.from_args(args, saved), self.decoding)
        args.decoder_file = self.root/'custom.yaml'
        args.decoder = 'original'
        other = DecodeConfig(stage_radius_seconds=.25)
        other.save(args.decoder_file)
        self.assertEqual(Decoding.from_args(args, saved), Decoding('original', other))
        self.assertEqual(self.decoding.metadata(), saved)
        for invalid in ('bad_key: 1', 'stage_method: median', 'event_radius: 1.5',
                        'event_on: 0.2\nevent_off: 0.6', 'event_off: .2\nevent_off: .1',
                        'event_thresholds: {bogus: [.8, .5]}'):
            args.decoder_file.write_text(invalid)
            with self.assertRaises(ValueError):
                Decoding.from_args(args, saved)


if __name__ == '__main__':
    unittest.main()
