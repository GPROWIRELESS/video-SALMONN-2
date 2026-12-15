"""CPU regression tests. Run from the repository root with .venv/bin/python SFT/test_joint_frames.py."""
import copy
import os
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import event_query_metrics, frame_metrics, validation_rank
from joint_data import (EVENTS, OUTPUT, SCHEMA, SEPARATE_RECORDINGS, STAGES, export_annotations,
                        interval, load_manifest, parse_pair, validate_manifest, validate_target)
from joint_decode import assemble, observations, save_predictions
from joint_frames import FrameHeads, FrameQueries
from joint_overfit import passes
from joint_windows import Settings, Window, supplement, targets, training_schedule, windows
from prepare_data import assign_splits
from timeline import TRACKS, UNKNOWN, read_json


TEST_MANIFEST = Path(os.environ.get('SFT_TEST_MANIFEST', OUTPUT/'manifest.json'))


class Tokenizer:
    def encode(self, text, **kwargs):
        return ['ABCDENY'.index(text)] if len(text) == 1 else [0]


def example():
    return {h: dict(all=[interval(UNKNOWN, 1, 4), interval('reach ring', 5, 8), interval('grab ring', 9, 12)],
                    combined=[interval(UNKNOWN, 1, 4), interval('reach and grab ring', 5, 8),
                              interval('reach and grab ring', 9, 12)],
                    events=[interval(UNKNOWN, 1, 1), interval(EVENTS[0], 2, 9),
                            interval(EVENTS[1], 4, 5), interval(EVENTS[0], 10, 10),
                            interval(UNKNOWN, 11, 12)]) for h in TRACKS}


def ideal_prediction(target, frames, settings, points=None):
    """Probe every endpoint to separate decoder fidelity from sparse sampling."""
    if points is None:
        points = sorted({n for t in target.values() for rows in t.values() for row in rows
                         for n in row['frame_number']})
    questions = FrameQueries(Tokenizer(), settings)
    labels, bounds, _ = targets(target, points, settings)
    logits = torch.zeros((*labels.shape, 7))
    for j, ids in enumerate(questions.choices):
        tokens = torch.tensor(ids)[torch.tensor(labels[..., j])]
        logits[:, :, j].scatter_(-1, tokens.unsqueeze(-1), 20.)
    obs = list(observations(questions, Window(0, frames, points), logits, torch.tensor(bounds)))
    return assemble(obs, frames, settings)


class JointFramesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_spike_question_and_legacy_adapter(self):
        class TextTokenizer:
            def encode(self, text, **kwargs):
                return [text]

        saved = Settings().metadata()
        current = Settings.from_config(saved)
        del saved['spike_question']
        legacy = Settings.from_config(saved)
        new = FrameQueries(TextTokenizer(), current)
        old = FrameQueries(TextTokenizer(), legacy)
        items = ['All Stage', 'Combined Stage', *EVENTS]
        expected = [[f'\n{hand} {item}? Answer:'] for hand in TRACKS for item in items]
        self.assertEqual(old.questions, expected)
        for i, hand in enumerate(TRACKS):
            expected[i * len(items) + items.index('PSM hit spikes')] = [
                f'\nDoes the {hand} PSM make a spike bend or wobble? Answer:']
        self.assertEqual(new.questions, expected)
        self.assertEqual(new.choices, old.choices)

    def test_masks_unknown_stages_and_overlapping_events(self):
        labels, bounds, mask = targets(example(), [1, 4, 5, 10], Settings())
        self.assertEqual(labels.shape, (4, 2, 11))
        np.testing.assert_array_equal(labels[1, 0, :4], [4, 2, 1, 1])
        np.testing.assert_array_equal(bounds[1, 0, :4], [[1, 4], [1, 4], [2, 9], [4, 5]])
        self.assertTrue(mask[:, :, :2].all())
        self.assertFalse(mask[0, :, 2:].any())
        self.assertEqual(bounds[3, 1, 2].tolist(), [10, 10])

    def test_invalid_tracks_and_pair_differences(self):
        t = example()
        data = {k: export_annotations(t, k) for k in STAGES}
        self.assertEqual(parse_pair(data, 12), t)
        data['combined']['left'][2]['events'] = ['wrong spikes']
        with self.assertRaisesRegex(ValueError, 'differ'):
            parse_pair(data, 12)
        for key, row in (('all', interval(UNKNOWN, 1, 5)), ('events', interval(UNKNOWN, 1, 2)),
                         ('events', interval('none', 1, 1)), ('events', interval(UNKNOWN, 0, 1))):
            bad = example()
            bad['right'][key][0] = row
            with self.assertRaises(ValueError):
                validate_target(bad, 12)

    def test_window_grid_edges_and_training_only_supplement(self):
        spans = np.stack([np.arange(423), np.arange(1, 424)], axis=1) / 60.
        schedule = windows(spans, Settings())
        self.assertEqual(schedule[1].queries, (136, 166, 196, 226))
        self.assertEqual((schedule[0].first, schedule[-1].stop), (0, 423))
        points = [q for w in schedule for q in w.queries]
        self.assertEqual(points, sorted(set(points)))
        for w in schedule:
            self.assertTrue(all(w.first < q <= w.stop for q in w.queries))
        extra = supplement(spans, Settings(), schedule, example(), random.Random(42))
        self.assertIn(10, [w.queries[0] for w in extra])
        self.assertNotIn(10, points)
        self.assertEqual(windows(spans[:1], Settings())[0].queries, (1,))

    def test_global_unbounded_frames_and_gradients(self):
        head = FrameHeads(8, Settings())
        for module in head.heads.values():
            torch.nn.init.constant_(module[-1].bias, 5.)
        x = torch.randn(1, 2, 11, 8, requires_grad=True)
        y = head(x, [9000], 240)
        self.assertTrue((y[..., 0] < 8760).all() and (y[..., 1] > 9240).all())
        y.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)
        for h in head.heads.values():
            self.assertGreater(h[-1].weight.grad.abs().sum().item(), 0)

    def test_weighted_ny_ce_and_frame_normalization(self):
        settings = Settings()
        questions = FrameQueries(Tokenizer(), settings)
        weights = dict(event_ce=1., event_frame=1., stage_frame=1.,
                       event_positive={k: i+2. for i,k in enumerate(EVENTS)})
        for frame in (1, 4):
            truth = targets(example(), [frame], settings)
            logits = torch.randn(1, 2, 11, 7, requires_grad=True)
            pred = (torch.tensor(truth[1]).float()+2).requires_grad_()
            losses = questions.losses(logits, pred, truth, 12, weights)
            labels = torch.tensor(truth[0])
            for j, key in enumerate(settings.stages):
                plain = F.cross_entropy(logits[:, :, j].reshape(-1, 7), labels[..., j].flatten())
                torch.testing.assert_close(plain, losses[key+'_ce'])
            ce = F.cross_entropy(logits[:, :, 2:, 5:].reshape(-1, 2), labels[..., 2:].flatten(),
                                 reduction='none')
            factors = torch.where(labels[..., 2:].bool(), torch.arange(2., 11.), 1.).flatten()
            torch.testing.assert_close((ce * factors).sum()/factors.sum(), losses['events_ce'])
            self.assertAlmostEqual(losses['all_frame_loss'].item(), 1.5/12)
            self.assertAlmostEqual(losses['events_frame_loss'].item(), 0 if frame == 1 else 1.5/12)
            losses['loss'].backward()
            self.assertEqual(torch.count_nonzero(logits.grad[..., 2:, :5]), 0)
            np.testing.assert_array_equal(pred.grad.abs().sum(-1).numpy() > 0, truth[2])

    def test_linear_regression_and_old_checkpoint(self):
        saved = Settings().metadata()
        del saved['event_regression']
        old = FrameHeads(8, Settings.from_config(saved))
        head = FrameHeads(8, Settings())
        with torch.no_grad():
            head.heads['events'][-1].weight.zero_()
            head.heads['events'][-1].bias.fill_(-25.)
        old.load_state_dict(head.state_dict())
        x = torch.randn(1, 2, 11, 8)
        pred, previous = head(x, [1234], 240), old(x, [1234], 240)
        torch.testing.assert_close(pred[:, :, :2], previous[:, :, :2])
        self.assertEqual(previous[0, 0, 2, 0].item(), 1234)
        pred[..., 2:, 0].mean().backward()
        self.assertAlmostEqual(head.heads['events'][-1].bias.grad[0].item(), -240., places=4)

    def test_sampled_weights_and_repeats(self):
        settings = Settings()
        spans = np.stack([np.arange(12), np.arange(1, 13)], 1) / 6.
        rows = [dict(id='event', split='train', target=example())]
        for i in range(5):
            idle = example()
            for track in idle.values():
                track['events'] = [interval(UNKNOWN, 1, 12)]
            rows.append(dict(id=str(i), split='train', target=idle))
        times = {r['id']: spans for r in rows}
        args = rows, times, settings
        schedules, extra, stats = training_schedule(*args, random.Random(42), .5)
        self.assertEqual(extra['event'], 1)
        self.assertEqual((stats['positive_windows'], stats['total_windows']), (5, 10))
        self.assertEqual(schedules, training_schedule(*args, random.Random(42), .5)[0])
        for j, key in enumerate(EVENTS):
            y = [label for r in rows for w in schedules[r['id']]
                 for label in targets(r['target'], w.queries, settings)[0][..., 2+j].flatten()]
            counts = stats['events'][key]
            self.assertEqual((counts['positive'], counts['negative']), (sum(y), len(y)-sum(y)))
            self.assertAlmostEqual(counts['weight'], min(10., ((len(y)-sum(y))/sum(y))**.5) if sum(y) else 1.)
        rows[0]['split'] = 'val'
        with self.assertRaises(ValueError):
            training_schedule(*args, random.Random(42), .5)

    def test_classification_and_frame_diagnostics_are_independent(self):
        answers = [dict(frame=q, **{h: dict(events={k: dict(frame_number=[q, q], probability=0.)
                                      for k in EVENTS}) for h in TRACKS}) for q in (1, 4)]
        answers[1]['left']['events'][EVENTS[1]]['probability'] = .8
        result = event_query_metrics(example(), answers, Settings())
        self.assertEqual(result['single_frame_on_positives'], 4)
        self.assertEqual((result['tp'], result['support'], result['predicted']), (1, 4, 1))
        self.assertAlmostEqual(result['mean_positive_probability'], .2)
        no_pos = event_query_metrics(example(), answers[:1], Settings())
        self.assertIsNone(no_pos['median_predicted_offsets_frames'])

    def test_modes_and_output_files(self):
        for mode in ('all', 'combined', 'both'):
            settings = Settings(mode)
            self.assertEqual(Settings.from_config(settings.metadata()), settings)
            actual = ideal_prediction(example(), 12, settings)
            with tempfile.TemporaryDirectory() as tmp:
                save_predictions(Path(tmp), actual, settings)
                for key in settings.stages:
                    path = Path(tmp)/f'stage_vlm_{key}.json'
                    self.assertEqual(read_json(path), export_annotations(example(), key))
                self.assertEqual(len(list(Path(tmp).iterdir())), len(settings.stages))
            self.assertEqual(frame_metrics([(example(), actual)], settings)['selection']['score'], 1.)

    def test_event_scoring_independent_of_stage_and_unknown_included(self):
        truth = example()
        pred = copy.deepcopy(truth)
        pred['left']['all'][0]['label'] = 'grab ring'
        scores = frame_metrics([(truth, pred)], Settings())
        self.assertEqual(scores['event_micro']['f1'], 1.)
        self.assertEqual(scores['stages']['all']['support'], 6)
        self.assertEqual(scores['stages']['all']['tp'], 5)
        self.assertAlmostEqual(scores['selection']['score'], .4*5/6+.4+.2)
        single = frame_metrics([(truth, pred)], Settings('all'))
        self.assertAlmostEqual(single['selection']['score'], .8*5/6+.2)
        self.assertGreater(validation_rank(dict(scores, invalid_recordings=0)),
                           validation_rank(dict(scores, invalid_recordings=1)))
        self.assertTrue(passes(scores['event_micro'], .9, 60))
        self.assertFalse(passes(dict(scores['event_micro'], median_end_error_frames=61), .9, 60))

    def test_separate_recordings_split(self):
        records = [dict(id=k, group=k, target=example(), frames=12)
                   for k in [*SEPARATE_RECORDINGS, *(str(i) for i in range(9))]]
        manifest = dict(schema_version=SCHEMA, all_train=False, recordings=records)
        permutations, others = set(), set()
        for seed in range(50):
            assign_splits(records, seed, False)
            validate_manifest(manifest)
            splits = tuple(r['split'] for r in records)
            self.assertEqual(set(splits[:3]), {'train', 'test', 'val'})
            self.assertEqual([splits.count(k) for k in ('train', 'test', 'val')], [8, 2, 2])
            permutations.add(splits[:3])
            others.add(splits[3:])
        self.assertEqual(len(permutations), 6)
        self.assertGreater(len(others), 1)
        records[0]['split'] = records[1]['split']
        with self.assertRaisesRegex(ValueError, 'different splits'):
            validate_manifest(manifest)
        assign_splits(records, 2025, False)
        expected = [r['split'] for r in records]
        assign_splits(records, 2025, False)
        self.assertEqual(expected, [r['split'] for r in records])
        assign_splits(records, 2025, True)
        self.assertTrue(all(r['split'] == 'train' for r in records))

    def test_checkpoint_ranking_and_resumption(self):
        import logging
        import sys
        from unittest.mock import patch
        from types import SimpleNamespace

        import train
        from timeline import write_json

        class Reader:
            def __len__(self):
                return 12

            def get_frame_timestamp(self, indices):
                return np.stack([indices / 6, (indices+1) / 6], axis=1)

        class Data:
            model = 'toy'
            fps = 10.
            tokenizer = Tokenizer()
            prompt = 'test'

            def settings(self):
                return dict(model=self.model, prompt=self.prompt, fps=10., resolution=[256, 192])

            def open_video(self, path):
                return Reader()

            def encode_frames(self, *args, **kwargs):
                return dict(input_ids=torch.tensor([[0]])), {}

        class TinyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = torch.nn.Identity()
                self.embed = torch.nn.Embedding(7, 8)

            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(last_hidden_state=self.embed(input_ids))

        class TinyModel(torch.nn.Module):
            def __init__(self, _, checkpoint, settings, **kwargs):
                super().__init__()
                self.model = TinyBackbone()
                self.lm_head = torch.nn.Linear(8, 7)
                self.frame_heads = FrameHeads(8, settings)
                if checkpoint:
                    self.load_state_dict(torch.load(checkpoint/'tiny.pt', weights_only=True))

            def get_input_embeddings(self):
                return self.model.embed

            def get_base_model(self):
                return SimpleNamespace(model=self.model, lm_head=self.lm_head, parameters=self.model.parameters)

            def save_pretrained(self, directory):
                directory.mkdir()
                torch.save(self.state_dict(), directory/'tiny.pt')

        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'load_model', TinyModel), \
                patch.object(train, 'VideoInput', return_value=Data()):
            root = Path(tmp)
            manifest = root/'manifest.json'
            records = [dict(id=name, group=name, split=split, target=example(), frames=12, video='toy')
                       for name, split in zip(SEPARATE_RECORDINGS, ('train', 'test', 'val'))]
            write_json(manifest, dict(schema_version=SCHEMA, all_train=False, recordings=records))
            run = root/'run'
            argv = ['train', '--out', str(run), '--manifest', str(manifest)]
            for opts in (['--epochs', '1'], ['--epochs', '2', '--resume']):
                with patch.object(sys, 'argv', argv+opts):
                    train.train(train.arguments(), logging.getLogger('test'))
            for name in ('best', 'best_stage', 'best_event', 'final'):
                self.assertTrue(Path(read_json(run/f'{name}.json')['checkpoint']).is_dir())
            # The one-frame event at frame 10 needs a supplemental update each epoch.
            first = read_json(run/'epoch-1/steps.json')[0]
            second = read_json(run/'epoch-2/steps.json')[0]
            self.assertEqual(first['supplemental_windows'], 1)
            self.assertEqual(first['step'], 2)
            check = read_json(run/'epoch-1/sampling.json')
            self.assertEqual(check['events'][EVENTS[0]]['positive'], 8)
            self.assertEqual(check['events'][EVENTS[0]]['negative'], 2)
            self.assertEqual(check['events'][EVENTS[0]]['weight'], .5)
            self.assertEqual(check['positive_windows'], 2)
            self.assertEqual(read_json(run/'epoch-1/input_config.json')['event_regression'], 'linear')
            self.assertEqual(second['step'], first['step'] + second['optimizer_steps'])
            validation = run/'epoch-2/validation'
            self.assertEqual(read_json(validation/'metrics.json')['invalid_recordings'], 0)
            for mode in STAGES:
                self.assertTrue((validation/records[-1]['id']/f'stage_vlm_{mode}.json').exists())
            for index, (stage, event) in enumerate(((.8, .2), (.55, .8)), start=1):
                write_json(run/f'epoch-{index}/validation/metrics.json', dict(
                    selection=dict(stage=stage, event=event, score=.8*stage+.2*event), invalid_recordings=0))
            train.save_best(run, [run/'epoch-1', run/'epoch-2'], validation=True)
            self.assertEqual(read_json(run/'best.json')['checkpoint'], str(run/'epoch-1'))
            self.assertEqual(read_json(run/'best_event.json')['checkpoint'], str(run/'epoch-2'))

    @unittest.skipUnless(TEST_MANIFEST.exists(), 'Run prepare_data to test the local dataset')
    def test_real_endpoint_round_trip(self):
        records = load_manifest(TEST_MANIFEST)['recordings']
        for r in records:
            with self.subTest(recording=r['id']):
                actual = ideal_prediction(r['target'], r['frames'], Settings())
                scores = frame_metrics([(r['target'], actual)], Settings())
                self.assertEqual(scores['selection']['score'], 1.)
                for hand in TRACKS:
                    for key in Settings().tasks:
                        def canonical(rows):
                            return sorted((row['label'], *row['frame_number']) for row in rows)
                        self.assertEqual(canonical(actual[hand][key]), canonical(r['target'][hand][key]))


if __name__ == '__main__':
    unittest.main()
