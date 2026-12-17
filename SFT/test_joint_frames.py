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
from joint_decode import assemble, observations, prediction_files, save_predictions
from joint_frames import FrameHeads, FrameQueries, replica_windows
from joint_overfit import passes, summarize
from joint_windows import (Settings, Window, settings_from_args, supplement, targets, training_schedule,
                           window_arguments, windows)
from prepare_data import assign_splits
from prompt_loader import PROMPTS, load_prompt, save_prompt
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

    def test_replica_schedule(self):
        a, b, c = (Window(i, i+4, (i+1,)) for i in range(3))
        order = [a, a, b, c, a]
        self.assertEqual(list(replica_windows(order, 2, 0)), [(a, 1.), (b, 1.), (a, 2.)])
        self.assertEqual(list(replica_windows(order, 2, 1)), [(a, 1.), (c, 1.), (a, 0.)])

    def test_batched_vision_attention(self):
        import model_runtime  # Registers the local Pro modules.
        from qwenvl.model.modeling_qwen3_vl import Qwen3VLVisionAttention, Qwen3VLVisionConfig
        from unittest.mock import patch

        config = Qwen3VLVisionConfig(hidden_size=32, num_heads=4)
        config._attn_implementation = 'sdpa'
        attention = Qwen3VLVisionAttention(config).eval()
        x, pos = torch.randn(36, 32), torch.randn(36, 8)
        lengths = torch.tensor([0, 12, 24, 36])
        opts = dict(position_embeddings=(pos.cos(), pos.sin()))
        with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as op:
            reference = attention(x, lengths, **opts)
            self.assertEqual(op.call_count, 3)
            op.reset_mock()
            actual = attention(x, lengths, frame_batch_size=2, **opts)
            self.assertEqual(op.call_count, 2)
            torch.testing.assert_close(reference, actual)
        x[12:] += 5
        torch.testing.assert_close(actual[:12], attention(x, lengths, frame_batch_size=2, **opts)[:12])

    def test_async_window_order(self):
        from types import SimpleNamespace
        from threading import Event
        from visual_cache import WindowIO

        next_started = Event()
        def encode(data, reader, w, decode):
            if w == 2:
                next_started.set()
            if w == 3:
                raise ValueError('reader error')
            return {'id': w}, [], {}
        io = WindowIO(SimpleNamespace(encode=encode), None, None, prefetch=True)
        with io.prepare([1, 2, 3]) as iterator:
            self.assertEqual(next(iterator).inputs['id'], 1)
            self.assertTrue(next_started.wait(5))
            self.assertEqual(next(iterator).inputs['id'], 2)
            with self.assertRaisesRegex(ValueError, 'reader error'):
                next(iterator)

    def test_feature_lru_accounts_for_storage_and_recency(self):
        from visual_cache import FeatureLRU, storage_bytes
        shared = torch.zeros(8)
        features = ((shared[:1],), [shared[2:5]])
        self.assertEqual(storage_bytes(features), 32)
        cache = FeatureLRU(64)
        cache.put('a', features)
        cache.put('b', ((torch.zeros(8),), []))
        self.assertIs(cache.get('a'), features)
        cache.put('c', ((torch.ones(8),), []))
        self.assertIsNone(cache.get('b'))
        self.assertEqual(cache.used, 64)
        cache.put('c', ((torch.ones(3),), []))
        cache.put('large', ((torch.ones(50),), []))
        self.assertEqual(cache.used, 44)
        self.assertIsNone(cache.get('large'))

    def test_hybrid_cache_and_disk_cap(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from visual_cache import CacheLimits, WindowIO
        queries = SimpleNamespace(encode=lambda *args, **kwargs: ({}, [], {}))
        first, second = Window(0, 6, (1,)), Window(1, 7, (2,))
        features = ((torch.ones(4, 8),), [torch.zeros(4, 8)])
        limits = CacheLimits(ram_bytes=256, disk_bytes=70000)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'visual-v1'/'snapshot'/'recording'
            directory.mkdir(parents=True)
            io = WindowIO(queries, None, None, directory, limits=limits)
            with io.prepare([first, second, second, first]) as items:
                one, two = next(items), next(items)
                io.store(one.path, features)
                with self.assertLogs(level='WARNING'):
                    io.store(two.path, features)
                self.assertTrue(one.path.exists())
                self.assertFalse(two.path.exists())
                with patch('visual_cache._load', side_effect=AssertionError('RAM hit should skip disk')):
                    self.assertEqual(next(items).source, 'ram')
                # The entry read from scratch is promoted into the LRU.
                self.assertEqual(next(items).source, 'disk')
            fresh = WindowIO(queries, None, None, directory, limits=limits)
            with fresh.prepare([first, first]) as items:
                self.assertEqual([item.source for item in items], ['disk', 'ram'])

    def test_shared_scratch_quota(self):
        from unittest.mock import patch
        import scratch_quota
        from timeline import write_json
        from visual_cache import CacheLimits, _load, _save

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'visual-v1'
            first, second = root/'30fps'/'rec'/'a.pt', root/'60fps'/'rec'/'b.pt'
            for path in (first, second):
                path.parent.mkdir(parents=True)
            db = Path(tmp)/'quota.json'
            group = str(os.getegid())
            features = ((torch.ones(4, 8),), [torch.zeros(4, 8)])
            # One small serialized window reserves 17 filesystem blocks.
            block = 17 * 4096
            limits = CacheLimits(disk_bytes=10 * block, scratch_reserve=2 * block)
            write_json(db, {group: {'/scratch': dict(used=7*block, limit=10*block, state='OK')}})
            with patch.object(scratch_quota, 'QUOTA_DB', db):
                self.assertTrue(_save(first, features, limits))
                ledger = root/'.reserved_bytes'
                self.assertEqual(int(ledger.read_text()), block)
                # A different run sharing the same quota report cannot spend it twice.
                other = CacheLimits(disk_bytes=10 * block, scratch_reserve=2 * block)
                with self.assertLogs(level='WARNING'):
                    self.assertFalse(_save(second, features, other))
                self.assertFalse(second.exists())
                self.assertEqual(int(ledger.read_text()), block)
                torch.testing.assert_close(_load(first), features)

                stamp = db.stat().st_mtime_ns + 1_000_000_000
                write_json(db, {group: {'/scratch': dict(used=0, limit=10*block, state='OK')}})
                os.utime(db, ns=(stamp, stamp))
                with self.assertLogs(level='WARNING'), patch.object(scratch_quota.shutil, 'disk_usage') as usage:
                    usage.return_value.free = 2*block
                    self.assertFalse(_save(second, features, other))
                self.assertTrue(_save(second, features, other))
                with self.assertLogs(level='WARNING'):
                    os.utime(db, (1, 1))
                    self.assertFalse(limits.reserve(first, 256))
                    db.unlink()
                    self.assertFalse(limits.reserve(first, 256))
                self.assertEqual(int(ledger.read_text()), 2*block)

    def test_stage_validation_ram_across_epochs_when_disk_full(self):
        from types import SimpleNamespace
        from visual_cache import CacheLimits, FeatureLRU, WindowIO
        queries = SimpleNamespace(encode=lambda *args, **kwargs: ({}, [], {}))
        windows = [Window(0, 6, (1,)), Window(1, 7, (2,))]
        features = ((torch.ones(4, 8),), [torch.zeros(4, 8)])
        limits = CacheLimits(disk_bytes=1, retained=FeatureLRU(256))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'visual-v1'/'snapshot'/'recording'
            directory.mkdir(parents=True)
            for epoch in range(3):
                io = WindowIO(queries, None, None, directory, prefetch=True, limits=limits)
                with self.assertLogs(level='WARNING'), io.prepare(windows) as items:
                    sources = []
                    for item in items:
                        sources.append(item.source)
                        if item.source == 'miss':
                            io.store(item.path, features)
                self.assertEqual(sources, ['ram' if epoch else 'miss', 'miss'])
                self.assertEqual(limits.retained.used, 256)
                self.assertFalse(list(directory.glob('*.pt')))

    def test_visual_cache_round_trip(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        settings = Settings(task_mode='event')
        queries = FrameQueries(Tokenizer(), settings)
        window = Window(0, 4, (1,))
        features = ((torch.randn(4, 8),), [torch.randn(4, 8) for _ in range(3)])
        visual = torch.nn.Identity().eval()
        backbone = Mock(visual=visual)
        backbone.get_video_features.return_value = features
        backbone.return_value = SimpleNamespace(last_hidden_state=torch.randn(1, 32, 8))
        base = SimpleNamespace(model=backbone, lm_head=torch.nn.Linear(8, 7))
        model = SimpleNamespace(get_base_model=lambda: base, frame_heads=FrameHeads(8, settings),
                                get_input_embeddings=lambda: torch.nn.Embedding(7, 8))
        data = Mock(prompt='test')
        def encode(*args, decode, **kwargs):
            inputs = dict(input_ids=torch.tensor([[0]]), video_grid_thw=torch.tensor([[1, 4, 4]]))
            if decode:
                inputs['pixel_values_videos'] = torch.ones(1)
            return inputs, {}
        data.encode_frames.side_effect = encode
        with tempfile.TemporaryDirectory() as tmp:
            from visual_cache import WindowIO, recording_cache, feature_root
            source = Path(tmp)/'video.mp4'
            source.write_bytes(b'video')
            data.model, data.fps, data.resolution = tmp, 60., [256, 192]
            data.processor.to_dict.return_value = {'merge_size': 2}
            root = feature_root(tmp, data)
            self.assertNotEqual(root, feature_root(tmp, data, 2))
            directory = recording_cache(root, source)
            for hit in (False, True):
                # A fresh pipeline per epoch must reuse the previous epoch's complete file.
                io = WindowIO(queries, data, None, directory, prefetch=True)
                with io.prepare([window]) as items:
                    item, = items
                    queries.forward(model, data, None, window, item, io)
                self.assertEqual(data.encode_frames.call_args.kwargs['decode'], not hit)
                torch.testing.assert_close(backbone.call_args.kwargs['cached_video_features'], features)
                self.assertNotIn('pixel_values_videos', backbone.call_args.kwargs)
            backbone.get_video_features.assert_called_once()
            self.assertFalse(list(directory.glob('*.part')))
            data.fps = 30.
            self.assertNotEqual(feature_root(tmp, data), root)
            source.write_bytes(b'new video')
            self.assertNotEqual(recording_cache(root, source), directory)

    def test_spike_question_and_legacy_adapter(self):
        class TextTokenizer:
            def encode(self, text, **kwargs):
                return [text]

        saved = Settings().metadata()
        del saved['task_mode']
        current = Settings.from_config(saved)
        self.assertEqual(current, Settings())
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            Settings.from_config(dict(saved, task_mode='event'))
        # Historical adapters stored the main text and an optional spike question.
        saved['prompt'] = current.prompt
        saved['spike_question'] = saved.pop('prompt_config')['questions']['PSM hit spikes']
        del saved['prompt_sha256']
        self.assertEqual(FrameQueries(TextTokenizer(), Settings.from_config(saved)).questions,
                         FrameQueries(TextTokenizer(), current).questions)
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

    def test_task_cli_defaults_and_ignored_event_granularity(self):
        import argparse
        parser = argparse.ArgumentParser()
        window_arguments(parser)
        self.assertEqual(settings_from_args(parser.parse_args([])), Settings())
        for stage in ('all', 'combined', 'both'):
            args = parser.parse_args(['--task-mode', 'event', '--stage-mode', stage])
            self.assertEqual(settings_from_args(args), Settings(task_mode='event'))
        with self.assertRaisesRegex(ValueError, 'task mode'):
            Settings(task_mode='invalid')

    def test_custom_prompt_snapshot_and_resume(self):
        import argparse
        from unittest.mock import Mock

        parser = argparse.ArgumentParser()
        window_arguments(parser)
        args = parser.parse_args(['--task-mode', 'event'])
        template = load_prompt(PROMPTS/'event.yaml')
        template.update(system_prompt='Observe.', user_prompt='Rules:\nExample 1.\nExample 2.',
                        frame_prompt='Frame #{frame}', answer_prompt='Result:')
        template['questions']['drop ring'] = 'Did {hand} drop it?'
        template['questions'] = dict(reversed(template['questions'].items()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'my event.yaml'
            save_prompt(path, template)
            args.prompt_file = path
            settings = settings_from_args(args)
            saved = dict(settings.metadata(), prompt=settings.prompt)
            self.assertEqual(settings.prompt, template['user_prompt'])
            self.assertEqual(settings_from_args(args, saved), settings)
            path.write_text((PROMPTS/'event.yaml').read_text())
            with self.assertRaisesRegex(ValueError, 'original prompt'):
                settings_from_args(args, saved)
            path.unlink()
            args.prompt_file = None
            self.assertEqual(settings_from_args(args, saved), settings)
            restored = Settings.from_config(saved)
            self.assertEqual(restored, settings)
            saved['prompt_config']['answer_prompt'] = 'tampered'
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                Settings.from_config(saved)

        # YAML order must never change the output head or the supervised positions.
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        queries = FrameQueries(tokenizer, restored)
        self.assertEqual(tokenizer.encode.call_args_list[0].args[0], '\nDid left drop it? Result:')
        data = Mock(prompt=restored.prompt)
        data.encode_frames.return_value = ({'input_ids': torch.tensor([[0]])}, {})
        _, positions, _ = queries.encode(data, None, Window(0, 10, (7,)), decode=False)
        tokenizer.encode.assert_called_with('\nFrame #7', add_special_tokens=False)
        self.assertEqual(data.encode_frames.call_args.kwargs['frame_prompts'], template)
        self.assertEqual(positions, list(range(2, 2+len(TRACKS)*len(EVENTS))))

    def test_prompt_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'prompt.yaml'
            for text in ('', 'questions: {}\nquestions: {}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_prompt(path)
        template = load_prompt(PROMPTS/'stage.yaml')
        for override in [dict(questions={}), dict(frame_prompt='Frame {id}'),
                         dict(video_frame_prompt='Missing ids'), dict(answer_prompt=''),
                         dict(user_prompt='Missing choices')]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                Settings(task_mode='stage', prompt_config={**template, **override})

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
        event_only = Settings(task_mode='event')
        self.assertEqual((schedules, extra, stats), training_schedule(rows, times, event_only, random.Random(42), .5))
        stage_only = Settings(task_mode='stage')
        stages, supplements, stage_stats = training_schedule(rows, times, stage_only, random.Random(42), .9)
        self.assertEqual(stage_stats['total_windows'], len(rows))
        self.assertEqual(stage_stats['repeated_windows'], 0)
        self.assertNotIn('events', stage_stats)
        for r in rows:
            self.assertEqual(stages[r['id']], windows(spans, stage_only))
            self.assertEqual(supplements[r['id']], 0)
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
        for task in ('joint', 'stage', 'event'):
            for mode in ('all', 'combined', 'both'):
                with self.subTest(task=task, stage=mode), tempfile.TemporaryDirectory() as tmp:
                    settings = Settings(mode, task_mode=task)
                    self.assertEqual(Settings.from_config(settings.metadata()), settings)
                    stages = () if task == 'event' else tuple(STAGES) if mode == 'both' else (mode,)
                    keys = stages if task == 'stage' else (*stages, 'events')
                    self.assertEqual(settings.tasks, keys)
                    self.assertEqual('stage' in settings.prompt.lower(), task != 'event')
                    self.assertEqual('event' in settings.prompt.lower(), task != 'stage')
                    actual = ideal_prediction(example(), 12, settings)
                    expected = {hand: {k: tracks[k] for k in keys} for hand, tracks in example().items()}
                    self.assertEqual(actual, expected)
                    if task != 'joint':
                        with self.assertRaises(ValueError):
                            validate_target(actual, 12)
                    save_predictions(Path(tmp), actual, settings)
                    files = prediction_files(actual, settings)
                    self.assertEqual(files, prediction_files(example(), settings))
                    self.assertEqual(tuple(files), stages or ('events',))
                    self.assertEqual(len(list(Path(tmp).iterdir())), len(files))
                    for key, data in files.items():
                        path = Path(tmp)/('events.json' if key == 'events' else f'stage_vlm_{key}.json')
                        self.assertEqual(read_json(path), data)
                        self.assertEqual(data, export_annotations(expected, key))
                        for row in data['left']:
                            if task != 'joint':
                                self.assertEqual(set(row), {'frame_number', 'events' if task == 'event' else 'stage'})
                    metrics = frame_metrics([(example(), actual)], settings)
                    self.assertEqual(metrics['selection']['score'], 1.)
                    self.assertEqual('event_micro' in metrics, task != 'stage')
                    self.assertEqual('stage' in metrics['selection'], task != 'event')
                    self.assertEqual('event' in metrics['selection'], task != 'stage')

    def test_enabled_questions_losses_and_gradients(self):
        points = [1, 4, 10]
        joint = targets(example(), points, Settings())
        for task in ('joint', 'stage', 'event'):
            for mode in ('both', 'all', 'combined'):
                with self.subTest(task=task, stage=mode):
                    settings = Settings(mode, task_mode=task)
                    questions = FrameQueries(Tokenizer(), settings)
                    columns = [list(STAGES).index(k) for k in settings.stages]
                    weights = {}
                    if task != 'event':
                        weights['stage_frame'] = 2.
                    if task != 'stage':
                        columns.extend(range(2, 11))
                        weights.update(event_ce=3., event_frame=4., event_positive=dict.fromkeys(EVENTS, 1.))
                    self.assertEqual(len(questions.questions), 2 * len(columns))
                    truth = targets(example(), points, settings)
                    for actual, original in zip(truth, joint):
                        np.testing.assert_array_equal(actual, original[:, :, columns])
                    heads = FrameHeads(8, settings)
                    self.assertEqual(tuple(heads.heads), settings.tasks)
                    states = torch.randn(*truth[0].shape, 8, requires_grad=True)
                    pred = heads(states, points, 12)
                    logits = torch.randn(*truth[0].shape, 7, requires_grad=True)
                    losses = questions.losses(logits, pred, truth, 12, weights)
                    self.assertEqual(set(losses), {'loss'} | {k+s for k in settings.tasks
                                                             for s in ('_ce', '_frame_loss')})
                    expected = 0.
                    if task != 'event':
                        expected += sum(losses[k+'_ce'] + 2*losses[k+'_frame_loss']
                                        for k in settings.stages) / len(settings.stages)
                    if task != 'stage':
                        expected += 3*losses['events_ce'] + 4*losses['events_frame_loss']
                    torch.testing.assert_close(losses['loss'], expected)
                    losses['loss'].backward()
                    self.assertGreater(logits.grad.abs().sum(), 0)
                    for head in heads.heads.values():
                        self.assertGreater(head[-1].weight.grad.abs().sum(), 0)

    def test_event_only_negative_window(self):
        settings = Settings(task_mode='event')
        truth = targets(example(), [1], settings)
        pred = torch.randn(1, 2, 9, 2, requires_grad=True)
        logits = torch.randn(1, 2, 9, 7, requires_grad=True)
        weights = dict(event_ce=1., event_frame=1., event_positive=dict.fromkeys(EVENTS, 1.))
        losses = FrameQueries(Tokenizer(), settings).losses(logits, pred, truth, 12, weights)
        self.assertEqual(losses['events_frame_loss'].item(), 0)
        losses['loss'].backward()
        self.assertEqual(torch.count_nonzero(pred.grad), 0)
        self.assertGreater(logits.grad.abs().sum(), 0)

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
        stage = frame_metrics([(truth, pred)], Settings(task_mode='stage'))
        self.assertAlmostEqual(stage['selection']['score'], (5/6 + 1)/2)
        pred['left']['events'] = [interval(UNKNOWN, 1, 12)]
        event = frame_metrics([(truth, pred)], Settings(task_mode='event'))
        self.assertAlmostEqual(event['selection']['score'], 2/3)
        self.assertEqual(frame_metrics([(truth, None)], Settings(task_mode='event'))['selection']['score'], 0.)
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

    def test_stage_lora_initializes_only_event_lora(self):
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from safetensors.torch import save_file
        from model_runtime import LORA_TARGETS, init_adapter_info, initialize_lora
        from timeline import write_json

        def tiny_model(task):
            backbone = torch.nn.Module()
            backbone.model = torch.nn.Module()
            backbone.model.language_model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.ModuleDict({k: torch.nn.Linear(8, 8)
                                                  for k in ('q_proj', 'k_proj', 'v_proj')})
            backbone.model.language_model.layers = torch.nn.ModuleList([layer])
            model = get_peft_model(backbone, LoraConfig(r=2, lora_alpha=4, target_modules=LORA_TARGETS))
            model.add_module('frame_heads', FrameHeads(8, Settings(task_mode=task)))
            return model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'epoch-7'
            source.mkdir()
            write_json(root/'best_stage.json', dict(checkpoint=source.name))
            write_json(source/'input_config.json', dict(model=tmp, task_mode='stage', fps=10))
            write_json(source/'adapter_config.json', dict(base_model_name_or_path=tmp, peft_type='LORA',
                       task_type='CAUSAL_LM', r=2, lora_alpha=4, target_modules=LORA_TARGETS, bias='none'))
            weights = get_peft_model_state_dict(tiny_model('stage'), save_embedding_layers=False)
            for tensor in weights.values():
                tensor.fill_(.125)
            path = source/'adapter_model.safetensors'
            save_file(weights, path)
            info = init_adapter_info(root/'best_stage.json', tmp, 2, 4)
            self.assertEqual(info['checkpoint'], str(source.resolve()))
            target = tiny_model('event')
            heads = copy.deepcopy(target.frame_heads.state_dict())
            initialize_lora(target, info)
            torch.testing.assert_close(get_peft_model_state_dict(target, save_embedding_layers=False), weights)
            torch.testing.assert_close(target.frame_heads.state_dict(), heads)
            self.assertEqual(list(target.frame_heads.heads), ['events'])
            self.assertTrue(all(p.requires_grad for n, p in target.named_parameters() if 'lora_' in n))
            with self.assertRaisesRegex(ValueError, 'base model'):
                init_adapter_info(source, root/'different', 2, 4)
            with self.assertRaisesRegex(ValueError, 'expected r='):
                init_adapter_info(source, tmp, 4, 4)
            weights.popitem()
            save_file(weights, path)
            with self.assertRaisesRegex(ValueError, 'weights changed'):
                initialize_lora(target, info)
            with self.assertRaisesRegex(ValueError, 'tensor names'):
                initialize_lora(target, init_adapter_info(source, tmp, 2, 4))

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

            def __init__(self, *args, prompt):
                self.prompt = prompt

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
                patch.object(train, 'VideoInput', side_effect=Data):
            root = Path(tmp)
            manifest = root/'manifest.json'
            records = [dict(id=name, group=name, split=split, target=example(), frames=12, video='toy')
                       for name, split in zip(SEPARATE_RECORDINGS, ('train', 'test', 'val'))]
            write_json(manifest, dict(schema_version=SCHEMA, all_train=False, recordings=records))
            run = root/'run'
            argv = ['train', '--out', str(run), '--manifest', str(manifest)]
            for opts in (['--epochs', '1'], ['--epochs', '2', '--resume']):
                if '--resume' in opts:
                    # The v2 run config predates both the task switch and YAML snapshots.
                    saved = read_json(run/'config.json')
                    self.assertEqual(load_prompt(run/'prompt.yaml'), saved['prompt_config'])
                    saved['spike_question'] = saved.pop('prompt_config')['questions']['PSM hit spikes']
                    del saved['prompt_sha256'], saved['task_mode']
                    write_json(run/'config.json', saved)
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

            for task, other in [('event', 'stage'), ('stage', 'event')]:
                with self.subTest(task=task):
                    run = root/task
                    argv = ['train', '--out', str(run), '--manifest', str(manifest),
                            '--overfit-id', records[0]['id'], '--task-mode', task]
                    for opts in (['--epochs', '1'], ['--epochs', '2', '--resume']):
                        with patch.object(sys, 'argv', argv+opts):
                            train.train(train.arguments(), logging.getLogger('test'))
                    with patch.object(sys, 'argv', argv[:-1]+[other, '--resume']):
                        with self.assertRaisesRegex(ValueError, 'Resume requires'):
                            train.train(train.arguments(), logging.getLogger('test'))
                    checkpoint = run/'epoch-2'
                    config = read_json(checkpoint/'input_config.json')
                    self.assertEqual(Settings.from_config(config), Settings(task_mode=task))
                    self.assertEqual('event_positive_weights' in config, task == 'event')
                    best = read_json(run/'best.json')
                    self.assertEqual(best['selection']['score'], best['selection'][task])
                    self.assertEqual(best['checkpoint'], read_json(run/f'best_{task}.json')['checkpoint'])
                    self.assertFalse((run/f'best_{other}.json').exists())
                    state = torch.load(checkpoint/'state.pt', weights_only=True)
                    rates = [g['lr'] for g in state['optimizer']['param_groups']]
                    self.assertEqual(rates, [2e-5, 1e-4 if task == 'event' else 1e-3])
                    metrics = read_json(checkpoint/'validation/metrics.json')
                    self.assertEqual(metrics['invalid_recordings'], 0)
                    self.assertEqual('event_queries' in metrics['recordings'][0], task == 'event')
                    self.assertEqual('event_micro' in metrics, task == 'event')
                    self.assertNotIn(other, metrics['selection'])
                    self.assertEqual(read_json(checkpoint/'steps.json')[0]['step'], 4 if task == 'event' else 2)
                    self.assertTrue((checkpoint/'validation'/records[0]['id']/
                                     ('events.json' if task == 'event' else 'stage_vlm_all.json')).exists())
                    report = summarize(run, records[0]['id'], 2, .9, 60)
                    self.assertEqual(tuple(report['epochs'][0]['tasks']), Settings(task_mode=task).tasks)

            run = root/'transfer'
            argv = ['train', '--out', str(run), '--manifest', str(manifest), '--task-mode', 'event',
                    '--fps', '20', '--window-step', '1', '--prediction-stride', '.25']
            source = dict(checkpoint=str(root/'stage/epoch-1'), task_mode='stage', fps=10, sha256='abc')
            with patch.object(train, 'init_adapter_info', return_value=source) as resolve, \
                    patch.object(train, 'initialize_lora') as initialize:
                for opts in (['--init-adapter', str(root/'stage/best_stage.json')], ['--resume']):
                    with patch.object(sys, 'argv', argv + opts + ['--epochs', '2' if '--resume' in opts else '1']):
                        train.train(train.arguments(), logging.getLogger('test'))
                resolve.assert_called_once()
                initialize.assert_called_once()
                self.assertEqual(initialize.call_args.args[1], source)
            self.assertEqual(read_json(run/'config.json')['init_adapter'], source)
            config = read_json(run/'epoch-2/input_config.json')
            self.assertEqual(config['init_adapter'], source)
            self.assertEqual(Settings.from_config(config),
                             Settings(task_mode='event', window_step=1., prediction_stride=.25))
            self.assertEqual(read_json(run/'epoch-1/steps.json')[0]['step'],
                             read_json(run/'epoch-1/sampling.json')['total_windows'])

            run = root/'early-stop'
            argv = ['train', '--out', str(run), '--manifest', str(manifest), '--task-mode', 'event']
            scores = iter([.5, .4, .6, .6, .5, .4, .3])

            def validate(model, data, rows, directory, *args, **kwargs):
                score = next(scores)
                settings = model.frame_heads.settings
                metrics = dict(invalid_recordings=0, selection={settings.task_mode: score, 'score': score},
                               stages={key: dict(f1=score) for key in settings.stages})
                if settings.events:
                    metrics['event_micro'] = dict(f1=score)
                write_json(directory/'metrics.json', metrics)
                return metrics

            def run_training(*opts):
                with patch.object(sys, 'argv', argv + list(opts)), patch.object(train, 'evaluate', validate):
                    train.train(train.arguments(), logging.getLogger('test'))

            with self.assertRaisesRegex(ValueError, 'held-out validation'):
                run_training('--overfit-id', records[0]['id'], '--early-stop-patience', '3')
            # A tie at epoch 4 already counts against patience when enabling it on resume.
            run_training('--epochs', '4')
            run_training('--resume', '--early-stop-patience', '3')
            final = read_json(run/'final.json')
            self.assertEqual(final['stop_reason'], 'early_stopping')
            self.assertEqual(final['epochs_without_improvement'], 3)
            self.assertEqual(final['checkpoint'], str(run/'epoch-6'))
            self.assertEqual(final['best_checkpoint'], str(run/'epoch-3'))
            self.assertEqual(read_json(run/'best_event.json')['checkpoint'], final['best_checkpoint'])
            self.assertTrue((run/'epoch-6/state.pt').exists())
            self.assertFalse((run/'epoch-7').exists())
            with patch.object(train, 'load_model') as load:
                run_training('--resume', '--early-stop-patience', '3')
                load.assert_not_called()
            run_training('--resume', '--epochs', '7', '--early-stop-patience', '0')
            final = read_json(run/'final.json')
            self.assertEqual(final['stop_reason'], 'max_epochs')
            self.assertEqual(final['completed_epochs'], 7)
            self.assertEqual(final['best_checkpoint'], str(run/'epoch-3'))

            # Resume after one bad validation. The very next tie must reduce
            # both rates, and both the reduction and patience must survive resume.
            run = root/'stage-plateau'
            argv = ['train', '--out', str(run), '--manifest', str(manifest), '--task-mode', 'stage',
                    '--stage-mode', 'both', '--window-step', '2', '--window-seconds', '4',
                    '--prediction-stride', '.25', '--early-stop-patience', '3', '--lr-scheduler', 'plateau']
            scores = iter([.4, .3, .4, .2])

            run_training('--epochs', '2')
            run_training('--epochs', '3', '--resume')
            state = torch.load(run/'epoch-3/state.pt', weights_only=True)
            self.assertEqual(state['lr_scheduler']['last_epoch'], 3)
            self.assertEqual([g['lr'] for g in state['optimizer']['param_groups']], [1e-5, 5e-4])
            self.assertEqual(read_json(run/'epoch-3/timing.json')['learning_rates'], [2e-5, 1e-3])
            with self.assertRaisesRegex(ValueError, 'Resume requires'):
                run_training('--resume', '--lr-scheduler', 'constant')
            run_training('--resume')
            self.assertEqual(read_json(run/'epoch-4/timing.json')['learning_rates'], [1e-5, 5e-4])
            self.assertEqual(read_json(run/'final.json')['stop_reason'], 'early_stopping')
            self.assertEqual(read_json(run/'best_stage.json')['checkpoint'], str(run/'epoch-1'))
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(run/'tensorboard')).Reload()
            for tag in ('val/stage_f1', 'epoch/loss', 'train/loss', 'live/rank0_loss'):
                self.assertEqual([v.step for v in events.Scalars(tag)], [1, 2, 3, 4])
            self.assertAlmostEqual(events.Scalars('lr/lora')[-1].value, 1e-5)
            self.assertAlmostEqual(events.Scalars('lr/stage_head')[-1].value, 5e-4)
            self.assertNotIn('val/event_f1', events.Tags()['scalars'])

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
