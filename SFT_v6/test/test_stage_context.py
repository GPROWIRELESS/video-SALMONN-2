"""Synthetic timelines only. Even serialization round trips stay in memory."""
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from SFT_v6.joint_data import STAGES, interval
from SFT_v6.stage_context import StageContext
from SFT_v6.timeline import TRACKS


def example(fps=12):
    meta = dict(fps=fps, frames=4, checkpoint='epoch-4', prompt_sha256='prompt',
                decode_config={}, recording_id='demo', prediction_source='held_out')
    timeline = {}
    arrays = dict(times=np.array([0., .1, .3, .6, .7]), queries=np.array([1, 4]))
    for h in TRACKS:
        timeline[h] = {}
        for mode, labels in STAGES.items():
            timeline[h][mode] = ([interval(labels[0], 1, 2), interval(labels[1], 3, 4)]
                                 if h == 'left' else [interval('unknown', 1, 4)])
            p = np.zeros((2, len(labels)))
            if h == 'left':
                p[0, 0] = p[1, 1] = 1
            else:
                p[:, -1] = 1
            arrays[f'{h}_{mode}'] = p
    return StageContext(meta, timeline, arrays)


class StageTests(TestCase):
    def test_disabled_context_no_io(self):
        self.assertIsNone(StageContext.load(None, 'missing', source='none'))

    def test_interpolation_and_hand_independence(self):
        for fps in (8, 12, 16):
            ctx = example(fps)
            view = ctx.at_frame(3, 'both')
            left = view['left']['all']
            self.assertEqual(left['label'], 'grab ring')
            self.assertAlmostEqual(left['probabilities']['reach ring'], .5)
            self.assertAlmostEqual(left['entropy'], np.log(2))
            self.assertEqual(left['previous_stage'], 'reach ring')
            self.assertAlmostEqual(left['remaining_seconds'], .4)
            self.assertEqual(view['right']['combined']['label'], 'unknown')
            self.assertAlmostEqual(ctx.at_frame(2, 'left')['all']['confidence'], 5/6)
        with self.assertRaises(ValueError):
            example(24)

    def test_window_history_transitions(self):
        ctx = example()
        self.assertEqual(ctx.get_history(0)['left']['all'], [])
        self.assertEqual(ctx.get_history(.3)['left']['all'],
                         [dict(label='reach ring', start_seconds=0., end_seconds=.3)])
        self.assertEqual(ctx.get_window(-5, 50), ctx.get_global())
        self.assertEqual(len(ctx.get_transitions(.3, 0.)), 2)
        self.assertFalse(ctx.get_transitions(.3, .5, hand='right'))
        self.assertEqual(ctx.get_window(.5, 2)['left']['all'][0]['end_seconds'], .7)
        for frame in (0, 5):
            with self.assertRaises(ValueError):
                ctx.at_frame(frame, 'left')

    def test_reject_wrong_timebase_and_bad_probabilities(self):
        for key in ('times', 'queries', 'left_all'):
            ctx = example()
            ctx.arrays[key][:] = 0
            with self.assertRaises(ValueError):
                StageContext(ctx.metadata, ctx.timeline, ctx.arrays)

    def test_read_write_in_memory(self):
        ctx = example()
        virtual = {}
        archive = BytesIO()
        pack, unpack = np.savez_compressed, np.load
        with (patch.object(Path, 'mkdir'), patch('SFT_v6.stage_context.digest', return_value='hash'),
              patch('SFT_v6.stage_context.write_json', side_effect=virtual.__setitem__),
              patch('SFT_v6.stage_context.read_json', side_effect=virtual.__getitem__),
              patch('SFT_v6.stage_context.np.savez_compressed',
                    side_effect=lambda path, **data: pack(archive, **data)),
              patch('SFT_v6.stage_context.np.load',
                    side_effect=lambda path, **kw: unpack(BytesIO(archive.getvalue()), **kw))):
            root = Path('virtual')
            ctx.save(root/'demo')
            virtual[root/'index.json'] = {'demo': 'hash'}
            virtual[root/'metadata.json'] = dict(ctx.metadata, schema=1, index_sha256='hash')
            restored = StageContext.load(root, 'demo', fps=12, source='held_out')
            self.assertEqual(restored.at_frame(2, 'left'), ctx.at_frame(2, 'left'))
            for kwargs in (dict(fps=8), dict(source='oof')):
                with self.assertRaises(ValueError):
                    StageContext.load(root, 'demo', **kwargs)
            virtual[root/'metadata.json']['checkpoint'] = 'different'
            with self.assertRaises(ValueError):
                StageContext.load(root, 'demo')
