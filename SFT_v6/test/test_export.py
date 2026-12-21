from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.decode_config import load_config
from SFT_v6.export import export_record
from SFT_v6.joint_data import STAGES, interval, parse_pair
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_stage_context import example
from SFT_v6.stage_context import StageContext
from SFT_v6.timeline import TRACKS, read_json


class ExportTests(TestCase):
    def test_external_stage_details_equal_embedded(self):
        raw = fixture(('drop ring', 10, 80))
        raw.metadata.update(stage_mode='none', checkpoint='fixture', weights_sha256={})
        ctx = example()
        for hand in TRACKS:
            for rows in ctx.timeline[hand].values():
                rows[-1]['frame_number'][-1] = 240
                if len(rows) > 1:
                    rows[0]['frame_number'][-1] = 50
                    rows[1]['frame_number'][0] = 51
        ctx.arrays['queries'][-1] = 240
        ctx.arrays['times'] = raw.times
        ctx = StageContext(dict(ctx.metadata, recording_id='ideal', frames=240), ctx.timeline, ctx.arrays)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_record(raw, load_config(), root/'external', ctx)
            self.assertNotIn('stage_timeline', raw.metadata)
            raw.metadata.update(ctx.prediction_metadata())
            export_record(raw, load_config(), root/'embedded')
            for path in (root/'external').iterdir():
                self.assertEqual(read_json(path), read_json(root/'embedded'/path.name))
            event, = read_json(root/'external/event_segments.json')['left']
            self.assertTrue(event['crosses_stage_transition'])
            self.assertEqual(set(event['stage_midpoint_confidence']), set(STAGES))
            self.assertEqual(len(event['stage']['all']), 2)

    def test_overlaps_roundtrip_and_missing_stage(self):
        raw = fixture(('drop ring', 10, 80), ('PSM hit spikes', 45, 90))
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                export_record(raw, load_config(), root)
            stage = {h: {k: [interval('unknown', 1, 50), interval(labels[0], 51, 240)]
                         for k, labels in STAGES.items()} for h in TRACKS}
            raw.metadata.update(stage_timeline=deepcopy(stage), stage_metadata=dict(recording_id='ideal'),
                                stage_mode='none', checkpoint='fixture', weights_sha256={})
            export_record(raw, load_config(), root)
            merged = parse_pair({k: read_json(root/f'stage_vlm_{k}.json') for k in STAGES}, 240)
            for h in TRACKS:
                for mode in STAGES:
                    self.assertEqual(merged[h][mode], stage[h][mode])
            self.assertEqual(merged['left']['events'][1:3], [interval('drop ring', 10, 80),
                                                           interval('PSM hit spikes', 45, 90)])
