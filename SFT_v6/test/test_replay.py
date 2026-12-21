from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.decode_config import load_config
from SFT_v6.inspect_p4 import check_archive
from SFT_v6.replay import replay, write_results
from SFT_v6.stage_context import digest
from SFT_v6.test.test_decode import fixture


class ReplayTest(TestCase):
    def test_replay_exact_and_read_only(self):
        with TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/'raw', Path(tmp)/'replay'
            cfg = load_config()
            for rid in ('one','two'):
                raw = fixture(('drop ring', 44, 60))
                raw.metadata['recording_id'] = rid
                write_results(raw, cfg, src/rid, save_raw=True)
                self.assertEqual(check_archive(src/rid)['named_segments'], 1)
            before = {p:digest(p) for p in src.glob('*/*')}
            replay(src, dest, cfg)
            for rid in ('one','two'):
                for name in ('events.json','event_segments.json'):
                    self.assertEqual(digest(src/rid/name), digest(dest/rid/name))
            cfg['boundary']['method'] = 'midpoint'
            replay(src/'one', Path(tmp)/'control', cfg)
            self.assertNotEqual(digest(src/'one/events.json'), digest(Path(tmp)/'control/one/events.json'))
            self.assertEqual(before, {p:digest(p) for p in src.glob('*/*')})
            with self.assertRaises(FileExistsError):
                replay(src, dest, cfg)
            with self.assertRaises(ValueError):
                replay(src, src/'overlap', cfg)
