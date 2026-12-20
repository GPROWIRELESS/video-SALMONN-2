from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.audit import audit, average_precision, duration_bin, replay
from SFT_v6.joint_data import interval
from SFT_v6.timeline import ROOT, write_json, read_json


class AuditTests(TestCase):
    def test_ties_and_duration_bins(self):
        self.assertEqual(average_precision([(.3, True), (.3, False)]), .5)
        self.assertIsNone(average_precision([(.7, False)]))
        self.assertEqual(duration_bin(.25), '<=0.25')
        self.assertEqual(duration_bin(.50001), '(0.5,1]')

    def test_replay_without_mutating_fragments(self):
        pred = [interval('drop ring', 1, 4), interval('drop ring', 7, 10)]
        tracks = [([interval('drop ring', 1, 10)], pred, 60)]
        self.assertEqual(replay(tracks, 2, .5)['tp'], 1)
        self.assertEqual(replay(tracks, 0, .5)['tp'], 0)

    def test_pending_and_incomplete_runs(self):
        manifest = ROOT/'output/joint_sft_v5/manifest.json'
        if not manifest.exists():
            self.skipTest('Requires existing v5 manifest')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoints = root/'checkpoints'
            write_json(checkpoints/'manifest.json', read_json(manifest))
            write_json(checkpoints/'config.json', dict(task_mode='event', fps=24,
                                                      window_seconds=4, prediction_stride=.1))
            status = audit(root, root/'report', manifest=manifest)
            self.assertEqual(status['status'], 'pending')
            self.assertEqual(status['results'], [])
            write_json(checkpoints/'final.json', {})
            with self.assertRaisesRegex(ValueError, 'lacks Event checkpoint'):
                audit(root, root/'report', manifest=manifest)

    def test_history(self):
        cases = [('v4/v4a_ddp_1epoch', [(7, 98)]), ('v4/v4b_ddp', [(3, 59)]),
                 ('v5/v5_0_event_ddp', [(3, 78), (3, 38)])]
        manifest = ROOT/'output/joint_sft_v5/manifest.json'
        with TemporaryDirectory() as tmp:
            for name, expected in cases:
                run = ROOT/'output'/('joint_sft_'+name)
                if not run.is_dir():
                    self.skipTest('Historical experiment files unavailable')
                result = audit(run, Path(tmp)/run.name, manifest=manifest)
                self.assertEqual([(r['tp'], r['predicted']) for r in result['results']], expected)
                self.assertTrue(all(r['support'] == 99 for r in result['results']))
