from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.evaluate import evaluate
from SFT_v6.test.test_evaluation_io import clock_patch, create_manifest, save_run
from SFT_v6.timeline import read_json


class EvaluateTests(TestCase):
    def test_reports_and_test_guard(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            folder, out = root/'preds', root/'report'
            save_run(root/'run', manifest, folder)
            with self.assertRaisesRegex(ValueError, 'best'):
                evaluate(folder, out, manifest, split='test')
            result = evaluate(folder, out, manifest)
            self.assertEqual(result['event_micro']['tp'], 1)
            self.assertEqual(read_json(out/'metrics.json')['short']['recall'], 1)
            for name in ('false_negatives.csv', 'false_positives.csv', 'duration_metrics.csv',
                         'stage_analysis.csv', 'temporal_errors.csv', 'report.md'):
                self.assertTrue((out/name).read_text())
            with self.assertRaises(FileExistsError):
                evaluate(folder, out, manifest)
