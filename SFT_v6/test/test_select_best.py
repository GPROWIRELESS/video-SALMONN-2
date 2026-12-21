from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from SFT_v6.evaluate import evaluate
from SFT_v6.select_best import rank, select
from SFT_v6.test.test_evaluation_io import clock_patch, create_manifest, save_run
from SFT_v6.timeline import read_json, write_json


class SelectTests(TestCase):
    def test_order(self):
        base = dict(micro_f1=.4, short_recall=.1, fp_per_minute=3., macro_f1=.2, epoch=2)
        for values in (dict(micro_f1=.5, short_recall=0), dict(short_recall=.2, fp_per_minute=5),
                       dict(fp_per_minute=1., macro_f1=0), dict(macro_f1=.3, epoch=4), dict(epoch=1)):
            self.assertGreater(rank(base | values), rank(base))

    def test_complete_validation_only(self):
        with TemporaryDirectory() as d, clock_patch():
            root = Path(d)
            manifest = create_manifest(root)
            reports = []
            for i in (2, 1):
                folder = root/f'pred-{i}'
                reports.append(root/f'evaluation-{i}')
                save_run(root/'run', manifest, folder, epoch=i)
                evaluate(folder, reports[-1], manifest)
            best = select(reports, root/'ranking', manifest)
            self.assertEqual(best['epoch'], 1)
            path = reports[-1]/'metrics.json'
            result = read_json(path)
            result['per_recording'].clear()
            write_json(path, result)
            with self.assertRaisesRegex(ValueError, 'complete'):
                select(reports, root/'incomplete', manifest)

    def test_lock_rejects_weights_or_decoder_changes(self):
        from SFT_v6.evaluate import check_lock
        from SFT_v6.decode_config import DEFAULT, load_config
        from SFT_v6.provenance import decoder_lineage
        from SFT_v6.prompt_loader import prompt_hash
        with TemporaryDirectory() as d:
            path = Path(d)/'best_event.json'
            decoder = load_config()
            chain = decoder_lineage(DEFAULT, decoder)
            write_json(path, dict(decoder_lineage=chain, split='val', mode='fixed', source={'epoch':2}, manifest_sha256='x',
                                  decoder_hash=prompt_hash(decoder)))
            info = dict(decoder_lineage=chain, manifest_sha256='x', sources=[{'epoch':2}])
            check_lock(path, info, decoder)
            with self.assertRaises(ValueError):
                check_lock(path, dict(info, sources=[{'epoch':3}]), decoder)
            decoder['classification']['on_threshold'] = .7
            with self.assertRaises(ValueError):
                check_lock(path, info, decoder)
