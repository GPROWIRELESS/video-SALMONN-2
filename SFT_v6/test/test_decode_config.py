from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

from SFT_v6.decode_config import DEFAULT, load_config, rules


class ConfigTests(TestCase):
    def test_controls(self):
        self.assertEqual(rules(load_config(DEFAULT.with_name('p4_baseline.yaml')))['drop ring'].method, 'midpoint')
        cfg = load_config()
        cfg['per_class']['drop ring'] = {'on_threshold': .7, 'max_gap_seconds': .08}
        self.assertEqual(rules(cfg)['drop ring'].on_threshold, .7)
        self.assertEqual(rules(cfg)['PSM hit PSM'].on_threshold, .5)

    def test_invalid(self):
        for group, key, value in [
                ('classification', 'off_threshold', .8), ('classification', 'on_threshold', 0),
                ('boundary', 'method', 'bad'), ('boundary', 'search_radius_seconds', float('nan')),
                ('per_class', 'drop', {}), ('per_class', 'drop ring', {'on':.2}),
                ('stage', 'hard_gate', True), ('handover', 'policy', 'labels'),
                ('linking', 'enabled', 1), ('linking', 'max_gap_seconds', -.1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                cfg = load_config()
                cfg[group][key] = value
                rules(cfg)

    def test_duplicate_key(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.yaml'
            path.write_text('version: 1\n'+DEFAULT.read_text())
            with self.assertRaises(ValueError):
                load_config(path)
