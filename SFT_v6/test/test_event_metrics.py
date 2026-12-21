from unittest import TestCase

from SFT_v6.decode_config import load_config
from SFT_v6.evaluate import settings
from SFT_v6.event_metrics import EventMetrics, timing
from SFT_v6.joint_data import interval
from SFT_v6.test.test_decode import fixture
from SFT_v6.test.test_evaluation_io import recording


def measure(raw, *events):
    data = EventMetrics(load_config(), settings())
    data.add(recording(raw, events=events), raw)
    return data


class MetricsTests(TestCase):
    def test_short_and_concurrent(self):
        events = [('drop ring', 10, 39), ('PSM hit spikes', 13, 100), ('handover_l_r', 105, 164)]
        result = measure(fixture(*events), *events)
        self.assertEqual(result.results()['short']['matched'], 3)
        self.assertEqual(result.results()['event_micro']['tp'], 4)
        self.assertEqual(result.duration_rows()[0]['support'], 1)
        self.assertEqual(result.results()['queries']['drop ring']['ap'], 1.)
        self.assertEqual(result.results()['timing']['0.1']['start_ms']['p90_absolute'], 0)

    def test_duplicate_counts_once(self):
        data = measure(fixture(('drop ring', 1, 60), ('drop ring', 61, 120)), ('drop ring', 1, 120))
        self.assertEqual(data.results()['event_micro']['tp'], 1)
        self.assertEqual(data.results()['false_positives'], {'duplicate': 1})
        self.assertEqual(data.results()['funnel']['over_segmented'], 1)
        self.assertEqual(data.results()['thresholds']['0.7']['tp'], 0)

    def test_variable_rate_inclusive_end(self):
        err = timing(interval('drop ring', 1, 2), interval('drop ring', 2, 3), [0., .05, .2, .5])
        self.assertAlmostEqual(err['start_ms'], 50)
        self.assertAlmostEqual(err['end_ms'], 300)
        self.assertAlmostEqual(err['duration_ms'], 250)
        self.assertEqual(err['duration_frames'], 0)

    def test_no_events(self):
        result = measure(fixture()).results()
        self.assertIsNone(result['macro_f1'])
        self.assertIsNone(result['queries']['drop ring']['ap'])
