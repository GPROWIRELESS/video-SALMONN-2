"""CPU contract checks on train/val labels only. These are NOT model predictions."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .decode_config import load_config
from .evaluate import settings, write_report
from .evaluation_io import MANIFEST, output_directory
from .event_metrics import EventMetrics
from .inspect_p4 import ideal_predictions
from .joint_data import load_manifest
from .prediction_io import Predictions
from .stage_context import require, source_times
from .targets import event_instances
from .timeline import write_json


def inspect(manifest, out):
    primary = load_manifest(manifest)
    require(not primary.get('oof') and not primary['all_train'], 'Use the primary manifest')
    counts = {}
    with output_directory(out) as work, TemporaryDirectory() as temp:
        for split in ('train', 'val'):
            data = EventMetrics(load_config(), settings())
            support = 0
            for r in primary['recordings']:
                if r['split'] != split:
                    continue
                instances = event_instances(r['target'])
                support += sum(len(e.hands) for e in instances)
                raw = ideal_predictions(source_times(r), instances, rid=r['id'])
                path = Path(temp)/r['id']
                raw.save(path)
                data.add(r, Predictions.load(path))
            folder = work/split
            folder.mkdir()
            report = write_report(folder, data, dict(split=split, mode='ideal_targets_only'))
            m = report['event_micro']
            require(m['support'] == support and sum(report['false_negatives'].values()) == m['fn']
                    and sum(report['false_positives'].values()) == m['fp'], 'Count mismatch')
            counts[split] = dict(recordings=len(data.durations), **m)
        write_json(work/'inspection.json', dict(mode='ideal_targets_only', counts=counts))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print('Ideal targets only', inspect(args.manifest, args.out))


if __name__ == '__main__':
    main()
