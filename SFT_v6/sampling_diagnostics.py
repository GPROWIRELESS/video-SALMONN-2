"""CPU checks of observable query features, without using pixels."""
from collections import Counter


def sampling_diagnostics(ds):
    """Summarize train or validation schedules using the actual query labels."""
    groups = {'positive': Counter(), 'negative': Counter()}
    fields = ('phase_ms', 'frame_phase', 'query_count')
    for i, sample in enumerate(ds.samples):
        item = ds[i]
        positive = bool(item['targets']['is_query_inside_event'].any())
        row = groups['positive' if positive else 'negative']
        q = item['inputs']['queries']
        # Match the millisecond precision used by VideoProcessor. Frame phase
        # uses the recording's mean source rate, not the requested visual FPS.
        axis = ds.times[sample.recording_id]
        core = ds.config.core_seconds
        period = max(1, round(core*(len(axis)-1)/axis[-1]))
        phase = round(float(f"{q['timestamps'][0]:.3f}")*1000) % max(1, round(1000*core))
        values = (phase, int(q['frame_ids'][0]-1) % period, len(q['frame_ids']))
        for key, value in zip(fields, values):
            row[key, value] += 1
        row['windows'] += 1
        row['off_center'] += int(abs(phase-500*ds.config.prediction_stride) > 20)
    result = {name: dict(windows=g['windows'], off_center=g['off_center']) for name, g in groups.items()}
    for field in fields:
        hist = {name: {k[1]: n for k, n in g.items() if k[0] == field} for name, g in groups.items()}
        p, n = hist.values()
        # Maximum possible advantage of a classifier using this field alone.
        distance = None
        if p and n:
            np_, nn = sum(p.values()), sum(n.values())
            distance = .5*sum(abs(p.get(x, 0)/np_ - n.get(x, 0)/nn) for x in p.keys() | n.keys())
        result[field] = dict(counts=hist, total_variation=distance)
    return result


def main():
    """Reproduce the review's first-query and per-instance coefficient measurements."""
    import argparse
    from pathlib import Path

    import numpy as np

    from .event_dataset import EventDataset
    from .joint_data import OUTPUT, load_manifest
    from .loss_normalization import EpochNormalization
    from .prompt_loader import load_prompt
    from .sampler import SamplingConfig
    from .timeline import HERE, write_json
    from .windows import WindowConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error('Expected positive epochs')
    cfg = load_prompt(HERE/'configs/p3_event_32b.yaml')
    train = [r for r in load_manifest(args.manifest)['recordings'] if r['split'] == 'train']
    args.out.mkdir(parents=True, exist_ok=False)
    times = None
    for epoch in range(args.epochs):
        ds = EventDataset(train, 'train', WindowConfig(**cfg['window']), seed=cfg['seed'], epoch=epoch,
                          sampling=SamplingConfig(**cfg['sampling']), times_by_id=times)
        times = ds.times
        stats = sampling_diagnostics(ds)
        plan = EpochNormalization.from_dataset(ds, fractions=cfg['loss_positive_fraction'],
                                               independent=cfg['independent_handover'])
        sums = Counter()
        for sample in ds.samples:
            rid = sample.recording_id
            target = ds.targets_for(sample)
            mask = np.ones(len(sample.window.query_frames), bool)
            values = plan.weights(rid, target, mask)['continuation']
            ids = target['instance_id']
            for instance in np.unique(ids[ids > 0]):
                sums[rid, instance] += float(values[ids == instance].sum())
        stats.update(coverage=len(sums), instances=sum(map(len, ds.instances.values())),
                     supplements=sum(s.supplemented for s in ds.samples),
                     continuation_min=min(sums.values(), default=None),
                     continuation_max=max(sums.values(), default=None), normalization=plan.stats)
        write_json(args.out/f'weights-{epoch+1}.json', stats)
        print(epoch+1, stats['positive'], stats['negative'], len(sums), stats['supplements'],
              stats['continuation_min'], stats['continuation_max'])


if __name__ == '__main__':
    main()
