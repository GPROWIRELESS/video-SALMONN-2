"""Epoch denominators for Event supervision, independent of window and DDP sharding."""
from collections import defaultdict

import numpy as np

from .event_heads import PAIRED, SINGLE


def supervision(target, valid, independent):
    """Yield signed owners per term. -1 is masked, 0 background, >0 recording-local ID."""
    ids = target['instance_id']
    masks = target['loss_mask']
    valid = np.asarray(valid, dtype=bool)
    dense = valid[:, None, None]
    cls = masks['classification'] & dense
    # For a mined handover, either hand selects the one shared direction CE.
    # Other true handovers in that window also keep their original direction.
    pair = cls[..., PAIRED]
    shared = masks['handover_direction'] & (pair.any(axis=(1, 2)) if 'negative_multiplier' in target
                                             else pair.all(axis=(1, 2)))
    if independent:
        shared = np.zeros_like(shared)
    yield 'single', np.where(cls[..., SINGLE], ids[..., SINGLE], -1)
    # Shared CE has one row per query, even though both hands carry the instance ID.
    yield 'direction', np.where(shared, ids[..., PAIRED].max(axis=(1, 2)), -1)
    fallback = cls[..., PAIRED] & ~shared[:, None, None]
    yield 'fallback', np.where(fallback, ids[..., PAIRED], -1)
    for side in ('start', 'end'):
        yield side+'_heat', np.where(masks['boundary_proximity'] & dense,
                                    target[side+'_proximity_id'], -1)
    for name in ('start_distance', 'end_distance', 'continuation', 'temporal_iou'):
        yield name, np.where(masks[name] & dense, ids, -1)


def multipliers(target):
    scale = target.get('negative_multiplier')
    if scale is None:
        return {}
    return dict(single=scale[..., SINGLE], direction=scale[..., PAIRED].max(axis=(1, 2)),
                fallback=scale[..., PAIRED])


def validate_fractions(fractions):
    if (not isinstance(fractions, dict) or
            set(fractions) - {'single', 'direction', 'fallback', 'start_heat', 'end_heat'} or
            any(v is not None and (type(v) not in (int, float) or not 0 < v < 1)
                for v in fractions.values())):
        raise ValueError('Expected positive loss fractions strictly between 0 and 1 or null')


class EpochNormalization:
    """Compute weights once on the unpadded global schedule, before rank slicing.

    Summed over all windows, each supervised term has mass one. Positive mass
    is divided equally among *eligible* instances, then among their positions.
    Background shares the remaining mass equally. If a group is absent, use
    the full mass for the other. null follows the sampled position fraction.
    """
    def __init__(self, rows, *, independent=False, fractions=None):
        self.independent = independent
        fractions = {} if fractions is None else fractions
        validate_fractions(fractions)
        counts = defaultdict(dict)
        extra = defaultdict(dict)
        for rid, target, valid in rows:
            scales = multipliers(target)
            for name, owners in supervision(target, valid, independent):
                # Use bin 0 for background. Masked positions never enter counts.
                hist = np.bincount(owners[owners >= 0], minlength=1)
                if name in scales:
                    # Record only extra mass. Keep the global fractions and per-instance
                    # budgets unchanged even when a hard example is repeated.
                    ids = (owners >= 0) & (scales[name] != 1.)
                    for owner, delta in zip(owners[ids], scales[name][ids]-1):
                        bucket = extra[name].setdefault(rid, defaultdict(float))
                        bucket[int(owner)] += float(delta)
                prev = counts[name].get(rid)
                if prev is None:
                    counts[name][rid] = hist
                elif len(prev) >= len(hist):
                    prev[:len(hist)] += hist
                else:
                    hist[:len(prev)] += prev
                    counts[name][rid] = hist

        self.tables, self.stats = {}, {}
        for name, group in counts.items():
            bg = sum(int(c[0]) for c in group.values())
            pos = sum(int(c[1:].sum()) for c in group.values())
            instances = sum(int(np.count_nonzero(c[1:])) for c in group.values())
            fraction = fractions.get(name)
            if not bg or not pos or fraction is None:
                fraction = pos/max(1, pos+bg)
            self.stats[name] = dict(positive=pos, background=bg, instances=instances,
                                    positive_fraction=fraction)
            denominator = bg + sum(add.get(0, 0.) for add in extra[name].values())
            for rid, counts_by_id in group.items():
                hist = counts_by_id.astype(float)
                for owner, delta in extra[name].get(rid, {}).items():
                    hist[owner] += delta
                # Extra trailing zero is indexed by -1 for masked positions.
                weights = np.zeros(len(hist)+1, dtype=np.float32)
                weights[0] = (1-fraction)/max(1, denominator)
                weights[1:-1] = fraction/max(1, instances)/np.maximum(hist[1:], 1)
                self.tables[name, rid] = weights

    @classmethod
    def from_dataset(cls, ds, **options):
        def rows():
            for sample in ds.samples:
                valid = np.ones(len(sample.window.query_frames), bool)
                yield sample.recording_id, ds.targets_for(sample), valid
        return cls(rows(), **options)

    def weights(self, rid, target, valid):
        scales = multipliers(target)
        return {name: self.tables[name, rid][owners]*scales.get(name, 1.)
                for name, owners in supervision(target, valid, self.independent)}
