"""Sparse second pass. Selection and score fusion use only label-free source times."""
from dataclasses import replace
from random import Random

import numpy as np

from .windows import WindowConfig, regular_windows


def fine_config(policy):
    return WindowConfig(**{k: policy[k] for k in vars(WindowConfig())})


def mix_training(schedule, times, instances, policy, seed, epoch):
    """Replace, never append. A replacement must preserve its original anchor."""
    rng = Random(f'fine:{seed}:{epoch}')
    grids = {}
    for rid, axis in times.items():
        grid = regular_windows(axis, fine_config(policy))
        grids[rid] = grid, np.array([w.core_end_seconds for w in grid])
    by_id = {(rid, e.instance_id): e for rid, events in instances.items() for e in events}
    order = list(range(len(schedule)))
    rng.shuffle(order)
    needed = round(len(order)*policy['training_fraction'])
    for index in order:
        if not needed:
            break
        sample = schedule[index]
        rid, w = sample.recording_id, sample.window
        grid, ends = grids[rid]
        first = ends.searchsorted(w.core_start_seconds, side='right')
        choices = []
        for j in range(first, len(grid)):
            fine = grid[j]
            if fine.core_end_seconds > w.core_end_seconds + 1e-9:
                break
            if fine.core_start_seconds < w.core_start_seconds - 1e-9:
                continue
            if sample.instance_id:
                event = by_id[rid, sample.instance_id]
                if not any(event.start_frame <= q <= event.end_frame for q in fine.query_frames):
                    continue
            elif sample.hard_frame:
                t = times[rid][sample.hard_frame-1]
                if not fine.core_start_seconds <= t < fine.core_end_seconds:
                    continue
            if not sample.instance_id and any(
                    (not sample.hard_label or e.label == sample.hard_label) and
                    any(e.start_frame <= q <= e.end_frame for q in fine.query_frames)
                    for e in instances[rid]):
                continue
            choices.append(fine)
        if choices:
            schedule[index] = replace(sample, window=rng.choice(choices), supplemented=False, fine=True)
            needed -= 1
    if needed:
        raise ValueError('Cannot meet refinement budget while preserving training anchors')


def select_windows(raw, grid, policy, transitions=()):
    """Both edges of active runs, weak peaks, and weak evidence near Stage cuts."""
    p = raw.arrays['probabilities']
    t = raw.times[raw.arrays['query_frames']-1]
    active = p >= policy['active_threshold']
    weak = (p >= policy['candidate_threshold']) & ~active
    edges = active & ~(np.roll(active, 1, axis=0) & np.roll(active, -1, axis=0))
    edges[[0,-1]] = active[[0,-1]]
    padded = np.pad(p, ((1,1),(0,0),(0,0)), constant_values=-1)
    peaks = weak & (p > padded[:-2]) & (p >= padded[2:])
    anchor = (edges | peaks).any(axis=(1,2))
    if len(transitions):
        cuts = np.sort(transitions)
        i = cuts.searchsorted(t)
        gap = np.minimum(abs(t-cuts[i-1]), abs(t-cuts[i.clip(max=len(cuts)-1)]))
        anchor |= (gap <= .25) & weak.any(axis=(1,2))
    # Include the adjoining core for uncertain boundaries near a seam.
    centers = t[anchor]
    radius = raw.metadata['window']['prediction_stride']
    i = centers.searchsorted([w.core_start_seconds-radius for w in grid])
    j = centers.searchsorted([w.core_end_seconds+radius for w in grid])
    return np.flatnonzero(i < j).tolist()


def fine_windows(raw):
    policy = raw.metadata['refinement']
    grid = regular_windows(raw.times, fine_config(policy))
    indices = raw.metadata['refinement_indices']
    if (not isinstance(indices, list) or sorted(set(indices)) != indices or
            any(type(i) is not int or not 0 <= i < len(grid) for i in indices)):
        raise ValueError('Invalid refinement indices')
    return [grid[i] for i in indices]


def first_pass(raw):
    meta = {k:v for k,v in raw.metadata.items() if not k.startswith('refinement')}
    return replace(raw, metadata=meta, refined=None)


def fused(raw):
    """Use one query grid per core. Keep distance/visibility heads with their own view."""
    if raw.refined is None or not len(raw.refined['query_frames']):
        return raw
    from .prediction_io import window_index
    from .sampler import Sample
    coarse, fine = raw.arrays, raw.refined
    spans = fine_windows(raw)
    windows = window_index([Sample('', w, 'fine') for w in spans])
    times = raw.times[coarse['query_frames']-1]
    points = raw.times[fine['query_frames']-1]
    # Retain coarse rows only outside selected cores, including slow variable-rate video.
    inside = np.zeros(len(times), dtype=bool)
    for w in spans:
        lo, hi = times.searchsorted([w.core_start_seconds, w.core_end_seconds])
        inside[lo:hi] = True
    inside |= np.isin(coarse['query_frames'], fine['query_frames'])
    frames = np.r_[coarse['query_frames'][~inside], fine['query_frames']]
    order = frames.argsort()
    arrays = {k:np.concatenate((v[~inside], fine[k]))[order] for k,v in coarse.items()}
    probs = coarse['probabilities'].reshape(len(times), -1)
    interp = np.stack([np.interp(points, times, col) for col in probs.T], axis=1)
    weight = raw.metadata['refinement']['fusion_weight']
    blend = weight*fine['probabilities'] + (1-weight)*interp.reshape(fine['probabilities'].shape)
    arrays['probabilities'][order >= (~inside).sum()] = blend

    def owners(rows):
        return np.repeat(np.arange(len(rows)), [r['stop_query']-r['first_query'] for r in rows])

    all_windows = raw.windows + windows
    source = np.r_[owners(raw.windows)[~inside], len(raw.windows)+owners(windows)][order]
    splits = np.r_[0, np.flatnonzero(np.diff(source))+1, len(source)]
    index = [dict(all_windows[source[a]], first_query=int(a), stop_query=int(b),
                  pass_index=2 if source[a] >= len(raw.windows) else 1,
                  source_index=int(source[a]) if source[a] < len(raw.windows)
                  else raw.metadata['refinement_indices'][source[a]-len(raw.windows)])
             for a,b in zip(splits, splits[1:])]
    return replace(raw, windows=index, arrays=arrays, refined=None)
