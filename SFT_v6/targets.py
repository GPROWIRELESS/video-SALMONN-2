"""Event instances and per-query supervision, isolated from model inputs."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .joint_data import EVENTS
from .timeline import TRACKS, UNKNOWN

HANDOVERS = ('handover_l_r', 'handover_r_l')


@dataclass(frozen=True)
class EventInstance:
    # IDs are per recording. Zero is reserved for background.
    instance_id: int
    label: str
    start_frame: int
    end_frame: int
    hands: tuple[str, ...]

    @property
    def unpaired(self):
        return self.label in HANDOVERS and len(self.hands) != 2


def event_instances(target):
    """Only merge exact two-hand matches for the same handover direction."""
    groups = {}
    for hand in TRACKS:
        for row in target[hand]['events']:
            label = row['label']
            if label == UNKNOWN:
                continue
            a, b = row['frame_number']
            key = a, b, label, '' if label in HANDOVERS else hand
            groups.setdefault(key, []).append(hand)
    return tuple(EventInstance(i, label, a, b, tuple(groups[a, b, label, h]))
                 for i, (a, b, label, h) in enumerate(sorted(groups), 1))


def _proximity(query_times, boundary, sigma, neighbors):
    """Peak at the nearest grid point, earlier wins ties, Gaussian tails to 3 sigma."""
    delta = np.abs(query_times-boundary)
    score = np.where(delta <= 3*sigma, np.exp(-.5*(delta/sigma)**2), 0.)
    closest = int(np.flatnonzero(delta <= delta.min()+1e-12)[0])
    before, after = neighbors
    if ((before is None or abs(before-boundary) > delta[closest]+1e-12) and
            (after is None or abs(after-boundary) >= delta[closest]-1e-12)):
        score[closest] = 1.
    return score


def event_targets(times, window, instances, boundary_sigma=.05, positive_counts=None, *, full=False):
    """All dense arrays are [query, hand, class] except the shared direction [query].

    Distances use source PTS of inclusive endpoint frames. Each visible endpoint has
    its own distance mask. A proximity score may supervise an inactive neighbor.
    """
    if not isfinite(boundary_sigma) or boundary_sigma <= 0:
        raise ValueError('Expected positive boundary sigma in seconds')
    frames = np.asarray(window.query_frames)
    pts = times[frames-1]
    neighbors = tuple(times[q-1] if q else None for q in (window.previous_query, window.next_query))
    shape = (len(frames), len(TRACKS), len(EVENTS))
    out = {name: np.zeros(shape, dtype=bool) for name in (
        'is_query_inside_event', 'event_start_in_visual_window', 'event_end_in_visual_window',
        'event_continues_before_window', 'event_continues_after_window')}
    out.update({name: np.zeros(shape, dtype=np.float32) for name in (
        'event_start_proximity_score', 'event_end_proximity_score',
        'seconds_since_event_start', 'seconds_until_event_end', 'instance_positive_weight')})
    out['instance_id'] = np.zeros(shape, dtype=np.int64)
    # A soft peak can lie outside the active interval. Record its own owner,
    # including the winner when two same-class Gaussian tails overlap.
    for side in ('start', 'end'):
        out[f'{side}_proximity_id'] = np.zeros(shape, dtype=np.int64)
    direction = np.zeros(len(frames), dtype=np.int64)
    direction_valid = np.ones(len(frames), dtype=bool)
    for event in instances:
        a, b = event.start_frame, event.end_frame
        if b < window.first_frame or a > window.last_frame:
            continue
        inside = (a <= frames) & (frames <= b)
        start_in_window = a >= window.first_frame
        end_in_window = b <= window.last_frame
        start_pts, end_pts = times[a-1], times[b-1]
        if event.label in HANDOVERS:
            if event.unpaired:
                direction_valid[inside] = False
            else:
                # Conflicting paired directions are ambiguous too.
                direction_valid[inside & (direction != 0)] = False
                direction[inside] = HANDOVERS.index(event.label)+1
        col = EVENTS.index(event.label)
        for hand in event.hands:
            h = TRACKS.index(hand)
            active = (inside, h, col)
            out['is_query_inside_event'][active] = True
            out['instance_id'][active] = event.instance_id
            if inside.any():
                n = positive_counts[event.instance_id] if positive_counts is not None else 1
                out['instance_positive_weight'][active] = 1./n
            out['event_start_in_visual_window'][active] = start_in_window
            out['event_end_in_visual_window'][active] = end_in_window
            out['event_continues_before_window'][active] = not start_in_window
            out['event_continues_after_window'][active] = not end_in_window
            if start_in_window or full:
                out['seconds_since_event_start'][active] = pts[inside]-start_pts
            if end_in_window or full:
                out['seconds_until_event_end'][active] = end_pts-pts[inside]
            for name, visible, boundary in (
                    ('event_start_proximity_score', start_in_window, start_pts),
                    ('event_end_proximity_score', end_in_window, end_pts)):
                if visible:
                    scores = out[name][:, h, col]
                    proposal = _proximity(pts, boundary, boundary_sigma, neighbors)
                    owner = 'start_proximity_id' if name == 'event_start_proximity_score' else 'end_proximity_id'
                    out[owner][proposal > scores, h, col] = event.instance_id
                    np.maximum(scores, proposal, out=scores)
    out.update(handover_direction=direction, handover_direction_valid=direction_valid)
    out['loss_mask'] = dict(
        classification=np.ones(shape, bool),
        boundary_proximity=np.ones(shape, bool),
        start_distance=out['is_query_inside_event' if full else 'event_start_in_visual_window'],
        end_distance=out['is_query_inside_event' if full else 'event_end_in_visual_window'],
        continuation=out['is_query_inside_event'],
        temporal_iou=out['event_start_in_visual_window'] & out['event_end_in_visual_window'],
        handover_direction=direction_valid)
    return out
