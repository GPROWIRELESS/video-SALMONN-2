"""Independent, mutually exclusive P5 miss reasons and descriptive Stage context."""
import numpy as np

from .joint_data import STAGES
from .metrics import iou
from .targets import HANDOVERS
from .timeline import UNKNOWN


def overlaps(row, rows):
    return [p for p in rows if p['label'] != UNKNOWN and iou(row['frame_number'], p['frame_number']) > 0]


def miss_reason(truth, same, other, covered, triggered):
    label = truth['label']
    if not covered:
        return 'no_query'
    if label in same:
        return 'boundary_error'
    if label in HANDOVERS and set(same).intersection(HANDOVERS):
        return 'wrong_direction'
    if label in other:
        return 'wrong_hand'
    if same:
        return 'wrong_class'
    return 'decoder_suppressed' if triggered else 'not_triggered'


def bucket(seconds, edges):
    for i, edge in enumerate(edges):
        if seconds <= edge + 1e-9:
            return f'({edges[i-1]:g},{edge:g}]' if i else f'<={edge:g}'
    return f'>{edges[-1]:g}'


def stage_context(raw, hand, row, truth, edges):
    meta = raw.metadata
    if 'stage_timeline' not in meta:
        return {}
    a, b = row['frame_number']
    q = (a+b)//2
    axis = raw.times
    actual = next(r['label'] for r in truth if r['frame_number'][0] <= q <= r['frame_number'][1])
    track = meta['stage_timeline'][hand]['all']
    index = next(i for i, s in enumerate(track) if s['frame_number'][0] <= q <= s['frame_number'][1])
    label = track[index]['label']
    labels = [None] + [s['label'] for s in track] + [None]
    cuts = [s['frame_number'][0] for s in track[1:]]
    gap = min((abs(axis[q-1]-axis[c-1]) for c in cuts), default=None)
    confidence = None
    if 'stage_probabilities' in meta:
        scores = np.asarray(meta['stage_probabilities'][hand+'_all'])
        confidence = float(np.interp(axis[q-1], axis[np.asarray(meta['stage_query_frames'])-1],
                                     scores[:, STAGES['all'].index(label)]))
    return dict(stage=label, stage_correct=label == actual, stage_confidence=confidence,
                confidence_bin=bucket(confidence, [.5, .8]) if confidence is not None else 'missing',
                previous_stage=labels[index], next_stage=labels[index+2],
                stage_sequence=' > '.join(c or '-' for c in labels[index:index+3]),
                transition_seconds=gap, transition_bin=bucket(gap, edges) if gap is not None else 'none',
                crosses_transition=any(a < c <= b for c in cuts))
