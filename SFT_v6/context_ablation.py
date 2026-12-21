"""Stage interventions for the same weights. Oracle inputs are validation diagnostics only."""
import numpy as np

from .joint_data import STAGES
from .stage_context import StageContext
from .timeline import TRACKS

DIAGNOSTICS = ('empty', 'shuffled_time', 'shuffled_video', 'oracle')


def ablation_sources(records, mode, manifest=None):
    if mode is None:
        return {}
    if mode not in DIAGNOSTICS or not records or any(r.get('split') != 'val' for r in records):
        raise ValueError('Stage interventions require a validation manifest')
    if mode == 'shuffled_video':
        if len(records) < 2:
            raise ValueError('Need a different validation video')
        ordered = sorted(records, key=lambda r:r['id'])
        return {r['id']: other for r, other in zip(ordered, ordered[1:]+ordered[:1])}
    if mode == 'oracle':
        # Never copy Event tracks into the inference dataset or the Stage metadata.
        return {r['id']: {h: {k:r['target'][h][k] for k in STAGES} for h in TRACKS}
                for r in manifest['recordings'] if r['split']=='val'}
    return {}


def oracle_context(timeline, times, rid):
    """Construct one-hot Stage features at segment edges without fake prediction files."""
    frames = len(times)-1
    queries = {1, frames}
    for h in TRACKS:
        for mode in STAGES:
            for r in timeline[h][mode]:
                queries.update(r['frame_number'])
    q = np.array(sorted(queries))
    arrays = dict(times=times, queries=q)
    for h in TRACKS:
        for mode, labels in STAGES.items():
            rows = timeline[h][mode]
            idx = np.searchsorted([r['frame_number'][1] for r in rows], q)
            arrays[f'{h}_{mode}'] = np.eye(len(labels))[[labels.index(rows[i]['label']) for i in idx]]
    return StageContext(dict(frames=frames, recording_id=rid, prediction_source='oracle'),
                        timeline, arrays)
