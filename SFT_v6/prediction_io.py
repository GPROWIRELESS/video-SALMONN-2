"""Versioned CPU-only archive of complete, label-free query outputs for one video."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .event_dataset import EventDataset
from .joint_data import EVENTS, STAGES, validate_target
from .stage_context import StageContext, digest
from .sampler import SamplingConfig
from .targets import HANDOVERS
from .timeline import TRACKS, read_json, write_json
from .windows import WindowConfig, time_axis

RAW_FILES = ('frame_times.npy', 'window_index.json', 'query_predictions.npz')
DENSE = (len(TRACKS), len(EVENTS))
V6_SHAPES = {
    'probabilities': DENSE,
    'non_handover_event_logits': (2, len(EVENTS)-len(HANDOVERS)),
    'shared_handover_direction_logits': (3,),
    'per_hand_handover_direction_logits': (2, 2),
    'event_start_proximity_logits': DENSE,
    'event_end_proximity_logits': DENSE,
    'seconds_since_start': DENSE,
    'seconds_until_end': DENSE,
    'event_continues_before_visual_window_logits': DENSE,
    'event_continues_after_visual_window_logits': DENSE,
}
LEGACY_SHAPES = {'probabilities': DENSE, 'logits': (*DENSE, 2), 'bounds': (*DENSE, 2)}
ORDER = dict(labels=list(EVENTS), hands=list(TRACKS), directions=['none', *HANDOVERS],
             non_handover_labels=[c for c in EVENTS if c not in HANDOVERS])


def window_index(samples):
    """Offsets refer to rows in the archive. Ends of row slices are exclusive."""
    result, offset = [], 0
    for sample in samples:
        w = sample.window
        stop = offset + len(w.query_frames)
        result.append(dict(first_frame=w.first_frame, last_frame=w.last_frame,
                           start_seconds=w.start_seconds, end_seconds=w.end_seconds,
                           core_start_seconds=w.core_start_seconds, core_end_seconds=w.core_end_seconds,
                           first_query=offset, stop_query=stop))
        offset = stop
    return result


@dataclass
class Predictions:
    metadata: dict
    times: np.ndarray
    windows: list
    arrays: dict
    refined: dict | None = None

    @classmethod
    def from_dataset(cls, ds, arrays, *, independent_handover=False, **provenance):
        if ds.mode != 'inference' or len(ds.times) != 1:
            raise ValueError('Expected one unlabeled recording')
        rid, times = next(iter(ds.times.items()))
        legacy = ds.legacy is not None
        if legacy and ds.sampling.strategy == 'instance':
            provenance['sampling_strategy'] = 'instance'
        metadata = dict(schema=1, recording_id=rid, frames=len(times)-1, window=asdict(ds.config),
                        legacy=legacy, independent_handover=legacy or independent_handover,
                        **ORDER, **provenance)
        raw = cls(metadata, times, window_index(ds.samples), arrays)
        raw.validate(ds)
        return raw

    def validate(self, dataset=None):
        m, a = self.metadata, self.arrays
        axis = time_axis(self.times)
        if (m['schema'] != 1 or any(m[k] != v for k, v in ORDER.items()) or
                m['frames'] != len(axis)-1 or type(m['legacy']) is not bool or
                type(m['independent_handover']) is not bool or
                (m['legacy'] and not m['independent_handover'])):
            raise ValueError('Incompatible query metadata')
        if 'stage_timeline' in m:
            validate_target(m['stage_timeline'], m['frames'], tasks=tuple(STAGES))
            if 'stage_probabilities' in m:
                scores = {k: np.asarray(v) for k, v in m['stage_probabilities'].items()}
                scores.update(times=axis, queries=np.asarray(m['stage_query_frames']))
                StageContext(m['stage_metadata'], m['stage_timeline'], scores)
                if m['stage_metadata']['recording_id'] != m['recording_id']:
                    raise ValueError('Inconsistent Stage recording')
        if dataset is None:
            rid = m['recording_id']
            dataset = EventDataset([dict(id=rid)], 'inference', WindowConfig(**m['window']),
                                   times_by_id={rid: axis}, legacy=m['legacy'],
                                   sampling=SamplingConfig(strategy=m.get('sampling_strategy')))
        expected = [q for s in dataset.samples for q in s.window.query_frames]
        frames = a['query_frames']
        if (self.windows != window_index(dataset.samples) or not np.issubdtype(frames.dtype, np.integer)
                or not np.array_equal(frames, expected) or np.any(np.diff(frames) <= 0)):
            raise ValueError('Missing, duplicate or misaligned queries/windows')
        self._outputs(a)
        if ('refinement' in m) != (self.refined is not None):
            raise ValueError('Incomplete refinement archive')
        if self.refined is not None:
            from .refinement import fine_windows
            expected = [q for w in fine_windows(self) for q in w.query_frames]
            frames = self.refined['query_frames']
            if (m['legacy'] or not m['refinement']['enabled'] or not np.issubdtype(frames.dtype, np.integer)
                    or not np.array_equal(frames, expected) or not 0 < m['refinement']['fusion_weight'] < 1):
                raise ValueError('Incompatible refinement grid')
            self._outputs(self.refined)

    def _outputs(self, a):
        m, frames = self.metadata, a['query_frames']
        shapes = LEGACY_SHAPES if m['legacy'] else V6_SHAPES
        if set(a) != {'query_frames', *shapes}:
            raise ValueError('Unexpected model output fields')
        for name, tail in shapes.items():
            values = a[name]
            if (values.shape != (len(frames), *tail) or values.dtype.kind != 'f'
                    or not np.isfinite(values).all()):
                raise ValueError(f'Invalid values or dimensions for {name}')
            if name.startswith('seconds_') and np.any(values < 0):
                raise ValueError('Negative temporal distance')
        p = a['probabilities']
        if np.any((p < 0) | (p > 1)):
            raise ValueError('Probability outside [0, 1]')
        if not m['independent_handover']:
            pair = p[:, :, [EVENTS.index(c) for c in HANDOVERS]]
            if not np.array_equal(pair[:, 0], pair[:, 1]) or np.any(pair.sum(-1) > 1.00001):
                raise ValueError('Inconsistent shared handover probabilities')

    def save(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        self.validate()
        np.save(root/RAW_FILES[0], self.times, allow_pickle=False)
        write_json(root/RAW_FILES[1], self.windows)
        np.savez_compressed(root/RAW_FILES[2], **self.arrays)
        files = list(RAW_FILES)
        if self.refined is not None:
            np.savez_compressed(root/'refinement.npz', **self.refined)
            files.append('refinement.npz')
        write_json(root/'metadata.json', dict(self.metadata,
                   files={name: digest(root/name) for name in files}))

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        meta = read_json(root/'metadata.json')
        files = list(RAW_FILES) + (['refinement.npz'] if 'refinement' in meta else [])
        if meta.pop('files') != {name: digest(root/name) for name in files}:
            raise ValueError('Damaged query archive')
        with np.load(root/RAW_FILES[2], allow_pickle=False) as data:
            raw = cls(meta, np.load(root/RAW_FILES[0], allow_pickle=False),
                      read_json(root/RAW_FILES[1]), dict(data))
        if 'refinement' in meta:
            with np.load(root/'refinement.npz', allow_pickle=False) as data:
                raw.refined = dict(data)
        raw.validate()
        return raw
