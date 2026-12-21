"""Read a single recording of offline Stage predictions. No model or labels required."""
from bisect import bisect_right
from hashlib import sha256
from math import isfinite, log
from pathlib import Path

import numpy as np

from .joint_data import STAGES, validate_target
from .timeline import TRACKS, read_json, write_json

STAGE_FPS = (8, 12, 16)
FILES = ('timeline.json', 'probabilities.npz', 'transitions.json')
SOURCES = ('in_sample', 'held_out', 'oof')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_times(record):
    """Read timestamps, without decoding or sampling the image stream."""
    from decord import VideoReader
    from .joint_windows import source_spans
    video = Path(record['video'])
    require(video.parent.name == record['id'], 'Video ID mismatch')
    reader = VideoReader(str(video), num_threads=1)
    spans = source_spans(reader, record['frames'])
    require(np.isclose(reader.get_avg_fps(), record['source_fps'], rtol=1e-5),
            'Source FPS differs from manifest')
    return np.r_[spans[:, 0], spans[-1, 1]]


def _hands(hand):
    require(hand in (*TRACKS, 'both'), 'Expected left, right or both')
    return TRACKS if hand == 'both' else (hand,)


class StageContext:
    """1-based inclusive source frames. Seconds are relative to the video start."""

    def __init__(self, metadata, timeline, arrays):
        self.metadata = metadata
        self.timeline = timeline
        self.arrays = arrays
        self.times = arrays['times']
        frames = metadata['frames']
        require((metadata['prediction_source'] == 'oracle' and 'fps' not in metadata) or
                (metadata['prediction_source'] in SOURCES and metadata['fps'] in STAGE_FPS),
                'Invalid Stage FPS or prediction source')
        validate_target(timeline, frames, tasks=tuple(STAGES))
        require(self.times.shape == (frames+1,) and self.times[0] == 0 and
                np.isfinite(self.times).all() and np.all(np.diff(self.times) > 0),
                'Invalid source time axis')
        self.duration = float(self.times[-1])
        q = arrays['queries']
        require(q.ndim == 1 and q.size and np.issubdtype(q.dtype, np.integer)
                and 1 <= q[0] <= q[-1] <= frames and np.all(np.diff(q) > 0),
                'Invalid Stage query frames')
        self.query_times = self.times[q-1]
        keys = {'times', 'queries'}
        self.starts = {}
        self.transitions = []
        for hand in TRACKS:
            for mode, labels in STAGES.items():
                key = f'{hand}_{mode}'
                keys.add(key)
                probs = arrays[key]
                require(probs.shape == (len(q), len(labels)) and np.isfinite(probs).all()
                        and np.all((0 <= probs) & (probs <= 1))
                        and np.allclose(probs.sum(axis=1), 1, atol=1e-5), f'Invalid {key} probabilities')
                rows = timeline[hand][mode]
                self.starts[key] = [r['frame_number'][0] for r in rows]
                for before, after in zip(rows, rows[1:]):
                    frame = after['frame_number'][0]
                    require(before['label'] != after['label'], 'Repeated Stage at transition')
                    self.transitions.append(dict(hand=hand, mode=mode, frame=frame,
                                                 seconds=float(self.times[frame-1]),
                                                 previous=before['label'], current=after['label']))
        require(set(arrays) == keys, 'Unexpected cache fields')
        self.transitions.sort(key=lambda t: t['frame'])

    def verify_video(self, video):
        # Equal file sizes and timestamps do not prove frame content is unchanged.
        require(self.metadata.get('video_sha256') == digest(video),
                f"{self.metadata['recording_id']}: Stage cache belongs to a different video")

    def prediction_metadata(self):
        return dict(stage_timeline=self.timeline, stage_metadata=self.metadata,
                    stage_query_frames=self.arrays['queries'].tolist(),
                    stage_probabilities={k: v.tolist() for k, v in self.arrays.items()
                                         if k not in ('queries', 'times')})

    def save(self, directory):
        require(self.metadata['prediction_source'] in SOURCES, 'Oracle contexts cannot be saved')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory/'timeline.json', self.timeline)
        write_json(directory/'transitions.json', self.transitions)
        np.savez_compressed(directory/'probabilities.npz', **self.arrays)
        write_json(directory/'metadata.json', dict(self.metadata,
                   files={name: digest(directory/name) for name in FILES}))

    @classmethod
    def load(cls, cache_dir, recording_id, *, fps=None, source=None):
        """Load one recording, or explicitly disable Stage conditioning with source='none'."""
        if source == 'none':
            return None
        require(source is None or source in SOURCES, 'Unsupported prediction source')
        root = Path(cache_dir)
        header = read_json(root/'metadata.json')
        index = read_json(root/'index.json')
        require(header['schema'] == 1 and header['index_sha256'] == digest(root/'index.json'),
                'Stage index mismatch')
        require(recording_id in index and Path(recording_id).name == recording_id, 'Unknown recording')
        directory = root/recording_id
        require(digest(directory/'metadata.json') == index[recording_id], 'Recording metadata mismatch')
        meta = read_json(directory/'metadata.json')
        require(meta['prediction_source'] in SOURCES, 'Invalid stored Stage source')
        require(meta['recording_id'] == recording_id and meta['fps'] == header['fps']
                and meta['checkpoint'] == header['checkpoint']
                and meta['prompt_sha256'] == header['prompt_sha256']
                and meta['decode_config'] == header['decode_config'], 'Mixed Stage runs')
        for field in ('manifest_sha256', 'training_manifest_sha256', 'fold', 'parent_fold',
                      'fixed_epoch', 'training_ids'):
            require(header.get(field) == meta.get(field), f'Mixed Stage {field}')
        require(fps is None or fps == meta['fps'], 'Wrong Stage FPS')
        require(source is None or source == meta['prediction_source'], 'Wrong prediction source')
        require(meta.pop('files') == {name: digest(directory/name) for name in FILES},
                'Damaged Stage context files')
        with np.load(directory/'probabilities.npz', allow_pickle=False) as archive:
            obj = cls(meta, read_json(directory/'timeline.json'), dict(archive))
        require(obj.transitions == read_json(directory/'transitions.json'), 'Stage transition mismatch')
        return obj

    def _at(self, frame, hand, mode):
        key = f'{hand}_{mode}'
        rows = self.timeline[hand][mode]
        i = bisect_right(self.starts[key], frame)-1
        row = rows[i]
        start, end = row['frame_number']
        t = float(self.times[frame-1])
        p = {label: float(np.interp(t, self.query_times, col))
             for label, col in zip(STAGES[mode], self.arrays[key].T)}
        distances = [abs(t-float(self.times[f-1])) for f in self.starts[key][1:]]
        return dict(label=row['label'], probabilities=p, confidence=p[row['label']],
                    nearest_transition_seconds=min(distances, default=None),
                    entropy=-sum(x*log(x) for x in p.values() if x),
                    previous_stage=rows[i-1]['label'] if i else None,
                    next_stage=rows[i+1]['label'] if i+1 < len(rows) else None,
                    elapsed_seconds=t-float(self.times[start-1]),
                    remaining_seconds=float(self.times[end])-t,
                    duration_seconds=float(self.times[end]-self.times[start-1]))

    def at_frame(self, frame, hand):
        require(type(frame) is int and 1 <= frame <= self.metadata['frames'], 'Frame out of range')
        if hand == 'both':
            return {h: self.at_frame(frame, h) for h in TRACKS}
        require(hand in TRACKS, 'Invalid hand')
        views = {m: self._at(frame, hand, m) for m in STAGES}
        return dict(frame=frame, hand=hand, **views)

    def get_window(self, start_seconds, end_seconds, hand='both'):
        """Clip Stage segments to [start, end), without reading a neighboring recording."""
        require(isfinite(start_seconds) and isfinite(end_seconds) and start_seconds <= end_seconds,
                'Invalid time interval')
        lo, hi = max(0., start_seconds), min(self.duration, end_seconds)
        result = {}
        for h in _hands(hand):
            result[h] = {}
            for mode, rows in self.timeline[h].items():
                segments = result[h][mode] = []
                for r in rows:
                    a, b = r['frame_number']
                    start, end = max(lo, float(self.times[a-1])), min(hi, float(self.times[b]))
                    if start < end:
                        segments.append(dict(label=r['label'], start_seconds=start, end_seconds=end))
        return result

    def get_history(self, time_seconds, history_seconds=30., hand='both'):
        require(0 <= time_seconds <= self.duration and history_seconds >= 0, 'Invalid history bounds')
        return self.get_window(time_seconds-history_seconds, time_seconds, hand)

    def get_global(self, hand='both'):
        return self.get_window(0., self.duration, hand)

    def get_transitions(self, time_seconds, radius_seconds=2., hand='both'):
        require(0 <= time_seconds <= self.duration and isfinite(radius_seconds)
                and radius_seconds >= 0, 'Invalid transition bounds')
        hands = _hands(hand)
        return [dict(t) for t in self.transitions if t['hand'] in hands
                and abs(t['seconds']-time_seconds) <= radius_seconds]
