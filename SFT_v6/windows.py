"""Label-free Event windows. Frame IDs are 1-based, all time intervals are [start, end)."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class WindowConfig:
    window_seconds: float = 2.
    visual_fps: float = 60.
    core_seconds: float = 1.
    prediction_stride: float = .1

    def __post_init__(self):
        if (not all(isfinite(x) and x > 0 for x in vars(self).values()) or
                not self.prediction_stride <= self.core_seconds <= self.window_seconds):
            raise ValueError('Expected positive FPS and 0 < stride <= core <= visual window')


@dataclass(frozen=True)
class EventWindow:
    start_seconds: float
    end_seconds: float
    core_start_seconds: float
    core_end_seconds: float
    first_frame: int
    last_frame: int
    visual_frames: tuple[int, ...]  # unique, before pair padding
    query_frames: tuple[int, ...]
    # Adjacent grid points prevent a second start/end peak across a core seam.
    previous_query: int | None = None
    next_query: int | None = None


def time_axis(times):
    """One source PTS per frame, followed by the exclusive end of the recording."""
    axis = np.asarray(times, dtype=np.float64)
    if (axis.ndim != 1 or len(axis) < 2 or axis[0] != 0 or
            not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)):
        raise ValueError('Source PTS must increase strictly from zero to the video end')
    return axis


def _frames_at(times, seconds):
    # searchsorted(right) gives the 1-based frame on screen at this instant.
    return np.searchsorted(times, seconds, side='right').clip(1, len(times)-1)


def make_window(times, config, core_start, core_end, queries, previous=None, following=None):
    """Shift the visual interval at video edges without changing core ownership."""
    duration = float(times[-1])
    if not 0 <= core_start < core_end <= duration or not len(queries):
        raise ValueError('Invalid core or empty query list')
    start = max(0., min(core_start - (config.window_seconds-config.core_seconds)/2,
                        duration-config.window_seconds))
    end = min(duration, start+config.window_seconds)
    first, last = int(_frames_at(times, start)), int(np.searchsorted(times, end))
    if not first <= queries[0] <= queries[-1] <= last or np.any(np.diff(queries) <= 0):
        raise ValueError('Queries must be ordered, unique and inside their visual window')
    count = max(1, round((end-start)*config.visual_fps))
    if last-first+1 <= count:
        frames = tuple(range(first, last+1))
    elif last-first == count:
        # At native FPS a shifted interval can straddle two partial edge frames.
        # Drop the less visible edge instead of losing interior action to PTS jitter.
        skip_first = int(times[first]-start < end-times[last-1])
        frames = tuple(range(first+skip_first, first+skip_first+count))
    else:
        # Use PTS bin centers. Never synthesize extra frames in slow VFR sections.
        centers = start + (np.arange(count)+.5)*((end-start)/count)
        frames = tuple(np.unique(_frames_at(times, centers)).tolist())
    return EventWindow(start, end, core_start, core_end, first, last, frames,
                       tuple(map(int, queries)), previous, following)


def regular_windows(times, config=WindowConfig()):
    """The single global midpoint grid shared by validation and inference."""
    times = time_axis(times)
    duration = float(times[-1])
    starts = np.arange(0, duration, config.prediction_stride)
    starts = starts[starts < duration]
    centers = (starts + np.minimum(starts+config.prediction_stride, duration))/2
    frames, indices = np.unique(_frames_at(times, centers), return_index=True)
    cores = np.floor(centers[indices]/config.core_seconds + 1e-12).astype(int)
    cuts = np.r_[0, np.flatnonzero(np.diff(cores))+1, len(frames)]
    result = []
    for i, j in zip(cuts[:-1], cuts[1:]):
        a = int(cores[i])*config.core_seconds
        result.append(make_window(times, config, a, min(a+config.core_seconds, duration),
                                  frames[i:j], int(frames[i-1]) if i else None,
                                  int(frames[j]) if j < len(frames) else None))
    return result


def training_window(times, config, anchor_frame, rng, jitter=True):
    """One training-only view centered approximately on a source frame."""
    stride = config.prediction_stride
    duration = float(times[-1])
    t = float(times[anchor_frame-1:anchor_frame+1].mean())
    offset = rng.uniform(-.25, .25) if jitter else 0.
    a = max(0., min(t - (.5+offset)*config.core_seconds, duration-config.core_seconds))
    b = min(duration, a+config.core_seconds)
    left = np.arange(0, b-a, stride)
    left = left[(left == 0) | (left < b-a-1e-12)]
    phase = rng.uniform(.1, .9) if jitter else .5
    centers = a + left + phase*np.minimum(stride, b-a-left)
    queries = np.unique(_frames_at(times, centers))
    before, after = _frames_at(times, [centers[0]-stride, centers[-1]+stride])
    return make_window(times, config, a, b, queries,
                       int(before) if a > 0 and before < queries[0] else None,
                       int(after) if b < duration and after > queries[-1] else None)


def window_inputs(times, window):
    """Right-pad only odd visual counts. Queries are unpadded until batching."""
    visual = np.array(window.visual_frames, dtype=np.int64)
    count = len(visual)
    if count % 2:
        visual = np.append(visual, visual[-1])
    queries = np.array(window.query_frames, dtype=np.int64)
    return dict(
        window=dict(start_seconds=window.start_seconds, end_seconds=window.end_seconds,
                    core_start_seconds=window.core_start_seconds, core_end_seconds=window.core_end_seconds),
        visual=dict(frame_ids=visual, timestamps=times[visual-1], valid_mask=np.arange(len(visual)) < count),
        queries=dict(frame_ids=queries, timestamps=times[queries-1], valid_mask=np.ones(len(queries), bool)))
