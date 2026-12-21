"""Build additional full-frame views from one recording's presentation times."""
import numpy as np


def _view(times, frames):
    ids = np.unique(frames).astype(np.int64)
    n = len(ids)
    if n % 2:
        ids = np.append(ids, ids[-1])
    return dict(frame_ids=ids, timestamps=times[ids-1], valid_mask=np.arange(len(ids)) < n)


def global_view(times, opts, stage=None):
    count = opts.get('max_frames', 16)
    if count < 1:
        raise ValueError('Invalid global frame count')
    quota = opts.get('transition_frames', 0) if stage else 0
    if not 0 <= quota < count:
        raise ValueError('Invalid transition quota')
    n = count-quota
    ids = set(np.searchsorted(times, (np.arange(n)+.5)*times[-1]/n, side='right'))
    if quota:
        limit = len(ids)+quota
        for t in stage.transition_times:
            ids.add(int(times.searchsorted(t, side='right')))
            if len(ids) == limit:
                break
        # Fill unused slots without introducing a variable frame count cue.
        for i in np.searchsorted(times, (np.arange(count)+.5)*times[-1]/count, side='right'):
            if len(ids) == count:
                break
            ids.add(int(i))
    return _view(times, sorted(ids))


def views(times, window, config):
    center = (window.core_start_seconds + window.core_end_seconds) / 2
    extra = {}
    for name in ('temporal', 'historical', 'global'):
        opts = config.get(name, {})
        if not opts.get('enabled', False):
            continue
        if name == 'global':
            extra[name] = global_view(times, opts)
            continue
        else:
            if name == 'historical':
                lo, hi = center+opts.get('start_seconds', -36), center+opts.get('end_seconds', -6)
                if not lo < hi <= center:
                    raise ValueError('Historical view must precede the center')
            else:
                radius = opts.get('window_seconds', 12)/2
                lo, hi = center-radius, center+radius
            fps = opts.get('fps', 4 if name == 'temporal' else 1)
            if fps <= 0 or hi <= lo:
                raise ValueError('Invalid context range or FPS')
            lo, hi = max(0., lo), min(times[-1], hi)
            if hi <= lo:
                continue
            count = max(1, round((hi-lo)*fps))
            samples = lo + (np.arange(count)+.5)*(hi-lo)/count
        extra[name] = _view(times, np.searchsorted(times, samples, side='right'))
    return extra
