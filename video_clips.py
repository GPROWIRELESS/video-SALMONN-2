"""Shared source-frame boundaries for SALMONN timeline inference."""
import math


def clip_windows(count, source_fps):
    """Half-open source-frame ranges, split only above 90 seconds."""
    duration = count / source_fps
    boundaries = [0]
    if duration > 90:
        for seconds in range(60, math.ceil(duration), 60):
            frame = round(seconds * source_fps)
            if boundaries[-1] < frame < count:
                boundaries.append(frame)
    boundaries.append(count)
    return list(zip(boundaries, boundaries[1:]))
