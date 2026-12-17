"""Independent, inclusive source-frame decoding for each hand, stage task and event."""

import torch

from joint_data import STAGES, export_annotations, interval, validate_target
from joint_frames import FrameQueries
from joint_windows import source_spans, windows
from timeline import TRACKS, UNKNOWN, write_json
from visual_cache import CacheLimits, WindowIO, recording_cache


def observations(queries, window, logits, predicted):
    if not torch.isfinite(logits).all() or not torch.isfinite(predicted).all():
        raise ValueError('Nonfinite query outputs')
    probabilities = [logits[:, :, j, ids].softmax(-1).tolist() for j, ids in enumerate(queries.choices)]
    bounds = predicted.tolist()
    n = len(queries.settings.stages)
    for i, frame in enumerate(window.queries):
        row = dict(frame=frame, window=[window.first + 1, window.stop])
        for h, hand in enumerate(TRACKS):
            result = {}
            for j, key in enumerate(queries.settings.stages):
                scores = probabilities[j][i][h]
                result[key] = dict(label=STAGES[key][scores.index(max(scores))], confidence=max(scores),
                                   frame_number=bounds[i][h][j])
            if queries.settings.events:
                result['events'] = {
                    name: dict(probability=probabilities[j][i][h][1], frame_number=bounds[i][h][j])
                    for j, name in enumerate(queries.settings.events, n)}
            row[hand] = result
        yield row


def decode_track(samples, frames):
    """Fuse overlapping proposals by confidence, respecting all queried classes.

    A negative query always separates two instances. Disjoint proposals also
    separate adjacent instances of the same label, even without a negative query.
    """
    runs = []
    active = None
    for i, (q, label, weight, span) in enumerate(samples):
        if label is None:
            active = None
            continue
        left = max(1, min(q, round(span[0])))
        right = min(frames, max(q, round(span[1])))
        if active is None or active['label'] != label or active['last_end'] < left:
            active = dict(label=label, first=i, weight=0., left=0., right=0.)
            runs.append(active)
        active['last_end'] = right
        active['last'] = i
        active['weight'] += weight
        active['left'] += left * weight
        active['right'] += right * weight
    result = []
    for run in runs:
        i, j = run['first'], run['last']
        low = samples[i-1][0]+1 if i else 1
        high = samples[j+1][0]-1 if j+1 < len(samples) else frames
        start = max(low, min(samples[i][0], round(run['left']/run['weight'])))
        end = min(high, max(samples[j][0], round(run['right']/run['weight'])))
        if result and result[-1]['frame_number'][1] >= start:
            previous = result[-1]['frame_number']
            cut = (previous[1] + start - 1) // 2
            previous[1], start = cut, cut+1
        result.append(interval(run['label'], start, end))
    return result


def complete(rows, frames):
    """Fill gaps in the union without splitting overlapping events or joining attempts."""
    result, covered = [], 0
    for row in sorted(rows, key=lambda r: r['frame_number'][0]):
        a, b = row['frame_number']
        if a > covered+1:
            if row['label'] == UNKNOWN:
                row = interval(UNKNOWN, covered+1, b)
            elif result and result[-1]['label'] == UNKNOWN:
                result[-1]['frame_number'][1] = a-1
            else:
                result.append(interval(UNKNOWN, covered+1, a-1))
        result.append(row)
        covered = max(covered, b)
    if covered < frames:
        if result and result[-1]['label'] == UNKNOWN:
            result[-1]['frame_number'][1] = frames
        else:
            result.append(interval(UNKNOWN, covered+1, frames))
    return result


def assemble(rows, frames, settings):
    result = {}
    for hand in TRACKS:
        tracks = {}
        for key in settings.stages:
            samples = []
            for row in rows:
                stage = row[hand][key]
                samples.append((row['frame'], stage['label'], stage['confidence'], stage['frame_number']))
            tracks[key] = complete(decode_track(samples, frames), frames)
        if settings.events:
            events = []
            for label in settings.events:
                samples = []
                for row in rows:
                    p = row[hand]['events'][label]
                    prob = p['probability']
                    samples.append((row['frame'], label if prob >= .5 else None, prob, p['frame_number']))
                events.extend(decode_track(samples, frames))
            tracks['events'] = complete(events, frames)
        result[hand] = tracks
    validate_target(result, frames, tasks=settings.tasks)
    return result


@torch.inference_mode()
def predict_frames(model, data, video, window_seconds=None, *, cache_dir=None, prefetch=False, limits=CacheLimits()):
    settings = model.frame_heads.settings
    if window_seconds not in (None, settings.window_seconds):
        raise ValueError('Joint frame prediction requires the checkpoint window settings')
    reader = data.open_video(video)
    schedule = windows(source_spans(reader), settings)
    queries = FrameQueries(data.tokenizer, settings)
    rows = []
    if cache_dir or prefetch:
        io = WindowIO(queries, data, reader, recording_cache(cache_dir, video), prefetch, limits)
        with io.prepare(schedule) as prepared:
            for w, item in zip(schedule, prepared, strict=True):
                rows.extend(observations(queries, w, *queries.forward(model, data, reader, w, item, io)))
    else:
        for w in schedule:
            rows.extend(observations(queries, w, *queries.forward(model, data, reader, w)))
    result = assemble(rows, len(reader), settings)
    stats = dict(**settings.metadata(), decoder='joint_frames', video=str(video), frames=len(reader),
                 sampling_fps=data.fps, windows=len(schedule), query_frames=len(rows))
    return result, rows, stats


def prediction_files(target, settings):
    """Joint exports include shared events in each stage file, event-only has one file."""
    return {mode: export_annotations(target, mode, include_events=bool(settings.events))
            for mode in settings.stages or ('events',)}


def save_predictions(directory, target, settings):
    for mode, annotations in prediction_files(target, settings).items():
        filename = 'events.json' if mode == 'events' else f'stage_vlm_{mode}.json'
        write_json(directory / filename, annotations)
