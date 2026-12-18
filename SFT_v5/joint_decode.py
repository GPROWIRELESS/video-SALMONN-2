"""One forward pass per window. Keep raw scores for repeatable offline decoding."""
from .decode_config import DecodeConfig
from .joint_data import STAGES, export_annotations
from .joint_windows import source_spans, windows
from .temporal_decode import assemble
from .timeline import TRACKS, write_json


def observations(queries, window, logits, predicted):
    import torch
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
                                   probabilities=dict(zip(STAGES[key], scores, strict=True)),
                                   frame_number=bounds[i][h][j])
            if queries.settings.events:
                result['events'] = {
                    name: dict(probability=probabilities[j][i][h][1], frame_number=bounds[i][h][j])
                    for j, name in enumerate(queries.settings.events, n)}
            row[hand] = result
        yield row


def collect_queries(model, data, video, *, cache_dir=None, prefetch=False, limits=None):
    import torch
    from .joint_frames import FrameQueries
    from .visual_cache import CacheLimits, WindowIO, recording_cache

    settings = model.frame_heads.settings
    reader = data.open_video(video)
    schedule = windows(source_spans(reader), settings)
    queries = FrameQueries(data.tokenizer, settings)
    rows = []
    with torch.inference_mode():
        if cache_dir or prefetch:
            io = WindowIO(queries, data, reader, recording_cache(cache_dir, video), prefetch, limits or CacheLimits())
            with io.prepare(schedule) as prepared:
                for w, item in zip(schedule, prepared, strict=True):
                    rows.extend(observations(queries, w, *queries.forward(model, data, reader, w, item, io)))
        else:
            for w in schedule:
                rows.extend(observations(queries, w, *queries.forward(model, data, reader, w)))
    stats = dict(**settings.metadata(), decoder='joint_frames', video=str(video), frames=len(reader),
                 sampling_fps=data.fps, windows=len(schedule), query_frames=len(rows))
    return rows, stats


def decode_both(rows, frames, settings, decoding):
    # These paths always start from the same raw rows. Never smooth a previous decode.
    return {'original': assemble(rows, frames, settings, DecodeConfig.original()),
            'temporal': assemble(rows, frames, settings, decoding.temporal)}


def save_both(directory, predictions, settings, decoding):
    for name, pred in predictions.items():
        dest = directory if name == decoding.mode else directory/name
        save_predictions(dest, pred, settings)


def prediction_files(target, settings):
    """Joint exports include shared events in each stage file, event-only has one file."""
    return {mode: export_annotations(target, mode, include_events=bool(settings.events))
            for mode in settings.stages or ('events',)}


def save_predictions(directory, target, settings):
    for mode, annotations in prediction_files(target, settings).items():
        filename = 'events.json' if mode == 'events' else f'stage_vlm_{mode}.json'
        write_json(directory / filename, annotations)
