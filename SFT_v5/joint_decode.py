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


def _pipeline_rows(model, queries, data, reader, schedule, prepared, io):
    """CUDA queues the second shard asynchronously. Read its results off the
    submission thread so CPU synchronization doesn't stall the next window.
    """
    from concurrent.futures import ThreadPoolExecutor
    import torch

    @torch.inference_mode()
    def finish(window, hidden, positions):
        outputs = queries.project(model, window, hidden, positions)
        return list(observations(queries, window, *outputs))

    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        for window, item in zip(schedule, prepared, strict=True):
            hidden, positions = queries.hidden_states(model, data, reader, window, item, io)
            if pending is not None:
                yield from pending.result()
            pending = worker.submit(finish, window, hidden, positions)
        if pending is not None:
            yield from pending.result()


def collect_queries(model, data, video, *, cache_dir=None, prefetch=False, limits=None):
    import torch
    from .joint_frames import FrameQueries
    from .visual_cache import CacheLimits, WindowIO, recording_cache

    settings = model.frame_heads.settings
    reader = data.open_video(video)
    schedule = windows(source_spans(reader), settings)
    queries = FrameQueries(data.tokenizer, settings)
    rows = []
    pipeline = getattr(model.get_base_model().model.language_model, 'inference_split', None) is not None
    io = WindowIO(queries, data, reader, recording_cache(cache_dir, video),
                  prefetch or pipeline, limits or CacheLimits())
    with torch.inference_mode(), io.prepare(schedule) as prepared:
        if pipeline:
            rows.extend(_pipeline_rows(model, queries, data, reader, schedule, prepared, io))
        else:
            for w, item in zip(schedule, prepared, strict=True):
                rows.extend(observations(queries, w, *queries.forward(model, data, reader, w, item, io)))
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
