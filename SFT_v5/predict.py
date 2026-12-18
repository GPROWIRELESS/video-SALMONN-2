"""Generate original and temporally decoded timelines from the same adapter pass."""
import argparse
from pathlib import Path

from .decode_config import Decoding, decoder_arguments
from .joint_data import OUTPUT
from .joint_decode import collect_queries, decode_both, save_both
from .joint_windows import Settings
from .prompt_loader import save_prompt
from .timeline import read_json, write_json


def checkpoint_path(path):
    """A pointer copied with its sibling epochs should still work after a move."""
    path = Path(path).resolve()
    if path.is_file() and path.suffix == '.json':
        target = Path(read_json(path)['checkpoint'])
        local = path.parent/target.name
        path = local if (local/'input_config.json').is_file() else path.parent/target
    if not (path/'input_config.json').is_file():
        raise ValueError(f'Expected an epoch directory or a checkpoint pointer, got {path}')
    return path.resolve()


def inference_arguments(parser):
    parser.add_argument('--adapter', required=True, type=Path, help='Epoch directory or best*.json')
    parser.add_argument('--out', type=Path, help='New result directory')
    decoder_arguments(parser)


def load_inference(args):
    # Replay and command-line help do not need the GPU model dependencies.
    import torch
    from .model_runtime import load_model
    from .timeline_data import VideoInput

    torch.set_num_threads(4)
    adapter = checkpoint_path(args.adapter)
    config = read_json(adapter/'input_config.json')
    settings = Settings.from_config(config)
    decoding = Decoding.from_args(args, config)
    data = VideoInput(config['model'], config['fps'], config['resolution'], prompt=settings.prompt)
    model = load_model(data.model, adapter, settings=settings)
    metadata = dict(**data.settings(), **settings.metadata(), **decoding.metadata(), adapter=str(adapter))
    return model, data, decoding, metadata


def save_inputs(directory, metadata, decoding):
    write_json(directory/'input_config.json', metadata)
    save_prompt(directory/'prompt.yaml', metadata['prompt_config'])
    decoding.temporal.save(directory/'decoder.yaml')


def generate(model, data, video, directory, decoding, **kwargs):
    settings = model.frame_heads.settings
    directory = Path(directory)
    directory.mkdir(parents=True)
    try:
        rows, stats = collect_queries(model, data, video, **kwargs)
        write_json(directory/'window_answers.json', rows)
        predictions = decode_both(rows, stats['frames'], settings, decoding)
    except ValueError as exc:
        write_json(directory/'generation.json', dict(video=str(video), error=str(exc), **decoding.metadata()))
        return None, None, str(exc)
    save_both(directory, predictions, settings, decoding)
    write_json(directory/'generation.json', dict(**stats, **decoding.metadata(), error=None))
    return predictions, rows, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_arguments(parser)
    parser.add_argument('--video', required=True, type=Path)
    args = parser.parse_args()
    dest = args.out or OUTPUT/'prediction'
    if dest.exists():
        parser.error(f'Choose a new prediction directory: {dest}')
    if not args.video.is_file():
        parser.error(f'No such video: {args.video}')
    model, data, decoding, metadata = load_inference(args)
    _, _, error = generate(model, data, args.video, dest, decoding)
    save_inputs(dest, metadata, decoding)
    if error:
        raise SystemExit(f'Invalid prediction: {error}')
    print(dest)


if __name__ == '__main__':
    main()
