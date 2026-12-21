"""Decode saved scores with NumPy alone, without loading the model, video or labels."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .decode import decode
from .decode_config import DEFAULT, load_config
from .prediction_io import Predictions
from .prompt_loader import save_prompt
from .timeline import write_json


def write_results(raw, config, directory, *, save_raw=False, source=None):
    details, events, diagnostics = decode(raw, config)
    target = Path(directory)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)/'result'
        if save_raw:
            raw.save(work)
        else:
            work.mkdir()
        if source:
            diagnostics['source'] = str(Path(source).resolve())
        save_prompt(work/'decoder_config.yaml', config)
        write_json(work/'event_segments.json', details)
        write_json(work/'events.json', events)
        write_json(work/'diagnostics.json', diagnostics)
        work.rename(target)
    return diagnostics


def archives(directory):
    directory = Path(directory)
    if (directory/'metadata.json').is_file():
        return [directory]
    found = sorted(p.parent for p in directory.glob('*/metadata.json'))
    if not found:
        raise ValueError(f'No raw prediction archives in {directory}')
    return found


def replay(directory, out, config):
    source, out = Path(directory).resolve(), Path(out).resolve()
    if out.is_relative_to(source):
        raise ValueError('Replay output must be outside the source archive')
    paths = archives(source)
    out.mkdir(parents=True, exist_ok=False)
    for path in paths:
        raw = Predictions.load(path)
        print(write_results(raw, config, out/path.name, source=path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--decoder', type=Path, default=DEFAULT)
    args = parser.parse_args()
    replay(args.input, args.out, load_config(args.decoder))


if __name__ == '__main__':
    main()
