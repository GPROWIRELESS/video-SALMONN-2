"""Capture the actual model input for the first training window, without reading pixels."""
import argparse
from pathlib import Path

from .joint_data import OUTPUT, load_manifest
from .joint_frames import FrameQueries
from .joint_windows import settings_from_args, source_spans, window_arguments, windows
from .prompt_loader import save_prompt


def save_previews(directory, settings, data, record):
    queries = FrameQueries(data.tokenizer, settings)
    reader = data.open_video(record['video'])
    window = windows(source_spans(reader, record['frames']), settings)[0]
    inputs, _, _ = queries.encode(data, reader, window, decode=False)
    example = data.tokenizer.decode(inputs['input_ids'][0].tolist(), skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
    rendered = settings.prompt_config['system_prompt'] + '\n\n' + settings.prompt
    for filename, text in [('prompt_rendered.txt', rendered), ('prompt_example.txt', example)]:
        with (directory/filename).open('x', encoding='utf-8') as stream:
            stream.write(text + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    window_arguments(parser)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--fps', type=float, default=10.)
    parser.add_argument('--resolution', type=int, nargs=2, default=[256, 192])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new preview directory')
    from .timeline_data import VideoInput

    settings = settings_from_args(args)
    records = load_manifest(args.manifest)['recordings']
    record = next((r for r in records if r['split'] == 'train'), None)
    if not record:
        parser.error('No training video in the manifest')
    data = VideoInput(args.model, args.fps, args.resolution, prompt=settings.prompt)
    args.out.mkdir(parents=True)
    save_previews(args.out, settings, data, record)
    save_prompt(args.out/'prompt.yaml', settings.prompt_config)
    print(record['id'], args.out/'prompt_example.txt')


if __name__ == '__main__':
    main()
