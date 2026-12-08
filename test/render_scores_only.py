#!/usr/bin/env python3
"""Keep an existing annotated video/timeline and replace assessment prose with scores."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeline-bottom', type=int, default=1300)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Output must differ from input')
    env = os.environ.copy()
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        # The workspace has cached Conda binaries without an activated environment.
        packages = Path.home() / '.conda/pkgs'
        binary_dir = next(packages.glob('ffmpeg-*/bin'))
        ffmpeg, ffprobe = str(binary_dir / 'ffmpeg'), str(binary_dir / 'ffprobe')
        env['LD_LIBRARY_PATH'] = ':'.join(map(str, packages.glob('*/lib'))) + ':' + env.get('LD_LIBRARY_PATH', '')
    info = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames:format=duration', '-of', 'json', str(args.input)
    ], env=env))
    width = info['streams'][0]['width']
    duration = float(info['format']['duration'])
    report = json.loads(args.report.read_text())
    assessments = sorted(report['assessments'], key=lambda x: x['start_seconds'])
    body = ImageFont.truetype('DejaVuSans.ttf', 21)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
    score_font = ImageFont.truetype('DejaVuSans-Bold.ttf', 23)
    panel_height = 394
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='scores-only-') as directory:
        assets = Path(directory)

        def card(item, name):
            panel = Image.new('RGB', (width, panel_height), '#121b2a')
            draw = ImageDraw.Draw(panel)
            draw.line((24, 0, width - 24, 0), fill='#33435b')
            draw.text((24, 13), 'Stage skill assessment', font=bold, fill='#edf2f8')
            draw.text((width - 24, 16), 'Scores: 1–5   |   N/E = not evaluable',
                      font=body, fill='#afbed0', anchor='ra')
            if item is None:
                draw.text((24, 52), 'No active assessed stage', font=body, fill='#afbed0')
            else:
                maneuver = int(item['action_id'].split('/')[0].split('-')[-1])
                action = item['stage'].replace('-', ' ').title()
                draw.text((24, 49), f'Maneuver {maneuver:02d}  ·  {action}  ·  '
                          f'{item["start_seconds"]:g}–{item["end_seconds"]:g}s',
                          font=body, fill='#afbed0')
                for column, group in enumerate(item['rubric_groups']):
                    x = 24 + column * (width // 2)
                    right = x + width // 2 - 48
                    draw.text((x, 91), group['label'].title(), font=bold, fill='#65aaff')
                    for row, metric in enumerate(group['metrics']):
                        y = 132 + row * 35
                        value = item['scores'][metric['id']]
                        label = metric['label']
                        # Retain the complete rubric label at this larger type size.
                        assert draw.textlength(label, font=body) < right - x - 70, label
                        draw.text((x, y), label, font=body, fill='#edf2f8')
                        draw.text((right, y), 'N/E' if value is None else str(value),
                                  font=score_font, fill='#afbed0' if value is None else '#8ed68b', anchor='ra')
                        draw.line((x, y + 30, right, y + 30), fill='#263449')
            panel.save(assets / name)

        boundaries = sorted({0.0, duration} | {
            min(duration, max(0.0, item[key])) for item in assessments
            for key in ('start_seconds', 'end_seconds')
        })
        entries = ['ffconcat version 1.0']
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            active = [item for item in assessments if item['start_seconds'] <= start < item['end_seconds']]
            if len(active) > 1:
                raise ValueError('Concurrent assessments require separate score panels')
            name = f'scores-{index:03d}.png'
            card(active[0] if active else None, name)
            entries += [f"file '{name}'", f'duration {end - start:.9f}']
        entries.append(f"file '{name}'")
        (assets / 'cards.ffconcat').write_text('\n'.join(entries) + '\n')
        # The existing video and timeline pixels keep their layout and timing.
        filters = (f'[0:v]crop={width}:{args.timeline_bottom}:0:0,'
                   f'pad={width}:{args.timeline_bottom + panel_height}[base];'
                   f'[base][1:v]overlay=0:{args.timeline_bottom}:eof_action=repeat[out]')
        subprocess.run([
            ffmpeg, '-hide_banner', '-loglevel', 'warning', '-stats', '-y',
            '-filter_complex_threads', '2', '-i', str(args.input.resolve()),
            '-safe', '0', '-f', 'concat', '-i', str(assets / 'cards.ffconcat'),
            '-filter_complex', filters, '-map', '[out]', '-map', '0:a?',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '17', '-threads', '12',
            '-pix_fmt', 'yuv420p', '-vsync', '0', '-c:a', 'copy', '-t', str(duration),
            '-movflags', '+faststart', str(args.output.resolve())
        ], env=env, check=True)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
