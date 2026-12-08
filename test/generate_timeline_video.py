#!/usr/bin/env python3
"""Render SALMONN Pro-32B maneuver/action timelines beneath the source video.

Accept decimal seconds or MM:SS / HH:MM:SS timestamps from the model answer.
Reference and prediction tracks are displayed without accuracy scoring.
"""

import argparse
import csv
import itertools
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DIRECTORY = Path(__file__).resolve().parents[2] / "test"
STAGE_COLORS = {
    "reach": "#65aaff",
    "grasp": "#f3c86c",
    "transfer": "#57cfbf",
    "handoff": "#bb9bff",
    "regrasp": "#f0a4d3",
    "place": "#8ed68b",
    "drop": "#ff8b83",
}
OUTCOME_COLORS = {
    "placed": STAGE_COLORS["place"],
    "dropped": STAGE_COLORS["drop"],
    "abandoned": "#a8b5c8",
}
REFERENCE_ROW = 26
ANSWER_ROW = 121
REFERENCE_TRACK_HEIGHT = 27
FOREGROUND = "#edf2f8"
MUTED = "#afbed0"
TIME_VALUE = r"(?:[0-9]+:){0,2}[0-9]+(?:\.[0-9]+)?|unknown"
MANEUVER_PATTERN = re.compile(
    rf'^\(maneuver-(?P<number>\d+) :start (?P<start>{TIME_VALUE})'
    rf' :stop (?P<end>{TIME_VALUE}) :ring-color "(?P<ring>[a-z-]+)"'
    r' [^\n]*?:outcome "(?P<outcome>[^"]+)"',
    re.MULTILINE,
)
ACTION_PATTERN = re.compile(
    rf'^[ \t]*\((?P<stage>[a-z]+(?:-ring)?) (?P<start>{TIME_VALUE}) (?P<end>{TIME_VALUE})'
    r'(?: :manipulator "(?P<manipulator>[a-z-]+)")?(?=\s|\))',
    re.MULTILINE,
)


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    label: str
    color: str
    end_mark: str | None = None
    details: str = ""


def probe_video(path):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,duration:format=duration",
        "-of", "json", str(path),
    ]
    metadata = json.loads(subprocess.check_output(command))
    stream = metadata["streams"][0]
    duration = float(stream.get("duration") or metadata["format"]["duration"])
    return stream["width"], stream["height"], float(Fraction(stream["avg_frame_rate"])), duration


def normalize_stage(label):
    stage = label.removesuffix(" ring").removesuffix("-ring")
    return "grasp" if stage == "grab" else stage


def read_csv_intervals(path, first_frame, fps):
    intervals = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        for label, group in itertools.groupby(rows, key=lambda row: row["stage"].strip().lower()):
            frames = [int(row["Frame_Number"]) for row in group]
            stage = normalize_stage(label)
            if stage in {"", "none"}:
                continue
            for _, run in itertools.groupby(enumerate(frames), key=lambda item: item[1] - item[0]):
                run_frames = [frame for _, frame in run]
                intervals.append(Interval(
                    (run_frames[0] - first_frame) / fps,
                    (run_frames[-1] + 1 - first_frame) / fps,
                    stage,
                    STAGE_COLORS[stage],
                ))
    return intervals


def parse_timestamp(value):
    """Convert model clock timestamps or decimal seconds to seconds."""
    parts = value.split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"Unsupported timestamp: {value}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def read_model_intervals(answer, duration):
    headers = list(MANEUVER_PATTERN.finditer(answer))
    if not headers:
        raise ValueError("No maneuver records found in the SALMONN answer.")

    maneuvers = []
    actions = []
    for index, header in enumerate(headers):
        fields = header.groupdict()
        start = parse_timestamp(fields["start"]) if fields["start"] != "unknown" else 0.0
        end = parse_timestamp(fields["end"]) if fields["end"] != "unknown" else duration
        end_mark = OUTCOME_COLORS.get(fields["outcome"]) if fields["end"] != "unknown" else None
        maneuvers.append(Interval(start, end, str(int(fields["number"])), "#354762", end_mark))

        record_end = headers[index + 1].start() if index + 1 < len(headers) else len(answer)
        for match in ACTION_PATTERN.finditer(answer, header.end(), record_end):
            label, start, end, manipulator = match.groups()
            stage = normalize_stage(label)
            if stage in STAGE_COLORS and start != "unknown" and end != "unknown":
                details = ", ".join(value for value in (fields["ring"], manipulator) if value and value != "unknown")
                actions.append(Interval(parse_timestamp(start), parse_timestamp(end), stage, STAGE_COLORS[stage], details=details))
    return maneuvers, actions


def live_label_filters(assets, reference, actions, fps, duration, left, reference_y, answer_y):
    """Use timed overlays; this HPC's FFmpeg does not support drawtext reinit."""
    def frame_at(seconds):
        return max(0, math.ceil(seconds * fps - 1e-7))

    total = frame_at(duration)
    reference_frames = [(frame_at(i.start), frame_at(i.end), i) for i in reference]
    action_frames = [(frame_at(i.start), frame_at(i.end), i) for i in actions]
    boundaries = {0, total}
    for start, stop, _ in itertools.chain(reference_frames, action_frames):
        boundaries.update((min(start, total), min(stop, total)))
    boundaries = sorted(boundaries)
    filters = []
    for start, stop in zip(boundaries, boundaries[1:]):
        if stop <= start:
            continue
        ref = next((i for a, b, i in reference_frames if a <= start < b), None)
        active = [i for a, b, i in action_frames if a <= start < b]
        ref_text = ("Grab ring" if ref.label == "grasp" else f"{ref.label.title()} ring") if ref else "No labeled stage"
        names = list(dict.fromkeys(
            f"{i.label.title()} ({i.details})" if i.details else i.label.title() for i in active))
        for text, color, y, size in [
            (ref_text, ref.color if ref else MUTED, reference_y, 20),
            (" · ".join(names) or "No active action", FOREGROUND if names else MUTED, answer_y, 19),
        ]:
            name = f"label-{len(filters):04d}.txt"
            (assets / name).write_text(text, encoding="utf-8")
            filters.append(
                f"drawtext=fontfile=labels.ttf:textfile={name}:expansion=none:fontsize={size}:"
                f"fontcolor=0x{color[1:]}:x={left}:y={y}:enable='gte(n,{start})*lt(n,{stop})'")
    return ",".join(filters)


def place_in_lanes(intervals, duration):
    lanes = []
    for interval in sorted(intervals, key=lambda item: (item.start, item.end)):
        if max(0.0, interval.start) >= min(interval.end, duration):
            continue
        for lane in lanes:
            if interval.start >= lane[-1].end:
                lane.append(interval)
                break
        else:
            lanes.append([interval])
    return lanes


def format_time(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def draw_panel(path, width, duration, reference, actions, maneuvers, *, answer_label="SALMONN Pro-32B"):
    action_lanes = place_in_lanes(actions, duration) or [[]]
    maneuver_lanes = place_in_lanes(maneuvers, duration) or [[]]
    body_font = ImageFont.truetype("DejaVuSans.ttf", 13)
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    bar_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 10)
    track_color = "#1d2a3d"
    grid_color = "#33435b"

    left = 248
    right = width - 26
    reference_top = 57
    action_top = 149
    action_step = 22
    maneuver_step = 19
    maneuver_top = action_top + action_step * len(action_lanes) + 6
    ruler_top = maneuver_top + maneuver_step * len(maneuver_lanes) + 7
    legend_y = ruler_top + 47
    height = legend_y + 22
    height += height % 2
    panel = Image.new("RGB", (width, height), "#121b2a")
    draw = ImageDraw.Draw(panel)
    draw.line((0, 0, width, 0), fill=grid_color)

    def time_x(seconds):
        return round(left + min(max(seconds, 0.0), duration) / duration * (right - left))

    legend_x = left
    for stage, color in STAGE_COLORS.items():
        draw.rounded_rectangle((legend_x, legend_y - 5, legend_x + 10, legend_y + 5), radius=2, fill=color)
        draw.text((legend_x + 15, legend_y), stage.title(), fill=FOREGROUND, font=body_font, anchor="lm")
        legend_x += 22 + round(draw.textlength(stage.title(), font=body_font))

    draw.text((24, REFERENCE_ROW), "CSV stage labels", fill=FOREGROUND, font=title_font, anchor="lm")
    draw.line((24, 100, right, 100), fill=grid_color)
    draw.text((24, ANSWER_ROW), answer_label, fill=FOREGROUND, font=title_font, anchor="lm")
    draw.text((24, action_top + 9), "Predicted actions", fill=MUTED, font=body_font, anchor="lm")
    draw.text((24, maneuver_top + 8), "Maneuvers", fill=MUTED, font=body_font, anchor="lm")
    draw.text((24, ruler_top + 19), "Video time", fill=MUTED, font=body_font, anchor="lm")

    tracks = [(reference_top, REFERENCE_TRACK_HEIGHT, reference, False)]
    tracks += [(action_top + index * action_step, 18, lane, False) for index, lane in enumerate(action_lanes)]
    tracks += [(maneuver_top + index * maneuver_step, 16, lane, True) for index, lane in enumerate(maneuver_lanes)]
    for y, bar_height, _, _ in tracks:
        draw.rectangle((left, y, right, y + bar_height - 1), fill=track_color)

    tick_step = next(
        (step for step in (5, 10, 15, 30, 60, 120, 300, 600) if step / duration * (right - left) >= 76),
        max(600, math.ceil(duration / 600) * 600),
    )
    tick_times = [second for second in range(0, math.ceil(duration), tick_step) if time_x(second) < right - 48]
    for second in [*tick_times, duration]:
        x = time_x(second)
        for top, bottom in (
            (reference_top, reference_top + REFERENCE_TRACK_HEIGHT - 1), (action_top, ruler_top + 5)
        ):
            draw.line((x, top, x, bottom), fill=grid_color)
        anchor = "la" if second == 0 else "ra" if second == duration else "ma"
        draw.text((x, ruler_top + 10), format_time(second), fill=MUTED, font=body_font, anchor=anchor)

    for y, bar_height, intervals, is_maneuver in tracks:
        for interval in intervals:
            x1, end_x = time_x(interval.start), time_x(interval.end)
            x2 = min(right, max(x1 + 1, end_x - 1))
            if interval.end <= 0 or interval.start >= duration:
                continue
            draw.rectangle((x1, y, x2, y + bar_height - 1), fill=interval.color)
            if interval.end_mark:
                draw.rectangle((max(x1, x2 - 3), y, x2, y + bar_height - 1), fill=interval.end_mark)
            label = interval.label if is_maneuver else interval.label.title()
            if x2 - x1 >= draw.textlength(label, font=bar_font) + 7:
                text_color = FOREGROUND if is_maneuver else "#101928"
                draw.text(((x1 + x2) // 2, y + bar_height // 2), label, font=bar_font, fill=text_color, anchor="mm")

    panel.save(path)
    return height, left, right, reference_top, action_top, ruler_top + 6


def render(
    video, output, width, video_height, fps, duration, first_frame, reference, actions, maneuvers,
    *, answer_label="SALMONN Pro-32B", skill_assessments=None,
):
    with tempfile.TemporaryDirectory(prefix="timeline-assets-") as assets, tempfile.TemporaryDirectory(
        prefix=".timeline-render-", dir=output.parent
    ) as render_dir:
        panel_path = Path(assets) / "panel.png"
        playhead_path = Path(assets) / "playhead.png"
        output_path = Path(render_dir).resolve() / "timeline.mp4"
        height, left, right, playhead_top, action_top, playhead_bottom = draw_panel(
            panel_path, width, duration, reference, actions, maneuvers, answer_label=answer_label,
        )
        skill_filters = ""
        if skill_assessments is not None:
            # Append below the existing panel, retaining all original tracks.
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
            shutil.copyfile(font.path, Path(assets) / "skills.ttf")

            def wrap_line(text):
                lines, current = [], ""
                for word in text.split():
                    candidate = f"{current} {word}".strip()
                    if current and font.getlength(candidate) > width - 48:
                        lines.append(current)
                        current = word
                    else:
                        current = candidate
                return lines + [current]

            cards = []
            for item in skill_assessments:
                score = item["overall_score"]
                title = ("Two supplied tables | 1-5; N/E = not evaluable" if item.get("rubric_groups")
                         else f'Score: {score if score is not None else "N/A"}/5')
                lines = [f'{item["action_id"]} | {item["stage"]} | '
                         f'{item["start_seconds"]:.2f}-{item["end_seconds"]:.2f}s | '
                         f'{item["status"]} | {title}']
                values = item["scores"]
                if item.get("rubric_groups"):
                    for group in item['rubric_groups']:
                        lines.append(group['label'])
                        lines.extend(wrap_line("  |  ".join(
                            f'{metric["label"]}: {values[metric["id"]] if values[metric["id"]] is not None else "N/E"}'
                            for metric in group['metrics'])))
                else:
                    lines.append("    ".join(f'{key.replace("_", " ").title()}: {value if value is not None else "N/A"}'
                                             for key, value in values.items()))
                lines.extend(wrap_line("Assessment: " + item["summary"]))
                for evidence in item["evidence"]:
                    lines.extend(wrap_line(f'Evidence [{evidence["start_seconds"]:.2f}-{evidence["end_seconds"]:.2f}s]: '
                                           + evidence["observation"]))
                lines.extend(wrap_line("Improve: " + item["feedback"]))
                lines.extend(wrap_line("Limitations: " + item["limitations"]))
                cards.append((item, lines))
            # Separate lanes also support concurrent predicted actions.
            lanes = []
            placements = []
            for item, lines in sorted(cards, key=lambda pair: pair[0]["start_seconds"]):
                lane = next((i for i, end in enumerate(lanes) if end <= item["start_seconds"]), len(lanes))
                if lane == len(lanes):
                    lanes.append(item["end_seconds"])
                else:
                    lanes[lane] = item["end_seconds"]
                placements.append((item, lines, lane))
            card_height = max((len(lines) for _, lines in cards), default=1) * 24 + 12
            extra = 64 + card_height * max(1, len(lanes))
            extra += extra % 2
            with Image.open(panel_path) as original:
                expanded = Image.new("RGB", (width, height + extra), "#121b2a")
                expanded.paste(original, (0, 0))
                draw = ImageDraw.Draw(expanded)
                draw.line((24, height + 4, width - 24, height + 4), fill="#33435b")
                draw.text((24, height + 12), "Stage skill assessment | Pro-32B second pass | 1-5 rubric; N/A = not assessable",
                          font=font, fill=FOREGROUND)
                draw.text((24, height + 36), "Scores describe visible operation in this stage; uncalibrated model assessment.",
                          font=font, fill=MUTED)
                expanded.save(panel_path)
            filters_list = []
            for index, (item, lines, lane) in enumerate(placements):
                name = f"skill-{index:03d}.txt"
                (Path(assets) / name).write_text("\n".join(lines), encoding="utf-8")
                first = math.ceil(item["start_seconds"] * fps - 1e-7)
                last = math.ceil(item["end_seconds"] * fps - 1e-7)
                filters_list.append(
                    f"drawtext=fontfile=skills.ttf:textfile={name}:expansion=none:fontsize=16:line_spacing=5:"
                    f"fontcolor=0x{FOREGROUND[1:]}:x=24:y={video_height + height + 64 + lane * card_height}:"
                    f"enable='gte(n,{first})*lt(n,{last})'")
            skill_filters = ",".join(filters_list)
            if skill_filters:
                skill_filters += ","
            height += extra
        playhead_height = playhead_bottom - playhead_top
        playhead = Image.new("RGBA", (6, playhead_height))
        cursor = ImageDraw.Draw(playhead)
        for top, bottom in ((0, REFERENCE_TRACK_HEIGHT), (action_top - playhead_top, playhead_height)):
            cursor.rectangle((0, top, 5, bottom - 1), fill=(9, 15, 25, 155))
            cursor.rectangle((2, top, 3, bottom - 1), fill="#ffffff")
        playhead.save(playhead_path)
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
        shutil.copyfile(font.path, Path(assets) / "labels.ttf")

        x_expression = f"{left - 2}+({right - left})*min(max(t,0)/{duration},1)"
        reference_y = video_height + REFERENCE_ROW - 8
        answer_y = video_height + ANSWER_ROW - 8
        live_filters = live_label_filters(
            Path(assets), reference, actions, fps, duration, left, reference_y, answer_y)
        clock_text = r"Frame %{frame_num}  ·  %{pts\:hms}"
        filters = (
            f"[0:v]setpts=PTS-STARTPTS,pad={width}:{video_height + height}:0:0[base];"
            f"[base][1:v]overlay=0:{video_height}[panel];"
            f"[panel][2:v]overlay=x='{x_expression}':y={video_height + playhead_top},"
            f"{live_filters},"
            f"{skill_filters}"
            f"drawtext=fontfile=labels.ttf:fontsize=16:x={right}-tw:y={reference_y + 2}"
            f":fontcolor=0x{MUTED[1:]}:start_number={first_frame}:text='{clock_text}'[out]"
        )
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-filter_complex_threads", "2",
            "-i", str(video.resolve()), "-i", "panel.png", "-i", "playhead.png",
            "-filter_complex", filters, "-map", "[out]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads:v", "12",
            "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-c:a", "aac",
            "-movflags", "+faststart", str(output_path),
        ]
        subprocess.run(command, check=True, cwd=assets)
        output_path.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DIRECTORY / "test.mp4")
    parser.add_argument("--csv", type=Path, default=DIRECTORY / "test.csv")
    parser.add_argument("--answer", type=Path, default=DIRECTORY / "video-SALMONN-2-Pro-32B.json")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "video-SALMONN-2-Pro-32B_timeline.mp4")
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (args.video, args.csv, args.answer)}:
        parser.error("The output path must differ from the input paths.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.answer.open(encoding="utf-8") as handle:
        prediction = json.load(handle)
    width, height, fps, duration = probe_video(args.video)
    with args.csv.open(newline="", encoding="utf-8-sig") as handle:
        first_row = next(csv.DictReader(handle), None)
    if first_row is None:
        raise ValueError("The CSV is empty")
    first_frame = int(first_row["Frame_Number"])
    reference = read_csv_intervals(args.csv, first_frame, fps)
    maneuvers, actions = read_model_intervals(prediction["answer"], duration)
    print(f"Rendering {len(reference)} CSV stages, {len(actions)} predicted actions, and {len(maneuvers)} predicted maneuvers.", flush=True)
    answer_label = "SALMONN Pro-32B"
    render(args.video, args.output, width, height, fps, duration, first_frame, reference, actions, maneuvers,
           answer_label=answer_label)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
