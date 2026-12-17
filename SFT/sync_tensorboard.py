"""Backfill and follow one V4 run started before native TensorBoard logging."""
import argparse
import ast
from datetime import datetime
import fcntl
from pathlib import Path
import re
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from tb_metrics import epoch_scalars, lr_scalars, progress_scalars, record_scalars, write_scalars
from timeline import read_json


# The old launcher prints rank-zero samples between globally aggregated recording summaries.
SAMPLE = re.compile(r'Record \S+ update (\d+)/\d+ \| ([\d.]+) windows/s \| local loss ([\d.]+).*peak VRAM ([\d.]+) GiB')
RECORD = re.compile(r'Epoch (\d+), update (\d+), \S+: (\{.*\})$')
START = re.compile(r'Epoch (\d+) sampling ')
RATES = re.compile(r'Epoch (\d+) learning rates (\[.*\])$')


def points(run, active):
    out = run/'checkpoints'
    config = read_json(out/'config.json')
    task = config['task_mode']
    base_rates = [config[k] for k in ('lr', 'frame_lr', 'event_frame_lr') if k in config]
    ends = {0: 0}
    records = {}
    for checkpoint in sorted(out.glob('epoch-[0-9]*'), key=lambda p: int(p.name.split('-')[1])):
        epoch = int(checkpoint.name.split('-')[1])
        steps = read_json(checkpoint/'steps.json')
        timing = read_json(checkpoint/'timing.json')
        scores = read_json(checkpoint/'validation/metrics.json')
        ends[epoch] = steps[-1]['step']
        wall = (checkpoint/'timing.json').stat().st_mtime
        yield ends[epoch], wall, epoch_scalars(epoch, steps, timing, scores)
        yield ends[epoch-1]+1, wall-timing['epoch_seconds'], lr_scalars(timing.get('learning_rates', base_rates), task)
        for row in steps:
            records[row['step']] = wall, record_scalars(row)

    # Ignore the discarded partial epoch of stopped runs. For a live run, only
    # read through the epoch immediately following the last published checkpoint.
    last = max(ends)
    offset = None
    with (run/'run.log').open(errors='replace') as stream:
        for line in stream:
            if not line.endswith('\n'):
                break
            stamp, sep, msg = line.partition(' INFO ')
            if not sep:
                continue
            if match := START.match(msg):
                epoch = int(match[1])
                offset = ends.get(epoch - 1) if epoch <= last + int(active) else None
            elif match := RATES.match(msg):
                if active and int(match[1]) == last+1:
                    yield ends[last]+1, timestamp(stamp), lr_scalars(ast.literal_eval(match[2]), task)
            elif offset is not None and (match := SAMPLE.match(msg)):
                step, speed, loss, peak = match.groups()
                yield offset+int(step), timestamp(stamp), progress_scalars(float(loss), float(speed), float(peak))
            elif offset is not None and (match := RECORD.match(msg)):
                offset = int(match[2])
                if offset in records:
                    records[offset] = timestamp(stamp), records[offset][1]
                elif active and int(match[1]) == last+1:
                    records[offset] = timestamp(stamp), record_scalars(ast.literal_eval(match[3]))
    for step, (wall, values) in records.items():
        yield step, wall, values


def timestamp(stamp):
    return datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f').timestamp()


def last_steps(directory):
    if not any(directory.glob('events.out.tfevents.*')):
        return {}
    events = EventAccumulator(str(directory), size_guidance={'scalars': 0}).Reload()
    return {tag: events.Scalars(tag)[-1].step for tag in events.Tags()['scalars']}


def sync(run, writer, seen, active):
    count = 0
    for step, wall, values in sorted(points(run, active), key=lambda p: p[0]):
        new = {k: v for k, v in values.items() if step > seen.get(k, -1)}
        if new:
            written = write_scalars(writer, step, new, wall)
            seen.update(dict.fromkeys(written, step))
            count += len(written)
    if count:
        writer.flush()
        print(f'{run.name}: {count} scalars added, latest update {max(seen.values())}', flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='One experiment directory containing checkpoints/ and run.log')
    parser.add_argument('--watch', action='store_true', help='Follow the run until training exits')
    args = parser.parse_args()
    run = args.run
    if not (run/'checkpoints/config.json').is_file() or not (run/'run.log').is_file():
        parser.error(f'No V4 run logs and configuration in {run}')
    dest = run/'tensorboard'
    dest.mkdir(exist_ok=True)
    with (dest/'.sync.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(dest.glob('events.out.tfevents.*.sft')):
            return
        seen = last_steps(dest)
        with SummaryWriter(str(dest), filename_suffix='.sync', flush_secs=10) as writer:
            while not any(dest.glob('events.out.tfevents.*.sft')):
                active = 'TRAINING' in (run/'status.txt').read_text()
                sync(run, writer, seen, active)
                if not active or not args.watch:
                    return
                time.sleep(15)


if __name__ == '__main__':
    main()
