"""CPU checks for interruption, live log import, and TensorBoard replay."""
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from sync_tensorboard import last_steps, main, sync
from tb_metrics import training_writer, write_scalars
from timeline import write_json


class TensorBoardTest(unittest.TestCase):
    def test_import_is_scoped_to_one_experiment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, loss in [('v4c1', 1.0), ('v4c2', 2.0)]:
                run = root/name
                write_json(run/'checkpoints/config.json', dict(task_mode='stage', lr=2e-5, frame_lr=1e-3))
                (run/'status.txt').write_text('TRAINING\n')
                (run/'run.log').write_text(
                    '2026-12-17 13:58:03,215 INFO Epoch 1 sampling {}\n'
                    f"2026-12-17 13:58:03,216 INFO Epoch 1, update 1, rec: {{'loss': {loss}}}\n")
                with patch.object(sys, 'argv', ['sync_tensorboard.py', str(run)]):
                    main()
            self.assertFalse((root/'tensorboard').exists())
            for name, loss in [('v4c1', 1.0), ('v4c2', 2.0)]:
                events = EventAccumulator(str(root/name/'tensorboard')).Reload()
                self.assertEqual([v.value for v in events.Scalars('train/loss')], [loss])

    def test_resume_discards_only_unfinished_steps(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            logger = logging.getLogger('test')
            with training_writer(dest, 0, False, logger) as writer:
                write_scalars(writer, 10, {'train/loss': 2.})
                write_scalars(writer, 11, {'train/loss': 99.})
            with training_writer(dest, 10, True, logger) as writer:
                write_scalars(writer, 11, {'train/loss': 1.})
            events = EventAccumulator(tmp).Reload().Scalars('train/loss')
            self.assertEqual([(e.step, e.value) for e in events], [(10, 2.), (11, 1.)])

    def test_sync_checkpoint_and_partial_epoch(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            out = run/'checkpoints'
            first = out/'epoch-1'
            write_json(out/'config.json', dict(task_mode='event', lr=2e-5, event_frame_lr=1e-4))
            write_json(first/'steps.json', [dict(step=65, optimizer_steps=65, loss=1.)])
            write_json(first/'timing.json', dict(epoch_seconds=120))
            write_json(first/'validation/metrics.json', dict(invalid_recordings=0, stages={},
                       selection=dict(event=.25, score=.25), event_micro=dict(f1=.25, precision=None)))
            stamp = '2026-12-17 13:58:03,215 INFO '
            sample = ('Record rec update 5/20 | 0.5 windows/s | local loss 3.1000 | '
                      'local hits RAM 0 disk 1 | LRU 0.00 GiB | peak VRAM 37.25 GiB')
            log = run/'run.log'
            log.write_text(stamp+'Epoch 2 sampling {}\n'+stamp+sample+'\n'+stamp+'Epoch 2, update 85, rec: {')
            dest = run/'tb'
            seen = {}
            with SummaryWriter(str(dest)) as writer:
                self.assertGreater(sync(run, writer, seen, True), 0)
                self.assertEqual(sync(run, writer, seen, True), 0)
            self.assertEqual(seen['live/rank0_loss'], 70)
            self.assertEqual(seen['train/loss'], 65)
            self.assertEqual(seen['val/event_f1'], 65)
            self.assertNotIn('event/precision', seen)
            with log.open('a') as f:
                f.write("'loss': 2.25}\n")
            seen = last_steps(dest)
            with SummaryWriter(str(dest)) as writer:
                self.assertEqual(sync(run, writer, seen, True), 1)
            events = EventAccumulator(str(dest)).Reload().Scalars('train/loss')
            self.assertEqual([(e.step, e.value) for e in events], [(65, 1.), (85, 2.25)])


if __name__ == '__main__':
    unittest.main()
