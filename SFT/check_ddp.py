"""Two CPU workers exercise prefetch, cache reuse, DDP padding and validation.

Run with python -m torch.distributed.run --standalone --nproc-per-node=2 SFT/check_ddp.py.
"""
from contextlib import nullcontext
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from evaluate import evaluate
from joint_frames import FrameHeads, WindowModel, train_record
from joint_windows import Settings, Window
from tb_metrics import training_writer
from test_joint_frames import Tokenizer, example
from timeline import read_json, write_json
from train import finish_if_due, step_plateau
from visual_cache import CacheLimits


class Reader:
    def __len__(self):
        return 12

    def get_frame_timestamp(self, indices):
        return np.stack([indices / 6, (indices+1) / 6], axis=1)


class Data:
    tokenizer = Tokenizer()
    prompt = 'test'
    fps = 6.

    def open_video(self, video):
        return Reader()

    def encode_frames(self, reader, start, stop, decode, **kwargs):
        inputs = dict(input_ids=torch.tensor([[0]]), video_grid_thw=torch.tensor([[1, 4, 4]]))
        if decode:
            inputs['pixel_values_videos'] = torch.full((4, 8), float(start+1))
        return inputs, {}


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Identity().eval()
        self.embed = torch.nn.Embedding(7, 8)
        self.calls = 0

    def get_video_features(self, pixels, grid):
        self.calls += 1
        return (pixels,), [pixels + 1]

    def forward(self, input_ids, video_grid_thw, pixel_values_videos=None, cached_video_features=None, **kwargs):
        features = cached_video_features or self.get_video_features(pixel_values_videos, video_grid_thw)
        return SimpleNamespace(last_hidden_state=self.embed(input_ids) + features[1][0].mean())


class TinyModel(torch.nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.model = TinyBackbone()
        self.lm_head = torch.nn.Linear(8, 7)
        self.frame_heads = FrameHeads(8, settings)

    def get_input_embeddings(self):
        return self.model.embed

    def get_base_model(self):
        return self


def check(root, rank, writer):
    settings = Settings(task_mode='event', window_step=1., prediction_stride=.25)
    torch.manual_seed(7)
    model, data = TinyModel(settings), Data()
    replica = DistributedDataParallel(WindowModel(model))
    optimizer = torch.optim.AdamW(model.parameters())
    weights = dict(event_ce=1., event_frame=1., event_positive=dict.fromkeys(settings.events, 1.))
    rows = [dict(id=str(i), video=str(root/f'{i}.mp4'), target=example(), frames=12) for i in range(4)]
    if rank == 0:
        for row in rows:
            Path(row['video']).touch()
    dist.barrier()
    order = [Window(0, 6, (2,)), Window(0, 6, (4,)), Window(6, 12, (9,)),
             Window(6, 12, (10,)), Window(0, 6, (3,))]
    limits = CacheLimits(ram_bytes=1024, disk_bytes=2**20)
    for epoch in range(2):
        model.train()
        model.model.visual.eval()
        before = model.model.calls
        stats = train_record(model, optimizer, data, rows[0], order, supplements=0, weights=weights,
                             grad_clip=1., replica=replica, cache_dir=root/'cache', prefetch=True, limits=limits,
                             writer=writer, start_step=epoch*3)
        assert stats['optimizer_steps'] == 3
        assert stats['ram_hits'] >= 1
        if epoch:
            assert stats['cache_hits'] == 5
        directory = root/f'val-{epoch}'
        actual = evaluate(model, data, rows[1:], directory if rank == 0 else None,
                          distributed=True, cache_dir=root/'cache', prefetch=True, limits=limits)
        if epoch:
            assert before == model.model.calls
        if rank == 0:
            serial = evaluate(model, data, rows[1:], root/f'serial-{epoch}')
            assert actual == serial == read_json(directory/'metrics.json')
            assert actual['invalid_recordings'] == 0
            print(f'Epoch {epoch+1}: {stats["cache_hits"]}/5 train cache hits, validation matches serial')
        dist.barrier()

    # Only the writer has the new checkpoints. Both workers must make the same decision.
    args = SimpleNamespace(out=root, ddp=True, early_stop_patience=3, epochs=10)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5,
                                                         patience=1, threshold=0., threshold_mode='abs')
    checkpoints = []
    for epoch in range(1, 5):
        scores = None
        if rank == 0:
            checkpoints.append(root/f'epoch-{epoch}')
            scores = dict(invalid_recordings=0, selection=dict(score=.5, stage=.5))
            write_json(checkpoints[-1]/'validation/metrics.json', scores)
        step_plateau(scheduler, scores, distributed=True)
        assert optimizer.param_groups[0]['lr'] == (.001 if epoch < 3 else .0005)
        finished = finish_if_due(args, checkpoints, True, logging.getLogger('ddp'))
        assert finished == (epoch == 4)
    assert read_json(root/'final.json')['stop_reason'] == 'early_stopping'
    assert read_json(root/'best.json')['checkpoint'] == str(root.resolve()/'epoch-1')
    print(f'Rank {rank} reduced LR after epoch 3 and stopped after epoch 4')


if __name__ == '__main__':
    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2
        with TemporaryDirectory() if rank == 0 else nullcontext() as tmp:
            paths = [tmp]
            dist.broadcast_object_list(paths, src=0)
            root = Path(paths[0])
            logdir = root/'tensorboard'
            with training_writer(logdir, 0, False, logging.getLogger('ddp')) if rank == 0 else nullcontext() as writer:
                check(root, rank, writer)
            if rank == 0:
                from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
                assert len(list(logdir.glob('events.out.tfevents.*'))) == 1
                samples = EventAccumulator(str(logdir)).Reload().Scalars('live/rank0_loss')
                assert [sample.step for sample in samples] == [1, 4]
                print('One TensorBoard stream, correct global update offsets')
            # Rank zero owns the temporary directory. All readers must close
            # the checkpoint files before NFS can remove it.
            dist.barrier()
    finally:
        dist.destroy_process_group()
