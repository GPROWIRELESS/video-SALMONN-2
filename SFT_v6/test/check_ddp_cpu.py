"""Isolated CPU distributed check. Launch from a fresh interpreter on Linux."""
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from SFT_v6.test.tiny import setup
from SFT_v6.timeline import HERE
from SFT_v6.train import configuration, optimization, train_epoch


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+path, world_size=2, rank=rank)
    try:
        model, reader, ds = setup()
        ds.videos['test'] = __file__
        config = configuration(HERE/'configs/p3_smoke.yaml', base=True)
        config['accumulation'] = 2
        optimizer, scheduler = optimization(model, config, 2)
        ddp = DistributedDataParallel(model)
        before = model.heads.direction.weight.detach().clone()
        with patch('SFT_v6.train.open_video', return_value=reader):
            for epoch in range(2):
                step = train_epoch(ddp, ds, config, optimizer, scheduler, epoch, epoch, rank, 2)
                assert step == epoch+1
        current = model.heads.direction.weight.detach()
        assert not torch.equal(current, before)
        copies = [torch.empty_like(current) for _ in range(2)]
        dist.all_gather(copies, current)
        torch.testing.assert_close(*copies, atol=0, rtol=0)
        print('CPU Gloo, two steps, equal updated heads, rank', rank)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        torch.multiprocessing.start_processes(worker, args=(directory+'/store',), nprocs=2, start_method='fork')
