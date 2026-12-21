"""Optional per-view CPU LRU and atomic disk storage of frozen visual outputs."""
from collections import OrderedDict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def cache_key(version, video, name, view):
    data = [version, video, name, view['frame_ids'].tolist(), view['valid_mask'].tolist()]
    return sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def move(features, device):
    return tuple(tuple(x.detach().to(device) for x in group) for group in features)


class VisualCache:
    def __init__(self, directory=None, ram_mb=0):
        self.root = Path(directory) if directory else None
        self.capacity = int(ram_mb*1024**2)
        self.memory = OrderedDict()
        self.used = self.hits = self.misses = 0
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    def remember(self, key, value):
        size = sum(x.numel()*x.element_size() for group in value for x in group)
        if size > self.capacity:
            return
        while self.used + size > self.capacity:
            _, (_, old) = self.memory.popitem(last=False)
            self.used -= old
        self.memory[key] = value, size
        self.used += size

    @torch.no_grad()
    def get(self, key, tower, device, compute):
        if tower.training or any(p.requires_grad for p in tower.parameters()):
            raise ValueError('Visual features require a frozen eval tower')
        if key in self.memory:
            self.hits += 1
            self.memory.move_to_end(key)
            return move(self.memory[key][0], device)
        path = self.root / (key+'.pt') if self.root else None
        if path and path.exists():
            self.hits += 1
            value = torch.load(path, weights_only=True, map_location='cpu')
            self.remember(key, value)
            return move(value, device)
        self.misses += 1
        features = compute()
        if self.capacity or path:
            value = move(features, 'cpu')
            self.remember(key, value)
            if path:
                with NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                    try:
                        torch.save(value, tmp)
                        tmp.flush()
                        os.replace(tmp.name, path)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)
        return features
