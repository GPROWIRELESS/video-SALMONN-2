"""Bounded CPU prefetch, RAM LRU and persistent features for a frozen vision tower."""
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import errno
import fcntl
from hashlib import sha256
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import BadZipFile
from pickle import UnpicklingError

import torch

from .scratch_quota import scratch_allows


def storage_bytes(features):
    # Split tensors can be views. Count each underlying allocation once.
    storages = [t.untyped_storage() for group in features for t in group]
    return sum({s.data_ptr(): s.nbytes() for s in storages}.values())


class FeatureLRU:
    """Only CPU tensors are retained. Prefetch and the training thread share this LRU."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.entries = OrderedDict()
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][0]
        return None

    def put(self, key, features):
        if not self.capacity:
            return
        if any(t.device.type != 'cpu' for group in features for t in group):
            raise ValueError('RAM cache requires CPU features')
        size = storage_bytes(features)
        with self.lock:
            if key in self.entries:
                self.used -= self.entries.pop(key)[1]
            if size > self.capacity:
                return
            while self.used + size > self.capacity:
                self.used -= self.entries.popitem(last=False)[1][1]
            self.entries[key] = (features, size)
            self.used += size


@dataclass(frozen=True)
class CacheLimits:
    ram_bytes: int = 0  # per process
    disk_bytes: int = 0  # shared across ranks and runs, zero means uncapped
    retained: FeatureLRU | None = None  # reuse a bounded set across validation passes
    scratch_reserve: int = 0  # space kept free outside this cache on Pioneer

    def reserve(self, path, size):
        if not self.disk_bytes and not self.scratch_reserve:
            return True
        # All ranks share visual-v1/<snapshot>/<recording>/<window>.pt.
        # Reserve before writing so the cap also covers concurrent .part files.
        root = path.parents[2]
        with (root/'.reserved_bytes').open('a+b') as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            ledger.seek(0)
            raw = ledger.read()
            used = int(raw) if raw else sum(p.stat().st_size for p in root.glob('*/*/*.pt'))
            # Allow for torch serialization headers and round up to a filesystem block.
            reserved = (size + 65536 + 4095) // 4096 * 4096
            if self.disk_bytes and used + reserved > self.disk_bytes:
                return False
            if self.scratch_reserve and not scratch_allows(root, used, reserved, self.scratch_reserve):
                return False
            ledger.truncate(0)
            ledger.write(str(used + reserved).encode())
            ledger.flush()
        return True


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def feature_root(directory, data, vision_batch_size=1):
    """Invalidate on changes to the snapshot, preprocessing or feature format.

    Language adapters, label weights, and question suffixes never enter the vision tower.
    """
    import decord
    import transformers

    snapshot = Path(data.model)
    files = sorted(p for p in snapshot.iterdir() if p.suffix in ('.json', '.safetensors', '.bin'))
    key = dict(snapshot=[_identity(p) for p in files], fps=data.fps, resolution=data.resolution,
               processor=data.processor.to_dict(), dtype='bfloat16', vision_batch_size=vision_batch_size,
               torch=torch.__version__,
               transformers=transformers.__version__, decord=decord.__version__)
    return Path(directory)/'visual-v1'/_digest(key)


def recording_cache(root, video):
    if root is None:
        return None
    directory = root/_digest(_identity(video))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _load(path):
    try:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        embeds, deep = saved
        if (len(embeds) == 1 and all(isinstance(x, torch.Tensor) and x.ndim == 2
                                    and x.shape == embeds[0].shape and x.dtype == embeds[0].dtype
                                    for x in (*embeds, *deep))):
            return saved
        raise ValueError('Invalid visual features')
    except FileNotFoundError:
        return None
    except (EOFError, UnpicklingError, RuntimeError, ValueError, TypeError, BadZipFile) as exc:
        logging.warning('Rebuilding unreadable cache entry %s (%s)', path, exc)
        return None


def _save(path, features, limits):
    # Another rank may be prefetching the same window. Only publish complete files.
    if not limits.reserve(path, storage_bytes(features)):
        return False
    with NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            torch.save(features, stream)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return True


def move_features(features, device):
    embeds, deep = features
    return tuple(x.to(device) for x in embeds), [x.to(device) for x in deep]


@dataclass
class PreparedWindow:
    inputs: dict
    positions: list
    features: tuple | None
    path: Path | None
    source: str


class WindowIO:
    """One reader thread per rank owns Decord. Only the training thread touches CUDA."""
    def __init__(self, queries, data, reader, directory=None, prefetch=False, limits=CacheLimits()):
        self.queries = queries
        self.data = data
        self.reader = reader
        self.directory = directory
        self.prefetch = prefetch
        self.limits = limits
        self.ram = limits.retained or FeatureLRU(limits.ram_bytes)
        self.repeated = set()
        self.disk_full = False
        self.writer = self.pending = None

    def _prepare(self, window):
        path = self.directory/f'{window.first}-{window.stop}.pt' if self.directory else None
        features = self.ram.get(path) if self.limits.retained is not None or path in self.repeated else None
        source = 'ram'
        if features is None:
            features = _load(path) if path else None
            source = 'disk' if features is not None else 'miss'
            if features is not None and self._keep_in_ram(path, features):
                self.ram.put(path, features)
        inputs, positions, _ = self.queries.encode(self.data, self.reader, window, decode=features is None)
        return PreparedWindow(inputs, positions, features, path, source)

    def _iterate(self, windows, reader):
        if reader is None:
            for window in windows:
                yield self._prepare(window)
            return
        # Start the next CPU read before handing the current window to the GPU.
        pending = None
        for window in windows:
            current = pending.result() if pending else None
            pending = reader.submit(self._prepare, window)
            if current is not None:
                yield current
        if pending:
            yield pending.result()

    @contextmanager
    def prepare(self, windows):
        if self.directory and self.ram.capacity and self.limits.retained is None:
            windows = list(windows)
            counts = Counter((w.first, w.stop) for w in windows)
            self.repeated = {self.directory/f'{a}-{b}.pt' for (a, b), n in counts.items() if n > 1}
        with (ThreadPoolExecutor(max_workers=1) if self.prefetch else nullcontext()) as reader, \
             (ThreadPoolExecutor(max_workers=1) if self.prefetch and self.directory else nullcontext()) as writer:
            self.writer = writer
            try:
                yield self._iterate(windows, reader)
            finally:
                if self.pending:
                    self.pending.result()
                self.pending = self.writer = None

    def _persist(self, path, cpu):
        try:
            self.disk_full = not _save(path, cpu, self.limits)
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            self.disk_full = True
        if self.disk_full:
            logging.warning('Feature cache writes paused for this recording. Continuing with RAM and existing entries.')

    def _keep_in_ram(self, path, features):
        if self.limits.retained is None:
            return path in self.repeated
        # Validation scans in a fixed order. Evicting the oldest windows on every
        # miss would evict the entire cache before the next pass reaches them.
        return self.ram.used + storage_bytes(features) <= self.ram.capacity

    def store(self, path, features):
        if self.pending:
            self.pending.result()
        keep = self._keep_in_ram(path, features)
        if self.disk_full and not keep:
            return
        cpu = move_features(features, 'cpu')
        if keep:
            self.ram.put(path, cpu)
        if self.disk_full:
            return
        if self.writer:
            self.pending = self.writer.submit(self._persist, path, cpu)
        else:
            self._persist(path, cpu)
