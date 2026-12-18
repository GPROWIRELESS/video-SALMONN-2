"""Apply Pioneer's shared group quota to reservations for frozen video features."""
from functools import lru_cache
import grp
import json
import logging
import os
from pathlib import Path
import shutil
import time

from .timeline import read_json, write_json


# The same byte counts used by Pioneer's quotagrp, without its display rounding.
QUOTA_DB = Path('/usr/local/clusters/pioneer/quota_db.json')
MAX_AGE_SECONDS = 75 * 60


@lru_cache(maxsize=2)
def _group_free(database, gid, stamp):
    with database.open() as stream:
        data = json.load(stream)
    if database.stat().st_mtime_ns != stamp:
        raise ValueError('Quota report changed during read')
    group = data.get(str(gid), {}).get('/scratch')
    if group is None:
        group = data[grp.getgrgid(gid).gr_name]['/scratch']
    used, limit = group['used'], group['limit']
    if group['state'] != 'OK' or not (isinstance(used, int) and isinstance(limit, int) and 0 <= used <= limit):
        raise ValueError('Scratch group quota exceeded or unavailable')
    return limit - used


def scratch_allows(root, reserved, size, keep_free):
    """Called under the cache ledger lock, including for concurrent writes on other nodes."""
    try:
        if shutil.disk_usage(root).free < keep_free + size:
            logging.warning('Scratch filesystem is below the cache safety margin')
            return False
        stamp = QUOTA_DB.stat().st_mtime_ns
        if not -60 <= time.time() - stamp / 1e9 <= MAX_AGE_SECONDS:
            raise ValueError('Scratch quota report is stale')
        free = _group_free(QUOTA_DB, os.getegid(), stamp)
        # A quota report is a snapshot. All workers must debit new reservations
        # from the same snapshot, even if a worker starts midway through an epoch.
        path = root/'.quota_baseline.json'
        baseline = read_json(path) if path.exists() else None
        if baseline is None or stamp > baseline['stamp']:
            baseline = dict(stamp=stamp, reserved=reserved)
            write_json(path, baseline)
        if stamp != baseline['stamp'] or not 0 <= baseline['reserved'] <= reserved:
            raise ValueError('Scratch quota and cache ledger are out of sync')
        remaining = free - (reserved - baseline['reserved'])
        if remaining < keep_free + size:
            logging.warning('Scratch group quota guard stopped cache writes (%.1f GiB remaining, %.1f GiB reserved)',
                            remaining / 2**30, keep_free / 2**30)
            return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logging.warning('Cannot verify scratch space. Skipping cache writes (%s)', exc)
        return False
