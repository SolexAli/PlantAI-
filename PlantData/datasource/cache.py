"""
Caches for the PI source, so a question asked twice (or a chained plan that reads the same
signal three times) does not go back to the PI server.

* MemoryCache: the last few hundred reads, for a few minutes when they touch "now".
* DiskCache:  whole past months of interpolated values, one small Parquet file per
  tag / interval / month, in PlantData/local/pi_cache (kept out of git, it holds plant data).
  Months that end less than `settle` before now are never written, so late (backfilled)
  data still shows up.
"""

import hashlib
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pandas as pd


class MemoryCache:
    def __init__(self, max_items=256, live_seconds=60):
        self.max_items, self.live_seconds = max_items, live_seconds
        self._d = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return None
            value, expires = hit
            if expires is not None and time.monotonic() > expires:
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return value

    def put(self, key, value, live=False):
        with self._lock:
            self._d[key] = (value, time.monotonic() + self.live_seconds if live else None)
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)

    def clear(self):
        with self._lock:
            self._d.clear()


def _safe(text):
    """A file-name-safe, still readable, unique name for a tag."""
    short = re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:60]
    return f"{short}-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}"


class DiskCache:
    def __init__(self, folder, server=""):
        self.folder = Path(folder) / _safe(server or "default")
        self.ok = True

    def _path(self, tag, step_s, phase_s, month):
        return self.folder / _safe(tag) / f"{step_s}s_{phase_s}p_{month:%Y-%m}.parquet"

    def get(self, tag, step_s, phase_s, month):
        p = self._path(tag, step_s, phase_s, month)
        if not p.exists():
            return None
        try:
            return pd.read_parquet(p)["v"]
        except Exception:
            return None

    def put(self, tag, step_s, phase_s, month, series):
        if not self.ok:
            return
        p = self._path(tag, step_s, phase_s, month)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            pd.DataFrame({"v": series.astype("float64")}).to_parquet(tmp)
            tmp.replace(p)
        except Exception:
            self.ok = False   # no pyarrow, read-only folder...: just don't cache

    def size_mb(self):
        if not self.folder.exists():
            return 0.0
        return sum(f.stat().st_size for f in self.folder.rglob("*.parquet")) / 1e6
