"""
MockSource: reads the simulated history (data/history_<year>.parquet) and
answers like PIconnect would. Used at home where there is no PI server.
"""

import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd

from .base import DataSource, SUMMARY_TYPES


class MockSource(DataSource):
    def __init__(self, data_dir, now=None, tz="UTC"):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("history_*.parquet"))
        if not self.files:
            raise FileNotFoundError(f"No history_*.parquet in {self.data_dir}. Run: python demo/simulate.py")
        self.tz = tz
        self._cache = {}  # (file, tag) -> Series
        first = pd.read_parquet(self.files[0])
        self.tags = list(first.columns)
        last = pd.read_parquet(self.files[-1], columns=[self.tags[0]])
        self.data_start = first.index[0].tz_convert(tz)
        self.data_end = last.index[-1].tz_convert(tz)
        # "now" for relative times like "*-7d": the end of the mock history unless given
        self._now = pd.Timestamp(now, tz=tz) if now else self.data_end + pd.Timedelta(minutes=1)

    kind = "mock"

    def now(self):
        return self._now

    def describe(self):
        return {"kind": "mock", "folder": str(self.data_dir), "tz": str(self.tz), "tags": len(self.tags),
                "history_start": str(self.data_start)[:16], "history_end": str(self.data_end)[:16]}

    def search(self, pattern="*"):
        return [t for t in self.tags if fnmatch.fnmatch(t.upper(), pattern.upper())]

    # -- reading ---------------------------------------------------------------
    def _load(self, tag, start, end):
        if tag not in self.tags:
            raise KeyError(f"Unknown tag {tag!r}. Try search('*').")
        parts = []
        for year in range(start.year, end.year + 1):
            path = self.data_dir / f"history_{year}.parquet"
            if not path.exists():
                continue
            key = (path.name, tag)
            if key not in self._cache:
                s = pd.read_parquet(path, columns=[tag])[tag]
                s.index = s.index.tz_convert(self.tz)
                if s.dtype.kind == "f":
                    s = s.astype("float64")
                self._cache[key] = s
            parts.append(self._cache[key])
        if not parts:
            return pd.Series(dtype="float64", name=tag)
        s = pd.concat(parts)
        return s[(s.index >= start) & (s.index <= end)]

    def recorded_values(self, tag, start, end):
        """Like PI archive data: repeated values are compressed away, so a frozen
        sensor shows one value at the start of the freeze. Bad values are NaN."""
        start, end = self._times(start, end)
        s = self._load(tag, start, end)
        changed = s.ne(s.shift()) | s.isna()
        changed.iloc[-1:] = True  # always keep the last value
        out = s[changed]
        out.name = tag
        return out

    def interpolated_values(self, tag, start, end, interval):
        start, end = self._times(start, end)
        step = pd.Timedelta(interval)
        raw = self._load(tag, start - step, end + step)
        grid = pd.date_range(start, end, freq=step)
        if raw.dtype.kind in "iub":           # digital tags (gate ON/OFF): last value, no blending
            out = raw.reindex(raw.index.union(grid)).ffill().reindex(grid)
        else:
            both = raw.astype("float64").reindex(raw.index.union(grid))
            out = both.interpolate(method="time", limit_area="inside").reindex(grid)
            # keep gaps where the source had bad data
            bad = raw.isna().reindex(both.index).ffill().reindex(grid).fillna(False).astype(bool)
            out[bad] = np.nan
        out.name = tag
        return out

    def summaries(self, tag, start, end, interval, summary_types=("AVERAGE",)):
        start, end = self._times(start, end)
        step = pd.Timedelta(interval)
        s = self._load(tag, start, end - pd.Timedelta("1ns")).astype("float64")
        groups = s.resample(step, origin=start, label="left")
        stats = {}
        for name in summary_types:
            name = name.upper()
            if name not in SUMMARY_TYPES:
                raise ValueError(f"{name} not in {SUMMARY_TYPES}")
            if name == "AVERAGE":
                stats[name] = groups.mean()
            elif name == "MINIMUM":
                stats[name] = groups.min()
            elif name == "MAXIMUM":
                stats[name] = groups.max()
            elif name == "TOTAL":
                # PI convention: time integral in units*days (t/h -> multiply by 24 for tonnes)
                stats[name] = groups.mean() * (step / pd.Timedelta(days=1))
            elif name == "COUNT":
                stats[name] = groups.count()
            elif name == "STD_DEV":
                stats[name] = groups.std()
            elif name == "RANGE":
                stats[name] = groups.max() - groups.min()
            elif name == "PERCENT_GOOD":
                stats[name] = groups.count() / groups.size().replace(0, np.nan) * 100
        df = pd.DataFrame(stats)
        df.index.name = None
        return df
