"""
PISource: the DataSource interface on a real PI Data Archive, through the PI AF SDK.

Only used at work. PIconnect (or pythonnet alone) loads the AF SDK; the reads then call the
AF SDK directly (PIPoint.InterpolatedValues / RecordedValues / Summaries). That way the
code behaves the same on every PIconnect version, and times are exact: they are passed as
UTC instants, never as text that PI would read in the laptop's local time.

What it takes care of:
  * server: the one named in the config, else the laptop's default PI server (from the
    SDK's known-servers list, the one PI System Explorer / PI SMT use). A name that is not
    in the list is an error, not a silent switch to the default server.
  * time zones: PI keeps UTC; results come back in the configured time zone.
  * bad values: system digital states (Bad Input, I/O Timeout, Shutdown, No Data...) -> NaN.
  * digital tags (ON/OFF): their state code (0, 1, ...); state names are kept in .states.
  * long periods: reads are cut into pieces (max_points per call, month by month), so a
    year of 1-minute data does not hit the server's ArcMaxCollect limit or time out.
  * caching: recent reads in memory, past months of interpolated data on disk.
"""

import re
import threading
import time

import numpy as np
import pandas as pd

from . import afsdk
from .base import DataSource, SUMMARY_TYPES, parse_time
from .cache import DiskCache, MemoryCache

# AFSummaryTypes flags (same values as PIconnect.PIConsts.SummaryType)
SUMMARY_FLAGS = {"TOTAL": 1, "AVERAGE": 2, "MINIMUM": 4, "MAXIMUM": 8, "RANGE": 16, "STD_DEV": 32,
                 "POP_STD_DEV": 64, "COUNT": 128, "PERCENT_GOOD": 8192}
FLAG_NAMES = {v: k for k, v in SUMMARY_FLAGS.items()}


class PIConnectionError(RuntimeError):
    """Could not reach / use the PI server. The message says what to try."""


def explain(exc):
    """A .NET / PI error turned into one sentence with a hint."""
    text = f"{type(exc).__name__}: {exc}".strip()
    low = text.lower()
    if "no access" in low or "access denied" in low or "-10401" in low or "-10413" in low or "unauthorized" in low:
        hint = "PI refused this Windows account. Ask the PI admin for a PI mapping (or trust) for your user, read access is enough."
    elif "timed out" in low or "timeout" in low:
        hint = "PI did not answer in time. Check the VPN / plant network, or raise pi.timeout in PlantData/config.local.yaml."
    elif "no such host" in low or "host is unknown" in low or "could not be resolved" in low or "name resolution" in low:
        hint = "The server name is not known on this network. Check the name in PI System Explorer (File > Connections)."
    elif "pipointinvalid" in low or "not found" in low:
        hint = "The tag does not exist on this server. Search for it in the Plant builder's tag box."
    elif "maxcollect" in low or "exceeds" in low or "too many" in low:
        hint = "The server limits how many values one call may return. Lower pi.max_points in the config."
    else:
        hint = ""
    return f"{text}{'  ' + hint if hint else ''}"


def _to_pi_interval(interval):
    """'5min' / Timedelta -> '5m' style string that PI understands."""
    seconds = int(pd.Timedelta(interval).total_seconds())
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def known_servers():
    """(names, default name) of the PI Data Archive servers this laptop knows. Raises SDKMissing."""
    sdk = afsdk.load()
    servers = sdk.AF.PI.PIServers()
    names = []
    for s in servers:
        try:
            names.append(str(s.Name))
        except Exception:
            pass
    try:
        default = servers.DefaultPIServer
        default = str(default.Name) if default is not None else None
    except Exception:
        default = None
    return names, default


def _find_server(sdk, name):
    servers = sdk.AF.PI.PIServers()
    if not name:
        try:
            default = servers.DefaultPIServer
        except Exception:
            default = None
        if default is None:
            raise PIConnectionError("This laptop has no default PI server. Pick one on the Data source page, or "
                                    "add the server in PI System Explorer (File > Connections) and make it the default.")
        return default
    for s in servers:
        if str(s.Name).lower() == str(name).lower():
            return s
    names = [str(s.Name) for s in servers]
    raise PIConnectionError(f"PI server {name!r} is not in this laptop's list of known servers "
                            f"({', '.join(names) or 'none'}). Pick one of those, or add it in PI System Explorer.")


class PISource(DataSource):
    kind = "pi"

    def __init__(self, server=None, tz="UTC", timeout=10, history_start="*-365d", max_points=50000,
                 cache_dir=None, cache_settle="1D", connect=True):
        self.sdk = afsdk.load()
        self.tz = tz
        self.timeout = int(timeout or 10)
        self.history_start = history_start or "*-365d"
        self.max_points = max(1000, int(max_points or 50000))
        self.settle = pd.Timedelta(cache_settle or "1D")
        self.server = _find_server(self.sdk, server)
        self.server_name = str(self.server.Name)
        self.states = {}         # tag -> {code: state name} for digital tags, filled as data is read
        self._points = {}
        self._lock = threading.RLock()
        self.mem = MemoryCache()
        self.disk = DiskCache(cache_dir, self.server_name) if cache_dir else None
        try:
            info = self.server.ConnectionInfo
            info.ConnectionTimeOut = self.sdk.timeout(self.timeout)
            info.OperationTimeOut = self.sdk.timeout(max(60, self.timeout * 6))
        except Exception:
            pass
        if connect:
            self.connect()

    # -- connection -------------------------------------------------------------------
    def connect(self):
        t0 = time.monotonic()
        try:
            try:
                self.server.Connect(True)        # force: retry even if an earlier try failed
            except TypeError:
                self.server.Connect()
        except Exception as exc:
            raise PIConnectionError(f"Could not connect to PI server {self.server_name}. {explain(exc)}") from exc
        self.connect_seconds = round(time.monotonic() - t0, 2)
        return self

    def describe(self):
        out = {"kind": "pi", "server": self.server_name, "tz": str(self.tz), "af_sdk": self.sdk.version,
               "loaded_via": self.sdk.via, "piconnect": self.sdk.piconnect_version,
               "history_start": str(self.data_start)[:16], "cache": bool(self.disk and self.disk.ok)}
        try:
            out["server_version"] = str(self.server.ServerVersion)
        except Exception:
            pass
        try:
            out["connected"] = bool(self.server.ConnectionInfo.IsConnected)
        except Exception:
            out["connected"] = True
        return out

    def now(self):
        # whole minute: '*-7d' then lands on the same minute grid every time (better caching);
        # the newest value may be up to a minute old, which is fine for trending
        return pd.Timestamp.now(tz=self.tz).floor("min")

    @property
    def data_start(self):
        """'All the data' starts here (pi.history_start in the config)."""
        return parse_time(self.history_start, self.now(), self.tz)

    # -- tags ---------------------------------------------------------------------------
    def _point(self, tag):
        key = tag.upper()
        with self._lock:
            if key in self._points:
                return self._points[key]
        PIPoint = self.sdk.AF.PI.PIPoint
        point = None
        try:
            point = PIPoint.FindPIPoint(self.server, tag)
        except Exception:
            try:   # older SDKs / odd names: a search with the exact name
                point = next((p for p in PIPoint.FindPIPoints(self.server, tag, None, None)
                              if str(p.Name).upper() == key), None)
            except Exception as exc:
                raise PIConnectionError(f"Could not look up tag {tag!r} on {self.server_name}. {explain(exc)}") from exc
        if point is None:
            raise KeyError(f"Tag {tag!r} not found on PI server {self.server_name}")
        with self._lock:
            self._points[key] = point
        return point

    def search(self, pattern="*", limit=5000):
        """Tag names matching a PI wildcard pattern ('*' and '?'), at most `limit` (a big server has 100k+)."""
        out = []
        try:
            for p in self.sdk.AF.PI.PIPoint.FindPIPoints(self.server, str(pattern), None, None):
                out.append(str(p.Name))
                if limit and len(out) >= limit:
                    break
        except Exception as exc:
            raise PIConnectionError(f"Tag search {pattern!r} failed on {self.server_name}. {explain(exc)}") from exc
        return out

    def tag_info(self, tag):
        """Unit, description, point type and digital state names of one tag (best effort)."""
        p = self._point(tag)
        info = {"tag": str(p.Name)}
        try:
            p.LoadAttributes(["engunits", "descriptor", "pointtype", "digitalset", "step"])
        except Exception:
            pass
        for key, attr in (("unit", "engunits"), ("description", "descriptor"), ("type", "pointtype"),
                          ("digital_set", "digitalset"), ("step", "step")):
            try:
                val = p.GetAttribute(attr)
                if val is not None and str(val) != "":
                    info[key] = str(val)
            except Exception:
                pass
        return info

    # -- reading helpers ------------------------------------------------------------------
    def _series(self, values, tag):
        """AFValues -> float Series indexed by UTC time. Digital state names go to self.states."""
        secs, nums = [], []
        names = self.states.setdefault(tag, {})
        for v in values:
            num, state = afsdk.value_of(v)
            secs.append(afsdk.utc_seconds(v))
            nums.append(np.nan if num is None else num)
            if state is not None and num is not None:
                names.setdefault(int(num), state)
        if not names:
            self.states.pop(tag, None)
        idx = pd.to_datetime(np.round(np.asarray(secs, dtype="float64") * 1000).astype("int64"), unit="ms", utc=True)
        return pd.Series(np.asarray(nums, dtype="float64"), index=idx, name=tag)

    def _fetch_interp(self, point, tag, first, last, step):
        """Interpolated values on the grid first, first+step, ..., last (UTC), in pieces of max_points."""
        span = self.sdk.span(_to_pi_interval(step))
        parts, a = [], first
        while a <= last:
            b = min(last, a + step * (self.max_points - 1))
            try:
                vals = point.InterpolatedValues(self.sdk.time_range(a, b), span, "", False)
            except Exception as exc:
                raise PIConnectionError(f"Reading {tag} ({a:%Y-%m-%d} to {b:%Y-%m-%d}) failed. {explain(exc)}") from exc
            parts.append(self._series(vals, tag))
            a = b + step
        s = pd.concat(parts) if parts else pd.Series(dtype="float64", name=tag)
        return s[~s.index.duplicated(keep="first")]

    # -- the interface ----------------------------------------------------------------------
    def interpolated_values(self, tag, start, end, interval):
        start, end = self._times(start, end)
        step = pd.Timedelta(interval)
        if step < pd.Timedelta("1s"):
            raise ValueError(f"Interval {interval!r} is shorter than a second.")
        grid = pd.date_range(start, end, freq=step)
        if len(grid) == 0:
            return pd.Series(dtype="float64", name=tag, index=pd.DatetimeIndex([], tz=self.tz))
        key = ("interp", tag.upper(), grid[0].value, grid[-1].value, step.value)
        hit = self.mem.get(key)
        if hit is not None:
            return hit.copy()
        point = self._point(tag)
        g = grid.tz_convert("UTC")
        step_s = step.total_seconds()
        whole = step_s == int(step_s) and g[0].value % 10**9 == 0
        phase_s = int((g[0].value // 10**9) % int(step_s)) if whole else None
        limit = pd.Timestamp.now(tz="UTC") - self.settle
        pieces = []
        month = g[0].tz_localize(None).to_period("M").to_timestamp().tz_localize("UTC")
        while month <= g[-1]:
            nxt = month + pd.offsets.MonthBegin(1)
            sub = g[(g >= month) & (g < nxt)]
            if len(sub):
                if self.disk is not None and whole and nxt <= limit:
                    cached = self.disk.get(tag, int(step_s), phase_s, month)
                    if cached is None:
                        # the whole month on this grid, so the next question in this month is a cache hit
                        m_secs = month.value // 10**9
                        first = month + pd.Timedelta(seconds=(phase_s - m_secs) % int(step_s))
                        full = pd.date_range(first, nxt - pd.Timedelta("1ns"), freq=step)
                        cached = self._fetch_interp(point, tag, full[0], full[-1], step).reindex(full)
                        self.disk.put(tag, int(step_s), phase_s, month, cached)
                    pieces.append(cached.reindex(sub))
                else:
                    pieces.append(self._fetch_interp(point, tag, sub[0], sub[-1], step).reindex(sub))
            month = nxt
        out = pd.concat(pieces).reindex(g)
        out.index = grid
        out.name = tag
        self.mem.put(key, out, live=grid[-1] > pd.Timestamp.now(tz=self.tz) - self.settle)
        return out.copy()

    def recorded_values(self, tag, start, end):
        """Archived values between start and end. Long periods are read in pieces; a piece the
        server refuses as too big is halved and read again."""
        start, end = self._times(start, end)
        key = ("rec", tag.upper(), start.value, end.value)
        hit = self.mem.get(key)
        if hit is not None:
            return hit.copy()
        point = self._point(tag)
        inside = self.sdk.AF.Data.AFBoundaryType.Inside
        parts = []

        def read(a, b, depth=0):
            try:
                parts.append(self._series(point.RecordedValues(self.sdk.time_range(a, b), inside, "", False), tag))
            except Exception as exc:
                if depth < 8 and b - a > pd.Timedelta("1h") and re.search(r"max|exceed|too many|collect|timeout|timed out",
                                                                       str(exc), re.I):
                    mid = a + (b - a) / 2
                    read(a, mid, depth + 1)
                    read(mid + pd.Timedelta("1ms"), b, depth + 1)
                else:
                    raise PIConnectionError(f"Reading {tag} ({a:%Y-%m-%d} to {b:%Y-%m-%d}) failed. {explain(exc)}") from exc

        a = start
        while a <= end:
            b = min(end, a + pd.Timedelta(days=7))
            read(a, b)
            a = b + pd.Timedelta("1ms")
        s = pd.concat(parts) if parts else pd.Series(dtype="float64", name=tag)
        s = s[~s.index.duplicated(keep="first")].sort_index()
        s.index = s.index.tz_convert(self.tz)
        s.name = tag
        self.mem.put(key, s, live=end > pd.Timestamp.now(tz=self.tz) - self.settle)
        return s.copy()

    def summaries(self, tag, start, end, interval, summary_types=("AVERAGE",)):
        start, end = self._times(start, end)
        step = pd.Timedelta(interval)
        names = [n.upper() for n in summary_types]
        for n in names:
            if n not in SUMMARY_TYPES:
                raise ValueError(f"{n} not in {SUMMARY_TYPES}")
        AF = self.sdk.AF
        flags = self.sdk.enum(AF.Data.AFSummaryTypes, sum(SUMMARY_FLAGS[n] for n in set(names)))
        basis = AF.Data.AFCalculationBasis.TimeWeighted
        stamp = AF.Data.AFTimestampCalculation.EarliestTime
        span = self.sdk.span(_to_pi_interval(step))
        point = self._point(tag)
        frames, a = [], start
        while a < end:
            b = min(end, a + step * 5000)
            try:
                result = point.Summaries(self.sdk.time_range(a, b), span, flags, basis, stamp)
            except Exception as exc:
                raise PIConnectionError(f"Summaries of {tag} failed. {explain(exc)}") from exc
            cols = {}
            for item in result:
                name = FLAG_NAMES.get(int(item.Key), str(item.Key).upper())
                cols[name] = self._series(item.Value, tag)
            if cols:
                frames.append(pd.DataFrame(cols))
            a = b
        df = pd.concat(frames) if frames else pd.DataFrame(columns=names)
        df = df[~df.index.duplicated(keep="first")]
        if len(df):
            df.index = df.index.tz_convert(self.tz)
        df.index.name = None
        return df[[n for n in names if n in df.columns]]
