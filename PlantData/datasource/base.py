"""
The one data-source interface the app talks to.

MockSource (home, Parquet files) and PISource (work, PIconnect) both follow it,
so the rest of the app never knows where the data comes from.

The method names and the shape of what they return copy PIconnect:
    recorded_values(tag, start, end)              -> pandas Series, name = tag
    interpolated_values(tag, start, end, interval) -> pandas Series, name = tag
    summary(tag, start, end, summary_types)        -> DataFrame, one row
    summaries(tag, start, end, interval, types)    -> DataFrame, one row per interval
                                                     columns like "AVERAGE", "MAXIMUM"
The index is always a timezone-aware DatetimeIndex.

Times can be a datetime, a string like "2025-03-01 06:00", or PI-style
relative times: "*" (now), "*-8h", "*-7d", "*-30m".
"""

import re
from abc import ABC, abstractmethod

import pandas as pd

SUMMARY_TYPES = ("AVERAGE", "MINIMUM", "MAXIMUM", "TOTAL", "COUNT", "STD_DEV", "RANGE", "PERCENT_GOOD")


def parse_time(value, now, tz):
    """Turn '*', '*-7d', '2025-01-01' or a datetime into a tz-aware Timestamp."""
    if isinstance(value, str):
        text = value.strip()
        match = re.fullmatch(r"\*\s*(?:([+-])\s*(\d+(?:\.\d+)?)\s*([smhdw]))?", text)
        if match:
            sign, amount, unit = match.groups()
            if not sign:
                return now
            unit_name = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}[unit]
            delta = pd.Timedelta(**{unit_name: float(amount)})
            return now - delta if sign == "-" else now + delta
    ts = pd.Timestamp(value)
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


class DataSource(ABC):
    """Every data source must offer these methods."""

    @abstractmethod
    def search(self, pattern="*"):
        """List tag names matching a wildcard pattern, e.g. 'DEMO.CP30*'."""

    @abstractmethod
    def recorded_values(self, tag, start, end):
        """Raw stored values between start and end."""

    @abstractmethod
    def interpolated_values(self, tag, start, end, interval):
        """Values on an even time grid, e.g. interval='5min' or '1h'."""

    @abstractmethod
    def summaries(self, tag, start, end, interval, summary_types=("AVERAGE",)):
        """Statistics per interval (one row per interval)."""

    def summary(self, tag, start, end, summary_types=("AVERAGE",)):
        """Statistics over the whole period (one row)."""
        start_ts, end_ts = self._times(start, end)
        return self.summaries(tag, start_ts, end_ts, end_ts - start_ts, summary_types).iloc[:1]

    def get_data(self, tags, start, end, interval=None):
        """Convenience for the app: several tags side by side in one DataFrame.

        interval=None gives recorded values, otherwise interpolated values.
        """
        if isinstance(tags, str):
            tags = [tags]
        if interval is None:
            series = [self.recorded_values(t, start, end) for t in tags]
        else:
            series = [self.interpolated_values(t, start, end, interval) for t in tags]
        return pd.concat(series, axis=1)

    # subclasses set self.tz and self.now()
    def _times(self, start, end):
        now = self.now()
        return parse_time(start, now, self.tz), parse_time(end, now, self.tz)
