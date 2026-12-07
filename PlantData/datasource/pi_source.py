"""
PISource: the same interface, backed by a real PI server through PIconnect.
Only used at work. NOT tested yet (no PI server at home), so check it there first.

    pip install PIconnect     (needs the PI AF SDK installed on the laptop)
"""


import pandas as pd

from .base import DataSource


class PISource(DataSource):
    def __init__(self, server=None, tz="UTC"):
        import PIconnect as PI  # imported here so home machines don't need it

        self.PI = PI
        self.tz = tz
        try:
            PI.PIConfig.DEFAULT_TIMEZONE = tz
        except AttributeError:
            pass
        self.server = PI.PIServer(server)
        self._points = {}

    def now(self):
        return pd.Timestamp.now(tz=self.tz)

    def _point(self, tag):
        if tag not in self._points:
            found = [p for p in self.server.search(tag) if p.name.upper() == tag.upper()]
            if not found:
                raise KeyError(f"Tag {tag!r} not found on the PI server")
            self._points[tag] = found[0]
        return self._points[tag]

    def search(self, pattern="*"):
        return [p.name for p in self.server.search(pattern)]

    @staticmethod
    def _clean(series, tag):
        # PI returns digital states ("Bad Input", "I/O Timeout") for bad data: make them NaN
        s = pd.to_numeric(pd.Series(series), errors="coerce")
        s.name = tag
        return s

    def recorded_values(self, tag, start, end):
        start, end = self._times(start, end)
        return self._clean(self._point(tag).recorded_values(start, end), tag)

    def interpolated_values(self, tag, start, end, interval):
        start, end = self._times(start, end)
        pi_interval = _to_pi_interval(interval)
        return self._clean(self._point(tag).interpolated_values(start, end, pi_interval), tag)

    def summaries(self, tag, start, end, interval, summary_types=("AVERAGE",)):
        start, end = self._times(start, end)
        types = 0
        for name in summary_types:
            types |= getattr(self.PI.PIConsts.SummaryType, name.upper())
        df = self._point(tag).summaries(start, end, _to_pi_interval(interval), types)
        df.columns = [str(c).upper() for c in df.columns]
        return df


def _to_pi_interval(interval):
    """'5min' / Timedelta -> '5m' style string that PI understands."""
    seconds = int(pd.Timedelta(interval).total_seconds())
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"
