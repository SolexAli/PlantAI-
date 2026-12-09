"""
Function blocks the chatbot can call.

Each block is plain Python: it validates its arguments, resolves names through
the plant file, reads data through the DataSource interface and does all the
maths. The LLM only picks which block to call and explains the result.

Every block returns (result_for_llm: dict, charts: list[png_bytes]).
Charts go straight to the chat window and are never sent to the LLM.
"""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from datasource import parse_time  # noqa: E402
from plant import ResolveError  # noqa: E402

MAX_POINTS = 1500          # points per line on a chart
MAX_ROWS = 60              # rows of a table sent back to the LLM


class ToolError(ValueError):
    """A problem the LLM can fix by calling again with other arguments."""


# --- helpers ---------------------------------------------------------------
def _fmt_time(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def _round(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), nd)


def _duration(td):
    minutes = int(round(pd.Timedelta(td).total_seconds() / 60))
    if minutes < 120:
        return f"{minutes} min"
    if minutes < 72 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} days"


def _pick_interval(start, end):
    """Grid step that gives at most MAX_POINTS points, rounded to a nice value."""
    span = (end - start) / MAX_POINTS
    for step in ["1min", "2min", "5min", "10min", "15min", "30min", "1h", "2h", "4h", "6h", "12h", "1D"]:
        if pd.Timedelta(step) >= span:
            return step
    return "1D"


class Toolbox:
    def __init__(self, plant, source):
        self.plant = plant
        self.src = source
        self.theme = "light"   # the chat window sets "dark" so charts match it

    # -- argument checks ------------------------------------------------------
    def _times(self, start, end, default_start="*-1d"):
        start = start or default_start
        end = end or "*"
        try:
            s, e = self.src._times(start, end)
        except Exception:
            raise ToolError(f"Could not read the time range start={start!r} end={end!r}. "
                            "Use PI-style times like '*-7d', '*' or dates like '2026-11-01 06:00'.")
        if s >= e:
            raise ToolError(f"start {_fmt_time(s)} is not before end {_fmt_time(e)}.")
        return s, e

    def _time(self, value):
        try:
            return parse_time(value, self.src.now(), self.src.tz)
        except Exception:
            raise ToolError(f"Could not read the time {value!r}. " + TIME_HELP)

    def _signal(self, text, attribute=None):
        try:
            return self.plant.resolve(text, attribute)
        except ResolveError as exc:
            raise ToolError(str(exc))

    def _stats(self, signal, series):
        a = signal.attribute
        s = series.dropna()
        out = {"signal": signal.label, "tag": a.tag, "unit": a.unit}
        if s.empty:
            out["note"] = "no good data in this period"
            return out
        out.update({
            "average": _round(s.mean()), "minimum": _round(s.min()), "maximum": _round(s.max()),
            "time_of_max": _fmt_time(s.idxmax()), "time_of_min": _fmt_time(s.idxmin()),
            "last": _round(s.iloc[-1]),
            "percent_good_data": _round(100 * len(s) / max(len(series), 1), 1),
        })
        if a.states:
            out["percent_time_in_state"] = {
                str(name): _round(100 * (s == int(k)).mean(), 1) for k, name in a.states.items()}
        if a.normal_range:
            lo, hi = a.normal_range
            out["normal_range"] = [lo, hi]
            out["percent_time_above_normal"] = _round(100 * (s > hi).mean(), 1)
            out["percent_time_below_normal"] = _round(100 * (s < lo).mean(), 1)
            span = hi - lo
            if s.max() > hi:
                out["maximum_above_normal_by"] = f"{_round(s.max() - hi, 1)} {a.unit} ({_round(100 * (s.max() - hi) / span)}% of the normal span)"
            if s.min() < lo:
                out["minimum_below_normal_by"] = f"{_round(lo - s.min(), 1)} {a.unit} ({_round(100 * (lo - s.min()) / span)}% of the normal span)"
        if a.trip_high is not None:
            out["trip_limit"] = a.trip_high
            out["minutes_above_trip_limit"] = int((s > a.trip_high).sum() * self._step_minutes(s))
        return out

    @staticmethod
    def _step_minutes(s):
        if len(s) < 2:
            return 1
        return max(pd.Series(s.index).diff().median().total_seconds() / 60, 1 / 60)

    # -- block 1: trend --------------------------------------------------------
    def trend(self, signals, start=None, end=None):
        if isinstance(signals, str):
            signals = [signals]
        if not signals:
            raise ToolError("Give at least one signal, e.g. ['compactor 1 amps'].")
        if len(signals) > 6:
            raise ToolError("At most 6 signals on one trend.")
        sigs = [self._signal(t) for t in signals]
        s, e = self._times(start, end, "*-1d")
        step = _pick_interval(s, e)
        data = {sig.label: self.src.interpolated_values(sig.tag, s, e, step) for sig in sigs}

        # one panel per unit so different scales don't squash each other
        units = list(dict.fromkeys(sig.attribute.unit for sig in sigs))
        dark = self.theme == "dark"
        style = {"figure.facecolor": "#24252a", "axes.facecolor": "#24252a", "savefig.facecolor": "#24252a",
                 "text.color": "#d8d9dd", "axes.labelcolor": "#d8d9dd", "xtick.color": "#9b9da5",
                 "ytick.color": "#9b9da5", "axes.edgecolor": "#45474f", "grid.color": "#5a5d66",
                 "legend.facecolor": "#2d2f35", "legend.edgecolor": "#45474f",
                 "axes.prop_cycle": plt.cycler(color=["#6b9dff", "#f2a65a", "#5ccf9a", "#e879a6", "#b48cff", "#e8d36b"])
                 } if dark else {"axes.prop_cycle": plt.cycler(color=["#3d7bfd", "#e8833a", "#22a06b", "#d6457f", "#8a5cff", "#b8a000"])}
        with plt.rc_context(style):   # everything drawn inside picks up the theme
            fig, axes = plt.subplots(len(units), 1, figsize=(8, 2.4 * len(units) + 0.5),
                                     sharex=True, squeeze=False)
            for ax in axes[:, 0]:
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            for ax, unit in zip(axes[:, 0], units):
                limits_drawn = set()
                for sig in [x for x in sigs if x.attribute.unit == unit]:
                    ser = data[sig.label]
                    ax.plot(ser.index, ser.values, lw=1, label=sig.label,
                            drawstyle="steps-post" if sig.attribute.states else "default")
                    a = sig.attribute
                    if a.normal_range and len([x for x in sigs if x.attribute.unit == unit]) == 1:
                        ax.axhspan(*a.normal_range, color="tab:green", alpha=0.08, label="normal range")
                    if a.trip_high is not None and a.trip_high not in limits_drawn:
                        limits_drawn.add(a.trip_high)
                        ax.axhline(a.trip_high, color="tab:red", ls="--", lw=0.8, label=f"trip {a.trip_high} {unit}")
                    if a.states:
                        ax.set_yticks([int(k) for k in a.states], [str(v) for v in a.states.values()])
                ax.set_ylabel(unit)
                ax.grid(alpha=0.3)
                ax.legend(loc="upper left", fontsize=8)
            axes[0, 0].set_title(f"{_fmt_time(s)}  to  {_fmt_time(e)}   ({step} interpolated)", fontsize=9)
            axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
            plt.close(fig)

        result = {
            "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
            "chart": "shown to the user",
            "statistics": [self._stats(sig, data[sig.label]) for sig in sigs],
        }
        return result, [buf.getvalue()]

    # -- block 2: statistics -----------------------------------------------------
    def statistics(self, signal, start=None, end=None, interval=None):
        sig = self._signal(signal)
        s, e = self._times(start, end, "*-1d")
        if not interval:
            raw = self.src.interpolated_values(sig.tag, s, e, _pick_interval(s, e) if e - s > pd.Timedelta("1D") else "1min")
            return {"period": f"{_fmt_time(s)} to {_fmt_time(e)}", **self._stats(sig, raw)}, []
        try:
            step = pd.Timedelta(interval)
        except Exception:
            raise ToolError(f"Bad interval {interval!r}. Use e.g. '1h', '12h', '1d', '7d'.")
        if (e - s) / step > MAX_ROWS:
            raise ToolError(f"That gives {int((e - s) / step)} rows. Use a longer interval (max {MAX_ROWS} rows).")
        table = self.src.summaries(sig.tag, s, e, step, ["AVERAGE", "MINIMUM", "MAXIMUM"])
        rows = [{"from": _fmt_time(t), "average": _round(r.AVERAGE), "minimum": _round(r.MINIMUM),
                 "maximum": _round(r.MAXIMUM)} for t, r in table.iterrows()]
        return {"signal": sig.label, "unit": sig.attribute.unit, "interval": interval, "rows": rows}, []

    # -- block 3: stops and trips -----------------------------------------------
    def find_stops(self, asset, start=None, end=None, only_trips=False, min_minutes=5):
        a = self.plant.find_asset(asset)
        if a is None:
            raise ToolError(f"No asset matches {asset!r}. Known assets: {self.plant.asset_names()}")
        attr = a.primary()
        if attr is None:
            raise ToolError(f"{a.name} has no tags assigned in the plant model yet.")
        default_start = getattr(self.src, "data_start", None) or "*-30d"
        s, e = self._times(start, end, default_start)
        ser = self.src.interpolated_values(attr.tag, s, e, "1min")

        if attr.states:
            running = ser.fillna(1) > 0
        else:
            low = attr.normal_range[0] if attr.normal_range else ser.quantile(0.5)
            running = ser.fillna(low) > 0.2 * low      # bad data counts as running
        stopped = ~running
        run_id = (stopped != stopped.shift()).cumsum()
        events = []
        for _, block in ser[stopped].groupby(run_id[stopped]):
            t0, t1 = block.index[0], block.index[-1] + pd.Timedelta("1min")
            if (t1 - t0) < pd.Timedelta(minutes=min_minutes):
                continue
            before = ser[(ser.index >= t0 - pd.Timedelta("20min")) & (ser.index < t0)]
            peak = before.max() if not before.empty else np.nan
            tripped = attr.trip_high is not None and peak > attr.trip_high
            if only_trips and not tripped:
                continue
            ev = {"stopped_at": _fmt_time(t0), "restarted_at": _fmt_time(t1) if t1 < e else "still stopped",
                  "duration": _duration(t1 - t0)}
            if attr.trip_high is not None:
                ev["peak_before_stop"] = f"{_round(peak, 1)} {attr.unit}"
                ev["cause"] = (f"tripped on high {attr.name.lower()} (limit {attr.trip_high} {attr.unit})"
                               if tripped else "stopped without high load first")
            ev["whole_circuit_down"] = self._others_stopped(a, t0)
            events.append(ev)

        result = {"asset": a.name, "watched_signal": f"{attr.name} ({attr.tag})",
                  "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "what": "trips (stop after exceeding trip limit)" if only_trips else "all stops",
                  "count": len(events)}
        if len(events) > MAX_ROWS:
            result["note"] = f"showing the last {MAX_ROWS} of {len(events)}"
        result["events"] = events[-MAX_ROWS:]
        return result, []

    def _others_stopped(self, asset, t0):
        """True if every other asset with a numeric running signal was also stopped at t0."""
        t = t0 + pd.Timedelta("2min")
        for other in self.plant.assets:
            if other is asset:
                continue
            attr = other.primary()
            if attr is None or attr.states or not attr.normal_range:
                continue
            val = self.src.interpolated_values(attr.tag, t, t + pd.Timedelta("1min"), "1min").iloc[0]
            if pd.isna(val) or val > 0.2 * attr.normal_range[0]:
                return False
        return True

    # -- block 4: current status -------------------------------------------------
    def current_status(self, asset, at=None):
        a = self.plant.find_asset(asset)
        if a is None:
            raise ToolError(f"No asset matches {asset!r}. Known assets: {self.plant.asset_names()}")
        t = self._time(at or "*")
        rows = []
        for attr in a.attributes:
            last_hour = self.src.interpolated_values(attr.tag, t - pd.Timedelta("1h"), t, "1min").dropna()
            row = {"attribute": attr.name, "tag": attr.tag, "unit": attr.unit}
            if last_hour.empty:
                row["value"] = None
                row["note"] = "no good data in the last hour"
            else:
                v = last_hour.iloc[-1]
                row["value"] = attr.states.get(int(v), v) if attr.states else _round(v)
                row["last_hour_average"] = _round(last_hour.mean())
                if attr.normal_range and not attr.states:
                    lo, hi = attr.normal_range
                    row["status"] = "normal" if lo <= v <= hi else ("HIGH" if v > hi else "LOW")
                    row["normal_range"] = [lo, hi]
            rows.append(row)
        return {"asset": a.name, "time": _fmt_time(t), "values": rows}, []


# --- tool schemas for the LLM (JSON Schema, the format Ollama and OpenAI use) ---
TIME_HELP = "PI-style time: '*' = now, '*-7d', '*-12h', or a date like '2026-11-01' or '2026-11-01 06:00'."

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "trend",
        "description": "Plot one or more signals over time and return their statistics. "
                       "Use for 'trend', 'plot', 'show', 'chart' or 'compare' questions.",
        "parameters": {"type": "object", "properties": {
            "signals": {"type": "array", "items": {"type": "string"},
                        "description": "Each item is an asset plus attribute in plain words, e.g. 'compactor 1 amps'."},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
        }, "required": ["signals", "start"]}}},
    {"type": "function", "function": {
        "name": "statistics",
        "description": "Average, minimum, maximum and time outside the normal range for one signal. "
                       "Give interval (e.g. '1d') for one row per interval, like daily averages.",
        "parameters": {"type": "object", "properties": {
            "signal": {"type": "string", "description": "Asset plus attribute, e.g. 'product tph'."},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "interval": {"type": "string", "description": "Optional, e.g. '1h', '12h', '1d', '7d'."},
        }, "required": ["signal", "start"]}}},
    {"type": "function", "function": {
        "name": "find_stops",
        "description": "Find when an asset stopped or tripped, how long for, and whether the whole circuit was down. "
                       "Use for 'when did X trip/stop/go down' questions. Leave start empty to search all history.",
        "parameters": {"type": "object", "properties": {
            "asset": {"type": "string", "description": "Asset in plain words, e.g. 'compactor 2'."},
            "start": {"type": "string", "description": "Optional start time. " + TIME_HELP},
            "end": {"type": "string", "description": "Optional end time. " + TIME_HELP},
            "only_trips": {"type": "boolean", "description": "true = only stops caused by exceeding the trip limit."},
        }, "required": ["asset"]}}},
    {"type": "function", "function": {
        "name": "current_status",
        "description": "Latest value of every attribute of one asset, compared with its normal range.",
        "parameters": {"type": "object", "properties": {
            "asset": {"type": "string", "description": "Asset in plain words, e.g. 'screen'."},
            "at": {"type": "string", "description": "Optional point in time instead of now. " + TIME_HELP},
        }, "required": ["asset"]}}},
]
