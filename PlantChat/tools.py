"""
Function blocks the chatbot can call.

Each block is plain Python: it validates its arguments, resolves names through
the plant file, reads data through the DataSource interface and does all the
maths. The LLM only picks which block to call and explains the result.

Every block returns (result_for_llm: dict, charts: list[png_bytes]).
Charts go straight to the chat window and are never sent to the LLM.
"""

import dataclasses
import io
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as an  # noqa: E402
import routes  # noqa: E402
from analysis import AnalysisError  # noqa: E402
from datasource import parse_time  # noqa: E402
from plant import ResolveError  # noqa: E402

MAX_POINTS = 1500          # points per line on a chart
MAX_ROWS = 60              # rows of a table sent back to the LLM
MAX_EVENTS = 12           # stop events listed in full (a long list swamps an 8B model's context)
MAX_ANALYSIS_POINTS = 50000   # grid points per signal for correlation, regression and curve fits
MAX_SCATTER = 4000        # dots drawn on a scatter chart
STATS_STEP = "1min"       # statistics use every minute so no peak is missed (the history is 1-min data)
STATS_MAX_POINTS = 3_000_000   # ~5.7 years of 1-min data per signal
STEPS = ["1min", "2min", "5min", "10min", "15min", "30min", "1h", "2h", "4h", "6h", "12h", "1D"]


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


def _pick_interval(start, end, max_points=MAX_POINTS):
    """Grid step that gives at most max_points points, rounded to a nice value."""
    span = (end - start) / max_points
    for step in STEPS:
        if pd.Timedelta(step) >= span:
            return step
    return "1D"


def _sig(x, n=4):
    """Round to n significant figures for the LLM (None for NaN)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    x = float(x)
    return 0.0 if x == 0 else float(f"{x:.{n}g}")


def _td_text(td):
    minutes = pd.Timedelta(td).total_seconds() / 60
    if abs(minutes) < 120:
        return f"{minutes:g} min"
    return f"{minutes / 60:g} h"


def _thin(df, n=MAX_SCATTER):
    if len(df) <= n:
        return df
    return df.iloc[np.linspace(0, len(df) - 1, n).astype(int)]


def _origin(step, start):
    """Bins start at the period start; whole days are already aligned to midnight."""
    return {} if pd.Timedelta(step) >= pd.Timedelta("1D") else {"origin": start}


def _pi_units(value):
    """Accept '*-2y' and '*-1mo' too: years as 365 days, months as 30 days."""
    if not isinstance(value, str):
        return value
    m = re.fullmatch(r"\s*\*\s*([+-])\s*(\d+(?:\.\d+)?)\s*(y|yr|yrs|year|years|mo|mon|month|months)\s*", value)
    if not m:
        return value
    sign, amount, unit = m.groups()
    days = float(amount) * (365 if unit.startswith("y") else 30)
    return f"*{sign}{days:g}d"


def _interval(text):
    """'1h', '1d', '7d', '1w' as a Timedelta; '1mo', 'month', '1M' as calendar months ('MS')."""
    t = str(text).strip()
    m = re.fullmatch(r"(\d*)\s*(mo|mon|mons|month|months|monthly|M)", t)
    if m:
        return f"{m.group(1) or 1}MS"
    m = re.fullmatch(r"(\d*)\s*(y|yr|year|years|yearly)", t, flags=re.I)
    if m:
        return f"{m.group(1) or 1}YS"
    t = {"hourly": "1h", "daily": "1d", "weekly": "7d", "day": "1d", "hour": "1h", "week": "7d"}.get(t.lower(), t)
    try:
        step = pd.Timedelta(t)
    except Exception:
        raise ToolError(f"Bad interval {text!r}. Use e.g. '1h', '12h', '1d', '7d' or '1mo'.")
    if step <= pd.Timedelta(0):
        raise ToolError(f"Bad interval {text!r}: it must be longer than zero.")
    return step


def _day_filter(text):
    """'weekends', 'weekdays', 'mon,tue' -> weekday numbers (Monday = 0)."""
    t = str(text).lower()
    if "weekend" in t:
        return [5, 6]
    if "weekday" in t or "work" in t:
        return [0, 1, 2, 3, 4]
    names = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    out = [i for i, n in enumerate(names) if n in t]
    if not out:
        raise ToolError(f"days {text!r}: use 'weekends', 'weekdays' or day names like 'mon, tue'.")
    return out


def _unit_key(u):
    u = str(u or "").strip().lower().replace("°", "deg").replace(" ", "")
    return {"c": "degc", "degreesc": "degc", "celsius": "degc", "f": "degf", "fahrenheit": "degf", "kelvin": "k",
            "tph": "t/h", "tonnes/h": "t/h", "tons/h": "t/h", "t/hr": "t/h", "amps": "a", "amp": "a",
            "tpd": "t/d", "t/day": "t/d", "inch": "in", "inches": "in", "percent": "%"}.get(u, u)


# (from, to): (factor, offset), value_to = value_from * factor + offset
UNIT_CONVERSIONS = {
    ("bar", "psi"): (14.5038, 0), ("bar", "kpa"): (100, 0), ("bar", "mpa"): (0.1, 0), ("bar", "pa"): (1e5, 0),
    ("psi", "bar"): (1 / 14.5038, 0), ("kpa", "bar"): (0.01, 0),
    ("degc", "degf"): (1.8, 32), ("degc", "k"): (1, 273.15), ("degf", "degc"): (1 / 1.8, -32 / 1.8),
    ("t/h", "kg/s"): (1000 / 3600, 0), ("t/h", "kg/h"): (1000, 0), ("t/h", "t/d"): (24, 0),
    ("t/h", "kg/min"): (1000 / 60, 0), ("a", "ma"): (1000, 0), ("ma", "a"): (0.001, 0),
    ("mm", "in"): (1 / 25.4, 0), ("mm", "cm"): (0.1, 0), ("mm", "m"): (0.001, 0), ("in", "mm"): (25.4, 0),
}


WHOLE_PLANT_WORDS = {"plant", "circuit", "site", "everything", "all", "whole", "entire", "line", "process"}


def _norm_words(text):
    return set(re.findall(r"[a-z]+", str(text).lower()))


class Line:
    """One plotted or analysed series: a signal or a formula of signals, maybe smoothed."""

    def __init__(self, label, unit, series, signals, attribute=None, formula=None, note=None):
        self.label, self.unit, self.series = label, unit, series
        self.signals, self.attribute, self.formula, self.note = signals, attribute, formula, note


class Toolbox:
    def __init__(self, plant, source):
        self.plant = plant
        self.src = source
        self.theme = "light"   # the chat window sets "dark" so charts match it
        self.notes = []        # things the model must tell the user, collected during one call
        self.extra = {}        # full data of the last call (every event) for later chained steps, not for the model

    def call(self, name, **args):
        """Run one block; notes collected on the way (a period cut to the history) go into the result."""
        self.notes = []
        self.extra = {}
        result, charts = getattr(self, name)(**args)
        if self.notes and isinstance(result, dict):
            result["important"] = list(dict.fromkeys(self.notes))
        return result, charts

    # -- argument checks ------------------------------------------------------
    def _times(self, start, end, default_start="*-1d"):
        start = start or default_start
        end = end or "*"
        if str(start).strip().lower() in ("all", "*-all", "everything", "beginning", "start", "first"):
            start = getattr(self.src, "data_start", None) or "*-365d"   # "all the data"
        start, end = _pi_units(start), _pi_units(end)
        # a year or a month as the end means all of it ("in 2025": start '2025', end '2025')
        if isinstance(start, str) and re.fullmatch(r"\s*\d{4}(-\d{2})?\s*", start):
            start = start.strip() + ("-01" if len(start.strip()) == 7 else "-01-01")
        if isinstance(end, str) and re.fullmatch(r"\s*\d{4}(-\d{2})?\s*", end):
            t = end.strip()
            try:
                nxt = (pd.Timestamp(t + "-01-01") + pd.DateOffset(years=1)) if len(t) == 4 else \
                      (pd.Timestamp(t + "-01") + pd.DateOffset(months=1))
            except Exception:
                raise ToolError(f"{end!r} is not a real month. Ask the user which period they mean.")
            end = nxt.strftime("%Y-%m-%d 00:00")
        if isinstance(end, str) and re.fullmatch(r"\s*\d{4}-\d{2}-\d{2}\s*", end):
            # a date with no time as the end means the whole of that day ("Nov 1 to Nov 30")
            try:
                end = (pd.Timestamp(end.strip()) + pd.Timedelta("1D")).strftime("%Y-%m-%d")
            except Exception:
                raise ToolError(f"{end!r} is not a real date. Ask the user which date they mean.")
        try:
            s, e = self.src._times(start, end)
        except Exception:
            if any(re.search(r"(?<!\d)[a-z]{3,}", str(x or ""), re.I) for x in (start, end)):
                raise ToolError(f"start={start!r} end={end!r}: times must be dates or PI times. For 'since the last "
                                "trip or stop', call find_stops first (its last_event gives stopped_at and "
                                "restarted_at), then call again with that time.")
            raise ToolError(f"Could not read the time range start={start!r} end={end!r}: not a real date or time? "
                            "Use PI-style times like '*-7d', '*' or dates like '2026-11-01 06:00'. If the user gave "
                            "a date that does not exist, ask them which date they mean.")
        if s >= e:
            raise ToolError(f"start {_fmt_time(s)} is not before end {_fmt_time(e)}. Ask the user which period "
                            "they mean instead of guessing.")
        lo, hi = getattr(self.src, "data_start", None), self.src.now()
        if s >= hi or (lo is not None and e <= lo):
            cover = f"{_fmt_time(lo)} to {_fmt_time(hi)}" if lo is not None else f"up to {_fmt_time(hi)}"
            raise ToolError(f"The period {_fmt_time(s)} to {_fmt_time(e)} is outside the history, which covers "
                            f"{cover}. There is no data for it: tell the user so, and do not use another period.")
        cut = []
        if e > hi:
            cut.append(f"the end was moved from {_fmt_time(e)} to {_fmt_time(hi)} because there is no data after now")
            e = hi
        if lo is not None and s < lo:
            cut.append(f"the start was moved from {_fmt_time(s)} to {_fmt_time(lo)} because the history starts then")
            s = lo
        self.notes.extend(cut)
        return s, e

    def _time(self, value):
        try:
            t = parse_time(value, self.src.now(), self.src.tz)
        except Exception:
            raise ToolError(f"Could not read the time {value!r}. " + TIME_HELP)
        lo, hi = getattr(self.src, "data_start", None), self.src.now()
        if t > hi or (lo is not None and t < lo):
            cover = f"{_fmt_time(lo)} to {_fmt_time(hi)}" if lo is not None else f"up to {_fmt_time(hi)}"
            raise ToolError(f"{_fmt_time(t)} is outside the history, which covers {cover}. There is no data for "
                            "it: tell the user so, and do not use another time.")
        return t

    def _asset(self, text):
        try:
            return self.plant.match_asset(text)
        except ResolveError as exc:
            raise ToolError(str(exc))

    def _signal(self, text, attribute=None):
        try:
            return self.plant.resolve(text, attribute)
        except ResolveError as exc:
            raise ToolError(str(exc))

    def _stats(self, line):
        a = line.attribute
        s = line.series.dropna()
        series = line.series
        out = {"signal": line.label, "unit": line.unit}
        if a is not None:
            out["tag"] = a.tag
        if line.formula:
            out["formula"] = line.formula
            out["tags"] = [sig.tag for sig in line.signals]
        if s.empty:
            out["note"] = "no good data in this period"
            return out
        out.update({
            "average": _round(s.mean()), "minimum": _round(s.min()), "maximum": _round(s.max()),
            "time_of_max": _fmt_time(s.idxmax()), "time_of_min": _fmt_time(s.idxmin()),
            "last": _round(s.iloc[-1]),
            "percent_good_data": _round(100 * len(s) / max(len(series), 1), 1),
        })
        if a is None or not a.states:
            out["median"] = _round(s.median())
            out["std_dev"] = _round(s.std())
        unit = line.unit or ""
        if re.fullmatch(r"\s*\S+\s*/\s*h\s*", unit) and len(series) > 1:
            hours = len(series) * self._step_minutes(series) / 60
            out["total_over_period"] = (f"{_round(s.mean() * hours, 1)} {unit.split('/')[0].strip()} "
                                        f"(average rate x {_round(hours, 2)} h)")
        elif unit and not (a is not None and a.states):
            out["total_over_period"] = (f"none: {unit} is not a rate, so adding it up over time means nothing. "
                                        "Do not give a total")
        if a is None:
            return out
        if a.states:
            out["percent_time_in_state"] = {
                str(name): _round(100 * (s == int(k)).mean(), 1) for k, name in a.states.items()}
        if a.normal_range:
            lo, hi = a.normal_range
            out["normal_range"] = [lo, hi]
            out["percent_time_above_normal"] = _round(100 * (s > hi).mean(), 1)
            out["percent_time_below_normal"] = _round(100 * (s < lo).mean(), 1)
            out["minutes_above_normal"] = int(round((s > hi).sum() * self._step_minutes(s)))
            where = lambda v: "within the normal range" if lo <= v <= hi else ("ABOVE the normal range" if v > hi
                                                                               else "BELOW the normal range")
            out["compared_with_normal_range"] = {"average": where(s.mean()), "maximum": where(s.max()),
                                                 "minimum": where(s.min())}
            out["minutes_below_normal"] = int(round((s < lo).sum() * self._step_minutes(s)))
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

    # -- chart helpers ------------------------------------------------------------
    def _style(self):
        if self.theme == "dark":
            return {"figure.facecolor": "#24252a", "axes.facecolor": "#24252a", "savefig.facecolor": "#24252a",
                    "text.color": "#d8d9dd", "axes.labelcolor": "#d8d9dd", "xtick.color": "#9b9da5",
                    "ytick.color": "#9b9da5", "axes.edgecolor": "#45474f", "grid.color": "#5a5d66",
                    "legend.facecolor": "#2d2f35", "legend.edgecolor": "#45474f",
                    "axes.prop_cycle": plt.cycler(color=["#6b9dff", "#f2a65a", "#5ccf9a", "#e879a6", "#b48cff", "#e8d36b"])}
        return {"axes.prop_cycle": plt.cycler(color=["#3d7bfd", "#e8833a", "#22a06b", "#d6457f", "#8a5cff", "#b8a000"])}

    @staticmethod
    def _png(fig):
        for ax in fig.axes:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        return buf.getvalue()

    # -- data helpers shared by the blocks ---------------------------------------------
    def _step(self, s, e, interval=None, max_points=MAX_ANALYSIS_POINTS):
        """Grid step for an analysis: the interval asked for, or the finest that fits max_points."""
        if interval:
            try:
                step = an.parse_window(interval, "interval")
            except AnalysisError as exc:
                raise ToolError(str(exc))
            if (e - s) / step > 10 * max_points:
                raise ToolError(f"interval {interval} gives {int((e - s) / step)} points per signal. "
                                f"Use a longer interval or a shorter period.")
            return step
        return pd.Timedelta(_pick_interval(s, e, max_points))

    def _line(self, text, s, e, step, smoothing=None):
        """Read a signal or a formula like 'compactor 1 amps - compactor 2 amps' on a time grid."""
        try:
            expr = an.parse_expression(str(text))
        except AnalysisError as exc:
            raise ToolError(str(exc))
        sigs, virt = {}, {}
        for name in expr.names:
            hit = routes.find_duty(self.plant, name)
            if hit:       # 'primary trap pressure': follow whichever unit had the duty
                sigs[name], virt[name] = self._duty_signal(hit, name, s, e, step)
                continue
            parts = [p_.strip() for p_ in name.split("-")]
            if len(parts) == 2 and all(parts):   # 'c1 amps-c2 amps': a difference written without spaces?
                try:
                    a_, b_ = self.plant.resolve(parts[0]), self.plant.resolve(parts[1])
                    if a_.tag != b_.tag:
                        raise ToolError(f"{name!r} looks like a difference of two signals. Put spaces around the "
                                        f"minus: '{parts[0]} - {parts[1]}'.")
                except ResolveError:
                    pass
            try:
                sigs[name] = self.plant.resolve(name)
            except ResolveError as exc:
                hint = "" if expr.is_single else f" (in the formula {text!r}; put spaces around + - * /)"
                raise ToolError(str(exc) + hint)
        values = {n: virt[n] if n in virt else self.src.interpolated_values(sig.tag, s, e, step)
                  for n, sig in sigs.items()}
        signals = list({sig.tag: sig for sig in sigs.values()}.values())
        if expr.is_single:
            sig = sigs[expr.names[0]]
            line = Line(sig.label, sig.attribute.unit, values[expr.names[0]].astype("float64"), signals,
                        attribute=sig.attribute)
        else:
            series = expr.evaluate({n: v.astype("float64") for n, v in values.items()})
            if not isinstance(series, pd.Series):
                raise ToolError(f"The formula {text!r} has no signal in it.")
            inputs_ok = pd.concat(list(values.values()), axis=1).notna().all(axis=1)
            undefined = int((inputs_ok & series.isna()).sum())
            if undefined and undefined == int(inputs_ok.sum()):
                raise ToolError(f"The formula {text!r} has no valid value anywhere in this period (division by "
                                "zero, or log/sqrt of a negative number). Tell the user it cannot be calculated.")
            if undefined:
                self.notes.append(f"the formula {text!r} is undefined at {undefined} of {int(inputs_ok.sum())} "
                                  "points (division by zero, e.g. while equipment was stopped); those points are "
                                  "left out")
            label = expr.text
            marks = {}
            for i, n in enumerate(sorted(expr.names, key=len, reverse=True)):
                marks[f"\x00{i}\x00"] = sigs[n].label
                label = label.replace(n, f"\x00{i}\x00")
            for k, v in marks.items():
                label = label.replace(k, v)
            unit = an.formula_unit(expr, {n: sig.attribute.unit for n, sig in sigs.items()})
            line = Line(label, unit, series, signals, formula=expr.text)
        if smoothing:
            try:
                w = an.parse_window(smoothing, "smoothing window")
            except AnalysisError as exc:
                raise ToolError(str(exc))
            if w <= pd.Timedelta(step):
                line.note = (f"smoothing {smoothing} has no effect because the data step for this period "
                             f"is {_td_text(step)}; ask for a shorter period to smooth at {smoothing}")
            else:
                line.series = an.smooth(line.series, w)
                line.label += f" ({smoothing} avg)"
                line.attribute = None if line.attribute is None or line.attribute.states else line.attribute
        line.series.name = line.label
        return line

    def _duty_signal(self, hit, name, s, e, step):
        """A signal that follows a duty: the attribute of whichever unit had it at each time."""
        duty, said = hit
        rest = re.sub(rf"(?<![\w]){re.escape(said)}(?![\w])", " ", str(name).lower()).strip()
        try:
            series, used, attr, df = routes.follow(self.plant, self.src, duty, rest, s, e, step)
        except ResolveError as exc:
            raise ToolError(f"{name!r} follows the duty {duty.name}: {exc}")
        except ValueError as exc:
            raise ToolError(str(exc))
        names = {a.id: a.name for a in self.plant.assets}
        share = df.mean()
        self.notes.append(f"{name!r} follows the duty {duty.name}: at each time it is the {attr.name} of the unit "
                          "that had the duty (" + ", ".join(f"{names[c]} {_round(100 * share[c], 1)}% of the time"
                                                            for c in df.columns if share[c] > 0) + ")")
        both = int((df.sum(axis=1) > 1).sum())
        if both:
            self.notes.append(f"for {_round(100 * both / max(len(df), 1), 1)}% of the time more than one unit had "
                              f"the duty {duty.name}; then the value of the first of them is used")
        import dataclasses
        attr = dataclasses.replace(attr, tag=" | ".join(u.tag for u in used))
        label = f"{duty.name} {attr.name}"
        pseudo = type("DutyAsset", (), {"id": f"duty:{duty.id}", "name": duty.name})()
        sig = type("DutySignal", (), {"asset": pseudo, "attribute": attr, "label": label,
                                      "tag": " | ".join(u.tag for u in used)})()
        return sig, series

    def _running_mask(self, lines, s, e, step):
        """True where every asset behind these lines is running (stopped periods distort correlations)."""
        assets = list(dict.fromkeys(sig.asset.id for ln in lines for sig in ln.signals))
        index = lines[0].series.index
        mask = pd.Series(True, index=index)
        used = []
        for asset in self.plant.assets:
            if asset.id not in assets:
                continue
            attr = asset.primary()
            if attr is None or (not attr.states and not attr.normal_range):
                continue
            ser = self.src.interpolated_values(attr.tag, s, e, step).reindex(index)
            running = (ser > 0) if attr.states else (ser > 0.2 * attr.normal_range[0])
            mask &= running.fillna(True).astype(bool)
            used.append(asset.name)
        return mask, used

    def _frame(self, lines, s, e, step, running_only):
        """Align lines in one DataFrame, drop stopped periods and gaps. Returns (df, info)."""
        df = pd.concat([ln.series.rename(f"c{i}") for i, ln in enumerate(lines)], axis=1)
        total = len(df)
        info = {"period": f"{_fmt_time(s)} to {_fmt_time(e)}", "data_step": _td_text(step)}
        if running_only:
            mask, assets = self._running_mask(lines, s, e, step)
            if assets:
                df = df[mask.reindex(df.index).fillna(True).astype(bool)]
                info["stopped_periods_removed"] = (f"{_round(100 * (1 - len(df) / max(total, 1)), 1)}% of points, "
                                                   f"when any of {assets} was stopped")
        df = df.dropna()
        info["points_used"] = len(df)
        notes = list(dict.fromkeys(ln.note for ln in lines if ln.note))
        if notes:
            info["note"] = "; ".join(notes)
        return df, info

    def _stats_line(self, text, s, e, smoothing=None):
        """The line read at the data's own resolution, so min, max and their times are exact."""
        step = pd.Timedelta(STATS_STEP)
        if (e - s) / step > STATS_MAX_POINTS:
            step = pd.Timedelta(_pick_interval(s, e, STATS_MAX_POINTS))
            self.notes.append(f"statistics come from {_td_text(step)} interpolated data (the period is too long "
                              "for every minute), so the exact minimum and maximum may be missed")
        line = self._line(text, s, e, step, smoothing)
        if len(line.series) > 1:      # the grid includes the end time itself, which belongs to the next period
            line.series = line.series[line.series.index < e]
        return line

    def _exact(self, text, s, e, smoothing, unit):
        line = self._stats_line(text, s, e, smoothing)
        self._convert(line, unit)
        return line

    def _period(self, start, end, default="*-30d"):
        return self._times(start, end, default)

    # -- block 1: trend --------------------------------------------------------
    def trend(self, signals, start=None, end=None, smoothing=None, unit=None):
        if isinstance(signals, str):
            signals = [signals]
        if not signals:
            raise ToolError("Give at least one signal, e.g. ['compactor 1 amps'].")
        if len(signals) > 8:
            raise ToolError(f"At most 8 signals on one trend, {len(signals)} given. Make two trend calls, "
                            "so that no signal the user asked for is left out.")
        s, e = self._times(start, end, "*-1d")
        step = _pick_interval(s, e)
        # read on a finer grid so min/max and statistics don't miss short peaks, and draw the
        # average per `step` with a min-max band (only worth it when many points share a pixel)
        fine = _pick_interval(s, e, 200000)
        banded = pd.Timedelta(step) >= 5 * pd.Timedelta(fine)
        if not banded:
            step = fine      # few enough points to draw them all
        lines = [self._line(t, s, e, fine, smoothing) for t in signals]
        to_unit = unit    # 'unit' is reused below for the chart panels
        conversions = [c for c in (self._convert(ln, to_unit) for ln in lines) if c] if to_unit else []

        # one panel per unit so different scales don't squash each other
        units = list(dict.fromkeys(ln.unit for ln in lines))
        with plt.rc_context(self._style()):   # everything drawn inside picks up the theme
            fig, axes = plt.subplots(len(units), 1, figsize=(8, 2.4 * len(units) + 0.5),
                                     sharex=True, squeeze=False)
            for ax, unit in zip(axes[:, 0], units):
                limits_drawn = set()
                same = [x for x in lines if x.unit == unit]
                for ln in same:
                    a = ln.attribute
                    digital = a is not None and a.states
                    if banded and not digital:
                        g = ln.series.resample(step, label="left", **_origin(step, s))
                        avg = g.mean()
                        p_ = ax.plot(avg.index, avg.values, lw=1, label=f"{ln.label} ({step} average)")
                        ax.fill_between(avg.index, g.min().values, g.max().values, color=p_[0].get_color(),
                                        alpha=0.3, lw=0, label=f"{step} min to max")
                    else:
                        ser = ln.series.resample(step, **_origin(step, s)).last() if banded else ln.series
                        ax.plot(ser.index, ser.values, lw=1, label=ln.label,
                                drawstyle="steps-post" if digital else "default")
                    if a is None:
                        continue
                    if a.normal_range and len(same) == 1:
                        ax.axhspan(*a.normal_range, color="tab:green", alpha=0.08, label="normal range")
                    if a.trip_high is not None and a.trip_high not in limits_drawn:
                        limits_drawn.add(a.trip_high)
                        ax.axhline(a.trip_high, color="tab:red", ls="--", lw=0.8, label=f"trip {a.trip_high} {unit}")
                    if a.states:
                        ax.set_yticks([int(k) for k in a.states], [str(v) for v in a.states.values()])
                if any(x.formula and x.series.min() < 0 < x.series.max() for x in same):
                    ax.axhline(0, color="grey", lw=0.6)
                ax.set_ylabel(unit or "value")
                ax.grid(alpha=0.3)
                ax.legend(loc="upper left", fontsize=8)
            smooth_txt = f", {smoothing} rolling average" if smoothing and not lines[0].note else ""
            grid_txt = f"{fine} data, {step} min/max band" if banded else f"{step} interpolated"
            axes[0, 0].set_title(f"{_fmt_time(s)}  to  {_fmt_time(e)}   ({grid_txt}{smooth_txt})", fontsize=9)
            axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            png = self._png(fig)

        result = {
            "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
            "chart": "shown to the user",
            "lines_plotted": [ln.label for ln in lines],
            "data_step": _td_text(fine),
            "statistics": [self._stats(self._exact(t, s, e, smoothing, to_unit)) for t in signals],
        }
        if conversions:
            result["unit_conversion"] = conversions
        notes = [ln.note for ln in lines if ln.note]
        if notes:
            result["note"] = notes[0]
        return result, [png]

    # -- block 2: statistics -----------------------------------------------------
    def statistics(self, signal, start=None, end=None, interval=None, smoothing=None, running_only=False, unit=None,
                   above=None, below=None, days=None):
        s, e = self._times(start, end, "*-1d")
        step = _interval(interval) if interval else None
        if step is not None:
            n = len(pd.date_range(s, e, freq=step, inclusive="left")) if isinstance(step, str) else int(-(-(e - s) // step))
            if n > MAX_ROWS:
                raise ToolError(f"interval {interval} gives {n} rows, more than {MAX_ROWS}. For one figure over the "
                                f"whole period (an average, a total, a percentage) leave interval out. For a table, "
                                f"use a longer interval such as '1mo' or '7d', or a shorter period.")
        line = self._stats_line(signal, s, e, smoothing)
        kept = None
        if running_only and len(line.series) > 1:
            grid = line.series.index[1] - line.series.index[0]
            mask, used = self._running_mask([line], s, e, grid)
            mask = mask.reindex(line.series.index).fillna(True).astype(bool)
            line.series = line.series[mask]
            hours = len(mask) * self._step_minutes(mask) / 60
            kept = (f"only the {_round(100 * mask.mean(), 1)}% of the period when {used} was running: "
                    f"{_round(mask.mean() * hours, 1)} h running out of {_round(hours, 1)} h"
                    if used else "no running signal for this asset, so all data was used")
        picked = None
        if days:
            keep = _day_filter(days)
            line.series = line.series[line.series.index.dayofweek.isin(keep)]
            if line.series.empty:
                raise ToolError(f"No {days} in this period.")
            names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            picked = f"only {', '.join(names[d] for d in sorted(keep))}: {len(set(line.series.index.date))} days"
        converted = self._convert(line, unit)
        whole = {"period": f"{_fmt_time(s)} to {_fmt_time(e)}", **self._stats(line)}
        valid = line.series.dropna()
        for word, limit, test in (("above", above, lambda v, x: v > x), ("below", below, lambda v, x: v < x)):
            if limit in (None, ""):
                continue
            try:
                x = float(limit)
            except (TypeError, ValueError):
                raise ToolError(f"{word} must be a number, got {limit!r}.")
            hit = test(valid, x)
            whole[f"time_{word}_{x:g}"] = (f"{int(round(hit.sum() * self._step_minutes(valid)))} min "
                                          f"({_round(100 * hit.mean(), 1)}% of the valid data)")
        for k, v in (("running_only", kept), ("days", picked), ("unit_conversion", converted), ("note", line.note)):
            if v:
                whole[k] = v
        if step is None:
            return whole, []
        g = line.series.resample(step, label="left", **({} if isinstance(step, str) else _origin(step, s)))
        table = pd.DataFrame({"AVERAGE": g.mean(), "MINIMUM": g.min(), "MAXIMUM": g.max()})
        rows = [{"from": _fmt_time(max(t, s)), "average": _round(r.AVERAGE), "minimum": _round(r.MINIMUM),
                 "maximum": _round(r.MAXIMUM)} for t, r in table.iterrows() if t < e]
        if "total_over_period" in whole and not str(whole["total_over_period"]).startswith("none"):
            # a rate per hour (t/h): the amount made in each interval, same rule as the whole period
            per_h, mass = self._step_minutes(line.series) / 60, line.unit.split("/")[0].strip()
            for row, (t, hours) in zip(rows, (g.size() * per_h).items()):
                row["total"] = f"{_round(table.loc[t, 'AVERAGE'] * hours, 1)} {mass}"
        valid_rows = [r for r in rows if r["average"] is not None and not pd.isna(r["average"])]
        ranked = ({"highest_average": {"from": max(valid_rows, key=lambda r: r["average"])["from"],
                                        "average": max(valid_rows, key=lambda r: r["average"])["average"]},
                   "lowest_average": {"from": min(valid_rows, key=lambda r: r["average"])["from"],
                                       "average": min(valid_rows, key=lambda r: r["average"])["average"]}}
                  if valid_rows else {})
        for word, limit, test in (("above", above, lambda v, x: v > x), ("below", below, lambda v, x: v < x)):
            if limit not in (None, ""):
                x = float(limit)
                hits = [r["from"] for r in valid_rows if test(r["average"], x)]
                ranked[f"intervals_with_average_{word}_{x:g}"] = {"count": len(hits), "which": hits[:31]}
                ranked[f"intervals_with_average_{'below' if word == 'above' else 'above'}_or_equal_{x:g}"] = (
                    len(valid_rows) - len(hits))
        overall = {k: whole[k] for k in ("average", "minimum", "maximum", "time_of_max", "time_of_min", "median",
                                          "total_over_period", "percent_time_in_state") if k in whole}
        out = {"signal": line.label, "unit": line.unit, "period": whole["period"],
               "whole_period": overall, "interval": interval, **ranked, "rows": rows,
               "how_to_answer": ("the user asked per interval: list every row (from, and the figure asked for). For "
                                 "'which day/week/month had the highest or lowest average' use highest_average or "
                                 "lowest_average: whole_period maximum is a single minute, not an interval. For "
                                 "tonnes (an amount) list each row's total, not its average rate. For "
                                 "'how many days were above/below X' use intervals_with_average_above/below_X")}
        for k in ("running_only", "days", "unit_conversion", "note"):
            if k in whole:
                out[k] = whole[k]
        return out, []

    def _convert(self, line, unit):
        """Convert a line to another unit ('psi', 'degF', 't/d') with a fixed table. Returns a note."""
        if not unit or _unit_key(unit) == _unit_key(line.unit):
            return None
        if re.search(r"percent|%|time|state|for |,", str(unit), flags=re.I):
            return None      # not a unit to convert to ('% of time', a list of units): nothing to do
        rule = UNIT_CONVERSIONS.get((_unit_key(line.unit), _unit_key(unit)))
        if rule is None and re.fullmatch(r"\s*(h|hr|hrs|hours?|min|mins|minutes?|days?|s|sec|seconds?)\s*", str(unit), re.I):
            raise ToolError(f"'{unit}' is a time, not a unit of {line.unit}. For how long equipment ran, call "
                            "statistics with running_only=true (it reports hours running); for how long a signal was "
                            "above or below a value, use above= or below=.")
        if rule is None:
            raise ToolError(f"Cannot convert {line.unit or 'this signal'} to {unit}. Known conversions from "
                            f"{line.unit}: {sorted(t for f, t in UNIT_CONVERSIONS if f == _unit_key(line.unit)) or 'none'}. "
                            "Tell the user the value in its own unit instead.")
        factor, offset = rule
        line.series = line.series * factor + offset
        old = line.unit
        line.unit, a = unit, line.attribute
        if a is not None:            # its limits in the new unit too, so nobody has to convert them in their head
            conv = lambda v: round(v * factor + offset, 1 if abs(v * factor) >= 100 else 2)
            line.attribute = dataclasses.replace(
                a, unit=unit, normal_range=[conv(v) for v in a.normal_range] if a.normal_range else None,
                trip_high=conv(a.trip_high) if a.trip_high is not None else None)
        return f"converted from {old} to {unit}: value x {factor:g}" + (f" + {offset:g}" if offset else "")

    # -- block 3: stops and trips -----------------------------------------------
    def find_stops(self, asset, start=None, end=None, only_trips=False, min_minutes=5):
        if _norm_words(asset) & WHOLE_PLANT_WORDS and not self.plant.assets_in(asset, by_type=False):
            return self._whole_plant_stops(start, end, min_minutes)
        a = self._asset(asset)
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
        events, plant_down = [], None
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
            if plant_down is None:
                plant_down = self._plant_down(s, e)[0]
            ev["whole_circuit_down"] = bool(plant_down[(plant_down.index >= t0) & (plant_down.index < t1)].any())
            events.append(ev)

        result = {"asset": a.name, "watched_signal": f"{attr.name} ({attr.tag})",
                  "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "what": "trips (stop after exceeding trip limit)" if only_trips else "all stops",
                  "count": len(events)}
        if events:
            total = sum((((pd.Timestamp(x["restarted_at"]).tz_localize(s.tz) if x["restarted_at"] != "still stopped"
                           else e) - pd.Timestamp(x["stopped_at"]).tz_localize(s.tz)) for x in events), pd.Timedelta(0))
            result["total_stopped_time"] = (f"{_duration(total)} ({_round(total.total_seconds() / 3600, 1)} h, "
                                            f"{int(round(total.total_seconds() / 60))} min) over all {len(events)} stops")
            result["last_event"] = events[-1]
            result["longest_event"] = max(events, key=lambda x: (
                (pd.Timestamp(x["restarted_at"]).tz_localize(s.tz) if x["restarted_at"] != "still stopped" else e)
                - pd.Timestamp(x["stopped_at"]).tz_localize(s.tz)))
            if events[-1]["restarted_at"] != "still stopped":
                since = e - pd.Timestamp(events[-1]["restarted_at"]).tz_localize(s.tz)
                result["running_since_last_event"] = (f"{_duration(since)} (from {events[-1]['restarted_at']} "
                                                      f"to the end of the period, {_fmt_time(e)})")
        if len(events) > MAX_EVENTS:
            result["note"] = (f"only the last {MAX_EVENTS} of {len(events)} are listed; count, last_event and "
                              "longest_event cover all of them. Ask with a shorter period to list others")
        result["events"] = events[-MAX_EVENTS:]
        self.extra["events"] = events
        return result, []

    def _plant_down(self, s, e):
        """1-min mask of whole-plant stops: every asset stopped, or running empty because everything
        feeding it (by the material links, recycles left out) was stopped. Returns (mask, watched assets)."""
        stopped, watched = {}, []
        for a in self.plant.assets:
            attr = a.primary()
            if attr is None or (not attr.states and not attr.normal_range):
                continue
            ser = self.src.interpolated_values(attr.tag, s, e, "1min")
            if attr.states:
                stopped[a.id] = ~(ser.fillna(1) > 0)
            else:
                stopped[a.id] = ~(ser.fillna(attr.normal_range[0]) > 0.2 * attr.normal_range[0])
            watched.append(a.name)
        if not stopped:
            raise ToolError("No asset has a running signal, so whole-plant stops cannot be found.")
        feeders = {}
        for l in self.plant.links:
            if not l.get("recycle") and l["from"] in stopped and l["to"] in stopped:
                feeders.setdefault(l["to"], []).append(l["from"])
        memo = {}

        def down(aid, seen=()):
            if aid not in memo:
                own = stopped[aid]
                ups = [f for f in feeders.get(aid, []) if f not in seen]
                if ups:
                    starved = pd.concat([down(f, seen + (aid,)) for f in ups], axis=1).all(axis=1)
                    own = own | starved
                memo[aid] = own
            return memo[aid]

        everything = pd.concat([down(aid) for aid in stopped], axis=1)
        return everything.all(axis=1), watched

    def _whole_plant_stops(self, start, end, min_minutes=5):
        """Times when the whole plant was down: every asset stopped, or only running empty because
        everything feeding it (by the plant model's material links, recycles left out) was stopped."""
        s, e = self._times(start, end, getattr(self.src, "data_start", None) or "*-30d")
        plant_down, watched = self._plant_down(s, e)
        run_id = (plant_down != plant_down.shift()).cumsum()
        events, lengths = [], []
        for _, block in plant_down[plant_down].groupby(run_id[plant_down]):
            t0, t1 = block.index[0], block.index[-1] + pd.Timedelta("1min")
            if t1 - t0 >= pd.Timedelta(minutes=min_minutes):
                events.append({"stopped_at": _fmt_time(t0),
                               "restarted_at": _fmt_time(t1) if t1 < e else "still stopped",
                               "duration": _duration(t1 - t0)})
                lengths.append(min(t1, e) - t0)
        result = {"asset": "whole plant (every asset stopped or starved of feed)", "watched_assets": watched,
                  "period": f"{_fmt_time(s)} to {_fmt_time(e)}", "count": len(events)}
        if events:
            result["last_stop"] = events[-1]
            # measured on the timestamps themselves: "still stopped" (the plant is down at the end of the
            # period) used to mix a tz-aware end with tz-naive text and crash
            result["longest_event"] = events[max(range(len(events)), key=lambda i: lengths[i])]
        if len(events) > MAX_EVENTS:
            result["note"] = (f"only the last {MAX_EVENTS} of {len(events)} are listed; count, last_event and "
                              "longest_event cover all of them. Ask with a shorter period to list others")
        result["events"] = events[-MAX_EVENTS:]
        self.extra["events"] = events
        return result, []

    # -- block 4: current status -------------------------------------------------
    def current_status(self, asset, at=None, unit=None):
        a = self._asset(asset)
        t = self._time(at or "*")
        if unit and not any(_unit_key(unit) == _unit_key(x.unit) or (_unit_key(x.unit), _unit_key(unit)) in UNIT_CONVERSIONS
                            for x in a.attributes):
            hint = (" Power (kW) needs voltage and power factor, which are not measured: amps are motor current, "
                    "not power." if _unit_key(unit) in ("kw", "w", "mw", "hp", "kwh") else "")
            where = sorted({f"{b.name} {x.name}" for b in self.plant.assets for x in b.attributes
                            if _unit_key(x.unit) == _unit_key(unit)})
            hint += (f" Signals measured in {unit}: {where}. If the user meant one of those, call current_status "
                     "for that asset." if where else "")
            raise ToolError(f"No signal of {a.name} can be given in {unit} (units here: "
                            f"{sorted({x.unit for x in a.attributes if x.unit})}).{hint} Otherwise tell the user the "
                            "value in its own unit and that it cannot be converted.")
        rows = []
        for attr in a.attributes:
            last_hour = self.src.interpolated_values(attr.tag, t - pd.Timedelta("1h"), t, "1min").dropna()
            row = {"attribute": attr.name, "tag": attr.tag, "unit": attr.unit}
            if attr.trip_high is not None:
                row["trip_limit"] = attr.trip_high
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
                rule = UNIT_CONVERSIONS.get((_unit_key(attr.unit), _unit_key(unit))) if unit else None
                if rule and not attr.states:
                    row[f"value_in_{unit}"] = _round(v * rule[0] + rule[1])
            rows.append(row)
        return {"asset": a.name, "time": _fmt_time(t), "values": rows}, []

    # -- block: switched routes (duties) ----------------------------------------------
    def duty_history(self, duty, start=None, end=None, at=None):
        """Which unit had a duty (e.g. the primary trap) when: spans, share of time, and the holder at a time."""
        duties = getattr(self.plant, "duties", []) or []
        if not duties:
            raise ToolError("The plant model has no duties (switched routes). Tell the user to add one in the "
                            "Plant builder.")
        hit = routes.find_duty(self.plant, duty)
        if not hit:
            raise ToolError(f"No duty matches {duty!r}. Duties: {[d.name for d in duties]}.")
        d = hit[0]
        names = {a.id: a.name for a in self.plant.assets}
        if at and not start:
            t = self._time(at)
            s, e = max(t - pd.Timedelta("1D"), getattr(self.src, "data_start", None) or t - pd.Timedelta("1D")), \
                min(t + pd.Timedelta("1D"), self.src.now())
        else:
            s, e = self._times(start, end, "*-30d")
        step = pd.Timedelta(_pick_interval(s, e, MAX_ANALYSIS_POINTS))
        if step < pd.Timedelta("1min"):
            step = pd.Timedelta("1min")
        try:
            df, how = routes.activity(self.plant, self.src, d, s, e, step)
        except ValueError as exc:
            raise ToolError(str(exc))
        if len(df) > 1:        # the grid includes the end time itself, which belongs to the next period
            df = df[df.index < e]
        labels = routes.holder(df, names)
        sp = routes.spans(labels, e)
        result = {"duty": d.name, "candidates": [names[c] for c in d.candidates],
                  "period": f"{_fmt_time(s)} to {_fmt_time(e)}", "data_step": _td_text(step),
                  "how_decided": how[0]}
        if len(how) > 1:
            result["notes"] = how[1:]
        share = labels.value_counts(normalize=True)
        result["share_of_time"] = {k: f"{_round(100 * v, 1)}%" for k, v in share.items()}
        rows = [{"unit": lab, "from": _fmt_time(t0), "to": _fmt_time(t1), "duration": _duration(t1 - t0)}
                for lab, t0, t1 in sp]
        result["changes"] = max(len(rows) - 1, 0)
        if at:
            t = self._time(at)
            i = labels.index.searchsorted(t, side="right") - 1
            result["at"] = {"time": _fmt_time(t), "unit": labels.iloc[max(i, 0)]}
        if any(" + " in r["unit"] for r in rows):
            result["warning"] = ("at times more than one unit had the duty (valves open to several at once); "
                                 "those spans list every unit")
        if len(rows) > MAX_ROWS:
            result["note"] = f"only the last {MAX_ROWS} of {len(rows)} spans are listed"
        result["spans"] = rows[-MAX_ROWS:]
        self.extra["spans"] = rows
        return result, [self._duty_chart(d, df, names, s, e)]

    def _duty_chart(self, d, df, names, s, e):
        """One bar per candidate, filled while it had the duty (a Gantt chart)."""
        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(10, 0.9 + 0.45 * len(df.columns)))
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            for i, c in enumerate(df.columns):
                for on, t0, t1 in routes.spans(df[c], e):
                    if on:
                        ax.barh(i, t1 - t0, left=t0, height=0.6, color=colors[i % len(colors)])
            ax.set_yticks(range(len(df.columns)), [names[c] for c in df.columns])
            ax.invert_yaxis()
            ax.set_xlim(s, e)
            ax.set_title(f"{d.name}: which unit had it", fontsize=11, loc="left")
            ax.grid(axis="x", alpha=.3)
            loc = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            return self._png(fig)


    # -- block 5: correlation between two signals ---------------------------------
    def correlate(self, x, y, start=None, end=None, smoothing=None, lag=None, find_lag=False,
                  max_lag="2h", running_only=True):
        s, e = self._times(start, end, "*-30d")
        step = self._step(s, e)
        lx, ly = self._line(x, s, e, step, smoothing), self._line(y, s, e, step, smoothing)
        x_unshifted = lx.series
        if lag:
            try:
                lag_td = an.parse_window(str(lag).lstrip("+-"), "lag") * (-1 if str(lag).strip().startswith("-") else 1)
            except AnalysisError as exc:
                raise ToolError(str(exc))
            lx.series = lx.series.shift(freq=lag_td).reindex(ly.series.index)
        df, info = self._frame([lx, ly], s, e, step, running_only)
        try:
            c = an.correlation(df["c0"], df["c1"])
        except AnalysisError as exc:
            raise ToolError(str(exc))
        result = {"x": lx.label, "y": ly.label, **info,
                  "pearson_r": _sig(c["pearson_r"], 3), "r_squared": _sig(c["r_squared"], 3),
                  "strength": an.strength(c["pearson_r"]),
                  "spearman_r": _sig(c["spearman_r"], 3),
                  "best_fit_line": f"y = {_sig(c['intercept'])} + {_sig(c['slope'])} * x",
                  "meaning_of_slope": f"{ly.label} changes by {_sig(c['slope'])} {ly.unit} per 1 {lx.unit} of {lx.label}"}
        if smoothing:
            result["smoothing"] = f"{smoothing} rolling average on both"
        if lag:
            result["lag_applied"] = f"x shifted later by {lag} (x leads y)"
        lag_rows = None
        if find_lag:
            try:
                max_td = an.parse_window(max_lag, "max_lag")
                if max_td / step < 3:
                    raise ToolError(f"The data step for this period is {_td_text(step)}, too coarse to look for "
                                    f"lags up to {max_lag}. Use a shorter period (e.g. the last 7 days).")
                keep = pd.Series(True, index=df.index).reindex(ly.series.index).fillna(False).astype(bool)
                if running_only and info.get("stopped_periods_removed"):
                    mask, _ = self._running_mask([lx, ly], s, e, step)
                    keep = mask.reindex(ly.series.index).fillna(True).astype(bool)
                best, best_r, lag_rows = an.lag_scan(x_unshifted.where(keep), ly.series.where(keep), step, max_td)
            except AnalysisError as exc:
                raise ToolError(str(exc))
            result["best_lag"] = {"lag": _td_text(best), "pearson_r_at_best_lag": _sig(best_r, 3),
                                  "meaning": ("x leads y" if best > pd.Timedelta(0) else
                                              "y leads x" if best < pd.Timedelta(0) else "no delay")}
        hint = self._link_lag(lx, ly)
        if hint:
            result["plant_model_paths"] = hint

        with plt.rc_context(self._style()):
            ncols = 2 if lag_rows else 1
            fig, axes = plt.subplots(1, ncols, figsize=(8, 4), squeeze=False)
            ax = axes[0, 0]
            pts = _thin(df)
            ax.scatter(pts["c0"], pts["c1"], s=5, alpha=0.35, rasterized=True)
            xx = np.linspace(df["c0"].min(), df["c0"].max(), 50)
            ax.plot(xx, c["intercept"] + c["slope"] * xx, color="tab:red", lw=1.4,
                    label=f"r = {c['pearson_r']:.2f}, R² = {c['r_squared']:.2f}")
            ax.set_xlabel(f"{lx.label} [{lx.unit}]" if lx.unit else lx.label, fontsize=8)
            ax.set_ylabel(f"{ly.label} [{ly.unit}]" if ly.unit else ly.label, fontsize=8)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            ax.set_title(f"{_fmt_time(s)} to {_fmt_time(e)}, {len(df)} points", fontsize=9)
            if lag_rows:
                ax2 = axes[0, 1]
                ax2.plot([r[0].total_seconds() / 60 for r in lag_rows], [r[1] for r in lag_rows])
                ax2.axvline(best.total_seconds() / 60, color="tab:red", ls="--", lw=0.8)
                ax2.set_xlabel("lag of x (min), positive = x leads", fontsize=8)
                ax2.set_ylabel("r", fontsize=8)
                ax2.grid(alpha=0.3)
                ax2.set_title(f"best lag {_td_text(best)} (r = {best_r:.2f})", fontsize=9)
            png = self._png(fig)
        return result, [png]

    def _link_lag(self, lx, ly):
        """Material paths between the assets behind x and y in the plant model, with their total lag."""
        name = {a.id: a.name for a in self.plant.assets}
        nxt = {}
        for l in self.plant.links:
            nxt.setdefault(l["from"], []).append((l["to"], l.get("lag_min") or 0))

        def path(src, dst):
            best = {s0: (0, [s0]) for s0 in src}
            todo = list(src)
            while todo:
                cur = todo.pop(0)
                lag, route = best[cur]
                for to, lm in nxt.get(cur, []):
                    if to not in best or best[to][0] > lag + lm:
                        best[to] = (lag + lm, route + [to])
                        todo.append(to)
            hits = [best[d] for d in dst if d in best and d not in src]
            return min(hits) if hits else None

        xs = {sig.asset.id for sig in lx.signals}
        ys = {sig.asset.id for sig in ly.signals}
        out = []
        for a_, b_, who in ((xs, ys, "x feeds y"), (ys, xs, "y feeds x")):
            p = path(a_, b_)
            if p:
                out.append(f"{who}: {' -> '.join(name[i] for i in p[1])}, about {p[0]:g} min")
        return out or None

    # -- block 6: multiple linear regression -----------------------------------------
    def regression(self, inputs, output, start=None, end=None, smoothing=None, interval=None, running_only=True):
        if isinstance(inputs, str):
            inputs = [inputs]
        if not inputs:
            raise ToolError("Give at least one input signal.")
        if len(inputs) > 8:
            raise ToolError("At most 8 inputs.")
        s, e = self._times(start, end, "*-30d")
        step = self._step(s, e, interval)
        lx = [self._line(t, s, e, step, smoothing) for t in inputs]
        ly = self._line(output, s, e, step, smoothing)
        df, info = self._frame([*lx, ly], s, e, step, running_only)
        names = [ln.label for ln in lx]
        if len(set(names)) < len(names):
            raise ToolError("The same input is listed twice.")
        if ly.label in names:
            raise ToolError(f"{ly.label} is the output, so it cannot also be an input (the fit would be perfect and mean "
                            "nothing). Call again with it left out of inputs.")
        X = df[[f"c{i}" for i in range(len(lx))]].set_axis(names, axis=1)
        try:
            r = an.regression(X, df[f"c{len(lx)}"])
        except AnalysisError as exc:
            raise ToolError(str(exc))

        terms = [_sig(r["coefficients"][0]["coefficient"])]
        coefs = []
        for row, ln in zip(r["coefficients"][1:], lx):
            terms.append(f"{_sig(row['coefficient'])} * [{row['input']}]")
            p = row["p_value"]
            coefs.append({"input": row["input"], "unit": ln.unit, "coefficient": _sig(row["coefficient"]),
                          "std_error": _sig(row["std_error"], 2),
                          "p_value": "< 0.001" if p is not None and p < 0.001 else _sig(p, 2),
                          "standardized_coefficient": _sig(row["standardized"], 3),
                          "meaning": f"+1 {ln.unit} of {row['input']} changes {ly.label} by "
                                     f"{_sig(row['coefficient'])} {ly.unit}, others held constant"})
        ranked = sorted(coefs, key=lambda c: -abs(c["standardized_coefficient"] or 0))
        result = {"output": ly.label, "output_unit": ly.unit, **info,
                  "equation": f"[{ly.label}] = " + " + ".join(str(t) for t in terms),
                  "intercept": _sig(r["coefficients"][0]["coefficient"]),
                  "coefficients": coefs,
                  "most_influential_input": ranked[0]["input"],
                  "r_squared": _sig(r["r_squared"], 3), "adjusted_r_squared": _sig(r["adjusted_r_squared"], 3),
                  "rmse": f"{_sig(r['rmse'], 3)} {ly.unit}", "mean_absolute_error": f"{_sig(r['mae'], 3)} {ly.unit}",
                  "note_on_p_values": "plant data points are not independent, so p-values look better than they are; "
                                      "standardized coefficients are the better guide to which input matters most"}
        if r["r_squared"] < 0.3:
            result["warning"] = ("the inputs explain less than 30% of the variation in the output, "
                                 "so this model is weak; other factors drive it")
        if r["collinear_inputs"]:
            result["warning_inputs_move_together"] = [f"{a} and {b} (r = {_sig(c, 2)}): their separate coefficients "
                                                      "are unreliable" for a, b, c in r["collinear_inputs"]]
        if smoothing:
            result["smoothing"] = f"{smoothing} rolling average on all signals"

        with plt.rc_context(self._style()):
            fig = plt.figure(figsize=(8, 5.2))
            gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
            ax = fig.add_subplot(gs[0, :])
            act = r["actual"].reindex(pd.date_range(s, e, freq=step))
            fit = r["fitted"].reindex(act.index)
            plot_step = _pick_interval(s, e)
            if pd.Timedelta(plot_step) > step:      # draw averages so a month of 1-min data stays readable
                act = act.resample(plot_step, **_origin(plot_step, s)).mean()
                fit = fit.resample(plot_step, **_origin(plot_step, s)).mean()
            ax.plot(act.index, act.values, lw=0.9, label=f"actual {ly.label}")
            ax.plot(fit.index, fit.values, lw=0.9, label="model", alpha=0.85)
            ax.set_ylabel(ly.unit or "value")
            ax.legend(fontsize=8, loc="upper left")
            ax.grid(alpha=0.3)
            ax.set_title(f"R² = {r['r_squared']:.3f}, RMSE = {r['rmse']:.3g} {ly.unit}, {r['points']} points", fontsize=9)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            ax2 = fig.add_subplot(gs[1, 0])
            pts = _thin(pd.DataFrame({"a": r["actual"], "f": r["fitted"]}))
            ax2.scatter(pts["a"], pts["f"], s=5, alpha=0.35, rasterized=True)
            lo, hi = float(pts.min().min()), float(pts.max().max())
            ax2.plot([lo, hi], [lo, hi], color="tab:red", lw=1)
            ax2.set_xlabel("actual", fontsize=8)
            ax2.set_ylabel("model", fontsize=8)
            ax2.grid(alpha=0.3)
            ax3 = fig.add_subplot(gs[1, 1])
            ax3.barh([c["input"][:28] for c in ranked][::-1],
                     [c["standardized_coefficient"] or 0 for c in ranked][::-1])
            ax3.axvline(0, color="grey", lw=0.6)
            ax3.set_title("standardized effect", fontsize=9)
            ax3.tick_params(axis="y", labelsize=7)
            png = self._png(fig)
        return result, [png]

    # -- block 7: which curve fits best -----------------------------------------------
    def compare_fits(self, x, y, start=None, end=None, models=None, smoothing=None, running_only=True):
        s, e = self._times(start, end, "*-30d")
        step = self._step(s, e)
        lx, ly = self._line(x, s, e, step, smoothing), self._line(y, s, e, step, smoothing)
        df, info = self._frame([lx, ly], s, e, step, running_only)
        try:
            fits, skipped, simplest, (xs, ys) = an.fit_curves(df["c0"], df["c1"], models)
        except AnalysisError as exc:
            raise ToolError(str(exc))
        table = [{"rank": i + 1, "model": f["model"], "equation": f["equation"],
                  "rmse": f"{_sig(f['rmse'], 3)} {ly.unit}", "mae": f"{_sig(f['mae'], 3)} {ly.unit}",
                  "r_squared": _sig(f["r_squared"], 4)} for i, f in enumerate(fits)]
        best = fits[0]
        result = {"x": lx.label, "y": ly.label, **info, "ranked_by": "RMSE, lowest error first",
                  "best_fit": f"{best['model']}: {best['equation']} (RMSE {_sig(best['rmse'], 3)} {ly.unit}, "
                              f"R² {_sig(best['r_squared'], 3)})",
                  "fits": table}
        if best["r_squared"] < 0.1:
            result["warning"] = (f"every curve explains less than 10% of the variation in {ly.label}, so {lx.label} "
                                 "has little effect on it in this period and the ranking means little")
        if simplest != best["model"]:
            result["simplest_good_fit"] = (f"{simplest} is within 2% of the best error with fewer parameters, "
                                           "so it is the safer choice")
        if skipped:
            result["skipped"] = [f"{k['model']}: {k['reason']}" for k in skipped]
        if smoothing:
            result["smoothing"] = f"{smoothing} rolling average on both"

        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(8, 4.4))
            pts = _thin(pd.DataFrame({"x": xs, "y": ys}))
            ax.scatter(pts["x"], pts["y"], s=5, alpha=0.3, color="grey", rasterized=True, label="data")
            xx = np.linspace(float(xs.min()), float(xs.max()), 200)
            for i, f in enumerate(fits[:5]):
                with np.errstate(all="ignore"):
                    yy = f["predict"](xx)
                ax.plot(xx, yy, lw=2.4 if i == 0 else 1, alpha=1 if i == 0 else 0.75,
                        label=f"{f['model']} (RMSE {f['rmse']:.3g})" + ("  best" if i == 0 else ""))
            ax.set_xlabel(f"{lx.label} [{lx.unit}]" if lx.unit else lx.label, fontsize=8)
            ax.set_ylabel(f"{ly.label} [{ly.unit}]" if ly.unit else ly.label, fontsize=8)
            lo, hi = float(ys.min()), float(ys.max())
            pad = 0.15 * (hi - lo or 1)
            ax.set_ylim(lo - pad, hi + pad)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            ax.set_title(f"Best: {best['equation']}", fontsize=9)
            png = self._png(fig)
        return result, [png]


# --- tool schemas for the LLM (JSON Schema, the format Ollama and OpenAI use) ---
TIME_HELP = ("PI-style time: '*' = now, '*-7d', '*-12h', a date like '2026-11-01' or '2026-11-01 06:00', "
             "or 'all' for the start of the history.")
SIGNAL_HELP = ("A signal in plain words, e.g. 'compactor 1 amps', or a formula of signals with spaces around "
               "+ - * /, e.g. 'compactor 1 amps - compactor 2 amps'.")
SMOOTH_HELP = "Optional rolling average window applied first, e.g. '1min', '15min', '1h'."
UNIT_HELP = ("Optional unit to convert to when the user asks for another unit, e.g. 'psi', 'kPa', 'degF', "
             "'kg/s', 't/d'. The conversion is done for you: never convert numbers yourself.")
RUNNING_HELP = "Default true: leave out times when the equipment was stopped. false = use all data."

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "trend",
        "description": "Plot one or more signals over time and return their statistics. "
                       "Use for 'trend', 'plot', 'show', 'chart' or 'compare' questions. A signal can be a "
                       "formula, e.g. the difference of two signals, and can be smoothed with a rolling average.",
        "parameters": {"type": "object", "properties": {
            "signals": {"type": "array", "items": {"type": "string"},
                        "description": "Each item: " + SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "smoothing": {"type": "string", "description": SMOOTH_HELP},
            "unit": {"type": "string", "description": UNIT_HELP},
        }, "required": ["signals", "start"]}}},
    {"type": "function", "function": {
        "name": "statistics",
        "description": "Average, minimum, maximum and time outside the normal range for one signal. "
                       "Give interval (e.g. '1d') for one row per interval, like daily averages.",
        "parameters": {"type": "object", "properties": {
            "signal": {"type": "string", "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "interval": {"type": "string", "description": "Only for a table of one row per interval ('hourly', "
                                                          "'daily', 'per month'), e.g. '1h', '1d', '7d', '1mo'. Leave "
                                                          "out for one figure over the whole period."},
            "smoothing": {"type": "string", "description": SMOOTH_HELP},
            "running_only": {"type": "boolean", "description": "true = only times when the equipment was running "
                                                                  "('while running', 'excluding stops'). Default false."},
            "unit": {"type": "string", "description": UNIT_HELP},
            "above": {"type": "number", "description": "Optional threshold: how long the signal was above it "
                                                         "('how many minutes over 125 A')."},
            "below": {"type": "number", "description": "Optional threshold: how long the signal was below it."},
            "days": {"type": "string", "description": "Optional: only these days of the week, e.g. 'weekends', "
                                                       "'weekdays' or 'mon, fri'."},
        }, "required": ["signal", "start"]}}},
    {"type": "function", "function": {
        "name": "correlate",
        "description": "How strongly one signal y follows another signal x: Pearson r, R², best-fit line and a "
                       "scatter chart. Optional smoothing, a fixed lag, or find_lag=true to find the delay with the "
                       "strongest correlation. Use for 'correlate', 'relationship', 'does x affect y' questions.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "string", "description": "The driver signal. " + SIGNAL_HELP},
            "y": {"type": "string", "description": "The signal that may respond. " + SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "smoothing": {"type": "string", "description": SMOOTH_HELP},
            "lag": {"type": "string", "description": "Optional delay of y after x, e.g. '10min'."},
            "find_lag": {"type": "boolean", "description": "true = also search for the delay with the strongest correlation."},
            "max_lag": {"type": "string", "description": "Longest delay to search with find_lag, default '2h'."},
            "running_only": {"type": "boolean", "description": RUNNING_HELP},
        }, "required": ["x", "y", "start"]}}},
    {"type": "function", "function": {
        "name": "regression",
        "description": "Multiple linear regression: model an output y from n input signals. Returns the equation, "
                       "coefficients, which input matters most, R², adjusted R² and error (RMSE), with a chart of "
                       "model vs actual. Use for 'regression', 'model y from x1, x2, x3', 'what drives y'.",
        "parameters": {"type": "object", "properties": {
            "inputs": {"type": "array", "items": {"type": "string"},
                       "description": "1 to 8 input signals. Each item: " + SIGNAL_HELP},
            "output": {"type": "string", "description": "The output y. " + SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "smoothing": {"type": "string", "description": SMOOTH_HELP},
            "interval": {"type": "string", "description": "Optional data step, e.g. '1min', '1h'. Default: automatic."},
            "running_only": {"type": "boolean", "description": RUNNING_HELP},
        }, "required": ["inputs", "output", "start"]}}},
    {"type": "function", "function": {
        "name": "compare_fits",
        "description": "Fit y = f(x) with several curve shapes (linear, quadratic, cubic, logarithmic, exponential, "
                       "power, reciprocal), rank them by error and plot them. Use for 'which curve/model fits best', "
                       "'compare linear, log and exponential', 'least error'.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "string", "description": SIGNAL_HELP},
            "y": {"type": "string", "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "models": {"type": "array", "items": {"type": "string"},
                       "description": "Optional subset, e.g. ['linear', 'logarithmic', 'exponential']. Default: all."},
            "smoothing": {"type": "string", "description": SMOOTH_HELP},
            "running_only": {"type": "boolean", "description": RUNNING_HELP},
        }, "required": ["x", "y", "start"]}}},
    {"type": "function", "function": {
        "name": "find_stops",
        "description": "Find when an asset stopped or tripped, how long for, and whether the whole circuit was down. "
                       "Use for 'when did X trip/stop/go down' questions. Leave start empty to search all history.",
        "parameters": {"type": "object", "properties": {
            "asset": {"type": "string", "description": "Asset in plain words, e.g. 'compactor 2', or 'whole plant' "
                                                       "for times when everything was down at once."},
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
            "unit": {"type": "string", "description": UNIT_HELP},
        }, "required": ["asset"]}}},
    {"type": "function", "function": {
        "name": "duty_history",
        "description": "Which unit had a duty (a switched route, e.g. which trap was primary) and when: the spans, "
                       "the share of time per unit, and the unit at one time. Only for duties listed in the plant. "
                       "To trend a value of whichever unit had the duty, use trend with the duty name in the signal.",
        "parameters": {"type": "object", "properties": {
            "duty": {"type": "string", "description": "The duty's name, e.g. 'primary'."},
            "start": {"type": "string", "description": "Optional start time, default '*-30d'. " + TIME_HELP},
            "end": {"type": "string", "description": "Optional end time. " + TIME_HELP},
            "at": {"type": "string", "description": "Optional: the time to say which unit had the duty then. "
                                                   + TIME_HELP},
        }, "required": ["duty"]}}},
]
