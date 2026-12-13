"""
Richer function blocks for multi-step questions, and the schemas the model sees for them.

    find_excursions   episodes when a signal was above/below a limit (or outside its normal range)
    event_window      each signal in a window around many event times, aligned on the event
    compare_periods   the same signals over several periods, with the change from the first
    distribution      percentiles and a histogram
    change_points     when a signal's level shifted, and by how much
    rank_signals      several signals ranked by one statistic
    what_changed      every signal of the circuit in one period against just before it, for "why" questions
    compute           arithmetic on earlier results ('$s1.average / $s2.average * 100')
    asset_health      one asset's health check: stops and trips, limits, bad data, frozen tags, and a shift
                      from its own recent baseline (the health scan runs it equipment by equipment)

They are made to be chained: event_window takes the events of find_stops or find_excursions
as its times, compare_periods takes periods built from earlier results, compute works on any
number an earlier step returned. The language model only wires them together; every number
is calculated here. Nothing in this file knows the plant: names go through the plant model.
"""

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import analysis as an
import planner
import tools as T
from tools import ToolError, Toolbox, _fmt_time, _round, _sig, _duration, _td_text

MAX_EVENTS_WINDOW = 60        # events analysed by event_window (the most recent ones)
EVENT_TIME_KEYS = ("stopped_at", "start", "time", "at", "from", "time_of_max", "time_of_peak", "time_of_min")


def _segments(mask):
    """Runs of True in a boolean Series: list of (first index, last index)."""
    if not mask.any():
        return []
    run_id = (mask != mask.shift()).cumsum()
    return [(b.index[0], b.index[-1]) for _, b in mask[mask].groupby(run_id[mask])]


def binary_segmentation(values, max_changes=4, min_size=None, penalty=None):
    """Level shifts in a 1-D array: greedy binary segmentation on the squared error.
    A split is kept only when it removes more error than `penalty` (default: a strict BIC-like
    limit based on the noise of the series), so noise does not show up as a change.
    Returns sorted split positions."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    min_size = min_size or max(5, n // 40)
    if n < 2 * min_size:
        return []
    # noise from the first differences (robust to the shifts themselves); autocorrelated process
    # data has smaller step-to-step noise than its real spread, so the penalty is generous
    d = np.diff(x)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    sigma = max(sigma, 0.25 * np.std(x), 1e-12)
    penalty = penalty if penalty is not None else 12 * np.log(n) * sigma ** 2

    def best_split(a, b):
        seg = x[a:b]
        m = len(seg)
        if m < 2 * min_size:
            return None, 0.0
        c = np.cumsum(seg)
        c2 = np.cumsum(seg ** 2)
        total = c2[-1] - c[-1] ** 2 / m
        k = np.arange(min_size, m - min_size + 1)
        left = c2[k - 1] - c[k - 1] ** 2 / k
        right = (c2[-1] - c2[k - 1]) - (c[-1] - c[k - 1]) ** 2 / (m - k)
        gain = total - (left + right)
        i = int(np.argmax(gain))
        return a + int(k[i]), float(gain[i])

    splits, segs = [], [(0, n)]
    while len(splits) < max_changes:
        cands = [(best_split(a, b), (a, b)) for a, b in segs]
        (pos, gain), seg = max(cands, key=lambda c: c[0][1])
        if pos is None or gain <= penalty:
            break
        splits.append(pos)
        segs.remove(seg)
        segs += [(seg[0], pos), (pos, seg[1])]
    return sorted(splits)


class ChainToolbox(Toolbox):
    """The toolbox with the richer blocks. `extra` holds full data of the last call (every event,
    every row) that later steps can reference but the model is not shown."""

    # -- helpers -------------------------------------------------------------------------
    def _event_times(self, times):
        if isinstance(times, (str, dict)):
            times = [times]
        out = []
        for item in times or []:
            if isinstance(item, dict):
                value = next((item[k] for k in EVENT_TIME_KEYS if item.get(k) not in (None, "")), None)
            else:
                value = item
            if value in (None, "") or (isinstance(value, str) and value.startswith("...")):
                continue
            try:
                out.append(self._time(planner.shift_time(value)))
            except ToolError:
                raise
        if not out:
            raise ToolError("No event times given. Pass a list of times, or the events of an earlier step such as "
                            "'$s1.events' (from find_stops or find_excursions).")
        return sorted(set(out))

    def _window(self, text, name):
        try:
            return an.parse_window(str(text).lstrip("+-"), name)
        except an.AnalysisError as exc:
            raise ToolError(str(exc))

    def _running_only(self, line, s, e):
        if len(line.series) < 2:
            return None
        grid = line.series.index[1] - line.series.index[0]
        mask, used = self._running_mask([line], s, e, grid)
        mask = mask.reindex(line.series.index).fillna(True).astype(bool)
        line.series = line.series[mask]
        return (f"only times when {used} was running ({_round(100 * mask.mean(), 1)}% of the period)"
                if used else "no running signal for this asset, so all data was used")

    @staticmethod
    def _limit_of(line, which):
        a = line.attribute
        if a is None:
            return None
        if which == "trip":
            return a.trip_high
        return a.normal_range

    # -- find_excursions -------------------------------------------------------------------
    def find_excursions(self, signal, start=None, end=None, above=None, below=None, limit=None,
                        min_minutes=1, running_only=False):
        s, e = self._times(start, end, "*-30d")
        line = self._stats_line(signal, s, e)
        used = self._running_only(line, s, e) if running_only else None
        ser = line.series
        above = None if above in (None, "") else float(above)
        below = None if below in (None, "") else float(below)
        what = []
        if above is None and below is None:
            if str(limit or "").lower().startswith("trip"):
                above = self._limit_of(line, "trip")
                if above is None:
                    raise ToolError(f"{line.label} has no trip limit in the plant model. Give above= a number.")
            else:
                rng = self._limit_of(line, "normal")
                if not rng:
                    raise ToolError(f"{line.label} has no normal range in the plant model. Give above= or below=.")
                below, above = rng
        mask = pd.Series(False, index=ser.index)
        if above is not None:
            mask |= ser > above
            what.append(f"above {above:g} {line.unit}")
        if below is not None:
            mask |= ser < below
            what.append(f"below {below:g} {line.unit}")
        step = pd.Timedelta(T.STATS_STEP) if len(ser) < 2 else (ser.index[1] - ser.index[0])
        events = []
        for a, b in _segments(mask):
            t1 = b + step
            if (t1 - a) < pd.Timedelta(minutes=float(min_minutes or 0)):
                continue
            part = ser[a:b]
            hi_side = above is not None and part.max() > above
            peak_t = part.idxmax() if hi_side else part.idxmin()
            events.append({"start": _fmt_time(a), "end": _fmt_time(t1) if t1 < e else "still going",
                           "duration": _duration(t1 - a), "minutes": int(round((t1 - a).total_seconds() / 60)),
                           "peak": _round(part.loc[peak_t]), "time_of_peak": _fmt_time(peak_t),
                           "average": _round(part.mean())})
        total = sum(ev["minutes"] for ev in events)
        result = {"signal": line.label, "unit": line.unit, "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "condition": " or ".join(what), "min_minutes": min_minutes, "count": len(events),
                  "total_time": f"{total} min ({_round(total / 60, 1)} h)",
                  "percent_of_period": _round(100 * total / max((e - s).total_seconds() / 60, 1), 2)}
        if used:
            result["running_only"] = used
        if events:
            result["longest"] = max(events, key=lambda x: x["minutes"])
            worst = max(events, key=lambda x: x["peak"]) if above is not None else min(events, key=lambda x: x["peak"])
            result["worst_peak"] = worst
            result["last"] = events[-1]
        if len(events) > T.MAX_EVENTS:
            result["note"] = (f"only the last {T.MAX_EVENTS} of {len(events)} are listed; every episode is "
                              "available to later steps as $<this step>.events")
        result["events"] = events[-T.MAX_EVENTS:]
        self.extra["events"] = events

        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(8, 3.2))
            step_draw = T._pick_interval(s, e)
            if pd.Timedelta(step_draw) > step:
                g = ser.resample(step_draw, **T._origin(step_draw, s))
                ax.plot(g.mean().index, g.mean().values, lw=1, label=f"{line.label} ({step_draw} average)")
                ax.fill_between(g.max().index, g.min().values, g.max().values, alpha=0.25, lw=0)
            else:
                ax.plot(ser.index, ser.values, lw=1, label=line.label)
            for ev in events[-300:]:
                a = pd.Timestamp(ev["start"]).tz_localize(s.tz)
                b = e if ev["end"] == "still going" else pd.Timestamp(ev["end"]).tz_localize(s.tz)
                ax.axvspan(a, b, color="tab:red", alpha=0.18, lw=0)
            for v in (above, below):
                if v is not None:
                    ax.axhline(v, color="tab:red", ls="--", lw=0.8)
            ax.set_ylabel(line.unit or "value")
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)
            ax.set_title(f"{len(events)} episodes {' or '.join(what)}  ({_fmt_time(s)} to {_fmt_time(e)})", fontsize=9)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            png = self._png(fig)
        return result, [png]

    # -- event_window ----------------------------------------------------------------------
    def event_window(self, signals, times, before="1h", after="0min", unit=None):
        if isinstance(signals, str):
            signals = [signals]
        if not signals:
            raise ToolError("Give at least one signal.")
        if len(signals) > 4:
            raise ToolError("At most 4 signals in one event_window; make another call for the rest.")
        tb, ta = self._window(before, "before"), (pd.Timedelta(0) if str(after).strip() in ("0", "0min", "")
                                                   else self._window(after, "after"))
        if tb + ta <= pd.Timedelta(0):
            raise ToolError("before + after must be longer than zero.")
        if tb + ta > pd.Timedelta("3D"):
            raise ToolError("The window is longer than 3 days; use a shorter before/after.")
        ts = self._event_times(times)
        note = None
        if len(ts) > MAX_EVENTS_WINDOW:
            note = f"{len(ts)} events given; only the last {MAX_EVENTS_WINDOW} were analysed"
            ts = ts[-MAX_EVENTS_WINDOW:]
        length = tb + ta
        step = pd.Timedelta("1min") if length <= pd.Timedelta("12h") else pd.Timedelta("5min")
        lo = getattr(self.src, "data_start", None)
        rows, per_signal, curves = [], {}, {}
        for t in ts:
            row = {"event_time": _fmt_time(t)}
            for text in signals:
                a = t - tb - length                      # the same-length window just before, as a baseline
                if lo is not None and a < lo:
                    a = lo
                b = min(t + ta, self.src.now())
                line = self._line(text, a, b, step)
                if unit:
                    self._convert(line, unit)
                ser = line.series
                # the event minute itself belongs to 'after' (a stop's first minute is already stopped)
                inside = (ser.index >= t - tb) & ((ser.index < t) if ta == pd.Timedelta(0) else (ser.index <= t + ta))
                win, prev = ser[inside].dropna(), ser[ser.index < t - tb].dropna()
                just_before = ser[ser.index < t].dropna()
                key = line.label
                cell = {"average": _round(win.mean()) if len(win) else None,
                        "minimum": _round(win.min()) if len(win) else None,
                        "maximum": _round(win.max()) if len(win) else None,
                        "last_value_before_event": _round(just_before.iloc[-1]) if len(just_before) else None,
                        "baseline_average": _round(prev.mean()) if len(prev) else None}
                if cell["average"] is not None and cell["baseline_average"] is not None:
                    cell["change_vs_baseline"] = _round(win.mean() - prev.mean())
                row[key] = cell
                per_signal.setdefault(key, {"unit": line.unit, "cells": []})["cells"].append(cell)
                rel = pd.Series(ser.values, index=(ser.index - t) / pd.Timedelta("1min"))
                curves.setdefault(key, []).append(rel)
            rows.append(row)
        summary = []
        for key, d in per_signal.items():
            cells = d["cells"]
            avg = [c["average"] for c in cells if c["average"] is not None]
            base = [c["baseline_average"] for c in cells if c["baseline_average"] is not None]
            chg = [c["change_vs_baseline"] for c in cells if c.get("change_vs_baseline") is not None]
            mx = [c["maximum"] for c in cells if c["maximum"] is not None]
            lv = [c["last_value_before_event"] for c in cells if c["last_value_before_event"] is not None]
            summary.append({
                "signal": key, "unit": d["unit"], "events": len(cells),
                "mean_of_window_averages": _round(np.mean(avg)) if avg else None,
                "mean_of_baseline_averages": _round(np.mean(base)) if base else None,
                "mean_change_vs_baseline": _round(np.mean(chg)) if chg else None,
                "events_where_it_rose": int(sum(c > 0 for c in chg)),
                "events_where_it_fell": int(sum(c < 0 for c in chg)),
                "mean_of_window_maxima": _round(np.mean(mx)) if mx else None,
                "highest_window_maximum": _round(max(mx)) if mx else None,
                "mean_of_last_values_before_event": _round(np.mean(lv)) if lv else None,
            })
        result = {"window": f"{_td_text(tb)} before to {_td_text(ta)} after each event",
                  "baseline": f"the {_td_text(length)} just before each window",
                  "events": len(ts), "summary": summary}
        if note:
            result["note"] = note
        result["per_event"] = rows[-T.MAX_EVENTS:]
        if len(rows) > T.MAX_EVENTS:
            result["per_event_note"] = (f"only the last {T.MAX_EVENTS} of {len(rows)} events listed; the summary "
                                        "covers all of them")
        self.extra["per_event"] = rows

        with plt.rc_context(self._style()):
            fig, axes = plt.subplots(len(curves), 1, figsize=(8, 2.4 * len(curves) + 0.6), squeeze=False, sharex=True)
            for ax, (key, cs) in zip(axes[:, 0], curves.items()):
                for c in cs:
                    ax.plot(c.index, c.values, color="grey", lw=0.6, alpha=0.35)
                grid = np.arange(-(2 * length) / pd.Timedelta("1min"), ta / pd.Timedelta("1min") + 1,
                                 step / pd.Timedelta("1min"))
                aligned = pd.concat([c[~c.index.duplicated()].reindex(grid) for c in cs], axis=1)
                ax.plot(grid, aligned.mean(axis=1).values, lw=2, label=f"average of {len(cs)} events")
                ax.axvline(0, color="tab:red", lw=1, ls="--")
                ax.axvspan(-tb / pd.Timedelta("1min"), ta / pd.Timedelta("1min"), color="tab:orange", alpha=0.08)
                ax.set_ylabel(f"{key}\n[{per_signal[key]['unit']}]" if per_signal[key]["unit"] else key, fontsize=8)
                ax.grid(alpha=0.3)
                ax.legend(loc="upper left", fontsize=8)
            axes[-1, 0].set_xlabel("minutes from the event (0 = event time; shaded = window, before it = baseline)",
                                   fontsize=8)
            axes[0, 0].set_title(f"{len(ts)} events aligned on their time", fontsize=9)
            png = self._png(fig)
        return result, [png]

    # -- compare_periods -------------------------------------------------------------------
    def _periods(self, periods):
        out = []
        if isinstance(periods, dict):
            periods = [periods]
        for i, p in enumerate(periods or []):
            if isinstance(p, dict):
                a, b, label = p.get("start"), p.get("end"), p.get("label")
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                a, b, label = p[0], p[1], (p[2] if len(p) > 2 else None)
            elif isinstance(p, str) and " to " in p:
                a, b = [x.strip() for x in p.split(" to ", 1)]
                label = None
            else:
                raise ToolError(f"Period {i + 1} ({p!r}) needs a start and an end, e.g. "
                                "{'label': 'last week', 'start': '*-14d', 'end': '*-7d'}.")
            s, e = self._times(planner.shift_time(a), planner.shift_time(b) if b else None, "*-1d")
            out.append((label or f"{_fmt_time(s)} to {_fmt_time(e)}", s, e))
        if not 2 <= len(out) <= 8:
            raise ToolError(f"compare_periods needs 2 to 8 periods, {len(out)} given.")
        return out

    def compare_periods(self, signals, periods, running_only=False, unit=None):
        if isinstance(signals, str):
            signals = [signals]
        if not signals or len(signals) > 4:
            raise ToolError("Give 1 to 4 signals.")
        pers = self._periods(periods)
        table = []
        for text in signals:
            rows = []
            for label, s, e in pers:
                line = self._stats_line(text, s, e)
                self._convert(line, unit)
                used = self._running_only(line, s, e) if running_only else None
                v = line.series.dropna()
                row = {"period": label, "from": _fmt_time(s), "to": _fmt_time(e),
                       "average": _round(v.mean()) if len(v) else None,
                       "minimum": _round(v.min()) if len(v) else None,
                       "maximum": _round(v.max()) if len(v) else None,
                       "std_dev": _round(v.std()) if len(v) > 1 else None}
                if used:
                    row["running_only"] = used
                unit_txt = line.unit or ""
                if "/h" in unit_txt.replace(" ", "") and len(line.series) > 1:
                    hours = (e - s).total_seconds() / 3600
                    row["total_over_period"] = _round(v.mean() * hours * (len(v) / max(len(line.series), 1)), 1)
                rows.append(row)
            first = rows[0]["average"]
            for r in rows[1:]:
                if r["average"] is not None and first is not None:
                    r["change_vs_first"] = _round(r["average"] - first)
                    r["percent_change_vs_first"] = _round(100 * (r["average"] - first) / abs(first), 1) if first else None
            entry = {"signal": line.label, "unit": line.unit, "periods": rows}
            rated = [r for r in rows if r["average"] is not None]
            if len(rated) > 1:
                top, low = max(rated, key=lambda r: r["average"]), min(rated, key=lambda r: r["average"])
                entry["highest_average"] = f"{top['period']}: {top['average']} {line.unit or ''}".strip()
                entry["lowest_average"] = f"{low['period']}: {low['average']} {line.unit or ''}".strip()
                if low["average"]:
                    entry["highest_over_lowest"] = (f"{_round(top['average'] - low['average'])} {line.unit or ''} = "
                                                    f"{_round(100 * (top['average'] - low['average']) / abs(low['average']), 1)}%")
            table.append(entry)
        result = {"compared": [p[0] for p in pers], "signals": table,
                  "how_to_answer": "changes are against the first period; best against worst is highest_over_lowest"}

        with plt.rc_context(self._style()):
            fig, axes = plt.subplots(1, len(table), figsize=(max(4.5, 3.6 * len(table)), 3.4), squeeze=False)
            for ax, sig in zip(axes[0], table):
                labels = [r["period"] for r in sig["periods"]]
                av = np.array([np.nan if r["average"] is None else r["average"] for r in sig["periods"]])
                lo = np.array([np.nan if r["minimum"] is None else r["minimum"] for r in sig["periods"]])
                hi = np.array([np.nan if r["maximum"] is None else r["maximum"] for r in sig["periods"]])
                x = np.arange(len(labels))
                ax.bar(x, av, width=0.6, alpha=0.85)
                ax.errorbar(x, av, yerr=[av - lo, hi - av], fmt="none", ecolor="grey", capsize=4, lw=1)
                ax.set_xticks(x, [l if len(l) < 18 else l[:16] + "…" for l in labels], fontsize=7, rotation=15)
                ax.set_title(f"{sig['signal']} average (bars: min to max)", fontsize=8)
                ax.set_ylabel(sig["unit"] or "value", fontsize=8)
                ax.grid(alpha=0.3, axis="y")
            png = self._png(fig)
        return result, [png]

    # -- distribution ----------------------------------------------------------------------
    def distribution(self, signal, start=None, end=None, running_only=False, bins=30, unit=None):
        s, e = self._times(start, end, "*-30d")
        line = self._stats_line(signal, s, e)
        self._convert(line, unit)
        used = self._running_only(line, s, e) if running_only else None
        v = line.series.dropna()
        if len(v) < 10:
            raise ToolError(f"Too little valid data for {line.label} in this period ({len(v)} points).")
        qs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        pct = {f"P{q}": _round(np.percentile(v, q)) for q in qs}
        result = {"signal": line.label, "unit": line.unit, "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "points": len(v), "average": _round(v.mean()), "std_dev": _round(v.std()),
                  "minimum": _round(v.min()), "maximum": _round(v.max()), "percentiles": pct,
                  "middle_90_percent": f"{pct['P5']} to {pct['P95']} {line.unit}",
                  "skew": _round(float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 or 1)), 2)}
        if used:
            result["running_only"] = used
        a = line.attribute
        if a is not None and a.normal_range and not a.states:
            lo, hi = a.normal_range
            result["normal_range"] = [lo, hi]
            result["percent_within_normal_range"] = _round(100 * ((v >= lo) & (v <= hi)).mean(), 1)
        bins = int(min(max(int(bins or 30), 5), 100))
        counts, edges = np.histogram(v, bins=bins)
        top = int(np.argmax(counts))
        result["most_common_band"] = f"{_round(edges[top])} to {_round(edges[top + 1])} {line.unit} " \
                                     f"({_round(100 * counts[top] / len(v), 1)}% of the time)"
        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.hist(v.values, bins=edges, alpha=0.85)
            if a is not None and a.normal_range and not a.states:
                ax.axvspan(*a.normal_range, color="tab:green", alpha=0.08, label="normal range")
            for q, ls in (("P5", ":"), ("P50", "-"), ("P95", ":")):
                ax.axvline(pct[q], color="tab:red", ls=ls, lw=1, label=f"{q} {pct[q]}")
            ax.set_xlabel(f"{line.label} [{line.unit}]" if line.unit else line.label, fontsize=8)
            ax.set_ylabel("minutes" if (len(line.series) > 1 and line.series.index[1] - line.series.index[0]
                                        == pd.Timedelta("1min")) else "points", fontsize=8)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            ax.set_title(f"Distribution {_fmt_time(s)} to {_fmt_time(e)}", fontsize=9)
            png = self._png(fig)
        return result, [png]

    # -- change_points ---------------------------------------------------------------------
    def change_points(self, signal, start=None, end=None, max_changes=4, running_only=False):
        s, e = self._times(start, end, "*-30d")
        step = pd.Timedelta(T._pick_interval(s, e, 1500))
        line = self._line(signal, s, e, step)
        used = self._running_only(line, s, e) if running_only else None
        ser = line.series.dropna()
        if len(ser) < 30:
            raise ToolError(f"Too little valid data for {line.label} in this period to look for changes.")
        k = int(min(max(int(max_changes or 4), 1), 8))
        splits = binary_segmentation(ser.values, max_changes=k)
        bounds = [0, *splits, len(ser)]
        segs, changes = [], []
        for i in range(len(bounds) - 1):
            part = ser.iloc[bounds[i]:bounds[i + 1]]
            segs.append({"from": _fmt_time(part.index[0]),
                         "to": _fmt_time(ser.index[bounds[i + 1]] if bounds[i + 1] < len(ser) else e),
                         "average": _round(part.mean()), "std_dev": _round(part.std())})
        for i in range(1, len(segs)):
            a, b = segs[i - 1]["average"], segs[i]["average"]
            changes.append({"time": segs[i]["from"], "before": a, "after": b, "step": _round(b - a),
                            "percent": _round(100 * (b - a) / abs(a), 1) if a else None})
        result = {"signal": line.label, "unit": line.unit, "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "data_step": _td_text(step), "changes_found": len(changes), "changes": changes, "segments": segs,
                  "method": "binary segmentation of the averages; a change is kept only if it is much larger "
                            "than the normal noise"}
        if not changes:
            result["note"] = "no clear level shift in this period"
        if used:
            result["running_only"] = used
        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(ser.index, ser.values, lw=0.8, alpha=0.7, label=f"{line.label} ({_td_text(step)})")
            for i in range(len(bounds) - 1):
                part = ser.iloc[bounds[i]:bounds[i + 1]]
                ax.hlines(part.mean(), part.index[0], part.index[-1], colors="tab:red", lw=2)
            for c in changes:
                ax.axvline(pd.Timestamp(c["time"]).tz_localize(s.tz), color="tab:red", ls=":", lw=1)
            ax.set_ylabel(line.unit or "value")
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)
            ax.set_title(f"{len(changes)} level change(s)", fontsize=9)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            png = self._png(fig)
        return result, [png]

    # -- rank_signals ----------------------------------------------------------------------
    RANK_STATS = ("average", "maximum", "minimum", "median", "std_dev", "range", "last", "total",
                  "minutes_above_normal", "percent_time_above_normal")

    def rank_signals(self, signals, start=None, end=None, statistic="average", running_only=False,
                     lowest_first=False):
        if isinstance(signals, str):
            signals = [signals]
        if not signals or len(signals) < 2:
            raise ToolError("Give at least 2 signals to rank.")
        if len(signals) > 12:
            raise ToolError("At most 12 signals in one ranking.")
        stat = str(statistic or "average").lower().replace(" ", "_")
        stat = {"mean": "average", "avg": "average", "max": "maximum", "min": "minimum", "std": "std_dev",
                "sum": "total", "peak": "maximum"}.get(stat, stat)
        if stat not in self.RANK_STATS:
            raise ToolError(f"statistic must be one of {list(self.RANK_STATS)}.")
        s, e = self._times(start, end, "*-1d")
        rows, units = [], set()
        for text in signals:
            line = self._stats_line(text, s, e)
            used = self._running_only(line, s, e) if running_only else None
            v = line.series.dropna()
            if v.empty:
                rows.append({"signal": line.label, "value": None, "note": "no good data"})
                continue
            a = line.attribute
            if stat in ("minutes_above_normal", "percent_time_above_normal"):
                if a is None or not a.normal_range:
                    raise ToolError(f"{line.label} has no normal range, so {stat} cannot be ranked.")
                hit = v > a.normal_range[1]
                val = hit.sum() * self._step_minutes(v) if stat.startswith("minutes") else 100 * hit.mean()
            elif stat == "total":
                if "/h" not in (line.unit or "").replace(" ", ""):
                    raise ToolError(f"total needs a rate per hour; {line.label} is in {line.unit}.")
                val = v.mean() * (e - s).total_seconds() / 3600
            else:
                val = {"average": v.mean(), "maximum": v.max(), "minimum": v.min(), "median": v.median(),
                       "std_dev": v.std(), "range": v.max() - v.min(), "last": v.iloc[-1]}[stat]
            units.add(line.unit)
            row = {"signal": line.label, "value": _round(val), "unit": line.unit}
            if used:
                row["running_only"] = used
            rows.append(row)
        ranked = sorted([r for r in rows if r["value"] is not None], key=lambda r: r["value"],
                        reverse=not lowest_first)
        for i, r in enumerate(ranked):
            r["rank"] = i + 1
        result = {"statistic": stat, "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
                  "order": "lowest first" if lowest_first else "highest first", "ranking": ranked}
        missing = [r for r in rows if r["value"] is None]
        if missing:
            result["no_data"] = [r["signal"] for r in missing]
        if len(units) > 1 and stat not in ("minutes_above_normal", "percent_time_above_normal"):
            result["warning"] = f"the signals have different units {sorted(u or '-' for u in units)}, so the ranking " \
                                "compares unlike things"
        with plt.rc_context(self._style()):
            fig, ax = plt.subplots(figsize=(8, 0.4 * len(ranked) + 1.2))
            ax.barh([r["signal"] for r in ranked][::-1], [r["value"] for r in ranked][::-1], alpha=0.85)
            ax.set_xlabel(f"{stat} ({', '.join(u or '-' for u in units)})", fontsize=8)
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(alpha=0.3, axis="x")
            ax.set_title(f"{stat}, {_fmt_time(s)} to {_fmt_time(e)}", fontsize=9)
            png = self._png(fig)
        return result, [png]

    # -- compute -----------------------------------------------------------------------------
    # -- asset_health ----------------------------------------------------------------------
    HEALTH = {
        "min_episode_minutes": 10,     # shorter trips outside the normal range are ignored
        "outside_share": 0.05,         # outside the normal range for more than 5% of running time ...
        "outside_vs_baseline": 2.0,    # ... and at least 2x as often as in the baseline: abnormal
        "frozen_minutes": 60,          # a value that does not change for this long while running
        "settle_minutes": 30,          # readings this soon after a restart are warm-up, not abnormal
        "bad_data_percent": 2.0,       # more than this % of missing / bad values
        "shift_of_span": 0.30,         # average moved by 30% of the normal span from the baseline ...
        "shift_sigmas": 3.0,           # ... and by 3x the day-to-day spread of the baseline
    }

    def _running_series(self, asset, s, e, step):
        """True where the asset was running (same rule as find_stops), on a step grid."""
        attr = asset.primary()
        if attr is None:
            return None
        ser = self.src.interpolated_values(attr.tag, s, e, step)
        if attr.states:
            return ser.fillna(1) > 0
        low = attr.normal_range[0] if attr.normal_range else ser.quantile(0.5)
        return ser.fillna(low) > 0.2 * low

    @staticmethod
    def _longest_run(mask):
        """Longest stretch of True in a boolean series: (length in samples, start time, end time)."""
        if not mask.any():
            return 0, None, None
        ids = (mask != mask.shift()).cumsum()
        best = max((g for _, g in mask[mask].groupby(ids[mask])), key=len)
        return len(best), best.index[0], best.index[-1]

    def asset_health(self, asset, start=None, end=None, baseline="7d"):
        """Health check of one asset over a period: stops and trips, each attribute against its normal range
        and trip limit, missing data, frozen values, and the shift of its average from the baseline (the same
        length of time just before, default 7 days). Every finding has a severity: high, medium or low."""
        a = self._asset(asset)
        s, e = self._times(start, end, "*-24h")
        base_len = self._window(baseline or "7d", "baseline")
        bs = max(s - base_len, getattr(self.src, "data_start", None) or s - base_len)
        step = max(pd.Timedelta("1min"), ((e - s) / 4000).ceil("1min"))
        mins = step / pd.Timedelta("1min")
        H = self.HEALTH
        findings, checked = [], []

        def add(severity, kind, text, **numbers):
            findings.append({"severity": severity, "kind": kind, "what": text, **numbers})

        # stops and trips of the asset itself
        stops = {"count": 0}
        if a.primary() is not None:
            stops, _ = self.find_stops(a.name, start=_fmt_time(s), end=_fmt_time(e))
            evs = self.extra.get("events", stops.get("events", []))
            own = [ev for ev in evs if not ev.get("whole_circuit_down")]
            for ev in evs:
                tripped = "tripped" in str(ev.get("cause", ""))
                still = ev.get("restarted_at") == "still stopped"
                with_plant = ev.get("whole_circuit_down")
                if with_plant and not tripped:
                    continue                     # plant-wide stops are reported once, by the plant check
                if not (tripped or still) and len(own) > 3:
                    continue                     # plant-wide stops are reported once; many short ones below
                sev = "high" if (tripped or still) else "medium"
                why = ("TRIPPED: " + ev["cause"]) if tripped else "stopped on its own"
                add(sev, "trip" if tripped else "stop",
                    f"{a.name} {why}, at {ev['stopped_at']} for {ev['duration']}"
                    + (" and is STILL STOPPED" if still else f", restarted {ev['restarted_at']}"),
                    at=ev["stopped_at"], until=ev["restarted_at"] if not still else _fmt_time(e),
                    peak_before_stop=ev.get("peak_before_stop"))
            if len(own) > 3:
                add("medium", "repeated stops", f"{a.name} stopped {len(own)} times on its own (first "
                    f"{own[0]['stopped_at']}, last {own[-1]['stopped_at']}): stop-start or a signal that keeps "
                    "dropping to zero", count=len(own), at=own[0]["stopped_at"], until=own[-1]["stopped_at"])
        settle = max(1, int(pd.Timedelta(H["settle_minutes"], "min") / step))
        settled = lambda r: None if r is None else (r.astype(float).rolling(settle, min_periods=1).min() > 0)
        run_now = settled(self._running_series(a, s, e, step))
        run_base = settled(self._running_series(a, bs, s, step)) if bs < s else None
        running_minutes = int(run_now.sum() * mins) if run_now is not None else int((e - s) / pd.Timedelta("1min"))

        for attr in a.attributes:
            label = f"{a.name} {attr.name}"
            ser = self.src.interpolated_values(attr.tag, s, e, step)
            if ser.empty:
                continue
            row = {"signal": label, "unit": attr.unit}
            bad = 100 * ser.isna().mean()
            row["percent_bad_data"] = _round(bad, 1)
            if bad > H["bad_data_percent"]:
                gap, g0, g1 = self._longest_run(ser.isna())
                add("medium", "bad data", f"{label}: {_round(bad, 1)}% of the values are missing or bad "
                    f"(longest gap {_duration(gap * step)} from {_fmt_time(g0)})", percent_bad=_round(bad, 1),
                    at=_fmt_time(g0), until=_fmt_time(g1))
            if attr.states:
                row["percent_time_in_state"] = {str(n): _round(100 * (ser == int(k)).mean(), 1)
                                                for k, n in attr.states.items()}
                checked.append(row)
                continue
            on = run_now.reindex(ser.index).fillna(True).astype(bool) if run_now is not None else \
                pd.Series(True, index=ser.index)
            live = ser[on].dropna()
            if live.empty:
                row["note"] = "not running in this period"
                checked.append(row)
                continue
            row.update({"average_running": _round(live.mean()), "minimum_running": _round(live.min()),
                        "maximum": _round(ser.max())})
            # trip limit (all data: the climb before a trip is what matters)
            if attr.trip_high is not None:
                above = int((ser > attr.trip_high).sum() * mins)
                row["trip_limit"] = attr.trip_high
                if above:
                    add("high", "above trip limit", f"{label} was above its trip limit {attr.trip_high} {attr.unit} "
                        f"for {above} min (peak {_round(ser.max(), 1)} {attr.unit} at {_fmt_time(ser.idxmax())})",
                        minutes=above, peak=_round(ser.max(), 1), limit=attr.trip_high, at=_fmt_time(ser.idxmax()))
                elif ser.max() > attr.trip_high - 0.1 * abs(attr.trip_high):
                    add("medium", "near trip limit", f"{label} came within 10% of its trip limit: peak "
                        f"{_round(ser.max(), 1)} {attr.unit} (limit {attr.trip_high}) at {_fmt_time(ser.idxmax())}",
                        peak=_round(ser.max(), 1), limit=attr.trip_high, at=_fmt_time(ser.idxmax()))
            base = None
            if run_base is not None:
                bser = self.src.interpolated_values(attr.tag, bs, s, step)
                bon = run_base.reindex(bser.index).fillna(True).astype(bool)
                base = bser[bon].dropna()
            # normal range, while running, compared with how often it happened in the baseline
            if attr.normal_range:
                lo, hi = attr.normal_range
                span = (hi - lo) or 1.0
                row["normal_range"] = [lo, hi]
                for side, mask, b_mask in (
                        ("above", live > hi, (base > hi) if base is not None and len(base) else None),
                        ("below", live < lo, (base < lo) if base is not None and len(base) else None)):
                    ids = (mask != mask.shift()).cumsum()
                    eps = [g for _, g in mask[mask].groupby(ids[mask]) if len(g) * mins >= H["min_episode_minutes"]]
                    minutes = int(sum(len(g) for g in eps) * mins)
                    row[f"minutes_{side}_normal"] = minutes
                    if not minutes:
                        continue
                    share = minutes / max(running_minutes, 1)
                    b_share = float(b_mask.mean()) if b_mask is not None else None
                    worst = live.max() if side == "above" else live.min()
                    by = (worst - hi) if side == "above" else (lo - worst)
                    usual = (b_share is not None and share < H["outside_vs_baseline"] * b_share)
                    big = share > H["outside_share"] or by > 0.5 * span
                    sev = "medium" if big and not usual else "low"
                    longest = max(eps, key=len)
                    text = (f"{label} was {side} its normal range {lo}-{hi} {attr.unit} for {minutes} min while "
                            f"running ({_round(100 * share, 1)}% of running time), worst {_round(worst, 1)} "
                            f"{attr.unit}; longest stretch {_duration(len(longest) * step)} from "
                            f"{_fmt_time(longest.index[0])}")
                    if b_share is not None:
                        text += (f". In the baseline it was {side} normal {_round(100 * b_share, 1)}% of the time"
                                 + (", so this is usual for it" if usual else ""))
                    add(sev, f"{side} normal range", text, minutes=minutes, worst=_round(worst, 1),
                        percent_of_running=_round(100 * share, 1), at=_fmt_time(longest.index[0]),
                        until=_fmt_time(longest.index[-1]),
                        baseline_percent=_round(100 * b_share, 1) if b_share is not None else None)
            # frozen value while running
            same = live.diff().abs().fillna(1) == 0
            n, f0, f1 = self._longest_run(same)
            if n * mins >= H["frozen_minutes"]:
                add("medium", "frozen value", f"{label} did not change for {_duration(n * step)} while the equipment "
                    f"ran ({_fmt_time(f0)} to {_fmt_time(f1)}, stuck at {_round(live[f0], 3)} {attr.unit}): "
                    "a frozen sensor or a stale PI tag?", minutes=int(n * mins), value=_round(live[f0], 3),
                    at=_fmt_time(f0), until=_fmt_time(f1))
            # shift of the average from the baseline
            if base is not None and len(base) > 60 and len(live) > 30:
                daily = base.resample("1D").mean().dropna()
                spread = float(daily.std()) if len(daily) > 2 else float("nan")
                shift = live.mean() - base.mean()
                span = (attr.normal_range[1] - attr.normal_range[0]) if attr.normal_range else abs(base.mean()) or 1
                row["baseline_average"] = _round(base.mean())
                row["change_from_baseline"] = _round(shift)
                if abs(shift) > H["shift_of_span"] * span and not (spread == spread and
                                                                     abs(shift) < H["shift_sigmas"] * spread):
                    add("medium", "shift from baseline",
                        f"{label} averaged {_round(live.mean(), 2)} {attr.unit} while running, "
                        f"{'up' if shift > 0 else 'down'} {_round(abs(shift), 2)} from its baseline "
                        f"{_round(base.mean(), 2)} {attr.unit} ({_round(100 * abs(shift) / span)}% of the normal "
                        "span)", average=_round(live.mean(), 2), baseline_average=_round(base.mean(), 2),
                        change=_round(shift, 2))
            checked.append(row)

        order = {"high": 0, "medium": 1, "low": 2}
        findings.sort(key=lambda f: order[f["severity"]])
        status = ("ABNORMAL" if any(f["severity"] == "high" for f in findings) else
                  "WATCH" if any(f["severity"] == "medium" for f in findings) else "normal")
        out = {"asset": a.name, "period": f"{_fmt_time(s)} to {_fmt_time(e)}",
               "baseline": f"{_fmt_time(bs)} to {_fmt_time(s)}" if bs < s else "none (no history before)",
               "status": status, "running_minutes": running_minutes,
               "stops": stops.get("count", 0), "findings": findings, "signals_checked": checked}
        if not findings:
            out["summary"] = "no stops, nothing outside its limits, no bad or frozen data, no shift from baseline"
        self.extra = {"findings": findings}
        return out, []

    # -- what_changed -----------------------------------------------------------------------
    def what_changed(self, start, end=None, baseline=None):
        """Everything that behaved differently in one period than just before it: each signal of the circuit
        against its own baseline, stops and trips, frozen and missing values, and what the material links say
        about it (a unit that lost its feed, more recycle, a changed split). The block for "why" questions."""
        s, e = self._times(start, end, "*-24h")
        length = e - s
        if length < pd.Timedelta("10min"):
            raise ToolError("The period is too short to compare. Use at least 10 minutes around the moment.")
        base_len = self._window(baseline, "baseline") if baseline else min(max(length, pd.Timedelta("24h")),
                                                                           pd.Timedelta("30d"))
        first = getattr(self.src, "data_start", None)
        bs = max(s - base_len, first) if first is not None else s - base_len
        if bs >= s:
            raise ToolError("There is no history before this period to compare it with.")
        step = max(pd.Timedelta("1min"), (length / 3000).ceil("1min"))
        bstep = max(step, ((s - bs) / 3000).ceil("1min"))
        rows, quiet, events, sensor, states, by_asset = [], [], [], [], [], {}

        for a in self.plant.assets:
            if not a.attributes:
                continue
            prim = a.primary()
            if prim is not None and (prim.states or prim.normal_range):
                try:
                    res, _ = self.find_stops(a.name, start=_fmt_time(s), end=_fmt_time(e))
                    for ev in self.extra.get("events", res.get("events", [])):
                        events.append({"asset": a.name, "stopped_at": ev["stopped_at"]
                                       + (" or earlier (already down when the period began)"
                                          if ev["stopped_at"] == _fmt_time(s) else ""), "duration": ev["duration"],
                                       "restarted_at": ("after the end of this period"
                                                        if ev["restarted_at"] == "still stopped" and e < self.src.now()
                                                        else ev["restarted_at"]), "cause": ev.get("cause"),
                                       "peak_before_stop": ev.get("peak_before_stop"),
                                       "whole_plant": bool(ev.get("whole_circuit_down"))})
                except ToolError:
                    pass
            run_b = self._running_series(a, bs, s, bstep)
            run_n = self._running_series(a, s, e, step)
            for x in a.attributes:
                now_ = self.src.interpolated_values(x.tag, s, e, step)
                before = self.src.interpolated_values(x.tag, bs, s, bstep)
                label = f"{a.name} {x.name}"
                bad = 100 * now_.isna().mean() if len(now_) else 100.0
                if bad > self.HEALTH["bad_data_percent"]:
                    sensor.append(f"{label}: {_round(bad, 1)}% of its values are missing or bad in this period "
                                  "(a data or sensor problem, not a process change)")
                if x.states:
                    def share(ser):
                        return {str(n): _round(100 * (ser == int(k)).mean(), 1) for k, n in x.states.items()}
                    was, is_ = share(before.dropna()), share(now_.dropna())
                    states.append({"signal": label, "percent_of_time_before": was, "percent_of_time_in_period": is_})
                    by_asset.setdefault(a.id, {})["state"] = (label, is_, was)
                    continue
                live = now_[run_n.reindex(now_.index).fillna(True).astype(bool)] if run_n is not None else now_
                base = before[run_b.reindex(before.index).fillna(True).astype(bool)] if run_b is not None else before
                live, base = live.dropna(), base.dropna()
                if len(live) >= 5:
                    n, f0, f1 = self._longest_run(live.diff().abs().fillna(1) == 0)
                    if n * step >= min(pd.Timedelta(self.HEALTH["frozen_minutes"], "min"), max(length / 2, 10 * step)):
                        sensor.append(f"{label} was FROZEN at {_round(live[f0], 3)} {x.unit} for {_duration(n * step)} "
                                      f"({_fmt_time(f0)} to {_fmt_time(f1)}) while the equipment ran: a stuck sensor "
                                      "or stale tag, so its values there are not real")
                if len(live) < 3 or len(base) < 10:
                    continue
                span = (x.normal_range[1] - x.normal_range[0]) if x.normal_range else 4 * float(base.std() or 0)
                span = span or abs(float(base.mean())) or 1.0
                noise = float(base.resample("1h").mean().dropna().std() or 0)
                noise = noise if noise == noise else 0.0
                change = float(live.mean() - base.mean())
                row = {"signal": label, "unit": x.unit, "before": _round(base.mean()), "in_period": _round(live.mean()),
                       "change": _round(change)}
                if base.mean():
                    row["percent"] = _round(100 * change / abs(base.mean()), 1)
                size = change
                if length >= pd.Timedelta("3d"):       # a slow drift: what the period ended with counts too
                    tail = live[live.index >= e - length / 10]
                    if len(tail) >= 5:
                        row["at_end_of_period"] = _round(tail.mean())
                        drift = float(tail.mean() - base.mean())
                        size = drift if abs(drift) > abs(size) else size
                score = size / span
                by_asset.setdefault(a.id, {})[x.name] = (label, score, row)
                if x is prim:
                    by_asset[a.id]["_primary"] = (label, score, row)
                if abs(score) >= 0.12 and abs(size) > 1.2 * noise:
                    row["direction"] = "up" if size > 0 else "down"
                    rows.append((abs(score), row, x.tag))
                else:
                    quiet.append(label)
        rows.sort(key=lambda r: -r[0])
        findings = self._flow_findings(by_asset, events, s, e)
        period, ref = f"{_fmt_time(s)} to {_fmt_time(e)}", f"{_fmt_time(bs)} to {_fmt_time(s)}"
        trips = [ev for ev in events if "tripped" in str(ev.get("cause", ""))]
        whole = [ev for ev in events if ev["whole_plant"]]
        result = {"period": period, "compared_with": ref + " (just before)"}
        if findings:
            result["what_it_points_to"] = findings
        if sensor:
            result["sensor_problems"] = sensor[:8]
        plain = []
        for who in dict.fromkeys(ev["asset"] for ev in events):
            own = [ev for ev in events if ev["asset"] == who and ev not in trips]
            plain += own if len(own) <= 3 else [{"asset": who, "stops": len(own), "first": own[0]["stopped_at"],
                                                 "last": own[-1]["stopped_at"],
                                                 "note": "stop-start, or a signal that keeps dropping to about zero"}]
        result["stops_and_trips"] = (trips + plain)[:12] or "none"
        if whole and len({ev["asset"] for ev in whole}) > 1:
            result.setdefault("what_it_points_to", []).insert(
                0, f"The WHOLE PLANT stopped at {min(ev['stopped_at'] for ev in whole)}: every asset went down "
                   "together, so no single unit's reading explains it")
        result["changed_most"] = [r[1] for r in rows[:12]] or "no signal moved clearly away from its level before"
        if states:
            result["states"] = states[:12]
        result["no_clear_change"] = quiet[:30]
        result["how_to_answer"] = (
            "Changes are averages while running, against the period just before. Say which way each signal moved, as "
            "listed. Name the cause that what_it_points_to, stops_and_trips or sensor_problems shows; if they show "
            "none, describe what moved together and say the data does not prove the cause.")
        self.extra = {"events": events}
        return result, ([self._changes_chart(rows[:4], bs, s, e)] if rows else [])

    def _flow_findings(self, by_asset, events, s, e):
        """What the changes mean along the material links. Uses only the links of the plant model."""
        name = {a.id: a.name for a in self.plant.assets}
        kind = {a.id: a.type for a in self.plant.assets}
        links = self.plant.links
        prim = {k: v["_primary"] for k, v in by_asset.items() if "_primary" in v}
        stopped = {ev["asset"] for ev in events}
        feeders, outs = {}, {}
        for l in links:
            if not l.get("recycle"):
                feeders.setdefault(l["to"], []).append(l["from"])
                outs.setdefault(l["from"], []).append(l)
        out = []
        for ev in events:
            if "tripped" in str(ev.get("cause", "")):
                out.append(f"{ev['asset']} TRIPPED at {ev['stopped_at']} ({ev['cause']}), down {ev['duration']}")
        # a unit that kept running but lost its load while a parallel unit of the same kind took more
        for aid, (label, score, row) in prim.items():
            if score > -0.5 or name[aid] in stopped:
                continue
            mates = [b for b in prim if b != aid and kind[b] == kind[aid] and prim[b][1] > 0.3]
            for f in feeders.get(aid, []):
                st = by_asset.get(f, {}).get("state")
                where = f" {name[f]} feeds it"
                if st:
                    where += (f" and its signal ({st[0]}) read {', '.join(f'{k} {v}%' for k, v in st[1].items() if v)} "
                              "of the time")
                    where += (", the same as before, so it may show open while it is really closed or blocked"
                              if st[1] == st[2] else ", which changed")
                out.append(f"{name[aid]} kept running but without its usual load: {label} fell from {row['before']} to "
                           f"{row['in_period']} {row['unit']}"
                           + (f", while {prim[mates[0]][0]} rose from {prim[mates[0]][2]['before']} to "
                              f"{prim[mates[0]][2]['in_period']} {prim[mates[0]][2]['unit']}: the feed went to "
                              f"{name[mates[0]]} instead" if mates else "")
                           + f". So {name[aid]} was not being fed.{where}: check {name[f]}")
        # the split at one unit changed: one product stream up, the other down
        for aid, ls in outs.items():
            ups = [l for l in ls if l["to"] in prim and prim[l["to"]][1] > 0.15]
            downs = [l for l in ls if l["to"] in prim and prim[l["to"]][1] < -0.15]
            if ups and downs and kind[ups[0]["to"]] == kind[downs[0]["to"]] and not feeders.get(ups[0]["to"], [None])[1:]:
                u, d = prim[ups[0]["to"]], prim[downs[0]["to"]]
                if "state" in by_asset.get(aid, {}) or u[2]["unit"] != d[2]["unit"]:
                    continue
                out.append(f"The split at {name[aid]} changed: {d[0]} fell from {d[2]['before']} to {d[2]['in_period']} "
                           f"{d[2]['unit']} while {u[0]} rose from {u[2]['before']} to {u[2]['in_period']} {u[2]['unit']}. "
                           f"Material that should go to {downs[0].get('stream') or name[downs[0]['to']]} went to "
                           f"{ups[0].get('stream') or name[ups[0]['to']]}: check {name[aid]} for damage (for a screen, a "
                           "torn or holed deck)")
        # more recycle: the recycle's source and its destination both up, the final streams flat
        for l in links:
            if not l.get("recycle") or l["from"] not in prim or l["to"] not in prim:
                continue
            a, b = prim[l["from"]], prim[l["to"]]
            finals = [prim[o["to"]] for o in outs.get(l["from"], []) if o["to"] in prim]
            if a[1] > 0.12 and b[1] > 0.12 and finals and all(f[1] < 0.15 for f in finals):
                mids = feeders.get(l["from"], [])
                out.append(f"More {l.get('stream') or 'material'} is being recycled from {name[l['from']]} to "
                           f"{name[l['to']]}: {a[0]} and {b[0]} both rose while what leaves "
                           f"({', '.join(f[0] for f in finals)}) did not. The circuit carries more load for the same "
                           f"product, so {' or '.join(name[m] for m in mids) or 'the unit before it'} is making less "
                           "good product per pass (for compactors, worn or slipping rolls). These signals do not show "
                           "which one")
        return out[:8]

    def _changes_chart(self, rows, bs, s, e):
        with plt.rc_context(self._style()):
            fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.5 * len(rows) + 0.6), sharex=True, squeeze=False)
            t0 = max(bs, s - 2 * (e - s))
            step = max(pd.Timedelta("1min"), ((e - t0) / 1500).ceil("1min"))
            for ax, (_, row, tag) in zip(axes[:, 0], rows):
                ser = self.src.interpolated_values(tag, t0, e, step)
                ax.plot(ser.index, ser.values, lw=0.9)
                ax.axvspan(s, e, alpha=0.12, color="tab:orange", lw=0)
                ax.axhline(row["before"], color="tab:red", ls="--", lw=0.9)
                ax.set_title(f"{row['signal']} [{row['unit']}]: {row['before']} before, {row['in_period']} in the period",
                             fontsize=8, loc="left")
                ax.grid(alpha=0.3)
            axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
            return self._png(fig)

    def compute(self, expression, label=None, unit=None, _values=None, _shown=None):
        try:
            value = planner.calculate(expression, _values or {})
        except planner.PlanError as exc:
            raise ToolError(str(exc))
        out = {"label": label or "result", "expression": _shown or expression, "value": _sig(value, 6)}
        if _values:
            out["with_values"] = _with_values(expression, _values)
        if unit:
            out["unit"] = unit
        return out, []


def _with_values(expression, values):
    text = str(expression)
    for name in sorted(values, key=len, reverse=True):
        v = values[name]
        shown = (f"[{', '.join(str(x) for x in v[:8])}{', ...' if len(v) > 8 else ''}]" if isinstance(v, list)
                 else str(v))
        text = text.replace(name, shown)
    return text


# --- schemas --------------------------------------------------------------------------------
TIME_HELP = T.TIME_HELP + " Or a reference to an earlier step's time, e.g. '$s1.last_event.stopped_at - 2h'."
SIGNAL_HELP = T.SIGNAL_HELP

ADVANCED_SCHEMAS = [
    {"type": "function", "function": {
        "name": "what_changed",
        "description": "The first block for any 'why', 'what caused', 'root cause' or 'what is wrong' question. Checks "
                       "EVERY signal of the circuit in one period against the period just before: what moved most, "
                       "stops and trips, frozen or missing data, valve or gate states, and what the material flow says "
                       "about the cause. One call covers all equipment.",
        "parameters": {"type": "object", "properties": {
            "start": {"type": "string", "description": "Start of the odd period (for one moment: 30 to 60 minutes "
                                                       "before it). " + TIME_HELP},
            "end": {"type": "string", "description": "End of the odd period. " + TIME_HELP},
            "baseline": {"type": "string", "description": "How long before the start to compare with, e.g. '24h', "
                                                          "'7d'. Leave empty for the default."},
        }, "required": ["start", "end"]}}},
    {"type": "function", "function": {
        "name": "find_excursions",
        "description": "Find every episode when a signal (or formula) was above or below a limit: start, end, "
                       "duration, peak. With no above/below it uses the normal range from the plant model; "
                       "limit='trip' uses the trip limit. Its events can feed event_window.",
        "parameters": {"type": "object", "properties": {
            "signal": {"type": "string", "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "above": {"type": "number", "description": "Episodes above this value."},
            "below": {"type": "number", "description": "Episodes below this value."},
            "limit": {"type": "string", "enum": ["normal", "trip"],
                      "description": "Use the plant model's limit instead of a number."},
            "min_minutes": {"type": "number", "description": "Ignore episodes shorter than this, default 1."},
            "running_only": {"type": "boolean", "description": "true = only while the equipment ran."},
        }, "required": ["signal", "start"]}}},
    {"type": "function", "function": {
        "name": "event_window",
        "description": "Look at signals around many event times at once: for each event the average, min, max "
                       "in a window before/after it, compared with the window just before (baseline), plus a "
                       "summary over all events and a chart of every event aligned on its time. Use for 'what "
                       "happened to X before each trip', 'does Y rise before the stops'. times can be '$s1.events'.",
        "parameters": {"type": "object", "properties": {
            "signals": {"type": "array", "items": {"type": "string"}, "description": "1 to 4 signals. " + SIGNAL_HELP},
            "times": {"type": "array", "items": {"type": "string"},
                      "description": "Event times, or a reference to an earlier step's events such as '$s1.events'."},
            "before": {"type": "string", "description": "Window before each event, e.g. '30min', '2h'. Default '1h'."},
            "after": {"type": "string", "description": "Window after each event, default '0min'."},
            "unit": {"type": "string", "description": T.UNIT_HELP},
        }, "required": ["signals", "times"]}}},
    {"type": "function", "function": {
        "name": "compare_periods",
        "description": "Compare the same signals over 2 to 8 periods (this week vs last week, before vs after a "
                       "change, each month): average, min, max, std dev per period and the change from the first "
                       "period, with a bar chart.",
        "parameters": {"type": "object", "properties": {
            "signals": {"type": "array", "items": {"type": "string"}, "description": "1 to 4 signals. " + SIGNAL_HELP},
            "periods": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},
                "required": ["start", "end"]},
                "description": "e.g. [{'label': 'last week', 'start': '*-14d', 'end': '*-7d'}, {'label': 'this week', "
                               "'start': '*-7d', 'end': '*'}]. " + TIME_HELP},
            "running_only": {"type": "boolean", "description": "true = only while the equipment ran."},
            "unit": {"type": "string", "description": T.UNIT_HELP},
        }, "required": ["signals", "periods"]}}},
    {"type": "function", "function": {
        "name": "distribution",
        "description": "Percentiles (P1 to P99), spread, the most common band and a histogram of one signal. "
                       "Use for 'typical range', 'distribution', 'percentile', 'how spread out'.",
        "parameters": {"type": "object", "properties": {
            "signal": {"type": "string", "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "running_only": {"type": "boolean", "description": "true = only while the equipment ran."},
            "bins": {"type": "integer", "description": "Histogram bars, default 30."},
            "unit": {"type": "string", "description": T.UNIT_HELP},
        }, "required": ["signal", "start"]}}},
    {"type": "function", "function": {
        "name": "change_points",
        "description": "Find when a signal's level shifted (step changes) and by how much, with the average of "
                       "each segment. Use for 'when did X change', 'did it step up', 'level shift'.",
        "parameters": {"type": "object", "properties": {
            "signal": {"type": "string", "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "max_changes": {"type": "integer", "description": "Most changes to report, default 4."},
            "running_only": {"type": "boolean", "description": "true = only while the equipment ran."},
        }, "required": ["signal", "start"]}}},
    {"type": "function", "function": {
        "name": "rank_signals",
        "description": "Rank 2 to 12 signals by one statistic over a period (which compactor drew the most amps, "
                       "which had the most time above normal), with a bar chart.",
        "parameters": {"type": "object", "properties": {
            "signals": {"type": "array", "items": {"type": "string"}, "description": SIGNAL_HELP},
            "start": {"type": "string", "description": "Start time. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "statistic": {"type": "string", "enum": list(ChainToolbox.RANK_STATS)},
            "running_only": {"type": "boolean"},
            "lowest_first": {"type": "boolean", "description": "true = rank from the lowest value."},
        }, "required": ["signals", "start"]}}},
    {"type": "function", "function": {
        "name": "compute",
        "description": "Exact arithmetic on numbers from earlier steps, so you never calculate in your head: "
                       "e.g. '($s2.average - $s1.average) / $s1.average * 100', 'mean($s1.events[*].minutes)', "
                       "'$s1.count / 30'. Functions: mean, sum, min, max, median, std, count, abs, round, sqrt, log.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic with $step.field references and numbers."},
            "label": {"type": "string", "description": "What the number is, e.g. 'percent change in average amps'."},
            "unit": {"type": "string", "description": "Unit of the result, if any."},
        }, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "asset_health",
        "description": "Health check of ONE asset over a period: its stops and trips, every signal against its "
                       "normal range and trip limit, missing data, frozen values, and the change from its own "
                       "baseline (the time just before). Returns findings with a severity. For 'is anything wrong "
                       "with compactor 2', 'check the screen'.",
        "parameters": {"type": "object", "properties": {
            "asset": {"type": "string", "description": "One asset, in the user's words."},
            "start": {"type": "string", "description": "Start time, default '*-24h'. " + TIME_HELP},
            "end": {"type": "string", "description": "End time, default '*'. " + TIME_HELP},
            "baseline": {"type": "string", "description": "How far back to compare with, default '7d'."},
        }, "required": ["asset"]}}},
]

PLAN_SCHEMA = {"type": "function", "function": {
    "name": "run_plan",
    "description": "Run several blocks in order in one go, where later steps use earlier results through "
                   "references like '$stops.events' or '$a.average'. Every step is checked before anything runs. "
                   "Use for questions that need 2 or more connected steps.",
    "parameters": {"type": "object", "properties": {
        "goal": {"type": "string", "description": "One sentence: what the plan answers."},
        "steps": {"type": "array", "description": "The steps in order.", "items": {
            "type": "object", "properties": {
                "id": {"type": "string", "description": "Short unique name, e.g. 'trips' or 's1'."},
                "block": {"type": "string", "description": "A block (tool) name, e.g. 'find_stops'."},
                "args": {"type": "object", "description": "The block's arguments; values may be references."}},
            "required": ["id", "block", "args"]}},
    }, "required": ["steps"]}}}

ALL_SCHEMAS = T.TOOL_SCHEMAS + ADVANCED_SCHEMAS
