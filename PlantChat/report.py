"""
Calculation report for one answer: which function blocks ran, the parameters the model gave them,
what each one returned and which numbers of the answer came from where, so an engineer can check
the calculation by hand.

    save(record, folder)   -> writes folder/<id>/report.pdf and record.json, returns the report's summary
    list_reports(folder)   -> summaries of the saved reports, newest first

The PDF is made with fpdf2 (pure Python, `pip install fpdf2`), so no LaTeX install is needed. Formulas
are written in LaTeX maths and drawn by matplotlib's mathtext, which also needs no TeX. Without fpdf2
the same report is written as one self-contained HTML file instead.

A record is the dict Agent.ask() returns, plus a few fields app.py adds:
    question, answer, model, plant, data_now, asked_at, seconds, charts (PNG bytes),
    trace: [{tool, arguments, used_arguments, resolved_arguments, ok, error, result, charts,
             round, id, inputs_from, plan}, ...]   (only tool and arguments are required)
    thinking: [{round, text}] or a string,   tokens, mode   (optional)
Unknown keys are kept in record.json and ignored by the layout, so the engine can add fields freely.
"""

import base64
import datetime as dt
import html
import inspect
import io
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

REPORT_FILES = ("report.pdf", "report.html")
MAX_TABLE_ROWS = 60

# What each block computes, as (LaTeX maths or None, plain sentence). Keyed by block name; a block
# without an entry gets a generic note, so new blocks never break the report.
METHODS = {
    "trend": [
        (None, "Each signal is read from the historian as interpolated values on a regular grid (the data step). "
               "A formula signal is evaluated point by point on that grid:"),
        (r"$z(t_i) = f\,(x_1(t_i),\ x_2(t_i),\ \ldots)$", None),
        (None, "Smoothing, if asked, is a trailing rolling average over the window w:"),
        (r"$\tilde{x}(t) = \mathrm{mean}\,\{\,x(\tau) : t - w < \tau \leq t\,\}$", None),
        (None, "The statistics of each line are computed as in the statistics block."),
    ],
    "statistics": [
        (None, "Over the n good values x_i on the data grid (step Δt):"),
        (r"$\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar{x})^2}$", None),
        (r"$\mathrm{time\ above}\ L = \Delta t \cdot \#\{\,i : x_i > L\,\} \qquad "
         r"\%\,\mathrm{above} = 100 \cdot \#\{\,i : x_i > L\,\}\ /\ n$", None),
        (None, "For a rate signal (unit per hour) the total is the average rate times the hours in the period:"),
        (r"$\mathrm{total} = \bar{x} \cdot N \Delta t$", None),
        (None, "% good data = good values / all grid points. With an interval, the same is done per interval."),
    ],
    "find_stops": [
        (None, "The asset's main signal is read at 1-minute steps. A minute counts as stopped when the value is "
               "below 20% of the bottom of its normal range (or 0 for an on/off state). Runs of stopped minutes "
               "of at least min_minutes are the stops. A stop is a trip when the peak in the 20 minutes before "
               "it was above the trip limit."),
    ],
    "current_status": [
        (None, "For each attribute: the last good value at the given time, and the average of the last hour "
               "of 1-minute values. Status compares the value with the normal range [lo, hi]."),
    ],
    "duty_history": [
        (None, "Decided by valves: a unit has the duty at time t when some path of material links from the source "
               "reaches it with every valve on the path open (recycle links are not followed, and a path stops at "
               "the first candidate it reaches). A valve is open when its position state is one of its open states, "
               "or its % open is above the open limit."),
        (r"$\mathrm{duty}_u(t) = \bigvee_{p \in P(\mathrm{src},u)}\ \bigwedge_{v \in p} \mathrm{open}_v(t)$", None),
        (None, "Decided by a selector tag: the unit is the one mapped to the tag's value at t. Spans are runs of the "
               "same holder on the data grid; share of time = grid points held / all grid points."),
    ],
    "correlate": [
        (None, "On the common data grid, with stopped periods removed (running_only):"),
        (r"$r = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum (x_i-\bar{x})^2 \sum (y_i-\bar{y})^2}}"
         r"\qquad R^2 = r^2$", None),
        (None, "Spearman r is the same formula on the ranks of x and y. The best-fit line is least squares:"),
        (r"$\hat{y} = a + b\,x, \qquad b = r\,\frac{s_y}{s_x}, \qquad a = \bar{y} - b\,\bar{x}$", None),
        (None, "Lag search: r is computed with x shifted by k data steps, k from -max_lag to +max_lag; the lag with "
               "the largest |r| is reported. A positive lag means changes in x show up later in y."),
        (r"$r(\tau) = \mathrm{corr}\,(\,x(t-\tau),\ y(t)\,)$", None),
    ],
    "regression": [
        (None, "Ordinary least squares on the common data grid (rows with a gap in any signal dropped):"),
        (r"$y = b_0 + b_1 x_1 + \cdots + b_k x_k, \qquad \hat{b} = (X^{T}X)^{-1} X^{T} y$", None),
        (r"$R^2 = 1 - \frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2} \qquad "
         r"\bar{R}^2 = 1 - (1-R^2)\,\frac{n-1}{n-k-1}$", None),
        (r"$\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum (y_i-\hat{y}_i)^2} \qquad "
         r"\mathrm{MAE} = \frac{1}{n}\sum |y_i-\hat{y}_i|$", None),
        (None, "Standard errors come from the diagonal of s²(XᵀX)⁻¹; p-values use the normal distribution. "
               "Standardized coefficient = b_j · s_xj / s_y."),
    ],
    "compare_fits": [
        (None, "Each curve is fitted to the same (x, y) points by least squares (non-linear curves iteratively) "
               "and the fits are ranked by RMSE, lowest first:"),
        (r"$\mathrm{linear}\ a+bx \quad \mathrm{quadratic}\ a+bx+cx^2 \quad \mathrm{cubic}\ a+bx+cx^2+dx^3$", None),
        (r"$\mathrm{log}\ a+b\ln x \quad \mathrm{exponential}\ a\,e^{bx} \quad \mathrm{power}\ a\,x^{b} \quad "
         r"\mathrm{reciprocal}\ a+b/x$", None),
        (r"$\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum (y_i-\hat{y}_i)^2}$", None),
    ],
    "find_excursions": [
        (None, "Every grid point where the signal is above the upper limit or below the lower limit (the normal "
               "range from the plant model unless above/below or limit='trip' is given) is flagged. Consecutive "
               "flagged points form one episode; episodes shorter than min_minutes are dropped. For each: start, "
               "end, duration and the peak (furthest value from the limit)."),
    ],
    "event_window": [
        (None, "For each event time t_e the signals are read from t_e - before to t_e + after (1-minute steps, "
               "5-minute for windows over 12 h), and their statistics in that window are listed per event and "
               "summarised over all events."),
    ],
    "compare_periods": [
        (None, "The statistics block applied to each signal in each period, side by side. Differences between "
               "periods are period minus the first period:"),
        (r"$\Delta = \bar{x}_{\,\mathrm{period}} - \bar{x}_{\,\mathrm{first}} \qquad "
         r"\Delta\% = 100\,\Delta\ /\ |\bar{x}_{\,\mathrm{first}}|$", None),
    ],
    "distribution": [
        (None, "Histogram of the valid values in equal-width bins, and percentiles P_q: the value below which "
               "q% of the values lie (linear interpolation between ordered values)."),
    ],
    "change_points": [
        (None, "Level shifts found by binary segmentation on a grid of at most ~1500 points: the series is split "
               "where it most reduces the squared error, and a split is kept only if the reduction beats a "
               "penalty set from the noise, so noise is not reported as a change:"),
        (r"$\mathrm{cost}(a,b) = \sum_{i=a}^{b-1} (x_i - \bar{x}_{a:b})^2 \qquad "
         r"\mathrm{keep\ split\ if}\ \ \mathrm{cost}(a,b) - \mathrm{cost}(a,k) - \mathrm{cost}(k,b) > 12\,\sigma^2 \ln n$",
         None),
        (None, "The mean of each segment and the size of each step between segments are reported."),
    ],
    "rank_signals": [
        (None, "The chosen statistic (as in the statistics block) is computed for each signal over the same "
               "period, and the signals are sorted by it."),
    ],
    "asset_health": [
        (None, "One asset over the period, compared with a baseline (the same asset over the days just before). "
               "Stops and trips are found as in find_stops. Readings are taken only while the asset runs, leaving "
               "out the first 30 minutes after a restart. For each signal:"),
        (None, "Outside the normal range [lo, hi]: episodes of at least 10 minutes. Medium if they cover over 5% "
               "of running time (or the worst value is over half the span outside) and happen at least twice as "
               "often as in the baseline, otherwise low. Trip limit L: any minute above L is high; a peak within "
               "10% of L is medium."),
        (r"$\Delta = \bar{x}_{\,\mathrm{period}} - \bar{x}_{\,\mathrm{baseline}} \qquad "
         r"\mathrm{flag\ if}\ |\Delta| > 0.3\,(hi-lo)\ \ \mathrm{and}\ \ |\Delta| > 3\,s_{\,\mathrm{daily\ means}}$", None),
        (None, "Frozen value: the longest run of unchanged values while running, flagged from 60 minutes. Bad "
               "data: the share of missing values, flagged above 2%. In a health scan, a finding that starts "
               "within 10 minutes before to 45 minutes after another asset's trip or stop, or a plant-wide stop, "
               "is marked as a knock-on effect of it."),
    ],
    "what_changed": [
        (None, "Every signal of the circuit in the period is compared with its own baseline just before it (the same "
               "length of time, at least 24 hours, at most 30 days, unless given). Averages are taken while the asset "
               "runs. A signal is listed as changed when the shift is at least 12% of its normal span and larger than "
               "1.2 times the spread of the baseline's hourly averages; from 3 days up, the last tenth of the period "
               "counts too, so slow drifts show:"),
        (r"$\Delta = \bar{x}_{\,\mathrm{period}} - \bar{x}_{\,\mathrm{before}} \qquad "
         r"\mathrm{changed\ if}\ |\Delta| \geq 0.12\,(hi-lo)\ \mathrm{and}\ |\Delta| > 1.2\,s_{\,\mathrm{hourly\ means}}$", None),
        (None, "What it points to comes from the material links of the plant model: a running unit that lost its load "
               "while a parallel one gained it, two outlets of one unit moving in opposite directions, or a recycle "
               "that rose while the final streams stayed flat. These are pointers to check, not proof."),
    ],
    "compute": [
        (None, "Plain arithmetic on numbers taken from earlier steps' results ($step.field references). The "
               "result table shows the expression as the model wrote it, the same expression with the numbers "
               "filled in (with_values) and the value. Check it with a calculator."),
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now():
    return dt.datetime.now().replace(microsecond=0)


def _slug(text, n=40):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return s[:n].strip("-") or "question"


def _text(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        # sentences one under the other, names in a row (not as JSON with brackets and quotes)
        return "\n".join(v) if any(len(x) > 60 for x in v) else ", ".join(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, default=str)
    return "" if v is None else str(v)


def _fit_cell(text, width_mm, max_lines=45):
    """A table cell can't be taller than a page (fpdf2 refuses the row), so a long text in a narrow column is cut."""
    per_line = max(int((width_mm - 2.4) / 1.9), 1)
    out, lines = [], 0
    for part in text.split("\n"):
        left = (max_lines - lines) * per_line
        if left <= 0 or len(part) > left:
            return "\n".join(out + ([part[:left]] if left > 0 else [])) + " ..."
        out.append(part)
        lines += len(part) // per_line + 1
    return text


def _plain(answer):
    """The answer without Markdown marks (the PDF is plain text)."""
    text = re.sub(r"^#{1,6}\s*", "", str(answer or ""), flags=re.M)
    return re.sub(r"(?<!\w)(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text)


def _thinking_list(thinking):
    if not thinking:
        return []
    if isinstance(thinking, str):
        return [{"round": None, "text": thinking}]
    return [t if isinstance(t, dict) else {"round": None, "text": str(t)} for t in thinking]


@lru_cache(maxsize=256)
def _formula_png(tex):
    """A LaTeX maths line drawn by matplotlib (no TeX install needed). None if it can't be drawn."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import mathtext
        buf = io.BytesIO()
        mathtext.math_to_image(tex, buf, dpi=220, format="png")
        return buf.getvalue()
    except Exception:
        return None


def _defaults(block):
    """{argument: default} of a block, read from the Python function, so the report can show defaults applied."""
    try:
        try:
            from advanced import ChainToolbox as Toolbox
        except ImportError:
            from tools import Toolbox
        fn = getattr(Toolbox, block)
    except Exception:
        return {}
    return {k: p.default for k, p in inspect.signature(fn).parameters.items()
            if k != "self" and not k.startswith("_") and p.default is not inspect.Parameter.empty}


def _block_help(block):
    try:
        from advanced import ALL_SCHEMAS as TOOL_SCHEMAS
    except Exception:
        try:
            from tools import TOOL_SCHEMAS
        except Exception:
            return ""
    for t in TOOL_SCHEMAS:
        if t["function"]["name"] == block:
            d = t["function"].get("description", "")
            return re.split(r"(?<!e\.g)(?<!i\.e)(?<=\.)\s+(?=[A-Z])", d, maxsplit=1)[0]
    return ""


def _flatten(result, prefix=""):
    """A result dict as (key, value) rows and (title, columns, rows) tables for lists of dicts."""
    rows, tables = [], []
    for k, v in (result or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            r, t = _flatten(v, key + ".")
            rows += r
            tables += t
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            v = [_flat_item(x) for x in v]
            cols = list(dict.fromkeys(c for x in v for c in x))
            if len(cols) > 6 and len(v) <= 4:   # a few wide items read better turned on their side
                tables.append((key, ["Quantity"] + [f"{key} {i + 1}" for i in range(len(v))],
                               [[c] + [_text(x.get(c)) for x in v] for c in cols]))
            else:
                tables.append((key, cols, [[_text(x.get(c)) for c in cols] for x in v]))
        else:
            rows.append((key, _text(v)))
    return rows, tables


def _flat_item(item):
    """One list item with nested dicts spread into columns ('amps.average'); the sub-key alone if only one nests."""
    nested = [k for k, x in item.items() if isinstance(x, dict)]
    out = {}
    for k, x in item.items():
        if isinstance(x, dict):
            for sk, sv in x.items():
                out[sk if len(nested) == 1 and sk not in item else f"{k}.{sk}"] = sv
        else:
            out[k] = x
    return out


def _step_id(step, i):
    return str(step.get("id") or f"s{i + 1}")


def _summary(step):
    """One line saying what a step returned, for the overview table."""
    if not step.get("ok", True):
        return "error: " + str(step.get("error", ""))[:120]
    r = step.get("result")
    if not isinstance(r, dict):
        return _text(r)[:120]
    if "value" in r and "expression" in r:
        return f"{r.get('label', 'result')} = {_text(r['value'])}  ({r.get('with_values') or r['expression']})"[:140]
    for key in ("best_fit", "equation", "best_fit_line"):
        if key in r:
            return f"{key}: {r[key]}"[:140]
    picks = [k for k in ("count", "average", "minimum", "maximum", "pearson_r", "r_squared", "total_over_period")
             if k in r]
    if picks:
        return ", ".join(f"{k} {_text(r[k])}" for k in picks)[:140]
    if "statistics" in r and r["statistics"]:
        s0 = r["statistics"][0]
        return ", ".join(f"{k} {_text(s0[k])}" for k in ("average", "minimum", "maximum") if k in s0)[:140]
    if "values" in r:
        return f"{len(r['values'])} values"
    return ", ".join(list(r)[:5])


def trace_numbers(record):
    """Each number in the answer and the steps whose result holds it (exactly, or as a simple derivation)."""
    try:
        from agent import _close, _numbers, unverified_numbers
    except Exception:
        return []
    texts = [(_step_id(s, i), json.dumps(s["result"], default=str)) for i, s in enumerate(record.get("trace") or [])
             if s.get("ok", True) and s.get("result") is not None]
    known = {sid: [v for _, v, _ in _numbers(t)] for sid, t in texts}
    out, seen = [], set()
    for raw, value, dec in _numbers(record.get("answer", "")):
        if raw in seen or (abs(value) <= 12 and dec == 0):
            continue
        seen.add(raw)
        where = [sid for sid, vals in known.items() if _close(value, vals, dec) or _close(-value, vals, dec)]
        if where:
            out.append((raw, ", ".join(where), "found in the result"))
        elif texts and not unverified_numbers(raw, [t for _, t in texts], allow_question=False):
            out.append((raw, "", "derived from results (difference, sum, ratio, % or unit change)"))
        elif re.search(re.escape(raw), record.get("question", "")):
            out.append((raw, "", "from the question"))
        else:
            out.append((raw, "", "NOT FOUND in any block result: check it"))
    return out


def reproduce_code(record):
    lines = ["# Re-run the blocks of this answer (from the PlantChat folder, with the same plant model and data):",
             "from app import build",
             f"_, agent, _ = build(plant_file={record['plant_file']!r})" if record.get("plant_file") else
             "_, agent, _ = build()", "tb = agent.tb"]
    for i, s in enumerate(record.get("trace") or []):
        r = s.get("result") if isinstance(s.get("result"), dict) else {}
        if s.get("tool") == "compute" and r.get("with_values"):   # plain arithmetic: check with a calculator
            lines.append(f"# {_step_id(s, i)}: {r['with_values']} = {r.get('value')}   ({r.get('label', '')})")
            continue
        args = s.get("resolved_arguments") or s.get("used_arguments") or s.get("arguments") or {}
        lines.append(f"r{i + 1}, charts{i + 1} = tb.call({s.get('tool')!r}, "
                     + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The report as a list of layout items, drawn by the PDF or the HTML writer
# ---------------------------------------------------------------------------

def layout(record):
    """[(kind, payload), ...] with kinds: title, info, h1, h2, p, note, box, table, formula, image, code."""
    trace = record.get("trace") or []
    charts = record.get("charts") or []
    ok = sum(1 for s in trace if s.get("ok", True))
    items = [("title", record.get("question", "")),
             ("info", [("Asked", record.get("asked_at", "")), ("Model", record.get("model", "")),
                       ("Plant model", record.get("plant", "")), ("Data up to", record.get("data_now", "")),
                       ("Blocks run", f"{len(trace)} ({ok} ok, {len(trace) - ok} failed)"),
                       ("Time taken", f"{record.get('seconds', '')} s"),
                       ("Report", record.get("id", ""))])]
    if record.get("mode"):
        items[1][1].append(("Mode", record["mode"] + (f" ({record['mode_reason']})" if record.get("mode_reason") else "")))
    tokens = [t for t in record.get("tokens") or [] if isinstance(t, dict)]
    if tokens:
        items[1][1].append(("Model rounds", f"{len(tokens)} rounds, {sum(t.get('prompt') or 0 for t in tokens)} prompt "
                                            f"+ {sum(t.get('output') or 0 for t in tokens)} output tokens"))
    items += [("h1", "Answer given"), ("box", _plain(record.get("answer", "")))]

    if not trace:
        items += [("h1", "Blocks used"),
                  ("note", "No function block ran for this answer, so it holds no calculated values from the data.")]
    else:
        items += [("h1", "Blocks used"),
                  ("table", ("", ["Step", "Block", "Status", "Result"],
                             [[_step_id(s, i), str(s.get("tool")), "ok" if s.get("ok", True) else "failed", _summary(s)]
                              for i, s in enumerate(trace)], [8, 18, 10, 64]))]
    plans = [p for p in record.get("plans") or [] if isinstance(p, dict)]
    if plans:
        items.append(("h1", "Plans"))
        items.append(("p", "The model planned these steps in one go; later steps use earlier results through "
                           "$step references, filled in before each step ran."))
        items.append(("table", ("", ["Plan", "Goal", "Steps", "Status"],
                                [[str(p.get("id", "")), str(p.get("goal", "")), " → ".join(map(str, p.get("steps") or [])),
                                  "ok" if p.get("ok", True) else "rejected: " + _text(p.get("problems", ""))]
                                 for p in plans], [10, 45, 25, 20])))
    for i, s in enumerate(trace):
        sid, block = _step_id(s, i), str(s.get("tool"))
        items.append(("h2", f"Step {sid}: {block}"))
        if _block_help(block):
            items.append(("p", _block_help(block)))
        extra = []
        if s.get("round") is not None:
            extra.append(f"model round {s['round']}")
        if s.get("inputs_from"):
            extra.append("uses the output of " + ", ".join(map(str, s["inputs_from"])))
        if s.get("plan"):
            extra.append(f"part of plan {s['plan']}")
        if extra:
            items.append(("note", "; ".join(extra).capitalize() + "."))

        asked = s.get("arguments") or {}
        used = s.get("resolved_arguments") or s.get("used_arguments")
        rows = []
        for k in dict.fromkeys(list(asked) + list(used or {})):
            a, u = asked.get(k), (used or {}).get(k)
            note = ("" if used is None or (k in used and _text(a) == _text(u))
                    else "dropped (not asked for, or not a parameter)" if k not in used
                    else "filled in from an earlier step" if s.get("resolved_arguments") else "type fixed")
            rows.append([k, _text(a) if k in asked else "", _text(u) if used is not None and k in used else "", note])
        for k, d in _defaults(block).items():
            if k not in asked and (used is None or k not in used):
                rows.append([k, "", _text(d) if d is not None else "(none)", "default"])
        items.append(("table", ("Parameters", ["Parameter", "Model sent", "Used", "Note"], rows, [20, 30, 30, 20])))

        method = METHODS.get(block)
        items.append(("h3", "Method"))
        if method:
            for tex, text in method:
                items.append(("formula", tex) if tex else ("p", text))
        else:
            items.append(("note", "No method description for this block yet; check its result below."))

        if not s.get("ok", True):
            items.append(("box_err", f"The block returned an error, sent back to the model: {s.get('error', '')}"))
        if isinstance(s.get("result"), dict):
            kv, tables = _flatten(s["result"])
            items.append(("h3", "Result"))
            if kv:
                items.append(("table", ("", ["Quantity", "Value"], [list(r) for r in kv], [32, 68])))
            for title, cols, trows in tables:
                items.append(("table", (title, cols, trows, None)))
        for c in s.get("charts") or []:
            if isinstance(c, int) and 0 <= c < len(charts):
                items.append(("image", charts[c]))

    nums = trace_numbers(record)
    if nums:
        items += [("h1", "Where the numbers in the answer come from"),
                  ("table", ("", ["Number", "Step", "Check"], [list(n) for n in nums], [16, 14, 70]))]
    if trace:
        items += [("h1", "Reproduce"), ("p", "Run this in Python to repeat the calculation and compare:"),
                  ("code", reproduce_code(record))]
    thinking = _thinking_list(record.get("thinking"))
    if thinking:
        items.append(("h1", "Model reasoning"))
        for t in thinking:
            items.append(("note", f"Round {t.get('round')}" if t.get("round") is not None else "Reasoning"))
            items.append(("code", str(t.get("text", "")).strip()))
    return items


# ---------------------------------------------------------------------------
# PDF writer (fpdf2)
# ---------------------------------------------------------------------------

def _fonts():
    import matplotlib
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return {"": d / "DejaVuSans.ttf", "B": d / "DejaVuSans-Bold.ttf", "I": d / "DejaVuSans-Oblique.ttf",
            "mono": d / "DejaVuSansMono.ttf"}


def write_pdf(record, path):
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    rid = record.get("id", "")

    class PDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("body", "", 7.5)
            self.set_text_color(130)
            self.cell(0, 5, f"PlantChat calculation report  ·  {rid}", align="L")
            self.cell(0, 5, f"page {self.page_no()} / {{nb}}", align="R")

    pdf = PDF(format="A4")
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, 18)
    f = _fonts()
    for style in ("", "B", "I"):
        pdf.add_font("body", style, str(f[style]))
    pdf.add_font("mono", "", str(f["mono"]))
    pdf.set_title(f"Calculation report: {record.get('question', '')}"[:200])
    pdf.set_creator("PlantChat")
    pdf.add_page()
    W = pdf.epw
    accent, grey = (61, 123, 253), (110, 110, 110)

    def para(text, size=9.5, style="", color=(25, 25, 25), h=4.8):
        pdf.set_font("body", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(W, h, str(text), align="L", new_x="LMARGIN", new_y="NEXT")

    for kind, val in layout(record):
        if kind == "title":
            pdf.set_font("body", "B", 8.5)
            pdf.set_text_color(*accent)
            pdf.cell(W, 5, "CALCULATION REPORT", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("body", "B", 15)
            pdf.set_text_color(25)
            pdf.multi_cell(W, 7, str(val), align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif kind == "info":
            pdf.set_draw_color(225)
            for k, v in val:
                pdf.set_font("body", "", 8.5)
                pdf.set_text_color(*grey)
                pdf.cell(30, 5, k)
                pdf.set_text_color(25)
                pdf.multi_cell(W - 30, 5, _text(v), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif kind == "h1":
            pdf.ln(3)
            if pdf.will_page_break(20):
                pdf.add_page()
            para(val, 12.5, "B", color=accent, h=7)
            pdf.set_draw_color(*accent)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + W, pdf.get_y())
            pdf.ln(2)
        elif kind == "h2":
            pdf.ln(3)
            if pdf.will_page_break(40):
                pdf.add_page()
            pdf.set_fill_color(236, 241, 255)
            pdf.set_font("body", "B", 11)
            pdf.set_text_color(25)
            pdf.cell(W, 7.5, "  " + val, fill=True, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        elif kind == "h3":
            pdf.ln(1.5)
            para(val, 9.5, "B", h=5.5)
        elif kind == "p":
            para(val)
            pdf.ln(0.5)
        elif kind == "note":
            para(val, 8.5, "I", color=grey, h=4.5)
            pdf.ln(0.5)
        elif kind in ("box", "box_err"):
            pdf.set_fill_color(*((253, 236, 236) if kind == "box_err" else (246, 246, 243)))
            pdf.set_font("body", "", 9.5)
            pdf.set_text_color(25)
            pdf.multi_cell(W, 5, str(val) or "(empty)", fill=True, padding=3, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        elif kind == "formula":
            png = _formula_png(val)
            if png is None:
                para(val, 9, color=grey)
                continue
            from PIL import Image
            w_px, h_px = Image.open(io.BytesIO(png)).size
            w_mm = min(W - 8, 1.15 * w_px / 220 * 25.4)
            h_mm = w_mm * h_px / w_px
            if pdf.will_page_break(h_mm + 2):
                pdf.add_page()
            pdf.image(io.BytesIO(png), x=pdf.l_margin + 6, w=w_mm)
            pdf.ln(1.5)
        elif kind == "image":
            from PIL import Image
            w_px, h_px = Image.open(io.BytesIO(val)).size
            h_mm = W * h_px / w_px
            if pdf.will_page_break(h_mm + 2):
                pdf.add_page()
            pdf.image(io.BytesIO(val), w=W)
            pdf.ln(2)
        elif kind == "code":
            pdf.set_fill_color(246, 246, 243)
            pdf.set_font("mono", "", 7.5)
            pdf.set_text_color(40)
            pdf.multi_cell(W, 3.8, str(val), fill=True, padding=2.5, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        elif kind == "table":
            title, cols, rows, widths = val
            if title:
                para(title, 9, "B", color=(60, 60, 60), h=5.5)
            if not rows:
                para("(none)", 8.5, "I", color=grey)
                continue
            shown = rows[:MAX_TABLE_ROWS]
            if widths is None:   # share the width by the longest text per column
                longest = [max([len(c)] + [len(r[i]) for r in shown]) for i, c in enumerate(cols)]
                widths = [min(max(n, 8), 40) ** 0.8 for n in longest]
            pdf.set_font("body", "", 7.8 if len(cols) <= 4 else 7)
            pdf.set_text_color(25)
            pdf.set_draw_color(215)
            with pdf.table(col_widths=widths, width=W, line_height=4, padding=1.2, first_row_as_headings=True,
                           headings_style=FontFace(emphasis="BOLD", fill_color=(236, 236, 232)),
                           text_align="LEFT") as t:
                t.row(cols)
                for r in shown:
                    t.row([_fit_cell(c, W * w / sum(widths)) for c, w in zip(r, widths)])
            if len(rows) > len(shown):
                para(f"... {len(rows) - len(shown)} more rows in record.json", 8, "I", color=grey)
            pdf.ln(2)
    pdf.output(str(path))


# ---------------------------------------------------------------------------
# HTML writer (used when fpdf2 is not installed)
# ---------------------------------------------------------------------------

def write_html(record, path):
    e = html.escape
    out = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>Calculation report</title><style>'
           'body{font:14px/1.5 "Segoe UI",system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 18px;color:#1d1d1b}'
           'h1{font-size:18px;color:#3d7bfd;border-bottom:1px solid #3d7bfd;margin-top:26px}'
           'h2{font-size:15px;background:#ecf1ff;padding:5px 9px;margin-top:22px} h3{font-size:13px;margin:10px 0 4px}'
           'table{border-collapse:collapse;width:100%;font-size:12px;margin:4px 0 10px}td,th{border:1px solid #ddd;'
           'padding:3px 6px;text-align:left;vertical-align:top}th{background:#ecece8}.note{color:#777;font-style:italic}'
           '.box{background:#f6f6f3;padding:10px;white-space:pre-wrap}.err{background:#fdecec}'
           'pre{background:#f6f6f3;padding:8px;font-size:11.5px;overflow:auto}img{max-width:100%}'
           '.kicker{color:#3d7bfd;font-weight:700;font-size:11px}</style></head><body>']
    for kind, val in layout(record):
        if kind == "title":
            out.append(f'<div class="kicker">CALCULATION REPORT</div><h1 style="border:0;color:inherit">{e(val)}</h1>')
        elif kind == "info":
            out.append("<table>" + "".join(f"<tr><th>{e(k)}</th><td>{e(_text(v))}</td></tr>" for k, v in val) + "</table>")
        elif kind in ("h1", "h2", "h3"):
            out.append(f"<{kind}>{e(val)}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{e(val)}</p>")
        elif kind == "note":
            out.append(f'<p class="note">{e(val)}</p>')
        elif kind in ("box", "box_err"):
            out.append(f'<div class="box{" err" if kind == "box_err" else ""}">{e(val)}</div>')
        elif kind == "code":
            out.append(f"<pre>{e(val)}</pre>")
        elif kind == "formula":
            png = _formula_png(val)
            out.append(f'<p><img alt="{e(val)}" src="data:image/png;base64,{base64.b64encode(png).decode()}" '
                       f'style="height:auto;zoom:.45"></p>' if png else f"<pre>{e(val)}</pre>")
        elif kind == "image":
            out.append(f'<p><img src="data:image/png;base64,{base64.b64encode(val).decode()}"></p>')
        elif kind == "table":
            title, cols, rows, _ = val
            if title:
                out.append(f"<h3>{e(title)}</h3>")
            out.append("<table><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
    out.append("</body></html>")
    Path(path).write_text("".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
# Saving and listing
# ---------------------------------------------------------------------------

def _summary_of(record, folder_name, file_name):
    trace = record.get("trace") or []
    return {"id": folder_name, "file": file_name, "question": record.get("question", ""),
            "asked_at": record.get("asked_at", ""), "model": record.get("model", ""),
            "blocks": [s.get("tool") for s in trace], "failed": sum(1 for s in trace if not s.get("ok", True)),
            "unverified": sum(1 for n in trace_numbers(record) if n[2].startswith("NOT FOUND"))}


def save(record, folder):
    """Write the report of one answer to folder/<id>/. Returns its summary (as list_reports gives it)."""
    folder = Path(folder)
    stamp = _now()
    record = dict(record)
    record.setdefault("asked_at", stamp.strftime("%Y-%m-%d %H:%M:%S"))
    rid = f"{stamp:%Y%m%d-%H%M%S}-{_slug(record.get('question', ''))}"
    n = 2
    while (folder / rid).exists():
        rid = f"{stamp:%Y%m%d-%H%M%S}-{_slug(record.get('question', ''))}-{n}"
        n += 1
    record["id"] = rid
    out = folder / rid
    out.mkdir(parents=True)
    charts = record.get("charts") or []
    saved = {k: v for k, v in record.items() if k != "charts"}
    saved["chart_files"] = []
    for i, png in enumerate(charts):
        (out / f"chart{i + 1}.png").write_bytes(png)
        saved["chart_files"].append(f"chart{i + 1}.png")
    try:
        import fpdf  # noqa: F401
        name = "report.pdf"
        write_pdf(record, out / name)
    except Exception as exc:        # no fpdf2, or a page it can't lay out: a report is always written
        if not isinstance(exc, ImportError):
            print(f"  PDF report failed ({type(exc).__name__}: {exc}); wrote HTML instead", file=sys.stderr)
            (out / name).unlink(missing_ok=True)
        name = "report.html"
        write_html(record, out / name)
    summary = _summary_of(record, rid, name)
    saved["report"] = summary
    (out / "record.json").write_text(json.dumps(saved, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    return summary


def list_reports(folder, limit=500):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    for d in sorted((p for p in folder.iterdir() if p.is_dir()), reverse=True)[:limit]:
        try:
            rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
            out.append(rec["report"])
        except Exception:
            continue
    return out


def report_file(folder, rid, name):
    """The path of a report's file, or None. Only names inside the reports folder are served."""
    if not re.fullmatch(r"[\w.-]+", rid or "") or not re.fullmatch(r"(report\.(pdf|html)|chart\d+\.png|record\.json)", name or ""):
        return None
    path = (Path(folder) / rid / name).resolve()
    if Path(folder).resolve() not in path.parents or not path.is_file():
        return None
    return path
