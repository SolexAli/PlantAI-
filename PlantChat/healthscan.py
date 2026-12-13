"""
The health scan: a big open question ("check the plant for anything abnormal", "full health scan")
split into small ones, equipment by equipment, then put back together.

    1. plant-wide stops                     find_stops on the whole plant (one block)
    2. one health check per asset            asset_health for every asset in the plant model, or only the
                                             assets the question names ("check the compactors")
    3. one small prompt per asset with findings: the model explains just that asset's findings in a few
       sentences (healthy assets need no prompt)
    4. one final prompt that combines the asset notes into the answer, most serious first

Every number is calculated by the blocks; the model only reads short, ready-made findings, so each
prompt stays small enough for an 8B model. The asset list comes from the plant model: nothing here
knows the plant. Every step is a normal block step, so it shows in the trace and the report.
"""

import json
import re

import pandas as pd

SEVERITY = {"high": 0, "medium": 1, "low": 2}
MAX_NOTES = 10                    # assets the model explains one by one (most serious first); on a big area the rest
                                  # keep their findings as calculated, so a scan takes about the same time on any size
MAX_FINDINGS_PER_ASSET = 8        # findings shown to the model for one asset (most serious first)

ASSET_PROMPT = """You are a process engineer's assistant. Below are the automatic health-check findings for ONE
piece of equipment. Every number was calculated from plant history. In 1 to 3 short sentences, say what is
abnormal and what it may point to (for example a trip, a frozen sensor, a drifting reading, a knock-on effect
of another stop). Use only numbers and times that appear in the findings, never others. Do not invent causes:
say "may" or "check" when unsure. Plain text, no lists, no headings."""

COMBINE_PROMPT = """You are a process engineer's assistant. The user asked: "{question}"
A health scan of the plant ran equipment by equipment over {period}. Below are the plant-wide stops and a short
note for each piece of equipment that had findings, with its status (ABNORMAL is most serious, then WATCH).
Write the answer for the user:
- Start with one sentence: the overall verdict.
- Then the most serious items first, one short bullet each, with the equipment, what happened, and times.
- Equipment that looked normal, or only followed another stop, is listed under your answer automatically: leave it out.
Use only numbers and times that appear below. Do not add new findings. Plain text, '-' for bullets, no headings."""

_PERIODS = [
    (r"\b(?:last|past)\s+(\d+)\s*(?:hours?|hrs?|h)\b", lambda m: f"*-{m.group(1)}h"),
    (r"\b(?:last|past)\s+(\d+)\s*(?:days?|d)\b", lambda m: f"*-{m.group(1)}d"),
    (r"\b(?:last|past)\s+(\d+)\s*(?:weeks?|wks?)\b", lambda m: f"*-{int(m.group(1)) * 7}d"),
    (r"\b(?:last|past|this)\s+week\b", lambda m: "*-7d"),
    (r"\b(?:last|past|this)\s+month\b", lambda m: "*-30d"),
    (r"\b(?:last|past|this)\s+shift\b", lambda m: "*-12h"),
    (r"\b(?:today|so far today|last day|past day|24 ?h(?:ours?|rs?)?)\b", lambda m: "*-24h"),
]


_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_STAMP = r"(\d{4}-\d{2}-\d{2}(?:[ t]\d{1,2}:\d{2})?)"


def _named_period(q, now):
    """(start, end, words) for a calendar period in the question (dates, a month, a year, a weekday), else None.
    Date-only ends cover the whole day, like everywhere else."""
    ymd = lambda t: t.strftime("%Y-%m-%d")
    today = now.normalize()
    m = re.search(_STAMP + r"\s*(?:to|and|until|till|through|-)\s*" + r"(\d{4}-\d{2}-\d{2}(?:[ t]\d{1,2}:\d{2})?|\d{1,2}:\d{2})", q)
    if m:
        end = m.group(2) if len(m.group(2)) > 5 else f"{m.group(1)[:10]} {m.group(2)}"
        return m.group(1), end, m.group(0)
    m = re.search(r"\bsince\s+" + _STAMP, q)
    if m:
        return m.group(1), "*", m.group(0)
    m = re.search(r"\d{4}-\d{2}-\d{2}", q)
    if m:
        return m.group(0), m.group(0), m.group(0)
    # '10 June 2026', 'June 10th', 'on 10 June'
    for pat, order in ((r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH + r"(?:,?\s+(\d{4}))?\b", (2, 1, 3)),
                       (r"\b" + _MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)(?:,?\s+(\d{4}))?\b", (1, 2, 3))):
        m = re.search(pat, q)
        if m:
            mon, day, year = (m.group(i) for i in order)
            try:
                t = pd.Timestamp(year=int(year or now.year), month=_MONTHS.index(mon) + 1, day=int(day), tz=now.tz)
            except ValueError:
                continue
            if not year and t > now:
                t -= pd.DateOffset(years=1)
            return ymd(t), ymd(t), m.group(0)
    m = re.search(r"\b" + _MONTH + r"\s+(\d{4})\b", q) or re.search(r"\b(?:in|for|during|of|over|throughout)\s+" + _MONTH
                                                                    + r"(?![a-z\d])", q)
    if m:
        year = int(m.group(2)) if m.lastindex and m.lastindex > 1 else now.year
        a = pd.Timestamp(year=year, month=_MONTHS.index(m.group(1)) + 1, day=1, tz=now.tz)
        if m.lastindex == 1 and a > now:
            a -= pd.DateOffset(years=1)
        return ymd(a), ymd(a + pd.DateOffset(months=1) - pd.Timedelta("1D")), m.group(0)
    m = re.search(r"\bq([1-4])\s+(\d{4})\b", q)
    if m:
        a = pd.Timestamp(year=int(m.group(2)), month=3 * int(m.group(1)) - 2, day=1, tz=now.tz)
        return ymd(a), ymd(a + pd.DateOffset(months=3) - pd.Timedelta("1D")), m.group(0)
    m = re.search(r"\b(?:in|for|during|of|over|throughout)\s+((?:19|20)\d\d)\b", q)
    if m or re.search(r"\b(?:this|last) year\b", q):
        y = int(m.group(1)) if m else now.year - (1 if "last year" in q else 0)
        return f"{y}-01-01", f"{y}-12-31", m.group(0) if m else "year"
    for i, d in enumerate(_DAYS):
        if re.search(rf"\b{d}\b", q):
            back = (today.weekday() - i) % 7 or 7
            t = today - pd.Timedelta(days=back)
            return ymd(t), ymd(t), d
    if re.search(r"\byesterday\b", q):
        return ymd(today - pd.Timedelta("1D")), ymd(today - pd.Timedelta("1D")), "yesterday"
    return None


def scan_period(question, now=None):
    """(start, end, said) for the scan from the question; the last 24 hours when it names none.
    Calendar words (dates, months, weekdays, 'yesterday') need `now`, the end of the history."""
    q = question.lower()
    for pat, make in _PERIODS:
        m = re.search(pat, q)
        if m:
            return make(m), "*", m.group(0)
    named = _named_period(q, now) if now is not None else None
    return named or ("*-24h", "*", None)


def baseline_for(start, end="*"):
    """Compare with the 7 days before; a longer scan is compared with the same length before it, 60 days at most."""
    m = re.fullmatch(r"\*-(\d+)([hd])", str(start or ""))
    if m:
        days = int(m.group(1)) / (24 if m.group(2) == "h" else 1)
    else:
        a, b = _t(start), _t(end)
        days = (b - a) / pd.Timedelta("1D") + 1 if a is not None and b is not None else 7
    return "7d" if days <= 7 else f"{min(int(round(days)), 60)}d"


def _brief(findings):
    top = sorted(findings, key=lambda f: (bool(f.get("knock_on")), SEVERITY.get(f.get("severity"), 3)))
    top = [f for f in top if f.get("severity") in ("high", "medium")][:MAX_FINDINGS_PER_ASSET]
    return [f"[{f['severity']}{', knock-on of ' + f['knock_on'] if f.get('knock_on') else ''}] {f['what']}"
            for f in top]


def _t(text):
    try:
        return pd.Timestamp(text)
    except (ValueError, TypeError):
        return None


def link_knock_ons(results, plant_events, before="10min", after="45min"):
    """Mark findings that only followed another asset's trip or stop, or a plant-wide stop, as knock-on
    effects (f['knock_on'] = 'the Compactor 1 trip at 00:13'). Trips come first: a plain stop inside a trip's
    window is itself a knock-on. Returns {asset: [causes]} for the assets whose stops were knock-ons."""
    pad0, pad1 = pd.Timedelta(before), pd.Timedelta(after)
    incidents = []                                 # (owner, label, start, end, rank)
    for ev in plant_events:
        t0, t1 = _t(ev.get("stopped_at")), _t(ev.get("restarted_at")) or _t(ev.get("stopped_at"))
        if t0 is not None:
            incidents.append((None, f"the plant-wide stop at {ev['stopped_at']}", t0, t1, 0))
    for name, full in results:
        for f in full["findings"]:
            if f.get("kind") == "trip" and _t(f.get("at")) is not None:
                incidents.append((name, f"the {name} trip at {f['at']}", _t(f["at"]), _t(f.get("until")) or _t(f["at"]), 1))
    stops = sorted([(name, f) for name, full in results for f in full["findings"] if f.get("kind") == "stop"
                    and _t(f.get("at")) is not None], key=lambda x: _t(x[1]["at"]))
    together = pd.Timedelta("2min")      # assets that stop in the same minutes stopped together: one incident
    for name, f in stops:
        t0 = _t(f["at"])
        mates = [n for n, g in stops if n != name and abs(_t(g["at"]) - t0) <= together]
        cause = next((inc for inc in incidents if inc[0] != name and inc[0] not in mates
                      and inc[2] - pad0 <= t0 <= inc[3] + pad1), None)
        if cause:
            f["knock_on"] = cause[1]
            continue
        if mates:
            f["what"] += f" (together with {', '.join(mates)})"
        incidents.append((name, f"the {' + '.join([name] + mates)} stop at {f['at']}", t0,
                          _t(f.get("until")) or t0, 2))
    for name, full in results:
        for f in full["findings"]:
            if f.get("kind") in ("trip", "stop") or f.get("knock_on"):
                continue
            t0 = _t(f.get("at"))
            if t0 is None:
                continue
            cause = next((inc for inc in sorted(incidents, key=lambda x: x[4])
                          if inc[0] != name and name not in inc[1] and inc[2] - pad0 <= t0 <= inc[3] + pad1), None)
            if cause:
                f["knock_on"] = cause[1]
    return {}


def own_status(findings):
    """ABNORMAL / WATCH from the findings that are the asset's own; 'knock-on' when every finding that
    matters only followed another stop; 'normal' when nothing matters."""
    real = [f for f in findings if f.get("severity") in ("high", "medium")]
    own = [f for f in real if not f.get("knock_on")]
    if any(f["severity"] == "high" for f in own):
        return "ABNORMAL"
    if own:
        return "WATCH"
    return "knock-on" if real else "normal"


def _fallback_note(findings):
    lines = _brief([f for f in findings if not f.get("knock_on")])
    return " ".join(x.split("] ", 1)[1].rstrip(".") + "." for x in lines[:3]) if lines else "No findings."


def _fallback_answer(period, plant_line, notes, normal, knock=None):
    serious = [n for n in notes if n["status"] != "normal"]
    head = (f"Health scan over {period}: " + (f"{len(serious)} piece(s) of equipment need a look."
                                              if serious else "nothing abnormal found." if not plant_line
                                              else "the whole plant stopped; no equipment has a problem of its own."))
    out = [head]
    if plant_line:
        out.append(f"- Whole plant: {plant_line}")
    for n in sorted(serious, key=lambda n: (n["status"] != "ABNORMAL", n["asset"])):
        out.append(f"- {n['asset']} ({n['status']}): {n['note']}")
    return "\n".join(out) + _rest(normal, knock)


def _rest(normal, knock):
    """The closing lines: assets with nothing of their own. Written here, not by the model, which tends to
    turn 'its readings moved after the trip' into 'it stopped'."""
    out = []
    by = {}
    for k, v in (knock or {}).items():
        by.setdefault(", ".join(v[:3]) + (f" and {len(v) - 3} more" if len(v) > 3 else ""), []).append(k)
    for cause, who in by.items():
        out.append(f"Only after-effects of {cause}, nothing of their own: {', '.join(who)}.")
    if len(normal) > 30:
        out.append(f"Looked normal: the other {len(normal)} pieces of equipment.")
    elif normal:
        out.append("Looked normal: " + ", ".join(normal) + ".")
    return "".join("\n" + x for x in out)


def run(agent, question, run, why):
    """Run the scan for agent.ask. Fills run (trace, plans, tokens) and returns the answer text."""
    from agent import unverified_numbers, _strip_think

    tb, plant = agent.tb, agent.tb.plant
    start, end, _ = scan_period(question, tb.src.now())
    baseline = baseline_for(start, end)
    named = plant.assets_in(question)
    assets = [a for a in (named or plant.assets) if a.attributes]
    plan = {"id": f"p{agent.plan_no + 1}", "goal": f"health scan of {len(assets)} assets, one by one",
            "round": 0, "steps": [], "ok": False}
    agent.plan_no += 1
    run["plans"].append(plan)

    def step(block, args):
        res = agent._run_step({"name": block, "arguments": args}, question, 0, run, plan=plan["id"])
        sid = run["trace"][-1]["id"]
        plan["steps"].append(sid)
        return res, agent.store.get(sid)

    # 1. plant-wide stops (only when the whole plant is scanned)
    plant_line, sources = None, []
    if not named:
        res, full = step("find_stops", {"asset": "whole plant", "start": start, "end": end})
        if full:
            sources.append(json.dumps(res, default=str))
            evs = full.get("events", [])
            if evs:
                plant_line = (f"the whole plant was down {len(evs)} time(s)" + (", the last 5" if len(evs) > 5 else "") + ": " + "; ".join(
                    f"{x['stopped_at']} for {x['duration']}"
                    + (" (STILL DOWN)" if x["restarted_at"] == "still stopped" else "") for x in evs[-5:]))

    # 2. each asset's checks
    period, results = None, []
    for a in assets:
        res, full = step("asset_health", {"asset": a.name, "start": start, "end": end, "baseline": baseline})
        results.append((a, res, full))
        if full:
            period = period or full.get("period")
    plant_events = (agent.store.get(plan["steps"][0]) or {}).get("events", []) if not named else []
    knock_on = link_knock_ons([(a.name, full) for a, _, full in results if full], plant_events)

    # 3. a small prompt per asset that has findings of its own
    notes, normal = [], []
    think = {"think": False} if agent._takes_think else {}
    owned = [(a.name, full) for a, _, full in results if full and own_status(full["findings"]) in ("ABNORMAL", "WATCH")]
    owned.sort(key=lambda x: (own_status(x[1]["findings"]) != "ABNORMAL",
                              -sum(f.get("severity") in ("high", "medium") for f in x[1]["findings"])))
    explain = {n for n, _ in owned[:MAX_NOTES]}
    for a, res, full in results:
        if not full:
            notes.append({"asset": a.name, "status": "WATCH", "note": f"the check could not run: {res.get('error')}"})
            continue
        status = own_status(full["findings"])
        if status == "normal":
            normal.append(a.name)
            continue
        if status == "knock-on":
            causes = sorted({f["knock_on"] for f in full["findings"] if f.get("knock_on")})
            knock_on.setdefault(a.name, causes)
            continue
        brief = _brief(full["findings"])
        text = "\n".join(brief)
        sources.append(text)
        note = None
        if a.name not in explain:
            notes.append({"asset": a.name, "status": status, "note": _fallback_note(full["findings"])})
            continue
        try:
            reply = agent.llm.chat([{"role": "system", "content": ASSET_PROMPT},
                                    {"role": "user", "content": f"Equipment: {a.name}\nPeriod: {full['period']}\n"
                                                                f"Status: {status}\nFindings:\n{text}"}],
                                   tools=None, **think)
            if reply.get("tokens"):
                run["tokens"].append({"round": f"scan {a.name}", **reply["tokens"]})
            note = _strip_think(reply.get("content") or "").strip()
            if not note or unverified_numbers(note, [text], question):
                note = None                       # a number it made up: use the findings themselves
        except Exception:                         # the model is down or slow: the findings still stand
            note = None
        notes.append({"asset": a.name, "status": status, "note": note or _fallback_note(full["findings"])})
    knock = {k: v for k, v in knock_on.items() if k in [a.name for a, _, _ in results]
             and k not in [n["asset"] for n in notes]}

    # 4. one prompt that combines the notes
    period = period or f"{start} to {end}"
    plan["ok"] = True
    if not notes and not plant_line and not knock:
        return _fallback_answer(period, plant_line, notes, normal, knock)
    lines = [f"Whole plant: {plant_line or 'no plant-wide stops'}"]
    lines += [f"{n['asset']} ({n['status']}): {n['note']}" for n in
              sorted(notes, key=lambda n: (n["status"] != "ABNORMAL", n["asset"] not in explain))]
    if len(lines) > MAX_NOTES + 1:           # a big area: the model writes about the most serious ones
        rest = [ln.split(" (", 1)[0] for ln in lines[MAX_NOTES + 1:]]
        lines = lines[:MAX_NOTES + 1]
    else:
        rest = []
    if not notes:
        return _fallback_answer(period, plant_line, notes, normal, knock)
    body = "\n".join(lines)
    try:
        reply = agent.llm.chat([{"role": "system", "content": COMBINE_PROMPT.format(question=question, period=period)},
                                {"role": "user", "content": body}], tools=None, **think)
        if reply.get("tokens"):
            run["tokens"].append({"round": "scan combine", **reply["tokens"]})
        answer = _strip_think(reply.get("content") or "").strip()
        if not answer or unverified_numbers(answer, [body] + sources, question):
            answer = None
    except Exception:
        answer = None
    if answer is None:
        return _fallback_answer(period, plant_line, notes, normal, knock)
    if plant_line and not re.search(r"(?:whole|entire) (?:plant|circuit)|plant-wide", answer, re.I):
        answer += f"\n- Whole plant: {plant_line}"         # the model left the stops out
    if plant_line and re.search(r"\bno (?:plant-wide|whole-plant) stops", answer, re.I):
        return _fallback_answer(period, plant_line, notes, normal, knock)
    more = f"\nAlso worth a look (details in the steps): {', '.join(rest)}." if rest else ""
    return answer + more + _rest(normal, knock)
