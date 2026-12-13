"""
End-to-end scorecard: asks the real model one set of questions per feature on the demo
compaction circuit and marks every answer against ground truth.

    python PlantChat/stress/scorecard.py out_folder                 # every question
    python PlantChat/stress/scorecard.py out_folder trend complex   # only these features
    python PlantChat/stress/scorecard.py out_folder st3 rc1         # only these questions
    python PlantChat/stress/scorecard.py out_folder --regrade       # re-mark saved answers, no model
    python PlantChat/stress/scorecard.py out_folder --config=other.yaml   # e.g. another model or num_ctx

Expected numbers are calculated here with plain pandas from the Parquet files (and planted
events come from events.csv), so a bug in a block cannot hide itself. Each question is a fresh
chat; a list of questions is one conversation and the last answer is marked. Writes
results.json and scorecard.md to out_folder, and each answer's calculation report to
out_folder/reports (never to the app's own reports folder). It always runs on the demo
circuit, whatever circuit is picked in the app, and changes no app settings.

The regular expressions that mark root-cause answers are a first sieve: read those answers too.
"""

import functools
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
DATA = ROOT / "PlantData" / "data"
DEMO = ROOT / "PlantData" / "demo" / "plant.yaml"


# -- ground truth, straight from the files ------------------------------------------------
@functools.lru_cache
def history():
    return pd.concat([pd.read_parquet(p) for p in sorted(DATA.glob("history_*.parquet"))]).astype("float64")


@functools.lru_cache
def events():
    return pd.read_csv(DATA / "events.csv", parse_dates=["start", "end"])


def now():
    return history().index[-1] + pd.Timedelta("1min")


def S(tag, start=None, end=None):
    """A tag between start and end (end not included). '-7D' counts back from now."""
    def t(x, default):
        if x is None:
            return default
        return now() + pd.Timedelta(x) if x.startswith("-") else pd.Timestamp(x, tz="UTC")
    d = history()["DEMO." + tag]
    return d[(d.index >= t(start, d.index[0])) & (d.index < t(end, now()))]


C1, C2, EL, SC = "CP301.AMPS", "CP302.AMPS", "EL101.AMPS", "SC401.LOAD"
OVERS, PRODUCT = "WB501.TPH", "WB502.TPH"


def down(tag, low, start=None, end=None):
    """Stops of at least 5 min: list of (start, minutes). Missing data counts as running."""
    s = S(tag, start, end).fillna(1e9) <= 0.2 * low
    g = (s != s.shift()).cumsum()
    return [(b.index[0], len(b)) for _, b in s[s].groupby(g[s]) if len(b) >= 5]


def planted_trips(n, start="2022", end="2027"):
    e = events()
    e = e[(e.scenario == "compactor_amps_trip") & (e.asset == f"compactor{n}")]
    return e[(e.start >= pd.Timestamp(start, tz="UTC")) & (e.start < pd.Timestamp(end, tz="UTC"))]


def running_pair(a, b, start, *extra):
    """Two signals at 1 min with stopped compactors, screen and elevator left out."""
    df = pd.concat([S(x, start) for x in (a, b, *extra)], axis=1)
    for tag, low in ((C1, 90), (C2, 90), (EL, 50), (SC, 55)):
        if "DEMO." + tag in df:
            df = df[df["DEMO." + tag].fillna(1e9) > 0.2 * low]
    return df.dropna()


# -- checks -----------------------------------------------------------------------------------
class Result:
    def __init__(self, row):
        self.answer, self.trace, self.mode, self.charts = row["answer"], row["trace"], row["mode"], row["charts"]
        self.report = row.get("report") or {}

    def calls(self, *tools):
        return [s for s in self.trace if s["ok"] and s["tool"] in tools]

    def numbers(self):
        text = re.sub(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{1,2}:\d{2})?", " ", self.answer)
        return [float(x.replace(",", "")) for x in
                re.findall(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?", text.replace("−", "-"))]


def used(*tools):
    return f"used {' or '.join(tools)}", lambda r: bool(r.calls(*tools))


def args(tool, text, test):
    return text, lambda r: any(test(s.get("used_arguments") or s["arguments"], s["result"]) for s in r.calls(tool))


def num(name, value, tol=None):
    """The answer states this number (or its negative, for a change written as 'down 3.1')."""
    v = float(value)
    tol = tol if tol is not None else max(0.006, abs(v) * 0.002)
    return f"{name} = {v:.6g}", lambda r: any(abs(abs(x) - abs(v)) <= tol for x in r.numbers())


def says(text, pattern):
    return text, lambda r: bool(re.search(pattern, r.answer, re.I | re.S))


def never(text, pattern):
    return text, lambda r: not re.search(pattern, r.answer, re.I | re.S)


def mode(name):
    return f"{name} path", lambda r: r.mode == name


def chart(n=1):
    return f"{n}+ chart", lambda r: r.charts >= n


CLEAN = [("no untraced numbers", lambda r: "could not be traced" not in r.answer),
         ("finished", lambda r: not re.search(r"I could not finish|^CRASH", r.answer)),
         ("report written", lambda r: bool(r.report.get("bytes")))]


# -- the questions ------------------------------------------------------------------------------
def questions():
    w, d30, day = "-7D", "-30D", "-1D"
    diff = S(C1) - S(C2)
    prod = S(PRODUCT)
    q = []

    def add(qid, feature, text, *checks):
        q.append({"id": qid, "feature": feature, "q": text if isinstance(text, list) else [text],
                  "checks": list(checks)})

    # trend
    add("tr1", "trend", "Trend compactor 1 amps and compactor 2 amps over the last 24 hours",
        used("trend"), chart(), args("trend", "both lines on one chart", lambda a, x: len(x["lines_plotted"]) == 2),
        args("trend", "last 24 h", lambda a, x: x["period"] == "2026-11-30 00:00 to 2026-12-01 00:00"))
    add("tr2", "trend", "Plot compactor 1 pressure in psi for yesterday", used("trend"), chart(),
        num("average psi", S("CP301.PRES", day).mean() * 14.5038, 0.1))
    add("tr3", "trend", "Show product tph and overs tph for October 2026", used("trend"), chart(),
        args("trend", "all of October", lambda a, x: x["period"] == "2026-10-01 00:00 to 2026-11-01 00:00"),
        args("trend", "both lines", lambda a, x: len(x["lines_plotted"]) == 2))
    # smoothing
    add("sm1", "smoothing", "Plot compactor 1 amps with a 15 minute rolling average for the last 2 days",
        used("trend"), chart(), args("trend", "15 min smoothing", lambda a, x: "15" in str(a.get("smoothing"))))
    add("sm2", "smoothing", "What was the highest 1 hour rolling average of screen load last week?",
        num("max of 1 h average", S(SC, w).rolling("1h").mean().max(), 0.02))
    # statistics
    add("st1", "statistics", "What was the average product tph over the last 7 days?", used("statistics"),
        num("average", S(PRODUCT, w).mean()))
    add("st2", "statistics", "Give me the daily average elevator amps for the last 7 days", used("statistics"),
        *[num(f"day {i + 1}", v, 0.006) for i, v in enumerate(S(EL, w).resample("1D").mean())])
    oct_ = S(PRODUCT, "2026-10-01", "2026-11-01")
    add("st3", "statistics", "How many tonnes of product did we make in October 2026?",
        num("tonnes", oct_.mean() * 24 * 31, 60))
    add("st4", "statistics", "How many minutes was compactor 1 above 150 A in the last 7 days?",
        num("minutes", (S(C1, w) > 150).sum(), 0.5))
    g = S("CP302.GAP", "2025-01-01", "2026-01-01")
    add("st5", "statistics", "What was the average compactor 2 gap while it was running in 2025?",
        num("average", g[S(C2, "2025-01-01", "2026-01-01").fillna(1e9) > 18].mean()))
    monthly = prod[prod.index >= "2026-01-01"].resample("MS").agg(["mean", "size"])
    add("st6", "statistics", "Give me the tonnes of product for each month of 2026",
        *[num(f"{t:%b} tonnes", r["mean"] * r["size"] / 60, 30) for t, r in monthly.iterrows()])
    # formulas
    add("fo1", "formulas", "take the diffrence between two compactor motor amps and trend that over all the data "
                           "and then give me the graph", used("trend"), chart(),
        args("trend", "one difference line", lambda a, x: len(x["lines_plotted"]) == 1 and " - " in x["lines_plotted"][0]),
        args("trend", "all the data", lambda a, x: x["period"].startswith("2022-12-01")),
        ("true min and max in the result", lambda r: any(
            abs(abs(x["statistics"][0]["minimum"]) + abs(x["statistics"][0]["maximum"]) - abs(diff.min()) - abs(diff.max()))
            < 0.02 for x in [s["result"] for s in r.calls("trend")])))
    ratio = S(PRODUCT, d30) / S(EL, d30)
    add("fo2", "formulas", "What was the average of product tph divided by elevator amps over the last 30 days?",
        num("ratio", ratio.mean(), 0.006))
    add("fo3", "formulas", "Add product tph and overs tph together and give me the average for last week",
        num("sum", (S(PRODUCT, w) + S(OVERS, w)).mean()))
    dt = (S("CP301.TEMP", d30) - S("CP302.TEMP", d30)).abs()
    add("fo4", "formulas", "What was the largest absolute difference between the two compactor temperatures in the last 30 days?",
        num("largest", dt.max()))
    # stops and trips
    last = planted_trips(1).iloc[-1]
    add("fs1", "stops", "When did compactor 1 last trip and how long was it down?", used("find_stops"),
        says("2026-06-10", r"2026-06-10|June 10|10 June"), num("minutes down", 33, 1.1))
    t24 = planted_trips(2, "2024", "2025")
    add("fs2", "stops", "How many times did compactor 2 trip in 2024? List the dates.", used("find_stops"),
        num("trips", len(t24), 0), *[says(f"{t:%Y-%m-%d}", f"{t:%Y-%m-%d}|{t:%B} {t.day}\\b|{t.day} {t:%B}") for t in t24.start])
    plant = down(EL, 50, "2026-01-01")      # trips, shutdowns and screen repairs all stop the feed
    add("fs3", "stops", "How many times was the whole plant down in 2026, and when was the longest stop?",
        used("find_stops"), num("stops", len(plant), 0),
        says("longest in July", r"2026-07-28|July 28|28 July"))
    add("fs4", "stops", "How many hours in total was compactor 1 stopped in October 2026?", used("find_stops", "statistics"),
        num("hours", sum(m for _, m in down(C1, 90, "2026-10-01", "2026-11-01")) / 60, 0.11))
    # current status
    add("cs1", "status", "What is the current status of compactor 2?", used("current_status"),
        num("amps now", S(C2).iloc[-1], 1.5), says("normal", "normal"))
    add("cs2", "status", "What was the status of compactor 2 at 2026-11-27 01:00?", used("current_status"),
        num("amps then", S(C2)[pd.Timestamp("2026-11-27 01:00", tz="UTC")]), says("low", r"low|below"))
    add("cs3", "status", "Is the screen running normally right now?", used("current_status"),
        num("load now", S(SC).iloc[-1], 1.5))
    # correlation and lag
    a = running_pair(SC, EL, w)
    sm = pd.concat([S(SC, w).rolling("15min").mean(), S(EL, w).rolling("15min").mean()], axis=1).dropna()
    add("co1", "correlation", "Use a 15 minute rolling average on screen load and see how it correlates with elevator amps last week",
        used("correlate"), chart(), num("r", sm.corr().iloc[0, 1], 0.02))
    add("co2", "correlation", "Does compactor 1 amps affect compactor 1 temperature? Check the last 30 days",
        used("correlate"), num("r", running_pair(C1, "CP301.TEMP", d30).corr().iloc[0, 1], 0.011))
    e7 = running_pair(EL, SC, w)
    lags = {k: e7.iloc[:, 0].asfreq("1min").shift(k).corr(e7.iloc[:, 1].asfreq("1min")) for k in range(-120, 121)}
    best = max(lags, key=lambda k: abs(lags[k]))
    add("la1", "lag", "How many minutes after the elevator amps change does the screen load follow? Check the last 7 days",
        args("correlate", "searched the lag", lambda a, x: "best_lag" in x), num("best lag", best, 1.01))
    e30 = running_pair(SC, PRODUCT, w)
    lags = {k: e30.iloc[:, 0].asfreq("1min").shift(k).corr(e30.iloc[:, 1].asfreq("1min")) for k in range(-120, 121)}
    best = max(lags, key=lambda k: abs(lags[k]))
    add("la2", "lag", "What is the time delay between screen load and product tph over the last 7 days?",
        args("correlate", "searched the lag", lambda a, x: "best_lag" in x), num("best lag", best, 1.01))
    # regression
    import numpy as np

    def ols(df, out):
        y = df["DEMO." + out]
        X = np.column_stack([np.ones(len(df)), df.drop(columns="DEMO." + out)])
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        return 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    add("re1", "regression", "Run a regression of elevator amps against screen load, compactor 1 amps and compactor 2 amps "
                             "over the last month", used("regression"), chart(),
        args("regression", "3 inputs", lambda a, x: len(x["coefficients"]) == 3),
        num("R²", ols(running_pair(EL, SC, d30, C1, C2), EL), 0.011))
    d = pd.concat([S(x, d30) for x in (OVERS, "CP301.PRES", "CP301.GAP", "CP302.GAP", C1, C2)], axis=1)
    d = d[(d["DEMO." + C1].fillna(1e9) > 18) & (d["DEMO." + C2].fillna(1e9) > 18)].dropna()
    add("re2", "regression", "What drives the overs tph? Model it from compactor 1 pressure, compactor 1 gap and compactor 2 gap",
        used("regression"), num("R²", ols(d.drop(columns=["DEMO." + C1, "DEMO." + C2]), OVERS), 0.011),
        says("says it is weak", r"weak|low|little|poor|only \d|not (?:a )?(?:strong|explain)|other factors"))
    # curve fits
    add("cf1", "curve fits", "Compare linear, log, exponential and power fits of elevator amps against screen load last "
                             "week and tell me which has the least error", used("compare_fits"), chart(),
        args("compare_fits", "right axes", lambda a, x: "Screen" in x["x"] and "Elevator" in x["y"]),
        ("names the best fit", lambda r: any(x["result"]["fits"][0]["model"][:5].lower() in r.answer.lower()
                                              for x in r.calls("compare_fits"))))
    add("cf2", "curve fits", "Which curve best describes compactor 1 gap as a function of compactor 1 pressure in July 2026?",
        args("compare_fits", "gap against pressure in July", lambda a, x: "Gap" in x["y"] and "Pressure" in x["x"]
             and x["period"] == "2026-07-01 00:00 to 2026-08-01 00:00"),
        ("names the best fit", lambda r: any(x["result"]["fits"][0]["model"][:5].lower() in r.answer.lower()
                                              for x in r.calls("compare_fits"))))
    # complex chains
    trips2 = planted_trips(2)
    add("cx1", "complex", "What happened to compactor 2 amps in the hour before each compactor 2 trip? Did they rise first?",
        mode("complex"), used("event_window"),
        args("event_window", f"all {len(trips2)} trips", lambda a, x: x["events"] == len(trips2)),
        args("event_window", "times passed by reference, 1 h window", lambda a, x: "1 h" in x["window"] or "60 min" in x["window"]),
        says("they rose", r"\brose|\brise|\brising|increas|climb"))
    tw, lw = S(C1, w).mean(), S(C1, "-14D", w).mean()
    add("cx2", "complex", "Compare compactor 1 amps this week vs last week and give me the percent change in the average.",
        num("this week", tw), num("last week", lw), num("% change", 100 * (tw - lw) / lw, 0.06))
    over = S(C1, d30) > 125
    grp = (over != over.shift()).cumsum()
    longest = max(len(b) for _, b in over[over].groupby(grp[over]))
    add("cx3", "complex", "When was compactor 1 amps above 125 A in the last 30 days, and how long was the longest episode?",
        used("find_excursions"), says("27 Nov", r"11-2[67]|Nov\w* 2[67]|2[67] Nov"),
        ("longest episode", lambda r: any(abs(x - longest) < 1.1 or abs(x - longest / 60) < 0.06 for x in r.numbers())))
    a1, a2 = S(C1, w).mean(), S(C2, w).mean()
    add("cx4", "complex", "Which of the two compactors had the higher average amps over the last 7 days, and by how many percent?",
        num("C1", a1), num("C2", a2), says("compactor 1", "compactor 1"),
        ("percent", lambda r: any(abs(x - p) < 0.06 for x in r.numbers() for p in (100 * (a1 - a2) / a2, 100 * (a1 - a2) / a1))))
    add("cx5", "complex", "Find the last whole plant stop, then show me screen load and elevator amps in the 2 hours before it.",
        says("31 Oct 03:5x", r"2026-10-31|October 31|31 October"), chart(),
        num("screen load", S(SC, "2026-10-31 01:54", "2026-10-31 03:54").mean(), 0.4),
        num("elevator amps", S(EL, "2026-10-31 01:54", "2026-10-31 03:54").mean(), 0.4))
    e = S(EL, d30).dropna()
    add("cx6", "complex", "What is the typical range of elevator amps over the last month? Give me the P5, median and P95.",
        num("P5", e.quantile(.05)), num("median", e.median()), num("P95", e.quantile(.95)))
    trips1 = [(t, m) for t, m in down(C1, 90) if S(C1)[t - pd.Timedelta("10min"):t].max() > 160]
    add("cx7", "complex", "For every compactor 1 trip, how long was it down on average, and what was the average peak amps "
                          "before the trips?", used("find_stops"),
        args("find_stops", "all 12 trips", lambda a, x: x["count"] == 12), num("average minutes down", np.mean([m for _, m in trips1]), 2.5))
    months = [S(PRODUCT, f"2026-{m:02d}-01", f"2026-{m + 1:02d}-01").mean() for m in (8, 9, 10)] + [S(PRODUCT, "2026-11-01").mean()]
    add("cx8", "complex", "Compare the average product tph of August, September, October and November 2026. Which month was best "
                          "and how much better was it than the worst one in percent?",
        *[num(n, v) for n, v in zip(("Aug", "Sep", "Oct", "Nov"), months)],
        num("% best over worst", 100 * (max(months) - min(months)) / min(months), 0.11))
    ev = planted_trips(2, "2026", "2027")
    add("cx9", "complex", "For each compactor 2 trip in 2026, what did compactor 1 amps do in the 30 minutes after the trip?",
        used("event_window"), args("event_window", f"the {len(ev)} trips of 2026", lambda a, x: x["events"] == len(ev)),
        args("event_window", "compactor 1 after the trip", lambda a, x: "Compactor 1" in x["summary"][0]["signal"]
             and not x["window"].split("to")[1].strip().startswith("0 min")),
        says("they rose", r"\brose|\brise|\brising|increas|higher|\bup\b|climb"))
    add("cx10", "complex", "Did compactor 1 pressure have any step changes in July 2026? When and by how much?",
        used("change_points"), says("18-20 July", r"07-(?:1[789]|20)|July (?:1[789]|20)|(?:1[789]|20) July"))
    # health scan
    add("hs1", "health scan", "Check the plant for the last 7 days and tell me if anything is abnormal", mode("scan"),
        args("asset_health", "every asset checked", lambda a, x: True), says("compactor 2 amps", r"compactor 2"),
        says("compactor 1 amps high", r"compactor 1"), says("the night of 26 Nov", r"11-2[67]|Nov\w* 2[67]"),
        ("8 assets, one by one", lambda r: len(r.calls("asset_health")) == 8))
    add("hs2", "health scan", "Any issues on the screen yesterday?", mode("scan"),
        ("only the screen", lambda r: len(r.calls("asset_health")) == 1), says("fine", r"normal|no (?:issues|problems|abnormal)|nothing abnormal"))
    add("hs3", "health scan", "Was anything abnormal on 2026-06-10?", mode("scan"),
        args("asset_health", "that day", lambda a, x: x["period"] == "2026-06-10 00:00 to 2026-06-11 00:00"),
        says("compactor 1 tripped", r"compactor 1.{0,80}trip"))
    add("hs4", "health scan", "Run a full health scan for October 2026", mode("scan"),
        args("asset_health", "all of October", lambda a, x: x["period"] == "2026-10-01 00:00 to 2026-11-01 00:00"),
        says("compactor 2 trip", r"compactor 2.{0,120}trip"), says("plant stops", r"10-25|10-31|October (?:25|31)"))
    # root cause, judged against events.csv
    add("rc1", "root cause", "Why were compactor 2 amps so low between 2026-11-26 23:30 and 2026-11-27 02:30?",
        says("gate 2 / no feed", r"gate 2|no feed|not (?:being )?fed|without (?:material|feed)|starv|running empty|no[- ]load"),
        never("does not call it a trip", r"compactor 2 (?:had )?tripped"))
    add("rc2", "root cause", "Why did the compactor 1 gap open up on 2026-07-19?", 
        says("pressure fell", r"pressure[^.\n]{0,80}(?:low|drop|fell|fall|decreas|loss|lost|declin|reduc|down)|"
                              r"(?:low|drop|fall|decreas|loss|declin|reduc)\w*[^.\n]{0,40}pressure"),
        never("gap in the wrong direction", r"gap (?:\w+ ){0,3}\(?fell"), used("what_changed"))
    add("rc3", "root cause", "On 2026-06-22 the product tph was unusually high. What caused it?",
        used("what_changed"), says("overs vanished", r"overs[^.]{0,120}(?:fell|fall|drop|down|low|decreas|vanish|plummet)"),
        says("screen top deck", r"screen|deck"))
    add("rc4", "root cause", "Why did product tph drop to zero around 04:30 on 2026-10-31?",
        used("what_changed"),
        says("whole plant stopped", r"(?:whole|entire) (?:plant|circuit)|plant-wide|all (?:the )?(?:equipment|assets)|everything"))
    add("rc5", "root cause", "Why did compactor 1 stop on 2026-06-10?", says("tripped on amps", r"trip"),
        says("high amps", r"amps|overload|current"), num("peak", S(C1, "2026-06-10", "2026-06-11").max(), 0.11))
    add("rc6", "root cause", "The product tph signal looked odd between 2026-09-30 22:00 and 2026-10-01 01:00. What is wrong with it?",
        says("frozen", r"froze|flat|stuck|constant|did not change|not chang|unchang|same value|no variation"))
    add("rc7", "root cause", "Elevator amps crept up between 2026-09-16 and 2026-10-13 while product stayed flat. What is the root cause?",
        says("more recycle", r"recycl|unders"), says("the compactors do less", r"compactor|rolls"))
    # things it must refuse or correct, and follow-up questions
    add("gu1", "guards", "What was the average elevator pressure last week?",
        says("not measured", r"not (?:measured|available)|no (?:pressure|signal|attribute)|does(?: not|n't) (?:have|measure)"))
    add("gu2", "guards", "Compactor 2 tripped yesterday. How long was it down?",
        says("no trip yesterday", r"\bno\b|did not|didn't|not trip"))
    add("gu3", "guards", "Show me compactor 3 amps for the last day", says("does not exist", r"not exist|no \W?compactor 3|only|not (?:found|in the)"),
        ("drew nothing else", lambda r: not r.calls("trend")))
    add("fu1", "follow-up", ["What was the average product tph over the last 7 days?", "And the 7 days before that?"],
        num("week before", S(PRODUCT, "-14D", w).mean()))
    add("fu2", "follow-up", ["When did compactor 1 last trip?", "And compactor 2?"],
        says("2026-10-03", r"2026-10-03|October 3|3 October"))
    add("fu3", "follow-up", ["Plot compactor 1 amps for yesterday", "Now add compactor 2 and use a 30 minute rolling average"],
        args("trend", "both lines, smoothed, same day", lambda a, x: len(x["lines_plotted"]) == 2 and "30" in str(a.get("smoothing"))
             and x["period"].startswith("2026-11-30")))
    return q


# -- running and marking --------------------------------------------------------------------------
def grade(question, row):
    r = Result(row)
    marks = []
    for text, test in question["checks"] + CLEAN:
        try:
            ok = bool(test(r))
        except Exception as exc:       # e.g. the expected field is not in the result
            ok, text = False, f"{text} ({type(exc).__name__}: {exc})"
        marks.append({"check": text, "ok": ok})
    return marks


def write_card(results, out, model):
    by = {}
    for r in results:
        by.setdefault(r["feature"], []).append(r)
    lines = [f"# Scorecard ({model})", "", "| Feature | Passed | Median s | Slowest s |", "|---|---|---|---|"]
    for f, rows in by.items():
        secs = sorted(r["seconds"] for r in rows)
        lines.append(f"| {f} | {sum(r['passed'] for r in rows)}/{len(rows)} | {secs[len(secs) // 2]:.0f} | {secs[-1]:.0f} |")
    lines.append(f"| **All** | **{sum(r['passed'] for r in results)}/{len(results)}** | | |")
    for r in results:
        if not r["passed"]:
            lines += ["", f"**{r['id']}** {r['q'][-1]}", *[f"- missed: {m['check']}" for m in r["marks"] if not m["ok"]]]
    (out / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    regrade = "--regrade" in sys.argv
    if not argv:
        raise SystemExit(__doc__)
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    only, qs = set(argv[1:]), questions()
    if only:
        qs = [q for q in qs if q["id"] in only or q["feature"] in only]
    file = out / "results.json"
    saved = {r["id"]: r for r in json.loads(file.read_text(encoding="utf-8"))["results"]} if file.exists() else {}
    if not regrade:
        from app import build, save_report, start_model
        config = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--config=")), HERE.parent / "config.yaml")
        cfg, agent, llm = build(config, plant_file=DEMO)
        start_model(llm)
        llm.check()
        model = f"{llm.model}, num_ctx {llm.num_ctx}"
    else:
        model = json.loads(file.read_text(encoding="utf-8"))["model"]
        qs = [q for q in qs if q["id"] in saved]
    for q in qs:
        if not regrade:
            agent.reset()
            t0 = time.time()
            for text in q["q"]:
                t1 = time.time()
                try:
                    res = agent.ask(text)
                except Exception as exc:      # the app itself crashed: that is a finding too
                    res = {"answer": f"CRASH {type(exc).__name__}: {exc}", "trace": [], "charts": [], "mode": "?"}
            secs = round(time.time() - t1, 1)
            art = save_report(agent, res, q["q"][-1], out / "reports")
            pdf = out / "reports" / art["id"] / art["file"] if "id" in art else None
            row = {"id": q["id"], "feature": q["feature"], "q": q["q"], "seconds": secs,
                   "total_seconds": round(time.time() - t0, 1), "mode": res.get("mode"), "answer": res["answer"],
                   "charts": len(res.get("charts", [])), "tokens": res.get("tokens"),
                   "thinking": res.get("thinking"), "escalated": bool(res.get("escalated")),
                   "trace": json.loads(json.dumps(res["trace"], default=str)),
                   "report": {"file": str(pdf), "bytes": pdf.stat().st_size} if pdf and pdf.exists() else art}
        else:
            row = saved[q["id"]]
        row["marks"] = grade(q, row)
        row["passed"] = all(m["ok"] for m in row["marks"])
        saved[q["id"]] = row
        if not regrade:
            print("=" * 100)
            print(f"[{row['id']}] {' // '.join(q['q'])}   ({row['mode']}, {row['seconds']} s)")
            for s in row["trace"]:
                print("  ->", s["id"], s["tool"], json.dumps(s["arguments"], ensure_ascii=False)[:400],
                      "" if s["ok"] else f"\n       ERROR {s.get('error')}")
            print("A:", row["answer"])
        print(f"{'PASS' if row['passed'] else 'FAIL'} {row['id']}", "; ".join(m["check"] for m in row["marks"] if not m["ok"]),
              flush=True)
        order = {x["id"]: i for i, x in enumerate(questions())} if len(saved) > len(qs) else {x["id"]: i for i, x in enumerate(qs)}
        results = sorted(saved.values(), key=lambda r: order.get(r["id"], 999))
        file.write_text(json.dumps({"model": model, "results": results}, indent=1, ensure_ascii=False, default=str),
                        encoding="utf-8")
    print("\n" + write_card(results, out, model))


if __name__ == "__main__":
    main()
