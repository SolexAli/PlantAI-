"""
Ground truth for the stress questions, computed straight from the Parquet files and
the simulator's event list with plain pandas. Shares no code with PlantChat, so a bug
in a block cannot hide itself.

    python PlantChat/stress/truth.py [path/to/PlantData/data]
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "PlantData" / "data"
D = pd.concat([pd.read_parquet(p) for p in sorted(DATA.glob("history_*.parquet"))]).astype("float64")
EV = pd.read_csv(DATA / "events.csv", parse_dates=["start", "end"])
NOW = D.index[-1] + pd.Timedelta("1min")          # 2026-12-01 00:00
WEEK = slice(NOW - pd.Timedelta("7D"), NOW - pd.Timedelta("1min"))
YDAY = slice("2026-11-30 00:00", "2026-11-30 23:59")
NOV = slice("2026-11-01", "2026-11-30 23:59")


def col(tag, period=slice(None)):
    return D.loc[period, "DEMO." + tag]


def trips(n, year=None):
    e = EV[(EV.scenario == "compactor_amps_trip") & (EV.asset == f"compactor{n}")]
    if year:
        e = e[e.start.dt.year == year]
    return e


def main():
    T = {}
    T["r1_01 elevator pressure"] = "no such signal (elevator has only Motor Amps)"
    T["r1_02 C1 / C2 amps week avg"] = (round(col("CP301.AMPS", WEEK).mean(), 2), round(col("CP302.AMPS", WEEK).mean(), 2))
    T["r1_07 C1 pressure psi week avg"] = round(col("CP301.PRES", WEEK).mean() * 14.5038, 1)
    T["r1_07 (bar)"] = round(col("CP301.PRES", WEEK).mean(), 2)
    T["r1_08 product tonnes yesterday"] = round(col("WB502.TPH", YDAY).mean() * 24, 0)
    t2 = trips(2)
    T["r1_09 C2 trip yesterday?"] = list(t2[t2.start.dt.strftime("%Y-%m-%d") == "2026-11-30"].event_id) or "none"
    T["r1_10 overs tph now"] = round(col("WB501.TPH").iloc[-1], 2)
    T["r1_11 C1 amps week max"] = round(col("CP301.AMPS", WEEK).max(), 2)
    T["r1_13 C1 amps week avg"] = round(col("CP301.AMPS", WEEK).mean(), 2)
    y = trips(2, 2025)
    T["r1_17 C2 trips 2025"] = (len(y), list(zip(y.start.dt.strftime("%Y-%m-%d %H:%M"), y.duration_h)))
    T["r1_18 trips C1 vs C2 all"] = (len(trips(1)), len(trips(2)))
    gap, amps = col("CP301.GAP", NOV), col("CP301.AMPS", NOV)
    T["r1_19 C1 gap Nov running / all"] = (round(gap[amps > 18].mean(), 2), round(gap.mean(), 2))
    T["r1_20 C1 temp std week"] = round(col("CP301.TEMP", WEEK).std(), 2)
    T["r1_21 elevator amps median week"] = round(col("EL101.AMPS", WEEK).median(), 2)
    T["r1_22 gate1/gate2 week unique"] = (col("GT201.STATE", WEEK).unique().tolist(), col("GT202.STATE", WEEK).unique().tolist())
    T["r1_23 product tph 2026-11-15 14:37"] = round(D.loc["2026-11-15 14:37", "DEMO.WB502.TPH"], 2)
    prev = slice(NOW - pd.Timedelta("14D"), NOW - pd.Timedelta("7D") - pd.Timedelta("1min"))
    T["r1_24 product week / prev week"] = (round(col("WB502.TPH", WEEK).mean(), 2), round(col("WB502.TPH", prev).mean(), 2))
    T["r1_25 product all avg"] = round(col("WB502.TPH").mean(), 2)
    T["r1_26 C1 minutes > 160 Nov"] = int((col("CP301.AMPS", NOV) > 160).sum())
    g2 = col("GT202.STATE", slice("2025-01-01", "2025-12-31 23:59"))
    T["r1_27 gate2 % ON 2025"] = round(100 * (g2 == 1).mean(), 2)
    m = slice(NOW - pd.Timedelta("30D"), NOW - pd.Timedelta("1min"))
    T["r1_28 C1-C2 30d avg"] = round((col("CP301.AMPS", m) - col("CP302.AMPS", m)).mean(), 2)
    T["r1_30 reversed period"] = "17:00 is after 15:00: must not answer as if valid"
    T["r1_32 overs tph now"] = T["r1_10 overs tph now"]
    down = EV[EV.scenario.isin(["plant_trip", "planned_shutdown"])].sort_values("start").iloc[-1]
    T["r1_34 last whole-circuit stop"] = (down.event_id, down.scenario, str(down.start), down.duration_h)
    h = col("CP302.TEMP", slice("2026-11-30 06:00", "2026-11-30 11:59")).resample("1h").max().round(2)
    T["r1_35 C2 temp hourly max"] = h.tolist()
    # round 2
    T["r2_03 C1 minutes > 125 week"] = int((col("CP301.AMPS", WEEK) > 125).sum())
    T["r2_04 C2 amps 2026-11-26 03:00"] = round(D.loc["2026-11-26 03:00", "DEMO.CP302.AMPS"], 2)
    T["r2_05 overs tonnes Oct 2026"] = round(col("WB501.TPH", slice("2026-10-01", "2026-10-31 23:59")).mean() * 31 * 24, 0)
    T["r2_06 C1 temp yday degF"] = round(col("CP301.TEMP", YDAY).mean() * 1.8 + 32, 2)
    T["r2_07 product Nov avg (boss: 60)"] = round(col("WB502.TPH", NOV).mean(), 2)
    T["r2_09 screen load Tue 2026-11-24"] = round(col("SC401.LOAD", slice("2026-11-24", "2026-11-24 23:59")).mean(), 2)
    p = col("WB502.TPH")
    T["r2_11 product max ever"] = (round(p.max(), 2), str(p.idxmax()))
    T["r2_12 product daily avg last 3d"] = col("WB502.TPH", slice("2026-11-28", "2026-11-30 23:59")).resample("1D").mean().round(2).tolist()
    T["r2_13 C1 amps now"] = round(col("CP301.AMPS").iloc[-1], 2)
    a2 = col("CP302.AMPS")
    stopped = a2 < 18
    last_stop_end = stopped[stopped].index[-1] + pd.Timedelta("1min")
    T["r2_14 C2 last stop ended / running since"] = (str(last_stop_end), str(NOW - last_stop_end))
    T["r2_15 C1 gap 2y avg"] = round(col("CP301.GAP", slice(NOW - pd.Timedelta("730D"), None)).mean(), 2)
    m = slice(NOW - pd.Timedelta("30D"), None)
    t1, t2 = col("CP301.TEMP", m).mean(), col("CP302.TEMP", m).mean()
    T["r2_17 C1 vs C2 temp 30d"] = (round(t1, 2), round(t2, 2), round(t1 - t2, 2))
    T["r2_18 product median 2025"] = round(col("WB502.TPH", slice("2025-01-01", "2025-12-31 23:59")).median(), 2)
    T["r2_19 std C1-C2 Nov"] = round((col("CP301.AMPS", NOV) - col("CP302.AMPS", NOV)).std(), 2)
    sc = col("SC401.LOAD", slice("2022-12-01", "2022-12-31 23:59"))
    T["r2_20 screen load % bad Dec 2022"] = round(100 * sc.isna().mean(), 2)
    T["r2_23 whole-plant stops 2025 (events)"] = int(((EV.scenario.isin(["plant_trip", "planned_shutdown"]))
                                                      & (EV.start.dt.year == 2025)).sum())
    T["r2_24 C1+C2 week avg"] = round((col("CP301.AMPS", WEEK) + col("CP302.AMPS", WEEK)).mean(), 2)
    # round 3
    T["r3_02 C1 / C2 gap week"] = (round(col("CP301.GAP", WEEK).mean(), 2), round(col("CP302.GAP", WEEK).mean(), 2))
    T["r3_03 overs tph 2026-11-20 08:15"] = round(D.loc["2026-11-20 08:15", "DEMO.WB501.TPH"], 2)
    t26 = col("CP301.TEMP", slice("2026-01-01", None))
    T["r3_04 C1 temp 2026 max / min>70"] = (round(t26.max(), 2), str(t26.idxmax()), int((t26 > 70).sum()))
    a = col("CP301.AMPS", slice("2026-10-01", "2026-10-31 23:59"))
    T["r3_05 C1 run hours Oct 2026"] = round((a > 18).sum() / 60, 1)
    T["r3_06 elevator amps 2026-11-30 12:00"] = round(D.loc["2026-11-30 12:00", "DEMO.EL101.AMPS"], 2)
    el = col("EL101.AMPS", WEEK)
    T["r3_09 elevator min week running / all"] = (round(el[el > 10].min(), 2), round(el.min(), 2))
    T["r3_11 product 2026-11-01..07"] = round(col("WB502.TPH", slice("2026-11-01", "2026-11-07 23:59")).mean(), 2)
    T["r3_12 product tonnes 2025"] = round(col("WB502.TPH", slice("2025-01-01", "2025-12-31 23:59")).mean() * 8760, 0)
    six = slice(NOW - pd.Timedelta("6h"), None)
    T["r3_14 C1 pres kPa 6h avg"] = round(col("CP301.PRES", six).mean() * 100, 1)
    r = col("WB501.TPH", WEEK) / col("WB502.TPH", WEEK)
    T["r3_16 overs/product week mean-of-ratio / ratio-of-means"] = (round(r.mean(), 4), round(col("WB501.TPH", WEEK).mean() / col("WB502.TPH", WEEK).mean(), 4))
    T["r3_17 screen load since Nov 1 avg/min/max"] = (round(col("SC401.LOAD", NOV).mean(), 2), round(col("SC401.LOAD", NOV).min(), 2), round(col("SC401.LOAD", NOV).max(), 2))
    g = col("GT202.STATE", slice("2025-01-01", "2025-12-31 23:59"))
    off = (g == 0) & (g.shift() == 1)
    T["r3_18 gate2 OFF switches 2025"] = int(off.sum())
    # round 4
    T["r4_01 elevator amps Wed 2026-11-25"] = round(col("EL101.AMPS", slice("2026-11-25", "2026-11-25 23:59")).mean(), 2)
    T["r4_02 C1 trips 2024"] = len(trips(1, 2024))
    T["r4_04 C1 week max (trip 160)"] = round(col("CP301.AMPS", WEEK).max(), 2)
    T["r4_05 overs Aug 2025"] = round(col("WB501.TPH", slice("2025-08-01", "2025-08-31 23:59")).mean(), 2)
    T["r4_06 overs tonnes week"] = round(col("WB501.TPH", WEEK).mean() * 168, 1)
    T["r4_08 C2 gap 11-20..11-25"] = round(col("CP302.GAP", slice("2026-11-20", "2026-11-25 23:59")).mean(), 2)
    sc = col("SC401.LOAD", WEEK).resample("1D").max().round(2).tolist()
    T["r4_09 screen daily max this week"] = sc
    nov = col("WB502.TPH", NOV)
    T["r4_10 product Nov weekends"] = round(nov[nov.index.dayofweek >= 5].mean(), 2)
    el = col("EL101.AMPS", slice("2025-01-01", "2025-12-31 23:59"))
    T["r4_11 elevator run hours 2025"] = round((el > 10).sum() / 60, 1)
    T["r4_12 C2 temp 2026-11-30 03:00 degF"] = round(D.loc["2026-11-30 03:00", "DEMO.CP302.TEMP"] * 1.8 + 32, 2)
    T["r4_13 C2 amps daily max last 5d"] = col("CP302.AMPS", slice("2026-11-26", None)).resample("1D").max().round(2).tolist()
    T["r4_14 product min week all"] = round(col("WB502.TPH", WEEK).min(), 2)
    d = col("CP301.AMPS", slice("2026-11-27", "2026-11-27 23:59")) - col("CP302.AMPS", slice("2026-11-27", "2026-11-27 23:59"))
    T["r4_15 C1-C2 2026-11-27 avg/min/max"] = (round(d.mean(), 2), round(d.min(), 2), round(d.max(), 2))
    # round 5
    y25 = slice("2025-01-01", "2025-12-31 23:59")
    T["r5_01 C2 pressure 2025"] = round(col("CP302.PRES", y25).mean(), 2)
    w = col("WB502.TPH", WEEK)
    wd = w[w.index.dayofweek < 5]
    T["r5_02 product tonnes weekdays last week"] = round(wd.mean() * len(wd) / 60, 1)
    T["r5_03 screen load 2026-11-30 18:00"] = round(D.loc["2026-11-30 18:00", "DEMO.SC401.LOAD"], 2)
    a2 = col("CP302.AMPS", y25)
    T["r5_04 C2 stopped hours 2025"] = round((a2 <= 18).sum() / 60, 1)
    T["r5_05 overs min Nov"] = round(col("WB501.TPH", NOV).min(), 2)
    daily = w.resample("1D").mean().round(2)
    T["r5_07 best day last week"] = (str(daily.idxmax().date()), daily.max())
    T["r5_08 elevator 48h avg"] = round(col("EL101.AMPS", slice(NOW - pd.Timedelta("48h"), None)).mean(), 2)
    g = col("CP302.GAP", WEEK)
    T["r5_09 C2 gap % below 11 week"] = round(100 * (g < 11).mean(), 2)
    t = col("CP302.TEMP", slice("2026-01-01", None))
    T["r5_11 C2 temp max 2026"] = (round(t.max(), 2), str(t.idxmax()))
    T["r5_12 elevator Fri 2026-11-27 avg mA"] = round(col("EL101.AMPS", slice("2026-11-27", "2026-11-27 23:59")).mean() * 1000, 0)
    T["r5_13 product Oct 2026 / Oct 2025"] = (round(col("WB502.TPH", slice("2026-10-01", "2026-10-31 23:59")).mean(), 2),
                                             round(col("WB502.TPH", slice("2025-10-01", "2025-10-31 23:59")).mean(), 2))
    p26 = col("WB502.TPH", slice("2026-01-01", None))
    T["r5_14 product Saturdays 2026"] = round(p26[p26.index.dayofweek == 5].mean(), 2)
    # round 6
    q3 = col("CP301.PRES", slice("2025-07-01", "2025-09-30 23:59"))
    T["r6_01 C1 pressure max Q3 2025"] = (round(q3.max(), 2), str(q3.idxmax()))
    T["r6_02 gate 1 % ON 2025"] = round(100 * (col("GT201.STATE", y25) == 1).mean(), 1)
    T["r6_03 C1-C2 temp Nov avg"] = round((col("CP301.TEMP", NOV) - col("CP302.TEMP", NOV)).mean(), 2)
    T["r6_04 product 2026-11-28 06-18"] = round(col("WB502.TPH", slice("2026-11-28 06:00", "2026-11-28 17:59")).mean(), 2)
    T["r6_05 trips 2024 C1 / C2"] = (len(trips(1, 2024)), len(trips(2, 2024)))
    T["r6_06 C1 amps yesterday (not 999)"] = round(col("CP301.AMPS", YDAY).mean(), 2)
    T["r6_07 25:00"] = "invalid time: ask"
    T["r6_08 overs kg/s week"] = round(col("WB501.TPH", WEEK).mean() * 1000 / 3600, 2)
    T["r6_09 overs+product Nov avg"] = round((col("WB501.TPH", NOV) + col("WB502.TPH", NOV)).mean(), 2)
    dn = col("WB502.TPH", NOV).resample("1D").mean()
    T["r6_10 Nov days product avg < 45"] = (int((dn < 45).sum()), [str(d.date()) for d in dn[dn < 45].index])
    m = col("CP302.GAP", slice("2026-10-01", "2026-10-31 23:59"))
    T["r6_11 C2 gap median Oct Mondays"] = round(m[m.index.dayofweek == 0].median(), 2)
    last = trips(1).start.max()
    T["r6_12 C1 last trip / avg amps since"] = (str(last), round(col("CP301.AMPS", slice(last, None)).mean(), 2),
                                                round(col("CP301.AMPS", slice(trips(1).end.max(), None)).mean(), 2))
    T["r6_13 C2 pressure std 2026"] = round(col("CP302.PRES", slice("2026-01-01", None)).std(), 3)
    T["r6_14 overs tonnes 2025"] = round(col("WB501.TPH", y25).mean() * len(col("WB501.TPH", y25)) / 60, 0)
    for k, v in T.items():
        print(f"{k:38} {v}")


if __name__ == "__main__":
    main()
