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
    for k, v in T.items():
        print(f"{k:38} {v}")


if __name__ == "__main__":
    main()
