"""
Simulate years of 1-minute history for the demo compaction circuit.

    python demo/simulate.py              # full history from plant.yaml (4 years)
    python demo/simulate.py --days 60    # quick test run

Circuit (see plant.yaml):
    fresh feed + unders -> Feed Elevator -> Gate 1 / Gate 2 -> Compactor 1 / 2
    -> Screen -> overs  -> Overs weighbelt
              -> mids   -> Product weighbelt
              -> unders -> back to the Feed Elevator (recycle)

Outputs (in data/):
    history_<year>.parquet   one column per PI tag, one row per minute
    events.csv / events.json ground truth: every planted event with times,
                             affected tags, expected signature and measured change
    shifts.csv               which crew was on shift when

How the physics works, in short:
  * Mass balance: at steady state  fresh feed = product + overs.
    The elevator carries  fresh feed / (1 - recycled fraction).
  * The recycled (unders) fraction gets worse when a compactor's gap opens,
    its pressure drops or its rolls lose grip. More recycle = more load on the
    elevator and compactors = higher amps, while product stays the same.
  * Amps follow load and pressure. Gap opens with more feed, less pressure and
    roll wear. Temperature follows amps slowly plus the ambient temperature.
  * Material takes a few minutes to move between units (lag_min in plant.yaml).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"

MIN_PER_HOUR = 60
MIN_PER_DAY = 24 * 60


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def delay(x, minutes):
    """Shift an array later in time by a number of minutes (transport lag)."""
    if minutes <= 0:
        return x.copy()
    return np.concatenate([np.full(minutes, x[0]), x[:-minutes]])


def smooth(x, minutes):
    """First-order lag filter (like a tank or a thermal mass)."""
    return pd.Series(x).ewm(alpha=1.0 / minutes, adjust=False).mean().to_numpy()


def slow_noise(rng, n, minutes, std):
    """Random wander that changes over roughly `minutes` (AR(1) noise)."""
    white = rng.normal(0, 1, n)
    wander = smooth(white, minutes)
    return wander / wander.std() * std


def ramp(n_steps, end_value, start_value=0.0):
    return np.linspace(start_value, end_value, n_steps)


class Calendar:
    """Keeps track of booked time windows so events do not pile on top of each other."""

    def __init__(self, rng, n_minutes):
        self.rng = rng
        self.n = n_minutes
        self.lanes = {}

    def is_free(self, lane, start, end, margin=12 * MIN_PER_HOUR):
        for s, e in self.lanes.get(lane, []):
            if start < e + margin and end + margin > s:
                return False
        return True

    def add(self, lane, start, end):
        self.lanes.setdefault(lane, []).append((start, end))

    def find_slot(self, duration, lanes):
        """Random start time where [start, start+duration) is free in all lanes."""
        for _ in range(500):
            start = int(self.rng.integers(2 * MIN_PER_DAY, self.n - duration - MIN_PER_DAY))
            if all(self.is_free(lane, start, start + duration) for lane in lanes):
                return start
        return None


def uniform(rng, low_high):
    low, high = low_high
    return float(rng.uniform(low, high))


# ---------------------------------------------------------------------------
# 1. Plan the events (when does what happen)
# ---------------------------------------------------------------------------

def plan_events(cfg, rng, n, years):
    sc = cfg["scenarios"]
    cal = Calendar(rng, n)
    events = []

    def add_event(kind, asset, start, end, peak=None, **details):
        events.append(dict(kind=kind, asset=asset, start=int(start), end=int(end),
                           peak=peak if peak else (int(start), int(end)), details=details))

    def count(name):
        return int(round(sc[name]["per_year"] * years))

    # Planned shutdowns on a fixed rhythm (with a few days of jitter).
    p = sc["planned_shutdown"]
    t = 60 * MIN_PER_DAY
    while t < n - 3 * MIN_PER_DAY:
        start = t + int(rng.integers(-3, 4)) * MIN_PER_DAY + 6 * MIN_PER_HOUR
        dur = int(uniform(rng, p["duration_h"]) * MIN_PER_HOUR)
        cal.add("ops", start, start + dur)
        cal.add("planned", start, start + dur)
        add_event("planned_shutdown", "circuit", start, start + dur)
        t += p["every_days"] * MIN_PER_DAY

    # Long, slow problems first (they need the most room).
    p = sc["compaction_loss"]
    for i in range(count("compaction_loss")):
        ramp_len = int(uniform(rng, p["ramp_days"]) * MIN_PER_DAY)
        rep_len = int(uniform(rng, p["repair_h"]) * MIN_PER_HOUR)
        total = ramp_len + rep_len
        start = cal.find_slot(total, ["drift", "planned", "feed"])
        if start is None:
            continue
        rep_start = start + ramp_len
        if not cal.is_free("ops", rep_start, start + total):
            continue
        comp = int(rng.integers(1, 3))
        cal.add("drift", start, start + total)
        cal.add("ops", rep_start, start + total)
        add_event("compaction_loss", f"compactor{comp}", start, start + total,
                  peak=(rep_start - 2 * MIN_PER_DAY, rep_start),
                  compactor=comp, extra_unders=round(uniform(rng, p["extra_unders"]), 3),
                  repair_start=rep_start)

    p = sc["weighbelt_calibration_drift"]
    for i in range(count("weighbelt_calibration_drift")):
        dur = int(uniform(rng, p["duration_days"]) * MIN_PER_DAY)
        start = cal.find_slot(dur, ["drift", "feed"])
        if start is None:
            continue
        belt = ["overs_tph", "product_tph"][int(rng.integers(0, 2))]
        cal.add("drift", start, start + dur)
        add_event("weighbelt_calibration_drift", belt, start, start + dur,
                  peak=(start + dur - 2 * MIN_PER_DAY, start + dur),
                  sim=belt, end_factor=round(uniform(rng, p["end_factor"]), 3))

    p = sc["feed_rate_campaign"]
    for i in range(count("feed_rate_campaign")):
        dur = int(uniform(rng, p["duration_days"]) * MIN_PER_DAY)
        start = cal.find_slot(dur, ["drift", "feed"])
        if start is None:
            continue
        cal.add("feed", start, start + dur)
        add_event("feed_rate_campaign", "circuit", start, start + dur,
                  feed_factor=round(uniform(rng, p["feed_factor"]), 3))

    # Shorter operating problems.
    p = sc["hydraulic_pressure_loss"]
    for i in range(count("hydraulic_pressure_loss")):
        ramp_len = int(uniform(rng, p["ramp_h"]) * MIN_PER_HOUR)
        rep_len = int(uniform(rng, p["repair_h"]) * MIN_PER_HOUR)
        start = cal.find_slot(ramp_len + rep_len, ["ops", "drift"])
        if start is None:
            continue
        comp = int(rng.integers(1, 3))
        end = start + ramp_len + rep_len
        cal.add("ops", start, end)
        add_event("hydraulic_pressure_loss", f"compactor{comp}", start, end,
                  peak=(start + ramp_len - 3 * MIN_PER_HOUR, start + ramp_len),
                  compactor=comp, pressure_factor=round(uniform(rng, p["pressure_factor"]), 3),
                  repair_start=start + ramp_len)

    p = sc["screen_blinding"]
    for i in range(count("screen_blinding")):
        ramp_len = int(uniform(rng, p["ramp_h"]) * MIN_PER_HOUR)
        rep_len = int(uniform(rng, p["cleaning_h"]) * MIN_PER_HOUR)
        start = cal.find_slot(ramp_len + rep_len, ["ops", "drift"])
        if start is None:
            continue
        end = start + ramp_len + rep_len
        cal.add("ops", start, end)
        add_event("screen_blinding", "screen", start, end,
                  peak=(start + ramp_len - 2 * MIN_PER_HOUR, start + ramp_len),
                  blinded_fraction=round(uniform(rng, p["blinded_fraction"]), 3),
                  repair_start=start + ramp_len)

    p = sc["torn_top_deck"]
    for i in range(count("torn_top_deck")):
        dur = int(uniform(rng, p["duration_h"]) * MIN_PER_HOUR)
        rep_len = int(uniform(rng, p["repair_h"]) * MIN_PER_HOUR)
        start = cal.find_slot(dur + rep_len, ["ops", "drift"])
        if start is None:
            continue
        cal.add("ops", start, start + dur + rep_len)
        add_event("torn_top_deck", "screen", start, start + dur + rep_len,
                  peak=(start + 30, start + dur), repair_start=start + dur)

    p = sc["gate_stuck"]
    for i in range(count("gate_stuck")):
        dur = int(uniform(rng, p["duration_h"]) * MIN_PER_HOUR)
        start = cal.find_slot(dur, ["ops", "drift"])
        if start is None:
            continue
        gate = int(rng.integers(1, 3))
        cal.add("ops", start, start + dur)
        add_event("gate_stuck", f"gate{gate}", start, start + dur,
                  peak=(start + 15, start + dur), gate=gate)

    p = sc["compactor_amps_trip"]
    for i in range(count("compactor_amps_trip")):
        spike = int(uniform(rng, p["spike_min"]))
        down = int(uniform(rng, p["down_min"]))
        start = cal.find_slot(spike + down, ["ops"])
        if start is None:
            continue
        comp = int(rng.integers(1, 3))
        cal.add("ops", start, start + spike + down)
        add_event("compactor_amps_trip", f"compactor{comp}", start, start + spike + down,
                  peak=(start + spike, start + spike + down),
                  compactor=comp, trip_time=start + spike,
                  peak_amps=round(uniform(rng, p["peak_amps"]), 1))

    p = sc["plant_trip"]
    for i in range(count("plant_trip")):
        dur = int(uniform(rng, p["duration_min"]))
        start = cal.find_slot(dur, ["ops"])
        if start is None:
            continue
        cal.add("ops", start, start + dur)
        add_event("plant_trip", "circuit", start, start + dur)

    # Instrument problems (kept away from process events so each one is clean).
    for name, unit in [("sensor_flatline", "duration_h"), ("sensor_bad_values", "duration_min")]:
        p = sc[name]
        scale = MIN_PER_HOUR if unit == "duration_h" else 1
        for i in range(count(name)):
            dur = int(uniform(rng, p[unit]) * scale)
            start = cal.find_slot(dur, ["ops", "sensor"])
            if start is None:
                continue
            sim = p["tags"][int(rng.integers(0, len(p["tags"])))]
            cal.add("sensor", start, start + dur)
            add_event(name, sim, start, start + dur, sim=sim)

    events.sort(key=lambda ev: ev["start"])
    return events


# ---------------------------------------------------------------------------
# 2. Turn the events into minute-by-minute "state" of the plant
# ---------------------------------------------------------------------------

def build_states(events, n):
    s = dict(
        plant_running=np.ones(n, bool),
        comp_ok=[np.ones(n, bool), np.ones(n, bool)],      # compactor allowed to run
        gate_stuck=[np.zeros(n, bool), np.zeros(n, bool)],  # gate shows ON but is closed
        pressure_factor=[np.ones(n), np.ones(n)],
        extra_unders=[np.zeros(n), np.zeros(n)],
        blinded=np.zeros(n),
        torn_top=np.zeros(n),
        feed_factor=np.ones(n),
        roll_changes=[[0], [0]],
    )
    for ev in events:
        k, a, b, d = ev["kind"], ev["start"], ev["end"], ev["details"]
        if k in ("planned_shutdown", "plant_trip"):
            s["plant_running"][a:b] = False
            if k == "planned_shutdown":
                s["roll_changes"][0].append(b)
                s["roll_changes"][1].append(b)
        elif k == "compactor_amps_trip":
            c = d["compactor"] - 1
            s["comp_ok"][c][d["trip_time"]:b] = False
        elif k == "compaction_loss":
            c, r = d["compactor"] - 1, d["repair_start"]
            # grip loss gets worse faster towards the end (quadratic ramp)
            s["extra_unders"][c][a:r] = d["extra_unders"] * np.linspace(0, 1, r - a) ** 2
            s["comp_ok"][c][r:b] = False
            s["roll_changes"][c].append(b)
        elif k == "hydraulic_pressure_loss":
            c, r = d["compactor"] - 1, d["repair_start"]
            s["pressure_factor"][c][a:r] = ramp(r - a, d["pressure_factor"], 1.0)
            s["comp_ok"][c][r:b] = False
        elif k == "screen_blinding":
            r = d["repair_start"]
            s["blinded"][a:r] = ramp(r - a, d["blinded_fraction"])
            s["plant_running"][r:b] = False
        elif k == "torn_top_deck":
            r = d["repair_start"]
            s["torn_top"][a:r] = 0.92
            s["plant_running"][r:b] = False
        elif k == "gate_stuck":
            s["gate_stuck"][d["gate"] - 1][a:b] = True
        elif k == "feed_rate_campaign":
            s["feed_factor"][a:b] = d["feed_factor"]
    return s


def crew_schedule(index, shift_start_hour):
    """Classic 2 days / 2 nights / 4 off rotation with crews A-D."""
    shifted = index - pd.Timedelta(hours=shift_start_hour)
    day_no = (shifted - shifted[0].normalize()).days.to_numpy()
    is_night = shifted.hour.to_numpy() >= 12
    block = day_no // 2
    crew_no = np.where(is_night, block - 1, block) % 4
    return np.array(list("ABCD"))[crew_no], is_night


def roll_wear(change_times, n, rng, mm_per_quarter):
    """Gap creep since the last roll change (mm). Each roll set wears at its own rate."""
    wear = np.zeros(n)
    times = sorted(set(change_times)) + [n]
    quarter = 91 * MIN_PER_DAY
    for a, b in zip(times[:-1], times[1:]):
        rate = uniform(rng, mm_per_quarter) / quarter
        wear[a:b] = rate * np.arange(b - a)
    return wear


# ---------------------------------------------------------------------------
# 3. Physics: from plant state to process values
# ---------------------------------------------------------------------------

def simulate_process(cfg, plant, states, index, rng):
    n = len(index)
    no = cfg["normal_operation"]
    lag = {(l["from"], l["to"]): l["lag_min"] for l in plant["links"]}
    lag_gate_to_comp = lag[("GT201", "CP301")]
    lag_comp_to_screen = lag[("CP301", "SC401")]
    lag_screen_to_overs = lag[("SC401", "WB501")]
    lag_screen_to_product = lag[("SC401", "WB502")]
    recycle_lag = lag[("SC401", "EL101")]

    P0, G0, U0, O0 = no["pressure_bar"], no["gap_mm"], no["unders_fraction"], no["overs_fraction"]
    C0 = no["fresh_feed_tph"] / (1 - U0) / 2  # normal feed per compactor

    # --- fresh feed: setpoint x crew habit x night x campaigns x ore variability
    crew, is_night = crew_schedule(index, no["shift_start_hour"])
    crew_factor = pd.Series(crew).map(no["crew_feed_factor"]).to_numpy()
    night_factor = np.where(is_night, no["night_feed_factor"], 1.0)
    ore = 1 + slow_noise(rng, n, 6 * MIN_PER_HOUR, 0.03)
    feed = no["fresh_feed_tph"] * crew_factor * night_factor * states["feed_factor"] * ore
    feed = feed + slow_noise(rng, n, 10, 1.0)

    run = states["plant_running"]
    comp_running = [run & states["comp_ok"][c] for c in range(2)]
    gate_on = comp_running  # the gate closes when its compactor is not running
    flows = [comp_running[c] & ~states["gate_stuck"][c] for c in range(2)]
    n_running = comp_running[0].astype(int) + comp_running[1].astype(int)
    n_flowing = flows[0].astype(int) + flows[1].astype(int)

    # operators cut the feed when one compactor is down (they don't know about a stuck gate)
    feed = np.where(n_running == 2, feed,
                    np.where(n_running == 1, feed * no["single_compactor_feed_cut"], 0.0))
    feed = np.where(n_flowing == 0, 0.0, np.clip(feed, 0, None))
    share = [np.where(n_flowing > 0, flows[c] / np.maximum(n_flowing, 1), 0.0) for c in range(2)]
    share[0] = np.where(n_flowing == 2, 0.51, share[0])  # gates never split exactly 50/50
    share[1] = np.where(n_flowing == 2, 0.49, share[1])

    # --- hidden process variables
    hardness = slow_noise(rng, n, 2 * MIN_PER_DAY, 0.015)   # ore makes compaction harder/easier
    wear = [roll_wear(states["roll_changes"][c], n, rng, no["roll_wear_mm_per_quarter"]) for c in range(2)]
    pressure = [np.where(comp_running[c], P0 * states["pressure_factor"][c], 0.0) for c in range(2)]
    pressure = [pressure[c] + np.where(comp_running[c], slow_noise(rng, n, 30, 1.0), 0.0) for c in range(2)]

    def gap_of(c, comp_feed):
        g = G0 + 0.035 * (comp_feed - C0) - 0.08 * (pressure[c] - P0) + wear[c]
        return np.clip(g, 4.0, None)

    def unders_of(c, gap):
        return (U0 + hardness + 0.02 * (gap - G0) + 0.004 * (P0 - pressure[c])
                + states["extra_unders"][c])

    # --- solve the recycle loop: elevator = fresh feed / (1 - recycled fraction)
    elevator_ss = feed / (1 - U0)
    for _ in range(4):
        comp_feed = [elevator_ss * share[c] for c in range(2)]
        u_c = [unders_of(c, gap_of(c, comp_feed[c])) for c in range(2)]
        unders = np.where(n_flowing > 0,
                          (u_c[0] * comp_feed[0] + u_c[1] * comp_feed[1]) / np.maximum(elevator_ss, 1e-6),
                          U0)
        recycled = np.clip(unders * (1 - states["blinded"]), 0, 0.7)
        elevator_ss = feed / (1 - recycled)
    # the loop does not react instantly: the recycle takes a few minutes to come round
    elevator = smooth(elevator_ss, recycle_lag + 2)

    # --- each unit
    # a compactor feed chute takes at most ~90 t/h; any excess spills back to the elevator boot
    comp_feed = [np.minimum(delay(elevator, lag_gate_to_comp) * share[c], 90.0) for c in range(2)]
    gap = [np.where(comp_running[c], gap_of(c, comp_feed[c]), 0.5) for c in range(2)]
    comp_amps = [np.where(comp_running[c],
                          52 + 1.1 * comp_feed[c] * (np.maximum(pressure[c], 1) / P0) ** 0.8, 0.0)
                 for c in range(2)]

    month_angle = 2 * np.pi * (index.dayofyear.to_numpy() - 200) / 365.25
    hour_angle = 2 * np.pi * (index.hour.to_numpy() + index.minute.to_numpy() / 60 - 15) / 24
    ambient = 13 + 9 * np.cos(month_angle) + 3 * np.cos(hour_angle) + slow_noise(rng, n, MIN_PER_DAY, 2)
    comp_temp = [ambient + 0.30 * smooth(comp_amps[c], 40) for c in range(2)]

    screen_feed = delay(elevator, lag_gate_to_comp + lag_comp_to_screen)
    screen_load = np.where(screen_feed > 1, 28 + 0.36 * screen_feed + 25 * states["blinded"], 0.0)

    # What leaves the screen (not recycled) splits into overs and product.
    # Overs are a share of the fresh material, so extra recycle does NOT change overs or product.
    leaving = screen_feed * (1 - delay(recycled, lag_gate_to_comp + lag_comp_to_screen))
    overs_frac = O0 / (1 - U0) + slow_noise(rng, n, 8 * MIN_PER_HOUR, 0.012)
    overs_frac = overs_frac * (1 - states["torn_top"])   # torn top deck: overs fall into product
    overs = delay(leaving * overs_frac, lag_screen_to_overs)
    product = delay(leaving * (1 - overs_frac), lag_screen_to_product)

    elevator_amps = np.where(run, 21 + 0.39 * elevator, 0.0)

    values = dict(
        elevator_amps=elevator_amps,
        gate1_state=gate_on[0].astype(int), gate2_state=gate_on[1].astype(int),
        comp1_amps=comp_amps[0], comp2_amps=comp_amps[1],
        comp1_pressure=np.where(comp_running[0], pressure[0], 2.0),
        comp2_pressure=np.where(comp_running[1], pressure[1], 2.0),
        comp1_temp=comp_temp[0], comp2_temp=comp_temp[1],
        comp1_gap=gap[0], comp2_gap=gap[1],
        screen_load=screen_load, overs_tph=overs, product_tph=product,
    )
    hidden = dict(fresh_feed=feed, crew=crew)
    return values, hidden


# ---------------------------------------------------------------------------
# 4. Instruments: measurement noise, amps spikes and sensor faults
# ---------------------------------------------------------------------------

NOISE = dict(elevator_amps=0.8, comp1_amps=2.0, comp2_amps=2.0, comp1_pressure=0.8,
             comp2_pressure=0.8, comp1_temp=0.3, comp2_temp=0.3, comp1_gap=0.12,
             comp2_gap=0.12, screen_load=1.0, overs_tph=0.4, product_tph=1.0)


def apply_instruments(values, events, rng):
    for sim, std in NOISE.items():
        x = values[sim]
        on = x > 0.6
        values[sim] = np.where(on, x + rng.normal(0, std, len(x)), x)

    for ev in events:
        d, a, b = ev["details"], ev["start"], ev["end"]
        if ev["kind"] == "compactor_amps_trip":
            c, t = d["compactor"], d["trip_time"]
            amps = values[f"comp{c}_amps"]
            amps[a:t] = np.linspace(amps[a], d["peak_amps"], t - a) + rng.normal(0, 1.5, t - a)
            values[f"comp{c}_gap"][a:t] += np.linspace(0, 2.0, t - a)  # overfeed pushes the rolls apart
        elif ev["kind"] == "weighbelt_calibration_drift":
            values[d["sim"]][a:b] *= np.linspace(1.0, d["end_factor"], b - a)
        elif ev["kind"] == "sensor_flatline":
            values[d["sim"]][a:b] = values[d["sim"]][a]
        elif ev["kind"] == "sensor_bad_values":
            values[d["sim"]][a:b] = np.nan

    for sim in NOISE:
        values[sim] = np.where(values[sim] < 0, 0.0, values[sim])
    return values


# ---------------------------------------------------------------------------
# 5. Ground truth: what each event should look like in the data
# ---------------------------------------------------------------------------

SIGNATURES = {
    "planned_shutdown": ("all", "Whole circuit stopped: all amps, screen load and belts at 0, both gates OFF. "
                         "Both compactors get new rolls, so their gaps drop back after restart."),
    "plant_trip": ("all", "Whole circuit stops suddenly for minutes: all amps, screen load and belts to 0, gates OFF."),
    "compactor_amps_trip": ("comp{c}_amps comp{c}_gap comp{c}_pressure gate{c}_state comp{o}_amps elevator_amps product_tph",
                            "Compactor {c} amps climb over a few minutes above the 160 A trip limit, then the "
                            "interlock stops it: amps and pressure to ~0, gate {c} OFF. Feed is cut, the other "
                            "compactor takes all the flow, elevator amps and product TpH drop until restart."),
    "compaction_loss": ("comp{c}_amps comp{o}_amps elevator_amps product_tph overs_tph screen_load",
                        "Compactor {c} slowly loses compaction over weeks (rolls lose grip): more unders are "
                        "recycled, so elevator amps, both compactor amps and screen load creep up, while product "
                        "and overs TpH stay flat. Pressure looks normal and the gap only creeps up a little with the "
                        "extra feed. Ends with a roll change on "
                        "compactor {c} (stopped for some hours), then everything returns to normal."),
    "hydraulic_pressure_loss": ("comp{c}_pressure comp{c}_gap comp{c}_amps elevator_amps",
                                "Compactor {c} pressure falls slowly over a day or more, its gap opens and its "
                                "amps fall. Recycle rises, so elevator amps go up. Product stays about flat. "
                                "Fixed during a short stop of compactor {c}."),
    "screen_blinding": ("screen_load product_tph elevator_amps comp1_amps comp2_amps",
                        "Screen bottom deck clogs: unders stay on the deck and end up in product (off-spec fines). "
                        "Recycle falls, so elevator and both compactor amps drop over hours while product TpH "
                        "stays about flat (the mirror image of compaction loss). Screen load stays high or rises "
                        "despite less feed. Ends with a short whole-circuit stop for cleaning."),
    "torn_top_deck": ("overs_tph product_tph",
                      "Top deck tears: overs TpH drops almost to 0 and product TpH rises by the same amount. "
                      "Amps unchanged. Ends with a whole-circuit stop for the repair."),
    "gate_stuck": ("gate{g}_state comp{g}_amps comp{g}_gap comp{og}_amps comp{og}_temp",
                   "Gate {g} shows ON but is really closed. Compactor {g} runs empty (amps at no-load ~52 A, gap "
                   "closes), compactor {og} takes all the feed and its amps run near the trip limit and it heats up."),
    "feed_rate_campaign": ("elevator_amps comp1_amps comp2_amps product_tph overs_tph screen_load",
                           "Planned higher feed: product, overs, elevator amps, compactor amps and screen load all "
                           "rise together by about the same percentage. Not a fault."),
    "weighbelt_calibration_drift": ("{sim}",
                                    "The {sim} belt scale slowly reads high over weeks while every other tag is "
                                    "flat. Product + overs no longer matches the elevator load. Jumps back at "
                                    "recalibration."),
    "sensor_flatline": ("{sim}", "Tag {sim} freezes at one value (zero variation) while related tags keep moving."),
    "sensor_bad_values": ("{sim}", "Tag {sim} has no data (bad values / I/O timeout) for this period."),
}


def describe_events(events, values, index, sim_to_tag):
    rows = []
    for i, ev in enumerate(events, start=1):
        d = ev["details"]
        fmt = dict(c=d.get("compactor", ""), o=3 - d["compactor"] if "compactor" in d else "",
                   g=d.get("gate", ""), og=3 - d["gate"] if "gate" in d else "", sim=d.get("sim", ""))
        sims_text, signature = SIGNATURES[ev["kind"]]
        sims = list(NOISE) + ["gate1_state", "gate2_state"] if sims_text == "all" else sims_text.format(**fmt).split()
        tags = [sim_to_tag[s] for s in sims]
        signature = signature.format(**{k: (sim_to_tag[v] if k == "sim" and v else v) for k, v in fmt.items()})

        # measured change: 24 h before the event vs the "peak" window of the event
        a, b = ev["start"], ev["end"]
        pa, pb = ev["peak"]
        before = slice(max(a - MIN_PER_DAY, 0), a)
        observed = {}
        for s in sims:
            x = values[s]
            observed[sim_to_tag[s]] = dict(
                before_mean=_round(np.nanmean(x[before]) if np.isfinite(x[before]).any() else np.nan),
                peak_mean=_round(np.nanmean(x[pa:pb]) if np.isfinite(x[pa:pb]).any() else np.nan),
                peak_max=_round(np.nanmax(x[pa:pb]) if np.isfinite(x[pa:pb]).any() else np.nan),
            )
        details = {k: (index[v].isoformat() if k in ("repair_start", "trip_time") else v) for k, v in d.items()}
        if "sim" in details:
            details["tag"] = sim_to_tag[details.pop("sim")]
        rows.append(dict(
            event_id=f"E{i:03d}", scenario=ev["kind"], asset=ev["asset"] if ev["asset"] not in sim_to_tag else sim_to_tag[ev["asset"]],
            start=index[a].isoformat(), end=index[min(b, len(index) - 1)].isoformat(),
            duration_h=round((b - a) / 60, 2),
            peak_start=index[pa].isoformat(), peak_end=index[min(pb, len(index) - 1)].isoformat(),
            tags=tags, expected_signature=signature, details=details, observed=observed,
        ))
    return rows


def _round(x):
    return None if not np.isfinite(x) else round(float(x), 2)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, help="simulate only this many days (quick test)")
    parser.add_argument("--out", default=str(DATA_DIR), help="output folder")
    args = parser.parse_args()

    plant = yaml.safe_load(open(HERE / "plant.yaml"))
    cfg = yaml.safe_load(open(HERE / "scenarios.yaml"))
    rng = np.random.default_rng(cfg["seed"])

    h = plant["plant"]["history"]
    end = pd.Timestamp(h["end"]) if not args.days else pd.Timestamp(h["start"]) + pd.Timedelta(days=args.days)
    index = pd.date_range(h["start"], end, freq=h["interval"], inclusive="left", tz=plant["plant"]["timezone"])
    n = len(index)
    years = n / (365.25 * MIN_PER_DAY)
    print(f"Simulating {n:,} minutes ({years:.2f} years)...")

    sim_to_tag = {att["sim"]: att["tag"] for asset in plant["assets"] for att in asset["attributes"]}

    events = plan_events(cfg, rng, n, years)
    states = build_states(events, n)
    values, hidden = simulate_process(cfg, plant, states, index, rng)
    values = apply_instruments(values, events, rng)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({sim_to_tag[k]: v for k, v in values.items()}, index=index)
    for col in df.columns:
        df[col] = df[col].astype("int8") if col.endswith("STATE") else df[col].round(3).astype("float32")
    df.index.name = "timestamp"
    for year, part in df.groupby(df.index.year):
        path = out / f"history_{year}.parquet"
        part.to_parquet(path, compression="zstd")
        print(f"  wrote {path.name}  ({len(part):,} rows, {path.stat().st_size / 1e6:.1f} MB)")

    rows = describe_events(events, values, index, sim_to_tag)
    json.dump(rows, open(out / "events.json", "w"), indent=2)
    flat = pd.DataFrame(rows)
    flat["tags"] = flat["tags"].str.join(";")
    flat["details"] = flat["details"].apply(json.dumps)
    flat["observed"] = flat["observed"].apply(json.dumps)
    flat.to_csv(out / "events.csv", index=False)
    print(f"  wrote events.csv / events.json ({len(rows)} events)")
    print("   ", flat["scenario"].value_counts().to_dict())

    crew = pd.Series(hidden["crew"], index=index)
    change = crew.ne(crew.shift())
    shifts = pd.DataFrame({"start": crew.index[change], "crew": crew[change].to_numpy()})
    shifts["end"] = list(shifts["start"].iloc[1:]) + [index[-1] + pd.Timedelta(minutes=1)]
    shifts.to_csv(out / "shifts.csv", index=False)

    # quick mass-balance check over running time
    running = hidden["fresh_feed"] > 1
    fb = hidden["fresh_feed"][running].mean()
    pb = np.nanmean(values["product_tph"][running] + values["overs_tph"][running])
    print(f"  mass balance check: fresh feed {fb:.1f} t/h vs product+overs {pb:.1f} t/h")


if __name__ == "__main__":
    main()
