"""
Plot one example of each main scenario so you can see what the planted events look like.

    python demo/plot_scenarios.py            # writes demo/plots/<scenario>.png
    python demo/plot_scenarios.py E042       # plot one event by its id

It reads the data through the same MockSource the app will use.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from datasource import get_source  # noqa: E402

# One colour per thing, used the same way in every chart.
COLORS = {"comp1": "#257de0", "comp2": "#f47230", "elevator": "#6a4ce2", "screen": "#ec4647",
          "product": "#008a17", "overs": "#00b894"}

# Which panels to draw for each scenario. Each panel: (title, unit, [(sim key, label, colour key)])
PANELS = {
    "compactor_amps_trip": [
        ("Compactor amps", "A", [("comp1_amps", "Compactor 1", "comp1"), ("comp2_amps", "Compactor 2", "comp2")]),
        ("Gate state", "", [("gate1_state", "Gate 1", "comp1"), ("gate2_state", "Gate 2", "comp2")]),
        ("Feed elevator amps", "A", [("elevator_amps", "Elevator", "elevator")]),
        ("Product weighbelt", "t/h", [("product_tph", "Product", "product")]),
    ],
    "compaction_loss": [
        ("Feed elevator amps", "A", [("elevator_amps", "Elevator", "elevator")]),
        ("Compactor amps", "A", [("comp1_amps", "Compactor 1", "comp1"), ("comp2_amps", "Compactor 2", "comp2")]),
        ("Compactor gap", "mm", [("comp1_gap", "Compactor 1", "comp1"), ("comp2_gap", "Compactor 2", "comp2")]),
        ("Weighbelts", "t/h", [("product_tph", "Product", "product"), ("overs_tph", "Overs", "overs")]),
    ],
    "hydraulic_pressure_loss": [
        ("Compactor pressure", "bar", [("comp1_pressure", "Compactor 1", "comp1"), ("comp2_pressure", "Compactor 2", "comp2")]),
        ("Compactor gap", "mm", [("comp1_gap", "Compactor 1", "comp1"), ("comp2_gap", "Compactor 2", "comp2")]),
        ("Compactor amps", "A", [("comp1_amps", "Compactor 1", "comp1"), ("comp2_amps", "Compactor 2", "comp2")]),
        ("Feed elevator amps", "A", [("elevator_amps", "Elevator", "elevator")]),
    ],
    "screen_blinding": [
        ("Feed elevator amps", "A", [("elevator_amps", "Elevator", "elevator")]),
        ("Screen motor load", "%", [("screen_load", "Screen", "screen")]),
        ("Compactor amps", "A", [("comp1_amps", "Compactor 1", "comp1"), ("comp2_amps", "Compactor 2", "comp2")]),
        ("Weighbelts", "t/h", [("product_tph", "Product", "product"), ("overs_tph", "Overs", "overs")]),
    ],
    "gate_stuck": [
        ("Gate state", "", [("gate1_state", "Gate 1", "comp1"), ("gate2_state", "Gate 2", "comp2")]),
        ("Compactor amps", "A", [("comp1_amps", "Compactor 1", "comp1"), ("comp2_amps", "Compactor 2", "comp2")]),
        ("Compactor temperature", "°C", [("comp1_temp", "Compactor 1", "comp1"), ("comp2_temp", "Compactor 2", "comp2")]),
    ],
    "torn_top_deck": [
        ("Weighbelts", "t/h", [("product_tph", "Product", "product"), ("overs_tph", "Overs", "overs")]),
        ("Feed elevator amps", "A", [("elevator_amps", "Elevator", "elevator")]),
    ],
}

# How much time to show around the event
PADDING = {"compactor_amps_trip": "2h", "gate_stuck": "3h", "hydraulic_pressure_loss": "1D",
           "screen_blinding": "12h", "torn_top_deck": "12h", "compaction_loss": "7D"}


def plot_event(src, event, sim_to_tag, out_dir):
    kind = event["scenario"]
    pad = pd.Timedelta(PADDING[kind])
    start = pd.Timestamp(event["start"]) - pad
    end = pd.Timestamp(event["end"]) + pad
    interval = max(pd.Timedelta("1min"), ((end - start) / 800).ceil("1min"))
    panels = PANELS[kind]

    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.1 * len(panels) + 0.8), sharex=True)
    for ax, (title, unit, series) in zip(axes, panels):
        for sim, label, color in series:
            s = src.interpolated_values(sim_to_tag[sim], start, end, interval)
            ax.plot(s.index, s.to_numpy(), color=COLORS[color], lw=1.4, label=label,
                    drawstyle="steps-post" if sim.endswith("state") else "default")
        ax.axvspan(pd.Timestamp(event["start"]), pd.Timestamp(event["end"]), color="#999999", alpha=0.12, lw=0)
        ax.set_title(f"{title}" + (f" ({unit})" if unit else ""), loc="left", fontsize=10, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(colors="#666666", labelsize=8)
        if series[0][0].endswith("state"):
            ax.set_ylim(-0.1, 1.15)
            ax.set_yticks([0, 1], ["OFF", "ON"])
        if len(series) > 1:
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    fig.suptitle(f"{event['event_id']}  {kind.replace('_', ' ')}  ({event['asset']})   shaded = event window",
                 x=0.01, ha="left", fontsize=11, color="#191919")
    fig.text(0.01, 0.005, "Simulated data (mock PI). " + event["expected_signature"][:180] +
             ("..." if len(event["expected_signature"]) > 180 else ""), fontsize=7.5, color="#666666", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out_dir / f"{event['event_id']}_{kind}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    plant = yaml.safe_load(open(ROOT / "demo" / "plant.yaml"))
    sim_to_tag = {att["sim"]: att["tag"] for a in plant["assets"] for att in a["attributes"]}
    src = get_source()
    events = json.load(open(src.data_dir / "events.json"))
    out_dir = ROOT / "demo" / "plots"
    out_dir.mkdir(exist_ok=True)

    if len(sys.argv) > 1:
        chosen = [e for e in events if e["event_id"] in sys.argv[1:]]
    else:  # first example of each scenario that has a panel layout
        chosen, seen = [], set()
        for e in events:
            if e["scenario"] in PANELS and e["scenario"] not in seen and e["start"] > "2023":
                chosen.append(e)
                seen.add(e["scenario"])
    for e in chosen:
        if e["scenario"] not in PANELS:
            print(f"no plot layout for {e['scenario']}")
            continue
        print("wrote", plot_event(src, e, sim_to_tag, out_dir))


if __name__ == "__main__":
    main()
