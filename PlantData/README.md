# Mock PI layer: demo compaction circuit

Four years of fake, but physically consistent, 1-minute PI history for one
compaction circuit. It comes with a list of every "hiccup" planted in it, so the
smart trender can be tested against known answers. At home the app reads this
data. At work it reads real PI through the same interface.

```
fresh feed + recycle ──► Feed Elevator (EL101) ──► Gate 1 (GT201) ──► Compactor 1 (CP301) ─┐
                                    │                                                     ├─► Screen (SC401) ─┬─ overs ──► Overs belt (WB501)
                                    └──────────► Gate 2 (GT202) ──► Compactor 2 (CP302) ─┘                   ├─ mids  ──► Product belt (WB502)
                    ▲                                                                                         │
                    └────────────────────────────── unders (recycle) ────────────────────────────────────────┘
```

## Quick start

```bash
pip install -r requirements.txt
python demo/simulate.py          # ~5 s, writes data/ (about 60 MB)
python demo/plot_scenarios.py    # writes demo/plots/*.png
```

```python
from datasource import get_source

src = get_source()                                   # reads config.yaml (source: mock)
src.search("DEMO.CP30*")                             # list tags
amps = src.recorded_values("DEMO.EL101.AMPS", "*-7d", "*")
df = src.get_data(["DEMO.EL101.AMPS", "DEMO.WB502.TPH"], "2025-03-01", "2025-03-08", interval="15min")
daily = src.summaries("DEMO.WB502.TPH", "2025-01-01", "2025-02-01", "1d", ["AVERAGE", "MAXIMUM"])
```

`"*"` means "now". For the mock source, now is the end of the history (2026-12-01).

## Folder layout

| Path | What it is |
|---|---|
| `datasource/base.py` | The one interface the app uses (`recorded_values`, `interpolated_values`, `summary`, `summaries`, `search`, `get_data`) |
| `datasource/mock_source.py` | Reads the Parquet files and answers like PIconnect |
| `config.yaml` / `config.local.yaml` | `source: auto` (PI when reachable, else demo data), `pi` or `mock`; the local file (out of git) holds this PC's choices |
| `datasource/pi_source.py` | The same interface on the PI AF SDK: exact UTC times, bad values to NaN, digital states, reads in pieces, memory + disk cache. Tested on a fake AF SDK only, so check it at work first ([WORK_SETUP.md](../WORK_SETUP.md)) |
| `datasource/afsdk.py` | Loads the AF SDK through PIconnect, or pythonnet alone |
| `datasource/pi_check.py`, `check_pi.py` | The first-run checklist (Python, pythonnet, PIconnect, AF SDK, servers, connect, read) |
| `datasource/af_browse.py` | Browse PI AF and turn an element into a circuit draft |
| `test_pi_source.py` | Tests of all of that on a fake AF SDK |
| `demo/plant.yaml` | The demo semantic layer (edit it with the builder in PlantChat): equipment templates, assets, tags, nicknames, units, ranges, links with lags, known relationships. All names are invented |
| `demo/scenarios.yaml` | Normal operating values and how often each hiccup happens. Edit and re-run |
| `demo/simulate.py` | The simulator |
| `demo/plot_scenarios.py` | Plots one example of each main scenario (or `python demo/plot_scenarios.py E042`) |
| `data/history_<year>.parquet` | The history, one column per tag, one row per minute |
| `data/events.csv`, `events.json` | **Ground truth** of every planted event |
| `data/shifts.csv` | Which crew (A–D) was on shift when |

The app code holds no plant names. Everything plant-specific is in
`demo/plant.yaml`, which the real semantic layer replaces at work.

## Tags

| Tag | Asset / attribute | Unit | Normal |
|---|---|---|---|
| DEMO.EL101.AMPS | Feed Elevator / Motor Amps | A | 50–64 |
| DEMO.GT201.STATE, DEMO.GT202.STATE | Gate 1/2 / State | 1 = ON, 0 = OFF | ON |
| DEMO.CP301.AMPS, DEMO.CP302.AMPS | Compactor 1/2 / Motor Amps (trip at 160 A) | A | 90–125 |
| DEMO.CP301.PRES, DEMO.CP302.PRES | Compactor 1/2 / Pressure | bar | ~110 |
| DEMO.CP301.TEMP, DEMO.CP302.TEMP | Compactor 1/2 / Temperature | °C | 30–65, follows season |
| DEMO.CP301.GAP, DEMO.CP302.GAP | Compactor 1/2 / Gap | mm | 11–14, creeps up with roll wear |
| DEMO.SC401.LOAD | Screen / Motor Load | % | 55–70 |
| DEMO.WB501.TPH | Overs Weighbelt / TpH | t/h | ~9 |
| DEMO.WB502.TPH | Product Weighbelt / TpH | t/h | ~51 |

## How the physics hangs together

* **Mass balance.** Fresh feed (about 60 t/h, not measured) = product + overs. The
  elevator carries fresh feed / (1 − recycle fraction), about 90 t/h when healthy
  (one third recycled).
* **Recycle drives amps.** If compaction gets worse, more unders come back, so the
  elevator, compactors and screen all carry more. Their amps rise, but product and
  overs do not change. That is Ali's "amps up, product flat" case.
* **Compactors.** Amps follow feed and pressure. The gap opens with more feed, lower
  pressure and roll wear, and a wider gap means more recycle. Temperature follows amps
  slowly (about 40 minutes) on top of the season and day/night ambient temperature.
* **Lags.** Gate to compactor 1 min, compactor to screen 2 min, screen to the overs
  belt 3 min, to the product belt 4 min, and the recycle back to the elevator 5 min
  (`lag_min` in `plant.yaml`).
* **Operations.** 12-hour shifts (06:00/18:00), crews A–D on a 2 days / 2 nights /
  4 off rotation. Crew C runs about 4% harder, nights about 3% slower. Ore
  variability, a seasonal ambient temperature and measurement noise are added. When
  one compactor is down, operators cut the feed to 60%.
* **PI-like behaviour.** `recorded_values` drops repeated values the way PI
  compression does, so a frozen sensor shows up as very few points. Bad values are
  NaN. Gates are 0/1 and are stepped, not blended, when interpolated. `TOTAL` follows
  PI's convention (units × days, so multiply t/h by 24 to get tonnes).

## Planted events (148 in 4 years, seed 42)

| Scenario | Count | What you should see |
|---|---|---|
| compactor_amps_trip | 20 | Amps climb above 160 A over a few minutes, the interlock stops that compactor, its gate goes OFF, the other compactor takes all the flow, feed is cut |
| compaction_loss | 8 | Over 3–6 weeks one compactor loses grip, so elevator and compactor amps and screen load creep up while product and overs stay flat. Ends with a roll change |
| hydraulic_pressure_loss | 8 | Pressure on one compactor sags over 1–4 days, its gap opens, its amps drop and elevator amps rise. Ends with a short repair stop |
| screen_blinding | 12 | The bottom deck clogs, so recycle falls and elevator and compactor amps drop while product stays flat (the mirror image of compaction loss). Ends with a cleaning stop |
| torn_top_deck | 4 | Overs fall to about 0 and product rises by the same amount. Amps don't change |
| gate_stuck | 8 | The gate shows ON but is closed. That compactor runs empty (~52 A) while the other runs at ~150 A and heats up |
| feed_rate_campaign | 8 | Planned higher feed: everything rises together. Not a fault |
| weighbelt_calibration_drift | 4 | One belt slowly reads up to 8–15% high while nothing else changes. Then it is recalibrated |
| planned_shutdown | 16 | Everything stops for 1–2 days every quarter. Both compactors get new rolls, so their gaps drop back |
| plant_trip | 24 | Everything stops for 15–90 minutes |
| sensor_flatline | 12 | One tag freezes for 2–12 hours |
| sensor_bad_values | 24 | One tag has no data for 10 minutes to 6 hours |

Each row of `events.csv` has: `event_id`, `scenario`, `asset`, `start`, `end`,
`peak_start`/`peak_end` (when the effect is clearest), `tags` (the tags that
show it), `expected_signature` (in words), `details` (the settings used) and
`observed` (the mean of each tag in the 24 h before the event and in the peak
window, measured from the data itself). Events are kept apart in time so that
each one is clean. Roll wear (the gap creeping up between roll changes) runs in the
background all the time.

![Compactor amps trip](demo/plots/E011_compactor_amps_trip.png)

## Size and interval

1-minute data for 4 years is about 2.1 million rows × 15 tags, which is about 60 MB as
zstd Parquet and loads in about 2 seconds per year. Real PI stores values when they
change, so 1 minute is a fair stand-in. If you need it smaller, set `interval: 5min`
in `plant.yaml` (the lags are in minutes, so keep 1 min if the lags matter).

`data/*.parquet` is in `.gitignore`. The simulator always gives the same data for
the same seed, so regenerate it rather than committing it.

## Moving to work

1. Set `source: pi` in `config.yaml`, then `pip install PIconnect`.
2. Test `datasource/pi_source.py` against a few real tags first. It was written
   from the PIconnect docs and has not been run against a PI server.
3. Build the real semantic layer at work. It replaces `demo/plant.yaml` and stays
   out of the repo.
