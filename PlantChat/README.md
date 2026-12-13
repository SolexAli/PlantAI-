# PlantChat: first chatbot demo

A local chat window that answers questions about the plant from the PI layer
(`PlantData`). A small local LLM decides which function block to call. Plain
Python resolves names, reads the data and does every calculation. The LLM then
explains the numbers it was given.

```
question ──► LLM (Qwen3 8B in Ollama) ──► tool call (JSON) ──► validate ──► function block ──► DataSource (mock / PI)
                     ▲                                                          │
                     └──────────── numbers (JSON) ◄─────────────────────────────┘     chart ──► chat window
```

## Setup (once)

Double-click `Setup.cmd` in the project folder. It installs the Python packages into `.venv`,
puts a portable model server in `runtime\ollama` and the model (Qwen3 8B, about 5 GB) in
`models\ollama`, all inside the project folder, and checks that the model answers. At home it
copies the `qwen3:8b` you already pulled instead of downloading it again. For a PC whose network
blocks downloads, build an offline bundle (zip for a USB stick); see [setup/README.md](../setup/README.md).

Then make sure the mock data exists: `.venv\Scripts\python.exe PlantData\demo\simulate.py`

PlantChat starts the model server when it opens and stops it when it closes. Without the
project copy it falls back to an installed Ollama at `http://localhost:11434` (`llm.server` in
`config.yaml`).

## Run

Double-click `PlantChat\PlantChat.cmd`, or:

```powershell
.venv\Scripts\python.exe PlantChat\app.py
```

This opens PlantChat in its own desktop window, light or dark to match Windows. Like the
Claude app, it is one window with a sidebar on the left that switches between modes:
**Chat** (Ctrl+1), **Plant builder** (Ctrl+2) and **Artifacts** (Ctrl+3). Each mode keeps its state while you switch,
so a half-finished chat or unsaved plant model edits are still there when you come back
(an orange dot next to Plant builder means unsaved changes). **New chat** clears the
conversation. Ctrl+B collapses the sidebar to icons. The model starts loading as soon as
the window opens (the dot at the bottom of the sidebar turns green when it's ready).
`--browser` opens the same page in the web browser instead. Or ask one question in the terminal:

```powershell
.venv\Scripts\python.exe PlantChat\app.py --ask "when did compactor 2 trip?"
```

Under each answer, the "steps" button shows which blocks the model called and with what arguments.

## Artifacts: a calculation report for every answer

Every answer writes a PDF report so the calculation can be checked (`report.py`). The
**Calculation report** button under an answer, or the **Artifacts** mode in the sidebar, shows it.
Each report has:

- the question, the answer as given, the model, plant model and how far the data goes;
- per block: what it does, a parameter table (what the model sent, what was actually used,
  arguments dropped by the checks, and the defaults that applied), the method as formulas,
  every value the block returned, and its charts;
- a table that traces each number in the answer to the step whose result holds it, and flags
  numbers found in no result;
- Python code that re-runs the same block calls, and the model's reasoning if thinking is on.

No LaTeX install is needed: the PDF is made with fpdf2 and the formulas are LaTeX maths drawn by
matplotlib. Without fpdf2 the report is written as HTML instead. Reports go to `PlantChat\reports\`
(`reports_dir` in the config), one folder per answer with `report.pdf`, the chart PNGs and
`record.json` (the full machine-readable record). They hold plant data, so git ignores them.
`--ask` writes a report too and prints its path.

## Plant model builder (the semantic layer)

The chatbot only knows the plant through one file, the plant model (`plant_file` in
`config.yaml`, the demo one is `PlantData/demo/plant.yaml`). Nothing about the plant is in
the code. The builder edits that file:

- Click **Plant builder** in the sidebar, or double-click `PlantChat\PlantModel.cmd` (or run
  `.venv\Scripts\python.exe PlantChat\app.py --builder`) to open the window in that mode.
- **Template library** (top left): 35 generic equipment types to start from, grouped as
  Valves, Pumps and compressors, Heat transfer (exchanger, condenser, cold trap, chiller),
  Reactors, Vessels and separation, Solids handling and Instruments, each with its usual
  attributes and ISA-5.1 style tag suffixes (PT, TT, FT, LT, ZS...). Search it, then drag one
  onto the canvas (or press +): the template is copied into this model, where you can change
  it. **Save to my library** on a template keeps your own for other circuits in
  `library.local.yaml` (out of git). The built-in list is `library.yaml`.
- **Equipment templates** ("In this model", left): a kind of equipment (Reactor, Compactor, Gate, Screen,
  Weighbelt...) with its attributes. Each attribute has a unit, a role, a normal range, a trip
  limit, nicknames ("amps, current, draw") and a tag suffix. Role `running` marks the signal
  that says whether the equipment runs; `find_stops` uses it.
- **Assets** (canvas): drag a template onto the canvas (or press its +) to add one. Give it a
  main name, nicknames (every name an engineer might use), a functional location and notes.
  Under **Tags**, type the PI tag for each attribute (it autocompletes from the data source),
  or press **Fill empty** for `<tag prefix><id>.<suffix>`. Range fields left empty use the
  template's values.
- **Links**: drag from the dot on a tile's right edge to another tile. Links are drawn as
  straight lines with right-angle bends; a link going back upstream (a recycle) runs
  underneath the tiles. Click a link to set
  the stream (feed, overs, product...), the lag in minutes and whether it is a recycle.
- **Valves and duties (switched routes)**: when a flow can go to one of several units (a
  reactor feeding one of five cold traps, with one trap "primary" and another "secondary"),
  draw the valves: link source -> valve -> unit for each unit. A valve is any template with a
  `position` attribute (On/off valve, Control valve in the library): material passes it only
  while it is open (`open_when: [OPEN]` for a state, `open_above: 5` for % open). Then add a
  **Duty** (left): its name ("Primary trap"), where the material comes from, and the units that
  can take it. PlantChat works out from the valve positions which unit had the duty at each
  time; the panel lists each route and its valves and highlights them on the canvas. If the
  control system already has a "selected unit" tag, pick **Decided by: a selector tag** and
  give the tag value for each unit instead. In the chat, `duty_history` says who had the duty
  when, and any signal can follow a duty: "trend primary trap temperature" stitches together
  the temperature of whichever trap was primary. `examples/switched_routes.yaml` is a small
  made-up example (open it with `--plant`).
- Description and note boxes grow as you type.
- **Known relationships** (click empty canvas): plain-language facts that help explain the
  data. They are sent to the model with every question, along with the material flow.
- **Check tags** looks every tag up in the data source. The badge at the top lists problems:
  missing tags, the same nickname on two assets (the chatbot can't tell them apart), links to
  missing assets. Errors block a save; warnings don't.
- **Save** (Ctrl+S) writes the YAML file (the old one is kept as `.bak`). The chat uses it from
  the next question. Ctrl+Z undoes, Delete
  removes the selected tile or link, Tidy lays the tiles out left to right by flow.

The file stays readable and hand-editable (templates, assets, links, notes). Files in the
older flat format (attributes written out on every asset) still load and are converted on
the first save.

### The real plant model at work

Keep it out of git: save it as `PlantData\local\plant.yaml` (that folder is ignored) and
create `PlantChat\config.local.yaml` (also ignored) with:

```yaml
plant_file: ../PlantData/local/plant.yaml
```

A quick way to start is to copy the demo file there and change it in the builder, or start
from an empty file containing only `format: 2`. `--plant <file>` opens any other file for one run.

### Several circuits

You can keep more than one circuit (one plant model file each), for example the compaction
circuit and another one, and pick which one is running. The **Circuit** box at the top of the
sidebar shows the active circuit; click it for the list:

- Each circuit shows whether it is **running now**, from its assets' running signals (the same
  rule `find_stops` uses: how many assets are running out of those with data). This is a hint
  for picking; the pick itself is yours.
- Click a circuit to make it active. The chat starts a new conversation about it, its example
  questions come from its own asset names, and the Plant builder opens it. If the builder has
  unsaved changes you are asked first.
- **New circuit…** asks for a name and whether to start empty, reuse the equipment templates
  of the active circuit, or copy it whole. It opens in the builder.
- ✕ removes a circuit from the list. Its file is kept as `<name>.yaml.deleted`.

The list is `plant_file` plus every plant model file in `circuits_dir` (config.yaml, default
`PlantData/circuits`, ignored by git). New circuits are saved there. PlantChat remembers the
last pick in `PlantChat/active_circuit.local.json` (also ignored); `--plant <file>` starts on a
given file instead. At work, point both at the local folder in `config.local.yaml`:

```yaml
plant_file: ../PlantData/local/plant.yaml
circuits_dir: ../PlantData/local
```

All circuits read from the same data source (mock or PI).

### Data source (PI at work)

The sidebar shows where data comes from (**PI · SERVER**, **Demo data** or **No data source**);
click it, or press Ctrl+4, for the **Data source** page: status, a server picker, *Test
connection*, the setup checklist, and a PI AF browser that makes a new circuit from an AF
element. With `source: auto` (the default) PlantChat uses PI whenever the laptop reaches it and
the demo data otherwise. See [WORK_SETUP.md](../WORK_SETUP.md).

## Function blocks (`tools.py`)

| Block | What it does |
|---|---|
| `trend(signals, start, end, smoothing)` | Chart of up to 6 signals or formulas (one panel per unit, normal range and trip limit drawn) plus their statistics |
| `statistics(signal, start, end, interval, smoothing)` | Average, min, max, time outside the normal range, or one row per interval (e.g. daily averages) |
| `correlate(x, y, start, end, smoothing, lag, find_lag, max_lag)` | Pearson r, R², Spearman r, best-fit line and a scatter chart; optionally finds the delay with the strongest correlation and shows the material path between the two assets |
| `regression(inputs, output, start, end, smoothing, interval)` | Multiple linear regression of up to 8 inputs: equation, coefficients with standard errors, standardized effect (which input matters most), R², adjusted R², RMSE, MAE, warnings for weak models and inputs that move together; chart of model vs actual |
| `compare_fits(x, y, start, end, models)` | Fits linear, quadratic, cubic, logarithmic, exponential, power and reciprocal curves, ranks them by RMSE and names the simplest fit within 2% of the best |
| `find_stops(asset, start, end, only_trips)` | Every stop of an asset from the data itself, with duration, the peak before it, whether it was a high-load trip and whether the whole circuit was down |
| `current_status(asset, at)` | Latest value of every attribute of an asset against its normal range |
| `duty_history(duty, start, end, at)` | For a duty (switched route): which unit had it when (spans, share of time, the unit at one time) and a Gantt chart. Decided from valve positions along the links, or from a selector tag |

Any signal argument can be a formula of signals with spaces around the operators, such as
`compactor 1 amps - compactor 2 amps` or `abs(C1 temp - C2 temp)` (+ - * / ^, brackets,
abs, sqrt, log, exp). Formulas are parsed with a whitelist in `analysis.py`, never run as code.
`correlate`, `regression` and `compare_fits` leave out times when the equipment was stopped
(`running_only`, default true), so on/off swings don't fake a correlation.

All the maths is in `analysis.py` (numpy and pandas only): formulas, rolling averages,
correlation and lag search, least-squares regression and the curve fits. The model
only picks the block and explains the numbers it gets back.

Example questions:

- Take compactor 1 amps minus compactor 2 amps and plot it over the last two years
- Use a 15 minute rolling average on screen load and see how it correlates with elevator amps last week
- How long after the screen load changes do the elevator amps follow?
- Run a regression of elevator amps against screen load, compactor 1 amps and compactor 2 amps over the last month
- Compare linear, log, exponential and power fits of elevator amps against screen load and tell me which has the least error

Names like "comp 1 amps" or "product tph" are resolved in `plant.py` from the
nicknames and attributes in the plant file, so nothing plant-specific is in the
code. Times use PI syntax (`*`, `*-7d`) or dates.

## Multi-step questions: chained blocks and thinking

Each question first goes through a small router (`planner.route`):

- **Simple** questions ("average product tph last week") take the quick path: the 7 blocks above,
  no thinking, up to 6 rounds. This is the path the stress tests check.
- **Complex** questions ("what did compactor 2 amps do in the hour before each of its trips",
  "compare this week vs last week", "when was X above 120 A", "which compactor ran hottest",
  long or multi-part questions) get Qwen3 thinking switched on, up to 12 rounds, and six more
  blocks plus `run_plan` and `compute`. If the quick path runs out of rounds, the question is
  asked again in depth automatically. `agent.mode` in `config.yaml` can force either mode.

Chaining: every block result gets a step id (`s1`, `s2`, ...). A later call can use an earlier
result as an argument, so times and numbers flow from block to block in Python instead of being
copied by the model:

```
$s1.events                         the full list (also the events not shown to the model)
$s1.last_event.stopped_at - 2h     a time 2 hours before the last stop
$s2.average, $s1.events[*].minutes one value, or one field of every item
```

`run_plan` sends several connected steps at once; every step is checked (known block, required
arguments, references only to earlier steps) before anything runs, and a failing step stops the
plan with the error sent back so the model can fix it and send the rest. `compute` does exact
arithmetic on earlier results (`($b.average - $a.average) / $a.average * 100`, `mean($s1.events[*].minutes)`)
with a whitelist parser, so the model never calculates in its head. Long results are shortened
for the model (first and last items of long lists) while the full data stays referenceable.

| Block (complex mode) | What it does |
|---|---|
| `find_excursions(signal, start, end, above, below, limit)` | Every episode above/below a limit (or outside the normal range, or above the trip limit): start, end, duration, peak |
| `event_window(signals, times, before, after)` | Signals in a window around many events (e.g. `$s1.events`), each against the same-length baseline just before, a summary over all events and a chart of every event aligned on its time |
| `compare_periods(signals, periods)` | 2 to 8 periods side by side, change and % change from the first |
| `distribution(signal, start, end)` | P1 to P99, spread, most common band, histogram |
| `change_points(signal, start, end, max_changes)` | Level shifts (binary segmentation with a strict noise penalty) and each segment's average |
| `rank_signals(signals, start, end, statistic)` | 2 to 12 signals ranked by average, max, total, time above normal ... |
| `compute(expression)` | Arithmetic on earlier results |
| `run_plan(goal, steps)` | Several of the above in order, checked first |
| `what_changed(start, end, baseline)` | For "why" questions: every signal of the circuit against the period just before, stops and trips, frozen or missing data, gate states, and what the material links say about the cause (a unit that lost its feed, a changed split, more recycle) |
| `asset_health(asset, start, end, baseline)` | One asset's health check: stops and trips, each signal against its normal range and trip limit, bad data, frozen values, and the shift from its own baseline (default the 7 days before). Findings carry a severity |

**Health scan.** Open questions such as "check the plant for the last 24 hours and tell me if
anything is abnormal", "full health scan" or "any issues on the screen yesterday?" go to a third
path, `scan` (`healthscan.py`). The big question is split into small ones, equipment by equipment:
one `find_stops` on the whole plant, then one `asset_health` per asset in the plant model (or only
the assets the question names). Findings that only followed another asset's trip or stop, or a
plant-wide stop, are marked as knock-on effects so one trip doesn't show up as eight problems.
Then Qwen gets one small prompt per asset that has findings of its own (healthy assets need none)
and one final prompt that combines the notes, most serious first. Each prompt only sees short,
ready-made findings, which keeps it easy for an 8B model, and a note with a number that isn't in
the findings is replaced by the findings themselves. The thresholds are in `ChainToolbox.HEALTH`.
Slow drifts that build up over weeks (a weighbelt calibration creeping up, roll wear) can sit
inside the 7-day baseline and are not reliably caught yet.

Every answer returns a full record for the Artifact report: `trace` (one entry per block in the
order it ran: `id`, `tool`, `arguments`, `resolved_arguments`, `used_arguments`, `inputs_from`,
`plan`, `round`, `ok`, `error`, `result`, `charts`), plus `mode`, `thinking` (per round),
`tokens` and `plans`.

**Context and memory.** `num_ctx: auto` picks 16384 on a card with less than 12 GB (or none) and
32768, Qwen3 8B's native context, on a bigger one. On an 8 GB card that is the difference between
the whole model on the card (about 58 tokens a second on an RTX 3070) and a third of it on the CPU
(about 8). Thinking has no cap (`num_predict: -1`). The prompt is kept inside the context: older
questions' tool results are shortened first, then the oldest questions are dropped. PlantChat
starts its own model server with flash attention and a compact (q8_0) cache, set in `server_env`; an
Ollama that is already running would ignore those. Other programs that use the card's memory push part of the
model back to the CPU, so close them if answers get slow.

**Scorecard.** `python PlantChat/stress/scorecard.py <folder>` asks 57 questions over every feature
through the real model, marks the answers against the raw data and writes `scorecard.md`. Give ids
or feature names to run a few, `--regrade` to mark saved answers again.

## Files

| File | Purpose |
|---|---|
| `config.yaml` | Model, Ollama address, which plant file and data source to use |
| `llm.py` | The only code that talks to the model. Swap the model in `config.yaml`, or add another adapter |
| `agent.py` | The chat loop: system prompt, schema checks on every tool call, errors fed back to the model |
| `circuits.py` | The list of circuits (plant model files), the active one, new/delete, and "running now" per circuit |
| `plant.py` | Loads, checks and saves the plant model (semantic layer) and resolves names to tags |
| `routes.py` | Duties (switched routes): valve-gated paths, which unit had a duty over time, signals that follow a duty |
| `library.py`, `library.yaml` | The builder's template library (built-in generic types plus your own in `library.local.yaml`) |
| `examples/switched_routes.yaml` | A made-up plant showing valves and two duties (primary and secondary trap) |
| `tools.py` | The function blocks (data, charts) and their JSON schemas |
| `advanced.py` | The chainable blocks for complex questions and the `run_plan` schema |
| `planner.py` | References between steps, plan checks, `compute`, shortening results, the simple/complex/scan router |
| `healthscan.py` | The health scan: an open "anything abnormal?" question split equipment by equipment, then combined |
| `analysis.py` | The maths the blocks use: formulas, smoothing, correlation, regression, curve fits |
| `app.py`, `static/index.html` | Local web server, the desktop window (pywebview) and the app shell: the sidebar that switches modes |
| `static/chat.html` | The chat mode |
| `report.py`, `static/artifacts.html` | The calculation report of each answer (PDF) and the Artifacts mode that lists them |
| `static/builder.html` | The Plant builder mode: templates, the asset canvas with links, tags and nicknames |
| `datalink.py`, `static/datasource.html` | Which data source is in use (auto PI / demo), switching it live, and the Data source mode |
| `PlantChat.cmd`, `PlantModel.cmd` | Double-click launchers (starting in Chat or in Plant builder), without a console window |
| `test_chaining.py` | Tests for references, plans, compute, the router, the new blocks and the context limit |
| `test_circuits.py` | Tests for several circuits: new/copy/delete, the remembered pick, the picker's web endpoints |
| `test_routes.py` | Tests for duties (valve paths, spans, selector tags, signals that follow a duty, checks) and the template library |
| `test_plantchat.py` | Tests without the LLM: name resolution, the model file (old format, checks, save), trips vs the planted ground truth, the loop with a fake model |

## Trying another model

Any Ollama model with tool calling works: change `llm.model` in `config.yaml`
(for example `llama3.1:8b`, or `qwen3:14b` which needs partial CPU offload on 8 GB).
`think: auto` (the default) lets Qwen3 reason on complex questions only; `true` makes it think on
every question (slower), `false` never.
