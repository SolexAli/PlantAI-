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

1. Install Ollama: `winget install Ollama.Ollama` (or https://ollama.com/download).
2. Pull the model (about 5 GB, fits on an 8 GB GPU): `ollama pull qwen3:8b`
3. Make sure the mock data exists: `python PlantData\demo\simulate.py`
4. Install the desktop-window package: `.venv\Scripts\pip install -r PlantChat\requirements.txt`
   (pywebview, which uses the Edge WebView2 runtime built into Windows 11).

## Run

Double-click `PlantChat\PlantChat.cmd`, or:

```powershell
.venv\Scripts\python.exe PlantChat\app.py
```

This opens PlantChat in its own desktop window, light or dark to match Windows. Like the
Claude app, it is one window with a sidebar on the left that switches between modes:
**Chat** (Ctrl+1) and **Plant builder** (Ctrl+2). Each mode keeps its state while you switch,
so a half-finished chat or unsaved plant model edits are still there when you come back
(an orange dot next to Plant builder means unsaved changes). **New chat** clears the
conversation. Ctrl+B collapses the sidebar to icons. The model starts loading as soon as
the window opens (the dot at the bottom of the sidebar turns green when it's ready).
`--browser` opens the same page in the web browser instead. Or ask one question in the terminal:

```powershell
.venv\Scripts\python.exe PlantChat\app.py --ask "when did compactor 2 trip?"
```

Under each answer, "Plan" shows which blocks the model called and with what arguments.

## Plant model builder (the semantic layer)

The chatbot only knows the plant through one file, the plant model (`plant_file` in
`config.yaml`, the demo one is `PlantData/demo/plant.yaml`). Nothing about the plant is in
the code. The builder edits that file:

- Click **Plant builder** in the sidebar, or double-click `PlantChat\PlantModel.cmd` (or run
  `.venv\Scripts\python.exe PlantChat\app.py --builder`) to open the window in that mode.
- **Equipment templates** (left): a kind of equipment (Reactor, Compactor, Gate, Screen,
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

## Files

| File | Purpose |
|---|---|
| `config.yaml` | Model, Ollama address, which plant file and data source to use |
| `llm.py` | The only code that talks to the model. Swap the model in `config.yaml`, or add another adapter |
| `agent.py` | The chat loop: system prompt, schema checks on every tool call, errors fed back to the model |
| `plant.py` | Loads, checks and saves the plant model (semantic layer) and resolves names to tags |
| `tools.py` | The function blocks (data, charts) and their JSON schemas |
| `analysis.py` | The maths the blocks use: formulas, smoothing, correlation, regression, curve fits |
| `app.py`, `static/index.html` | Local web server, the desktop window (pywebview) and the app shell: the sidebar that switches modes |
| `static/chat.html` | The chat mode |
| `static/builder.html` | The Plant builder mode: templates, the asset canvas with links, tags and nicknames |
| `PlantChat.cmd`, `PlantModel.cmd` | Double-click launchers (starting in Chat or in Plant builder), without a console window |
| `test_plantchat.py` | Tests without the LLM: name resolution, the model file (old format, checks, save), trips vs the planted ground truth, the loop with a fake model |

## Trying another model

Any Ollama model with tool calling works: change `llm.model` in `config.yaml`
(for example `llama3.1:8b`, or `qwen3:14b` which needs partial CPU offload on 8 GB).
Set `think: true` to let Qwen3 reason first: slower, sometimes better on vague questions.
