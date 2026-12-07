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

This opens the chat in its own desktop window, light or dark to match Windows. The model
starts loading as soon as the window opens (the dot at the top turns green when it's ready).
`--browser` opens the same page in the web browser instead. Or ask one question in the terminal:

```powershell
.venv\Scripts\python.exe PlantChat\app.py --ask "when did compactor 2 trip?"
```

Under each answer, "Plan" shows which blocks the model called and with what arguments.

## Function blocks (`tools.py`)

| Block | What it does |
|---|---|
| `trend(signals, start, end)` | Chart of up to 6 signals (one panel per unit, normal range and trip limit drawn) plus their statistics |
| `statistics(signal, start, end, interval)` | Average, min, max, time outside the normal range, or one row per interval (e.g. daily averages) |
| `find_stops(asset, start, end, only_trips)` | Every stop of an asset from the data itself, with duration, the peak before it, whether it was a high-load trip and whether the whole circuit was down |
| `current_status(asset, at)` | Latest value of every attribute of an asset against its normal range |

Names like "comp 1 amps" or "product tph" are resolved in `plant.py` from the
nicknames and attributes in the plant file, so nothing plant-specific is in the
code. Times use PI syntax (`*`, `*-7d`) or dates.

## Files

| File | Purpose |
|---|---|
| `config.yaml` | Model, Ollama address, which plant file and data source to use |
| `llm.py` | The only code that talks to the model. Swap the model in `config.yaml`, or add another adapter |
| `agent.py` | The chat loop: system prompt, schema checks on every tool call, errors fed back to the model |
| `plant.py` | Loads the semantic layer and resolves names to tags |
| `tools.py` | The function blocks and their JSON schemas |
| `app.py`, `static/index.html` | Local web server, the desktop window (pywebview) and the chat page |
| `PlantChat.cmd` | Double-click launcher without a console window |
| `test_plantchat.py` | Tests without the LLM: name resolution, trips vs the planted ground truth, the loop with a fake model |

## Trying another model

Any Ollama model with tool calling works: change `llm.model` in `config.yaml`
(for example `llama3.1:8b`, or `qwen3:14b` which needs partial CPU offload on 8 GB).
Set `think: true` to let Qwen3 reason first: slower, sometimes better on vague questions.
