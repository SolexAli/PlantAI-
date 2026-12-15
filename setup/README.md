# Setup: one folder that runs on its own

**Work laptop without admin rights or Python?** Use the one-zip way instead:
[WORK_PACKAGE.md](../WORK_PACKAGE.md). This page is about setting up a PC that has Python.

PlantChat's AI model and the program that runs it live **inside the project folder**, so one
folder is all a PC needs. Nothing is installed in Windows, nothing goes in the user profile, no
admin rights are needed:

```
PlantAI\
  Setup.cmd                        double-click once
  PlantChat\PlantChat.cmd          double-click to use
  .venv\                           Python packages
  runtime\llama\                   llama.cpp's llama-server, CPU build (~30 MB)
  runtime\llama-cuda\              the same with NVIDIA CUDA 12.4 (only on a PC with an NVIDIA card, ~780 MB)
  models\gpt-oss-20b-MXFP4.gguf    the model (OpenAI gpt-oss-20b, 12.1 GB)
```

PlantChat starts the model server itself when it opens (on port 11435) and stops it when it
closes. The dot at the bottom of the sidebar turns green when the model is loaded.

## Why the weights are not in git

GitHub refuses files over 100 MB, and Git LFS's free quota is 1 GB, so a 12 GB model can't ride in
the repository. `runtime\`, `models\*.gguf` and `wheels\` are in `.gitignore`, and `Setup.cmd` (or
`setup\fetch.py`) fills them once. After that the folder is self-contained.

## Setup.cmd

Run it once on each PC (safe to run again; finished steps are skipped):

1. **Python packages**: makes `.venv` and installs the requirements.
2. **Model server**: llama.cpp release b13298 into `runtime\llama`; with an NVIDIA card also the
   CUDA build into `runtime\llama-cuda` (`--cpu-only` skips it).
3. **Model weights**: `models\gpt-oss-20b-MXFP4.gguf`, from `--from <folder>` (USB stick or another
   PlantAI copy) or downloaded from Hugging Face. A stopped download goes on where it stopped.
4. **Check**: starts the server, loads the model and asks it one question.

Options (`Setup.cmd --help`): `--from E:\PlantAI`, `--cpu-only`, `--portable-python`,
`--skip-python`, `--skip-check`.

Every download is pinned and checked against its sha256 (`setup\fetch.py`). To move to a newer
llama.cpp build, change `LLAMA_BUILD` and the sha256 values there.

## Settings (PlantChat\config.yaml, llm section)

| key | default | meaning |
|---|---|---|
| `provider` | `llamacpp` | llama-server or any OpenAI-compatible server; `ollama` for an installed Ollama |
| `model_file` | `gpt-oss-20b-MXFP4.gguf` | the weights, in `models\` or a full path |
| `server` | `auto` | `auto`: the project's own llama-server when runtime and model are there, else `url`. `bundled`: always the project's own. `external`: only `url`. |
| `gpu` | `auto` | `auto`: the CUDA build when it is there and the PC has an NVIDIA card; `cpu`; `cuda` |
| `server_args` | `[]` | extra llama-server options, e.g. `["--threads", "8"]` |
| `bundled_port` | `11435` | port of the project's own server |
| `reasoning_effort` | on: medium, off: low | how much gpt-oss reasons on complex / simple questions |

`python PlantChat\model_server.py` shows which server and model the app would use;
`--serve` starts it on its own. The server's log is `runtime\llama-server.log`.

## How tool calls stay checked

llama-server runs with `--jinja`: it uses gpt-oss's own chat template and constrains every tool
call's arguments to that tool's JSON schema while the model writes them. PlantChat then checks
each call against the schema again before it runs (as before), so `run_plan` plans stay
schema-checked.
