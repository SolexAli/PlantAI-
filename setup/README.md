# Setup: one folder that runs on its own

**Work laptop without admin rights or Python?** Use the ready-made package instead:
[WORK_PACKAGE.md](../WORK_PACKAGE.md). This page is about setting up a PC with Python.

PlantChat's AI model and the program that runs it live **inside the project folder**, so
one folder is all a PC needs. Nothing is installed in Windows, nothing goes in the user
profile, no admin rights are needed:

```
PlantAI\
  Setup.cmd               double-click once
  PlantChat\PlantChat.cmd double-click to use
  .venv\                  Python packages
  runtime\ollama\         the model server (portable Ollama, ~130 MB unpacked without GPU libraries)
  models\ollama\          the model weights (Qwen3 8B Q4, ~5 GB)
```

PlantChat starts the model server itself when it opens (on port 11435, so it never clashes
with an Ollama installed on the PC) and stops it when it closes. The dot at the bottom of the
sidebar turns green when the model is loaded.

## Why the weights are not in git

GitHub refuses files over 100 MB, and Git LFS's free quota is 1 GB of storage and 1 GB of
download a month, so a 5 GB model can't ride in the repository. So `runtime\`, `models\ollama\`
and `wheels\` are in `.gitignore`, and `Setup.cmd` fills them once. After that the folder is
self-contained: copy it anywhere and it works.

## Setup.cmd

Run it once on each PC (safe to run again; finished steps are skipped):

1. **Python packages**: makes `.venv` and installs the requirements (offline from `wheels\`
   when the folder came from an offline bundle).
2. **Model server**: unpacks a portable Ollama (pinned version) into `runtime\ollama`. It reads only
   the files this PC needs straight out of the release zip: ~50 MB on a laptop without an NVIDIA
   GPU instead of the 1.8 GB zip. With an NVIDIA GPU it also takes the matching CUDA libraries.
3. **Model weights**: into `models\ollama`. Taken from the first of:
   `--from <folder>` (USB stick or another PlantAI copy), an Ollama already installed on this PC
   (at home: copies your existing `qwen3:8b`, no download), or a download from the Ollama library.
4. **Check**: starts the server, loads the model and asks it one question.

Options (`Setup.cmd --help`): `--from E:\PlantAI`, `--ollama-zip <zip downloaded in a browser>`,
`--cpu-only`, `--no-reuse`, `--skip-check`.

## Work PC whose network blocks the downloads: offline bundle

At home, after `Setup.cmd`:

```powershell
.venv\Scripts\python.exe setup\make_bundle.py --python 3.12
```

`--python` is the Python version on the work PC (default: the home one). This writes
`dist\PlantAI-offline-<date>.zip` (~5.3 GB): the code (as it is in your folder now, without
your gitignored circuits or local config), the model server without the GPU libraries, the
model, and every Python package as a wheel. It is cut into 1.9 GB parts with a `JOIN.cmd`
(FAT32 USB sticks take at most 4 GB per file; `--split-mb 0` for one file on an NTFS/exFAT stick).
Add `--with-mock-data` to carry the demo data too.

On the work PC: put the parts in one folder, run `JOIN.cmd`, unzip (Explorer, or
`tar -xf PlantAI-offline-<date>.zip`), double-click `Setup.cmd`. It downloads nothing.

Afterwards, code updates still come with `git pull`; the model stays where it is.

**Without a USB stick**: the same parts can be uploaded by hand as assets of a GitHub Release
of the repository (each asset may be up to 2 GB) and downloaded in the browser at work, then
joined the same way. Because the repository is private, the download needs your GitHub login.

## Settings (PlantChat\config.yaml, llm section)

| key | default | meaning |
|---|---|---|
| `server` | `auto` | `auto`: the project copy if Setup.cmd has filled it, else our own server on the program and model of an Ollama installed on the PC, else the Ollama at `url`. `bundled`: always the project copy. `external`: only `url`. |
| `bundled_port` | `11435` | port of the project's own server |
| `server_env` | flash attention, q8_0 KV cache | settings for the project's own server (so the model fits an 8 GB card) |
| `url` | `http://localhost:11434` | an Ollama installed on the PC |

`python PlantChat\model_server.py` shows which server and model the app would use;
`--serve` starts it on its own. The server's log is `runtime\ollama-server.log`.

## Other ways considered

- **llama-cpp-python inside the venv** (no separate server at all): needs a C++ compiler or
  third-party prebuilt wheels on Windows, and PlantChat's tool calling would have to be
  rebuilt on it. The portable Ollama keeps the exact model and tool calling that were tested.
- **Git LFS**: 1 GB free; the model is 5 GB, so it needs a paid data pack and every clone pulls it.
- **Installed Ollama** (the old way): still works (`server: external`), but needs an install
  and keeps the model in the user profile, not in the project.
