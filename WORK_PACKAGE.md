# PlantChat on a work laptop without admin rights

One set of files, downloaded from the repository's **Releases** page, that runs from a folder in
your user profile. No installer, no Python or pip on the laptop, no service, no registry or PATH
change, no firewall question (both servers listen on `127.0.0.1` only).

## Get it

1. Open the repository on GitHub > **Releases** > *PlantAI work package* and download every file into
   one folder (not OneDrive). The repository is private, so sign in first.
2. Double-click **UNPACK.cmd**. It uses only programs that come with Windows (`tar`, `copy`,
   `certutil`), puts everything in `C:\Users\<you>\PlantAI`, checks the model against its
   sha256, then starts it once and asks it a question. Another place: `UNPACK.cmd D:\Tools`.
3. Start **Start PlantChat.cmd** in that folder.

| File | What |
|---|---|
| `PlantAI-app.zip` | the code, Python 3.15 with every package (also the PI ones), the demo data |
| `ollama-windows-amd64.zip` | the official Ollama release, with the NVIDIA libraries |
| `PlantAI-model.001` to `.003` | the Qwen3 8B weights in parts (GitHub allows 2 GB per file) |
| `UNPACK.cmd`, `READ-ME-FIRST.txt` | |

## Graphics card

The model server looks for an NVIDIA card each time it starts and uses it if the driver is there;
otherwise it runs on the processor. Nothing to set. On an 8 GB card (RTX 3070, desktop or
laptop) the context is kept at 16k so the whole model fits on it. `UNPACK.cmd` ends with the
speed and how much of the model is on the card; run that check again with

```
runtime\python\python.exe setup\check_package.py
```

## PI

The PI AF SDK is the one thing that cannot be in the package: it comes with **PI AF Client** (or PI
System Explorer), and IT installs it. If it is there, PlantChat connects to the laptop's default PI
server by itself; if not, it shows the demo data. Details: [WORK_SETUP.md](WORK_SETUP.md) (skip
`setup_work.cmd`, the package already has those Python packages). The PI check:

```
runtime\python\python.exe PlantData\check_pi.py
```

## What can stop it

| What you see | Why | What to do |
|---|---|---|
| "Windows protected your PC" on `UNPACK.cmd` | the file came from the internet | More info > Run anyway |
| "blocked by your administrator" / "This app has been blocked" | AppLocker or WDAC rules for user folders | Only IT can allow it: `runtime\python\python.exe` and `pythonw.exe` (publisher Python Software Foundation), `runtime\ollama\ollama.exe` and what is in `runtime\ollama\lib` (publisher Ollama) |
| PlantChat opens in the browser | Edge WebView2 is missing or blocked | nothing, it works the same |
| Nothing appears | see `runtime\plantchat-error.log`, or use *Start PlantChat in the browser.cmd* | |
| Slow answers, "on the processor" | no NVIDIA card, or its driver is too old | update the driver (IT) |

## Update, remove

* **Update:** download the newer `PlantAI-app.zip` and `UNPACK.cmd`, run `UNPACK.cmd`. The model is not
  downloaded again. Your circuits (`PlantData\circuits`, `PlantData\local`) and `*.local.yaml` files stay.
* **Remove:** delete the `PlantAI` folder. Ollama also leaves a small key file in
  `C:\Users\<you>\.ollama`, which you can delete too.

## Build a new one

Raise the number in `setup/PACKAGE_VERSION` and push: GitHub builds the files and attaches them to a
new release (`.github/workflows/package.yml`, about half an hour). By hand, on Windows:
`python setup/make_package.py --out C:/pkg` (`--app-only` for just the code).
