# PlantAI in one zip, for a PC without admin rights or internet

The whole project folder travels as one zip: the code, a complete Python with every package, the
program that runs the model (llama.cpp's `llama-server`, CPU build) and the model (OpenAI
gpt-oss-20b, 12.1 GB). On the target PC nothing is installed and nothing is downloaded: no Python,
no pip, no service, no registry or PATH change, no firewall question (both servers listen on
`127.0.0.1` only).

## Make the zip (at home)

1. Fill the folder. This downloads about 12.5 GB; the scheduled download does the same at night:

   ```
   .venv\Scripts\python.exe setup\fetch.py --python
   ```

   It goes on where it stopped when run again, and checks every file against its sha256.
   The log of a scheduled run is `runtime\fetch.log`; `runtime\FETCH-DONE.txt` appears when it finished.

2. Make the zip (a few minutes; the weights are stored as they are, they do not compress):

   ```
   .venv\Scripts\python.exe setup\make_zip.py
   ```

   That writes `dist\PlantAI-work-<date>.zip`, about 13 GB. `--out E:\` writes it to a USB disk.

3. Upload it to Google Drive (drive.google.com > New > File upload, or the Drive desktop app,
   which resumes a broken upload). Drive takes files up to 5 TB and 750 GB of uploads a day, but a free
   account has **15 GB in all**, shared with Gmail and Photos, so a 13 GB zip needs most of it.

## Use it (at work)

1. Download the zip from Drive (it warns that it cannot scan a file this big for viruses: Download
   anyway). Not into OneDrive.
2. Right-click > **Extract All** (or `tar -xf PlantAI-work-<date>.zip` in a Command Prompt). It makes a
   `PlantAI` folder. About 13 GB more disk space while both are there.
3. Double-click **Check PlantAI.cmd**: it loads the model, asks one question and says how fast it is.
4. Double-click **Start PlantChat.cmd**.

| In the zip | What |
|---|---|
| `PlantChat\`, `PlantData\`, `setup\` | the code and the demo data |
| `runtime\python\` | Python 3.15 from python.org (signed by the Python Software Foundation) with every package, also the PI ones |
| `runtime\llama\` | `llama-server.exe` and its DLLs, llama.cpp build b13298, CPU only (~30 MB) |
| `models\gpt-oss-20b-MXFP4.gguf` | the model, 12.1 GB, Apache 2.0 licence |
| `Start PlantChat.cmd`, `Start PlantChat in the browser.cmd`, `Check PlantAI.cmd` | |

## Signed programs only?

llama.cpp's release files are **not signed**. Windows' Smart App Control (Windows 11 home PCs) and
company code rules (WDAC, AppLocker) can refuse unsigned programs or DLLs; the check then says the
model server was blocked. Only the PC's owner or IT can allow it: `runtime\llama\llama-server.exe` and
the `.dll` files next to it.

## Graphics card

The work zip is CPU only. For a PC with an NVIDIA card, `setup\fetch.py --cuda` adds
`runtime\llama-cuda` (~780 MB), `setup\make_zip.py --cuda` keeps it in the zip, and PlantChat uses it
by itself when it finds the card (`llm.gpu` in `PlantChat\config.yaml`).

## PI

The PI AF SDK cannot be in the zip: it comes with **PI AF Client** (or PI System Explorer), and IT
installs it. If it is there, PlantChat connects to the laptop's default PI server by itself; if not,
it shows the demo data. Details: [WORK_SETUP.md](WORK_SETUP.md) (skip `setup_work.cmd`, the zip already
has those Python packages). The PI check: `runtime\python\python.exe PlantData\check_pi.py`

## Update, remove

* **Update:** unzip a newer zip over the folder. Your circuits (`PlantData\circuits`, `PlantData\local`)
  and `*.local.yaml` files are not in the zip, so they stay. For a code-only update, copy the changed
  `PlantChat\` and `PlantData\` folders.
* **Remove:** delete the `PlantAI` folder.
