# PlantAI

PlantChat is a chat window that answers questions about the plant from PI history. A local AI
model (OpenAI's open-weight gpt-oss-20b) picks the calculation, Python does the maths, and everything runs on your own PC.

**On this page:** [Get the folder](#1-get-the-folder) · [Unzip and check](#2-unzip-and-check) · [Start](#3-start-plantchat) ·
[Connect to PI](#4-connect-to-pi) · [Set up your circuit](#5-set-up-your-circuit) ·
[Ask questions](#6-ask-questions) · [Troubleshooting](#troubleshooting) ·
[Update or remove](#update-or-remove)

These steps are for a Windows PC **without admin rights**, such as a work laptop. Nothing is
installed: everything goes into one folder in your user profile.

## What you need

- 64-bit Windows 10 or 11, 16 GB of memory (32 GB is better), and about 27 GB of free disk space
  while unzipping (the zip is about 13 GB; you can delete it afterwards).
- No graphics card needed: the model runs on the processor. An NVIDIA card makes it faster when the
  folder also has `runtime\llama-cuda` (see [WORK_PACKAGE.md](WORK_PACKAGE.md)).
- For real plant data: **PI AF Client**, which IT has to install. Without it you get demo data, so
  you can try everything else first.

## 1. Get the folder

PlantAI travels as one zip, `PlantAI-work-<date>.zip`, that holds the whole folder: PlantChat, its own
Python, the program that runs the model (llama.cpp's `llama-server`) and the model itself. It is made
on a PC with internet ([WORK_PACKAGE.md](WORK_PACKAGE.md)) and carried over on Google Drive or a USB
disk. Download it into a normal folder, not OneDrive.

## 2. Unzip and check

1. Right-click the zip > **Extract All**, into for example `C:\Users\<you>`. That makes
   `C:\Users\<you>\PlantAI`. (Or from a Command Prompt: `tar -xf PlantAI-work-<date>.zip`.)
2. Double-click **`Check PlantAI.cmd`** in the `PlantAI` folder. If Windows says "Windows protected
   your PC", choose **More info**, then **Run anyway**. It loads the model (a minute or two), asks it
   one question and says how fast it answers, and whether this PC has the PI software.
3. You can now delete the zip.

## 3. Start PlantChat

1. Open the `PlantAI` folder and double-click **`Start PlantChat.cmd`**.
2. Wait until the dot at the bottom of the sidebar turns green. The model is then ready.
3. Type a question, for example *When did compactor 1 last trip?*

If no window appears, use **`Start PlantChat in the browser.cmd`**. Closing PlantChat also stops
the AI model.

## 4. Connect to PI

PlantChat only reads from PI. It never writes to it.

1. **Get the PI software.** If PI System Explorer works on the laptop, you already have it. If not,
   ask IT to install **PI AF Client**.
2. **Get on the plant network** or VPN, then start PlantChat.
3. **Look at the line above the plant name in the sidebar:**

   | Sidebar | Meaning |
   |---|---|
   | green dot, **PI · SERVERNAME** | reading real PI data from the laptop's default PI server |
   | blue dot, **Demo data** | no PI software on this PC |
   | amber dot, **Demo data** | PI software is there, but PI did not answer. Hover over it for the reason |
   | red dot, **No data source** | neither worked |

4. **If it isn't green,** click that line to open the **Data source** page (Ctrl+4). Pick the PI server
   and press **Test connection**. Each failed check says how to fix it. Then press **Save and use**.
5. **Once PI works, choose *PI only*** on that page. PlantChat then tells you when PI is down instead
   of switching to demo data.

The same checks also run without PlantChat. Open a Command Prompt in the `PlantAI` folder and run:

```
runtime\python\python.exe PlantData\check_pi.py
```

> Reading PI has been tested against a stand-in for the PI software, not yet against a real PI
> server. If a check fails at work, keep its text: it says what to fix.

All PI settings are explained in [WORK_SETUP.md](WORK_SETUP.md). Skip `setup_work.cmd` there: the
package already contains what it installs.

## 5. Set up your circuit

PlantChat needs to know which equipment you have and which PI tag belongs to each signal. That list is
called a *circuit*. The demo circuit only works with demo data, so make your own once PI is connected:

- **From PI AF (quickest):** on the **Data source** page, browse to your area in the PI AF section and
  press **Make a circuit from this element**.
- **By hand:** click the circuit name at the top of the sidebar, choose **New circuit…**, and add the
  equipment and tags in the **Plant builder** (Ctrl+2).

Then, in the Plant builder, add the normal ranges, the trip limits, the nicknames people use and the
links between equipment. Better details here give better answers. Pick the active circuit at the top
of the sidebar.

## 6. Ask questions

| You want | Ask something like |
|---|---|
| a value or an average | *What was the average product tph last week?* |
| a chart | *Plot compactor 1 and 2 amps for yesterday* |
| trips and stops | *List the compactor 1 trips this year* |
| a comparison | *Compare the average elevator amps of August and September 2026* |
| a relationship | *How does compactor 1 pressure affect product tph?* |
| a cause | *Why were compactor 2 amps so low last night?* |
| a health scan | *Anything abnormal in the last 7 days?* |

How long answers take with gpt-oss-20b has not been measured yet. The model reads about 3.6 billion
of its 21 billion parameters per word, so on a recent laptop processor expect roughly tens of seconds for
a simple question and minutes for "why" questions and health scans. `Check PlantAI.cmd` shows this PC's
speed. The first question after starting takes longer, because the
model is still loading. Reading from a real PI server takes extra time, mostly the
first time you ask about a period.

**Check the answers that matter.** The numbers come from calculations on the data, but the AI model writes
the explanation and can get a cause wrong. The button under an answer that says, for example, **2 steps**
shows what was calculated, and **Calculation report** opens a PDF with every value and chart. The **Artifacts** page (Ctrl+3) keeps all
reports.

## Troubleshooting

| What you see | What to do |
|---|---|
| "The model file ... is not in" | The zip was not unzipped completely. Check the free disk space and unzip again |
| "blocked by your administrator", or the check says Windows blocked the model server | A company rule (or Smart App Control on a home PC) that only lets signed programs run. llama.cpp's files are not signed, so only IT can allow `runtime\llama\llama-server.exe` and the `.dll` files next to it |
| Unzipping fails | Check the free disk space, or try `tar -xf` (step 2) |
| Nothing opens | Use `Start PlantChat in the browser.cmd`. The reason is in `runtime\plantchat-error.log` |
| The dot at the bottom stays off green | See `runtime\llama-server.log` |
| Answers are slow | On the processor that is expected: simple questions take tens of seconds, "why" questions minutes. Close other heavy programs and run `Check PlantAI.cmd` for the speed |
| **Demo data** at work | Hover over it for the reason, or run **Test connection** on the Data source page |
| *Could not load the PI AF SDK* | Ask IT for PI AF Client |
| *PI refused this Windows account* | Ask the PI admin for read access (a PI mapping) for your account |
| *did not answer in time* | Check the VPN or plant network |
| *not in this laptop's list of known servers* | Add the server in PI System Explorer (File > Connections) |
| Times are off by hours | Set the plant's time zone on the Data source page |

The speed check is `Check PlantAI.cmd` (the same as `runtime\python\python.exe setup\check_package.py`).

## Update or remove

- **Update:** close PlantChat and unzip a newer zip over the folder. Your circuits (`PlantData\circuits`,
  `PlantData\local`) and `*.local.yaml` files are not in the zip, so they stay.
- **Remove:** delete the `PlantAI` folder. Nothing else was installed.

## Your data stays on the PC

PlantChat and the AI model run on the laptop and can't be reached from other PCs. Your circuits, PI
settings and reports stay in the `PlantAI` folder and are kept out of git. Reports contain plant data,
so treat them that way when you share them.

## More

| Page | What is in it |
|---|---|
| [PlantChat/README.md](PlantChat/README.md) | every feature, the Plant builder, changing the model |
| [WORK_SETUP.md](WORK_SETUP.md) | all PI settings and how PI data is read |
| [WORK_PACKAGE.md](WORK_PACKAGE.md) | what is in the zip and how to make a new one |
| [setup/README.md](setup/README.md) | running from the source code on a PC where you can install things |
| [PlantData/README.md](PlantData/README.md) | the data layer and the demo data |
