# PlantAI

PlantChat is a chat window that answers questions about the plant from PI history. A local AI
model (Qwen3 8B) picks the calculation, Python does the maths, and everything runs on your own PC.

**On this page:** [Download](#1-download) · [Unpack](#2-unpack) · [Start](#3-start-plantchat) ·
[Connect to PI](#4-connect-to-pi) · [Set up your circuit](#5-set-up-your-circuit) ·
[Ask questions](#6-ask-questions) · [Troubleshooting](#troubleshooting) ·
[Update or remove](#update-or-remove)

These steps are for a Windows PC **without admin rights**, such as a work laptop. Nothing is
installed: everything goes into one folder in your user profile.

## What you need

- 64-bit Windows 10 or 11, 16 GB of memory, and about 16 GB of free disk space. It uses about 8 GB
  once you delete the downloads.
- A GitHub account that can open this private repository.
- Best with an NVIDIA card with 8 GB, such as an RTX 3070. PlantChat finds it by itself. Without
  one it still works, but slowly (see [Ask questions](#6-ask-questions)).
- For real plant data: **PI AF Client**, which IT has to install. Without it you get demo data, so
  you can try everything else first.

## 1. Download

1. Sign in to GitHub. The repository is private, so without signing in you get a "404" page.
2. Open [Releases](https://github.com/SolexAli/PlantAI-/releases) and pick the newest
   **PlantAI work package**.
3. Download all of these files into **one** folder, for example `Downloads\PlantAI-files`. Don't use
   a OneDrive folder. Together they are about 7 GB.

| File | What it is |
|---|---|
| `PlantAI-app.zip` | PlantChat, its own Python and the demo data |
| `ollama-windows-amd64.zip` | the program that runs the AI model |
| `PlantAI-model.001`, `.002`, `.003` | the AI model, in three parts |
| `UNPACK.cmd` | puts it all together |
| `READ-ME-FIRST.txt` | a short version of these steps |

You don't need the two "Source code" files that GitHub adds. Don't unzip anything yourself.

## 2. Unpack

1. Double-click **`UNPACK.cmd`**. If Windows says "Windows protected your PC", choose
   **More info**, then **Run anyway**.
2. Wait a few minutes. It puts everything in `C:\Users\<you>\PlantAI`, checks that the model was not
   damaged in the download, then starts it and asks one question.
3. Read the last lines. You want to see **Ready**, and on a PC with an NVIDIA card a line such as
   `100% of the model on the graphics card`. It also says whether this PC has the PI software.
4. You can now delete the downloaded files.

To use another folder, open a Command Prompt in the download folder and run `UNPACK.cmd D:\Tools`.
That makes `D:\Tools\PlantAI`.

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

| | NVIDIA card with 8 GB | No graphics card |
|---|---|---|
| Simple question | 2 to 10 seconds | about a minute |
| "Why" or multi-step question | about 30 seconds | several minutes |
| Health scan, about 150 tags over 7 days | about 40 seconds | 6 to 7 minutes |

The times with a card, and both scan times, were measured on demo data on a desktop PC with an RTX 3070.
The other times without a card are estimates. The first question after starting takes longer, because the
model is still loading. Reading from a real PI server takes extra time, mostly the
first time you ask about a period.

**Check the answers that matter.** The numbers come from calculations on the data, but the AI model writes
the explanation and can get a cause wrong. The button under an answer that says, for example, **2 steps**
shows what was calculated, and **Calculation report** opens a PDF with every value and chart. The **Artifacts** page (Ctrl+3) keeps all
reports.

## Troubleshooting

| What you see | What to do |
|---|---|
| GitHub shows "404" | Sign in with the account that can open this repository |
| "... is not in this folder" | A download is missing. Put every file in the same folder and run `UNPACK.cmd` again |
| "The model is damaged" | Download the `PlantAI-model` parts again. The message gives the right size |
| "blocked by your administrator" | A company rule, which only IT can change. Ask them to allow `runtime\python\python.exe`, `runtime\python\pythonw.exe`, `runtime\ollama\ollama.exe` and the files in `runtime\ollama\lib` |
| Unpacking fails | Check the free disk space, or try another folder: `UNPACK.cmd D:\Tools` |
| Nothing opens | Use `Start PlantChat in the browser.cmd`. The reason is in `runtime\plantchat-error.log` |
| The dot at the bottom stays off green | See `runtime\ollama-server.log` |
| Answers are slow | Close other programs that use the graphics card, then run the speed check below. If it says "on the processor" on a PC with an NVIDIA card, ask IT to update the card's driver |
| **Demo data** at work | Hover over it for the reason, or run **Test connection** on the Data source page |
| *Could not load the PI AF SDK* | Ask IT for PI AF Client |
| *PI refused this Windows account* | Ask the PI admin for read access (a PI mapping) for your account |
| *did not answer in time* | Check the VPN or plant network |
| *not in this laptop's list of known servers* | Add the server in PI System Explorer (File > Connections) |
| Times are off by hours | Set the plant's time zone on the Data source page |

The speed check, from a Command Prompt in the `PlantAI` folder:

```
runtime\python\python.exe setup\check_package.py
```

## Update or remove

- **Update:** close PlantChat, download the new `PlantAI-app.zip` and `UNPACK.cmd`, and run `UNPACK.cmd`.
  The model is not needed again, and your circuits and settings stay.
- **Remove:** delete the `PlantAI` folder. You can also delete `C:\Users\<you>\.ollama`, which holds a
  small key file, if you don't use Ollama for anything else.

## Your data stays on the PC

PlantChat and the AI model run on the laptop and can't be reached from other PCs. Your circuits, PI
settings and reports stay in the `PlantAI` folder and are kept out of git. Reports contain plant data,
so treat them that way when you share them.

## More

| Page | What is in it |
|---|---|
| [PlantChat/README.md](PlantChat/README.md) | every feature, the Plant builder, changing the model |
| [WORK_SETUP.md](WORK_SETUP.md) | all PI settings and how PI data is read |
| [WORK_PACKAGE.md](WORK_PACKAGE.md) | what is in the package and how to build a new one |
| [setup/README.md](setup/README.md) | running from the source code on a PC where you can install things |
| [PlantData/README.md](PlantData/README.md) | the data layer and the demo data |
