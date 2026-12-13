# Taking PlantChat to the plant (PI)

PlantChat reads the plant's PI history through the **PI AF SDK**. With the default setting
(`source: auto` in `PlantData/config.yaml`) it does this by itself: on a laptop that can reach
a PI server it connects to the laptop's **default PI server**; anywhere else it uses the demo
data. The same git folder works at home and at work, with no edits.

The sidebar shows which one is in use, just above the plant name:

| Sidebar | Meaning |
|---|---|
| green dot, **PI · SERVERNAME** | Reading real PI data |
| blue dot, **Demo data** | No PI software on this PC (normal at home) |
| amber dot, **Demo data** | This PC has PI software but PI could not be reached: hover for the reason |
| red dot, **No data source** | Neither worked (for example `source: pi` and PI is down) |

Click it to open the **Data source** page (or press Ctrl+4).

## First time on the work laptop (about 10 minutes)

1. **Get the code there:** `git clone` (or `git pull`) the repository into a folder such as
   `C:\Users\<you>\Documents\PlantAI`.
2. **Check the AF SDK is installed.** If PI System Explorer or PI Vision tools work on the
   laptop, it is. Otherwise ask IT for *PI AF Client* (it installs the AF SDK into
   `C:\Program Files\PIPC\AF\PublicAssemblies\4.0`).
3. **Double-click `setup_work.cmd`** in the PlantAI folder. It creates `.venv` if needed,
   installs PlantChat's packages plus `pythonnet` and `tzlocal`, and then runs the
   PI check. Behind a company proxy, see the message it prints if pip fails.
4. **Read the check's result.** Every line is `[ OK ]`, `[FAIL]` (with what to do) or `[ -- ]`
   (skipped). It ends with either *PI works* or the first thing to fix.
5. **Start PlantChat** (`PlantChat\PlantChat.cmd`). The sidebar should say **PI · YOURSERVER**.

Then build the real semantic layer at work (it never goes into git):

* **From PI AF (quickest):** Data source page > *PI AF: start a circuit from it* > Browse to the
  area's element > *Make a circuit from this element*. Child elements become assets, their
  attributes that point at PI tags become signals, AF element templates become equipment
  templates, and digital state sets become ON/OFF states. Then add nicknames, normal ranges and
  links in the Plant builder.
* **By hand:** Circuit picker > *New circuit…*, then type tags in the builder (they autocomplete
  from PI).

To keep the circuit files out of the repository folder's tracked files, put this in
`PlantChat\config.local.yaml`:

```yaml
plant_file: ../PlantData/local/plant.yaml   # optional: your main circuit
circuits_dir: ../PlantData/local
```

## The Data source page

* **Status:** the server, its version, the AF SDK version, the time zone, how far back
  "all the data" goes, and the reason if PI was not used. **Reconnect** opens it again.
* **Settings:** *Auto* / *PI only* / *Demo data*, the PI server (from the list the laptop knows,
  the default marked), the time zone, how far back "all the data" goes, and an optional tag
  to read. **Test connection** runs the checks (connect, search, read the last hour) without
  switching. **Save and use** writes `PlantData\config.local.yaml` (out of git) and switches at
  once, no restart.
* **Setup checklist:** the same checks as `check_pi.py`, with the fix for each failure.
* **PI AF:** browse servers, databases and elements, see each element's attributes and tags,
  and make a circuit from one element.

*PI only* is the safer choice for real work once PI is set up: if PI is down, PlantChat says so
instead of quietly showing demo data. `python PlantData\check_pi.py --save` sets it from the
command line.

## Settings (PlantData/config.yaml, override in PlantData/config.local.yaml)

| Setting | Default | What it does |
|---|---|---|
| `source` | `auto` | `auto`, `pi` or `mock` |
| `timezone` | `auto` | `auto` = the laptop's time zone for PI (UTC for the demo data), or a name like `Africa/Johannesburg` |
| `pi.server` | empty | empty = the laptop's default PI server |
| `pi.timeout` | `10` | seconds to wait for a connect (data calls get 6x this, at least 60 s) |
| `pi.history_start` | `*-365d` | where "all the data" starts |
| `pi.max_points` | `50000` | values per PI call; longer periods are read in pieces |
| `pi.cache_dir` | `local/pi_cache` | past months of data are cached here (plant data, out of git); empty = off |
| `pi.cache_settle` | `1D` | only months that ended at least this long ago are cached |

## How PI data is read (what was made robust)

* **PIconnect is optional.** `pythonnet` alone finds and loads the AF SDK (from `%PIHOME%`, then
  `C:\Program Files\PIPC`); if PIconnect is installed its loader is used instead. The reads call the
  AF SDK directly, which has been stable for years. PIconnect is no longer installed by default:
  it needs pandas below 3, which newer Pythons cannot get.
* **Time zones.** Times are sent to PI as exact UTC instants, never as text (which PI would read
  in the laptop's local time). Results come back in the configured zone, daylight saving included
  (needs `tzlocal`).
* **Bad data.** System states such as *Bad Input*, *I/O Timeout*, *Shutdown*, *No Data* become
  gaps (NaN), so averages and stops are not skewed.
* **Digital tags.** ON/OFF style tags give their state code (0, 1, ...); the names are kept and
  the AF import writes them into the circuit as states.
* **Long periods.** A year of 1-minute data is read in pieces (month by month, at most
  `max_points` per call), so it stays under the server's ArcMaxCollect limit. Raw (recorded)
  reads are cut by week and halved again if the server still refuses.
* **Caching.** Recent reads stay in memory for a minute; past months of interpolated data are
  kept on disk, so the second "over the last year" question is fast. "Now" is rounded down to
  the minute so repeated questions hit the cache.
* **Clear errors.** Connection problems come with a hint: no PI mapping for your account, timed
  out (VPN?), unknown server name, tag not found, too many values.
* **No silent server switch.** A server name that the laptop does not know is an error that lists
  the known servers (PIconnect would quietly use the default server instead).

## When something goes wrong

| Symptom | Try |
|---|---|
| Sidebar says *Demo data* at work | Hover it for the reason, or open the Data source page and run *Test connection* |
| *Could not load the PI AF SDK* | `setup_work.cmd` again; check Python is 64-bit; ask IT for PI AF Client |
| *PI refused this Windows account* | Ask the PI admin for a PI mapping for your user (read access) |
| *did not answer in time* | VPN / plant network; raise `pi.timeout` |
| *not in this laptop's list of known servers* | Add it in PI System Explorer (File > Connections) |
| Times look shifted by hours | Set `timezone` to the plant's zone name; install `tzlocal` |
| "All the data" is too short | Raise `pi.history_start` (e.g. `*-1095d`) |
| Wrong old values after a PI backfill | Delete `PlantData\local\pi_cache` |

Not tested against a real PI server yet (there is none at home): the code was tested on a fake
AF SDK (`python PlantData\test_pi_source.py`). The first run at work is the real test, so run
`setup_work.cmd` and send the check's output if anything fails.
