# Stress-test bug log

Adversarial rounds against PlantChat with the real model (qwen3:8b via Ollama on the
home PC, RTX 3070). Each round asks tricky questions in fresh chats (`run.py`), and every
answer is checked against ground truth computed straight from the Parquet files and the
simulator's event list (`truth.py`, which shares no code with PlantChat). Each fix has a
regression test in `test_plantchat.py` (class `TestStressFixes`, test names start with the
bug number).

| # | Found by | Symptom (what went wrong) | Cause | Fix |
|---|---|---|---|---|
| B01 | probing the blocks for round 1 | "elevator pressure", "screen temperature", "gate 1 amps" quietly returned a *different* signal (elevator amps, screen load, gate state), so the model would report it as the thing asked for | `resolve()` returned the only attribute of a one-attribute asset without checking the words left over | `resolve()` refuses when words remain that match no attribute, and the error tells the model to say the signal is not measured |
| B02 | probing | "compactor 1 amps and compactor 2 amps" became compactor 1 only; "screen overs" became screen load; "compactor 1 temp amps" became amps | the longest matching name won; other assets or attributes in the text were ignored | several assets, or two attributes, in one signal are refused with a message to use one signal each |
| B03 | probing | "compactor amps" and "compactor 3 amps" gave "No asset matches", which hides that there are two compactors and invites the model to guess | template-name fallback only handled exactly one asset of a kind | the error lists the assets of that kind and tells the model to ask the user, or to say the numbered one does not exist |
| B04 | probing | A period wholly outside the history (March 2031, 2019) returned "no good data in this period" with the requested dates, and `current_status` at 2026-12-25 returned nulls | no check of the period against the history | a clear error with the history's real span, and "do not use another period" |
| B05 | probing | `end='*+30d'` reported the period as ending 2026-12-31 with 18.9% good data | the end was not cut at now | periods are cut to the history; the result says what was cut under `important` |
| B06 | probing | `statistics` over a week gave max 156.63 A at 00:30 instead of 157.08 A at 01:55 (week of compactor 1 amps) | it read 10-min interpolated points for any period over a day, missing short peaks | statistics read every minute (up to ~5.7 years) and drop the end point that belongs to the next period |
| B07 | probing | Ali's acceptance question (compactor 1 − 2 amps over all the data) reported min −149.41 / max 153.44 A; the truth is −155.85 / 156.73 A, at other times | `trend` statistics came from the 15-min chart grid | `trend` statistics come from the exact 1-min data whatever the chart resolution |
| B08 | probing | 'compactor 1 amps / 0' returned "no good data in this period" | inf was turned into NaN silently | a formula with no valid value is an error ("cannot be calculated"); partly undefined formulas get a note |
| B09 | probing | no median, no standard deviation for plain signals, no totals for t/h | not computed, so the model would have to estimate them | `median`, `std_dev` for every numeric signal; `total_over_period` for rates per hour (t/h → t) |
| B10 | probing | "average gap while running" could only be answered with stops included | `statistics` had no running filter | `statistics(running_only=true)` |
