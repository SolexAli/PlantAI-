"""
Run multi-step questions through the real model and save everything to judge them.

    python PlantChat/try_chains.py                  # the built-in questions
    python PlantChat/try_chains.py out.json 3 5     # only questions 3 and 5, results to out.json

Each question starts a fresh chat. Prints per question: the mode, thinking size, every step
(id, block, which steps fed it, ok/error), the answer, time and tokens. Writes the full
results (trace with results, thinking text) to try_chains_results.json or the file given.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from app import build, start_model  # noqa: E402

DEMO = HERE.parent / "PlantData" / "demo" / "plant.yaml"     # whatever circuit is picked in the app

QUESTIONS = [
    "What happened to compactor 2 amps in the hour before each compactor 2 trip? Did they rise first?",
    "Compare compactor 1 amps this week vs last week and give me the percent change in the average.",
    "When was compactor 1 amps above 125 A in the last 30 days, and how long was the longest episode?",
    "Which of the two compactors had the higher average amps over the last 7 days, and by how many percent?",
    "Find the last whole plant stop, then show me screen load and elevator amps in the 2 hours before it.",
    "What is the typical range of elevator amps over the last month? Give me the P5, median and P95.",
    "Did compactor 1 amps have any step changes while running over the last 6 months? When and by how much?",
    "For every compactor 1 trip, how long was it down on average, and what was the average peak amps before the trips?",
    # simple ones: must stay on the quick path
    "average product tph last week",
    "when did compactor 2 last trip?",
]


def main():
    out_file = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].isdigit() else HERE / "try_chains_results.json"
    pick = [int(a) for a in sys.argv[1:] if a.isdigit()]
    qs = [(i, q) for i, q in enumerate(QUESTIONS, 1) if not pick or i in pick]
    cfg, agent, llm = build(plant_file=DEMO)
    start_model(llm)
    llm.check()
    print(f"model {llm.model}, num_ctx {llm.num_ctx}, think {llm.think}, mode {agent.mode}")
    results = []
    for i, q in qs:
        agent.reset()
        t0 = time.time()
        try:
            out = agent.ask(q)
        except Exception as exc:
            out = {"answer": f"CRASH {type(exc).__name__}: {exc}", "trace": [], "charts": [], "mode": "?",
                   "thinking": [], "tokens": [], "plans": []}
        secs = round(time.time() - t0, 1)
        print(f"\n=== Q{i} [{out.get('mode')}] {q}")
        think_chars = sum(len(t["text"]) for t in out.get("thinking", []))
        tok = out.get("tokens", [])
        print(f"    thinking {think_chars} chars, {len(tok)} model calls, max prompt "
              f"{max([t.get('prompt') or 0 for t in tok] or [0])} tokens, {secs} s")
        for p in out.get("plans", []):
            print(f"    plan {p['id']} ok={p['ok']} {p.get('problems', '')}")
        for s in out["trace"]:
            src = f" <- {s['inputs_from']}" if s.get("inputs_from") else ""
            print(f"    {s.get('id')}: {s['tool']} {json.dumps(s['arguments'], default=str)[:220]}{src}"
                  + ("" if s["ok"] else f"\n        ERROR {s.get('error')}"))
        print("    ANSWER:", out["answer"].replace("\n", "\n            "))
        out.pop("charts", None)
        results.append({"n": i, "q": q, "seconds": secs, **out})
        out_file.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
