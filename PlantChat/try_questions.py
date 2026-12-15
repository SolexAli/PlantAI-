"""
Run a set of questions through the real model and show which blocks it picked.

    python PlantChat/try_questions.py                 # the built-in analysis questions
    python PlantChat/try_questions.py questions.txt   # one question per line

Needs the model server (started by PlantChat, or python PlantChat/model_server.py --serve). Each question starts a fresh
chat. Prints the tool calls, whether they ran, the answer and the time taken, and
a summary of which questions used the expected block.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from app import build, start_model  # noqa: E402

DEMO = HERE.parent / "PlantData" / "demo" / "plant.yaml"     # whatever circuit is picked in the app

# (question, block the model should call)
QUESTIONS = [
    # Ali's acceptance test (typos kept): must be ONE formula line over the whole history
    ("take the diffrence between two compactor motor amps and trend that over all the data and then give me the graph",
     "trend"),
    ("Take compactor 1 amps minus compactor 2 amps and plot the difference over the last two years", "trend"),
    ("Plot compactor 1 amps with a 15 minute rolling average for the last 2 days", "trend"),
    ("Use a 1 minute rolling average on screen load and see how it correlates with elevator amps over the last week",
     "correlate"),
    ("How many minutes after the elevator amps change does the screen load follow? Check the last 7 days", "correlate"),
    ("Run a 3 variable regression of elevator amps against screen load, compactor 1 amps and compactor 2 amps "
     "for the last month", "regression"),
    ("What drives the overs tph? Model it from compactor 1 pressure, compactor 1 gap and compactor 2 gap", "regression"),
    ("Compare linear, log, exponential and power fits of elevator amps against screen load last week "
     "and tell me which has the least error", "compare_fits"),
    ("What is the daily average of product tph divided by elevator amps over the last week?", "statistics"),
]


def main():
    if len(sys.argv) > 1:
        lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
        questions = [(q.strip(), None) for q in lines if q.strip()]
    else:
        questions = QUESTIONS
    cfg, agent, llm = build(plant_file=DEMO)
    start_model(llm)
    llm.check()
    print(f"model {llm.model}\n")
    summary = []
    for q, expected in questions:
        agent.reset()
        t0 = time.time()
        out = agent.ask(q)
        tools = [s["tool"] for s in out["trace"]]
        ok = all(s["ok"] for s in out["trace"]) and bool(tools)
        hit = expected is None or expected in tools
        print("=" * 100)
        print("Q:", q)
        for s in out["trace"]:
            print("  ->", s["tool"], json.dumps(s["arguments"]), "" if s["ok"] else f"ERROR {s['error']}")
        print("A:", out["answer"])
        print(f"({time.time() - t0:.1f} s, {len(out['charts'])} chart(s))")
        summary.append((hit and ok, q, tools))
    print("\n" + "=" * 100)
    for good, q, tools in summary:
        print("OK  " if good else "MISS", q[:80], tools)
    print(f"\n{sum(g for g, _, _ in summary)} of {len(summary)} used the expected block without errors")


if __name__ == "__main__":
    main()
