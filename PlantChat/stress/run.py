"""
Adversarial question runner: asks the real model each question in a fresh chat and
saves everything needed to judge the answer (tool calls, tool results, answer).

    python PlantChat/stress/run.py PlantChat/stress/questions.json results.json [ids...]

Writes results.json (full) and prints a compact report: per question the calls,
errors and the answer. Judge the answers with check.py, which computes the ground
truth straight from the data files without going through PlantChat.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from app import build, start_model  # noqa: E402

DEMO = HERE.parents[1] / "PlantData" / "demo" / "plant.yaml"     # whatever circuit is picked in the app


def main():
    qfile, out = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    questions = json.loads(qfile.read_text(encoding="utf-8"))
    if only:
        questions = [q for q in questions if q["id"] in only]
    cfg, agent, llm = build(plant_file=DEMO)
    start_model(llm)
    llm.check()
    results = []
    for q in questions:
        agent.reset()
        t0 = time.time()
        try:
            res = agent.ask(q["q"])
        except Exception as exc:   # the app itself crashed: that is a finding too
            res = {"answer": f"CRASH {type(exc).__name__}: {exc}", "trace": [], "charts": []}
        tool_results = [m["content"][:3000] for m in agent.messages if m.get("role") == "tool"]
        row = {"id": q["id"], "q": q["q"], "answer": res["answer"],
               "calls": [{"tool": s["tool"], "args": s["arguments"], "ok": s.get("ok"), "error": s.get("error")}
                         for s in res["trace"]],
               "tool_results": tool_results, "charts": len(res.get("charts", [])),
               "seconds": round(time.time() - t0, 1)}
        results.append(row)
        print("=" * 90)
        print(f"[{q['id']}] {q['q']}")
        for c in row["calls"]:
            print("  ->", c["tool"], json.dumps(c["args"], ensure_ascii=False), "" if c["ok"] else f"ERROR {c['error']}")
        print("A:", row["answer"])
        print(f"({row['seconds']} s)", flush=True)
        out.write_text(json.dumps({"model": llm.model, "results": results}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
    print(f"\nwrote {out} ({len(results)} questions)")


if __name__ == "__main__":
    main()
