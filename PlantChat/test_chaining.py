"""
Tests for chained blocks, plans, compute, the router and the richer blocks.

    python -m unittest PlantChat/test_chaining.py
"""

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PlantData")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import planner  # noqa: E402
from advanced import ChainToolbox, binary_segmentation  # noqa: E402
from agent import Agent  # noqa: E402
from datasource import get_source  # noqa: E402
from plant import Plant  # noqa: E402
from tools import ToolError  # noqa: E402

PLANT = Plant(HERE.parent / "PlantData" / "demo" / "plant.yaml")
EVENTS = HERE.parent / "PlantData" / "data" / "events.csv"


class FakeLLM:
    model, num_ctx = "fake", 32768

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None, think=None):
        self.seen.append({"messages": json.loads(json.dumps(messages, default=str)),
                          "tools": [t["function"]["name"] for t in tools or []], "think": think})
        return self.replies.pop(0)


class TestPlanner(unittest.TestCase):
    STORE = {"s1": {"count": 2, "events": [{"stopped_at": "2026-11-01 10:00", "minutes": 30},
                                           {"stopped_at": "2026-11-02 12:30", "minutes": 50}],
                    "last_event": {"stopped_at": "2026-11-02 12:30"}},
             "s2": {"average": 110.0}, "s3": {"average": 100.0}}

    def test_references(self):
        used = set()
        r = planner.resolve({"times": "$s1.events", "start": "$s1.last_event.stopped_at - 2h",
                             "x": ["$s1.events[*].minutes"], "n": "$s1.events[-1].minutes"}, self.STORE, used)
        self.assertEqual(len(r["times"]), 2)
        self.assertEqual(r["start"], "2026-11-02 10:30")
        self.assertEqual(r["x"], [[30, 50]])
        self.assertEqual(r["n"], 50)
        self.assertEqual(used, {"s1"})

    def test_bad_reference_says_what_exists(self):
        with self.assertRaises(planner.PlanError) as cm:
            planner.resolve("$s1.last_stop", self.STORE, set())
        self.assertIn("last_event", str(cm.exception))
        with self.assertRaises(planner.PlanError):
            planner.resolve("$s9.average", self.STORE, set())

    def test_calculate_is_exact_and_safe(self):
        self.assertAlmostEqual(planner.calculate("(a - b) / b * 100", {"a": 110.0, "b": 100.0}), 10.0)
        self.assertEqual(planner.calculate("mean(v)", {"v": [30, 50, "... 3 more ...", "40 min"]}), 40.0)
        self.assertEqual(planner.calculate("v", {"v": "2.5 h"}), 150.0)
        for bad in ("__import__('os')", "a.b", "[x for x in v]", "open('f')"):
            with self.assertRaises(planner.PlanError):
                planner.calculate(bad, {"a": 1, "v": [1]})
        with self.assertRaises(planner.PlanError):
            planner.calculate("1 / 0", {})

    def test_plan_checks_before_running(self):
        steps = [{"id": "a", "block": "find_stops", "args": {"asset": "x"}},
                 {"id": "b", "block": "nope", "args": {}},
                 {"id": "a", "block": "compute", "args": {"expression": "$c.count"}}]
        problems = planner.check_plan(steps, {"find_stops", "compute"}, [])
        text = " ".join(problems)
        self.assertIn("unknown block 'nope'", text)
        self.assertIn("already used", text)
        self.assertIn("$c is not an earlier step", text)

    def test_summarize_keeps_ends_and_points_to_reference(self):
        big = {"count": 100, "events": [{"i": i, "pad": "x" * 80} for i in range(100)]}
        out = planner.summarize(big, 2000, "s4")
        self.assertEqual(out["events"][0]["i"], 0)
        self.assertEqual(out["events"][-1]["i"], 99)
        self.assertIn("$s4.events", out["shortened"][0])
        self.assertEqual(len(big["events"]), 100)     # the original is untouched

    def test_router(self):
        for q in ["what happened to compactor 2 amps in the hour before each compactor 2 trip?",
                  "compare screen load this week vs last week",
                  "when was compactor 1 amps above 120 A last month",
                  "which compactor had the highest average amps last week?",
                  "what is the P95 of elevator amps"]:
            self.assertEqual(planner.route(q)[0], "complex", q)
        for q in ["average product tph last week", "when did compactor 2 trip?",
                  "take the diffrence between two compactor motor amps and trend that over all the data and then "
                  "give me the graph", "trend compactor 1 amps today"]:
            self.assertEqual(planner.route(q)[0], "simple", q)

    def test_binary_segmentation_finds_a_real_step_and_ignores_noise(self):
        rng = np.random.default_rng(1)
        x = np.r_[rng.normal(100, 2, 300), rng.normal(110, 2, 300)]
        self.assertEqual(len(binary_segmentation(x)), 1)
        self.assertLess(abs(binary_segmentation(x)[0] - 300), 5)
        self.assertEqual(binary_segmentation(rng.normal(100, 2, 600)), [])


@unittest.skipUnless(EVENTS.exists(), "run PlantData/demo/simulate.py first")
class TestChainBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = ChainToolbox(PLANT, get_source(HERE.parent / "PlantData" / "config.yaml"))

    def test_find_stops_keeps_every_event_for_chaining(self):
        res, _ = self.tb.call("find_stops", asset="compactor 1", start="all")
        self.assertEqual(len(self.tb.extra["events"]), res["count"])

    def test_excursions_match_statistics(self):
        res, charts = self.tb.call("find_excursions", signal="compactor 1 amps", start="*-30d", above=125)
        stats, _ = self.tb.call("statistics", signal="compactor 1 amps", start="*-30d", above=125)
        self.assertEqual(int(res["total_time"].split()[0]), int(stats["time_above_125"].split()[0]))
        self.assertEqual(len(charts), 1)

    def test_excursions_need_a_limit(self):
        with self.assertRaises(ToolError):
            self.tb.call("find_excursions", signal="compactor 1 amps - compactor 2 amps", start="*-7d")

    def test_event_window_excludes_the_stopped_minute(self):
        stops, _ = self.tb.call("find_stops", asset="compactor 2", only_trips=True)
        res, charts = self.tb.call("event_window", signals=["compactor 2 amps"], times=stops["events"], before="30min")
        self.assertEqual(res["events"], stops["count"])
        for row in res["per_event"]:
            cell = row["Compactor 2 Motor Amps"]
            self.assertGreater(cell["minimum"], 0)          # still running inside the window
            self.assertGreater(cell["last_value_before_event"], 160)   # a trip: above the limit just before
        self.assertEqual(len(charts), 1)

    def test_compare_periods_changes(self):
        res, _ = self.tb.call("compare_periods", signals=["compactor 1 amps"], periods=[
            {"label": "a", "start": "*-14d", "end": "*-7d"}, {"label": "b", "start": "*-7d", "end": "*"}])
        a, b = res["signals"][0]["periods"]
        self.assertAlmostEqual(b["change_vs_first"], round(b["average"] - a["average"], 2), places=1)
        st, _ = self.tb.call("statistics", signal="compactor 1 amps", start="*-7d", end="*")
        self.assertAlmostEqual(b["average"], st["average"], places=1)
        # best against worst is worked out here, not by the model (B84)
        top, low = (a, b) if a["average"] >= b["average"] else (b, a)
        self.assertTrue(res["signals"][0]["highest_average"].startswith(top["period"]))
        self.assertTrue(res["signals"][0]["lowest_average"].startswith(low["period"]))
        self.assertIn("%", res["signals"][0]["highest_over_lowest"])

    def test_distribution_and_rank(self):
        d, _ = self.tb.call("distribution", signal="elevator amps", start="*-7d")
        p = d["percentiles"]
        self.assertTrue(p["P1"] <= p["P50"] <= p["P99"])
        r, _ = self.tb.call("rank_signals", signals=["compactor 1 amps", "compactor 2 amps"], start="*-7d")
        self.assertGreaterEqual(r["ranking"][0]["value"], r["ranking"][1]["value"])

    def test_change_points_runs(self):
        res, charts = self.tb.call("change_points", signal="compactor 1 amps", start="*-90d", running_only=True)
        self.assertIn("segments", res)
        self.assertEqual(len(charts), 1)


@unittest.skipUnless(EVENTS.exists(), "run PlantData/demo/simulate.py first")
class TestWhatChanged(unittest.TestCase):
    """The block for "why" questions, against planted events (PlantData/data/events.csv)."""

    @classmethod
    def setUpClass(cls):
        cls.tb = ChainToolbox(PLANT, get_source(HERE.parent / "PlantData" / "config.yaml"))

    def points(self, start, end):
        r, charts = self.tb.call("what_changed", start=start, end=end)
        return r, " ".join(r.get("what_it_points_to", [])), charts

    def test_stuck_gate(self):
        r, text, charts = self.points("2026-11-26 23:30", "2026-11-27 02:30")
        self.assertIn("Compactor 2 was not being fed", text)
        self.assertIn("check Gate 2", text)
        self.assertEqual(len(charts), 1)

    def test_torn_deck(self):
        self.assertIn("The split at Screen changed", self.points("2026-06-22", "2026-06-22")[1])

    def test_whole_plant_stop(self):
        self.assertIn("WHOLE PLANT", self.points("2026-10-31 04:00", "2026-10-31 05:00")[1])

    def test_trip(self):
        self.assertIn("Compactor 1 TRIPPED at 2026-06-10 09:36", self.points("2026-06-10", "2026-06-10")[1])

    def test_frozen_sensor(self):
        r = self.points("2026-09-30 22:00", "2026-10-01 01:00")[0]
        self.assertIn("FROZEN", " ".join(r["sensor_problems"]))

    def test_slow_loss_of_compaction(self):
        self.assertIn("is being recycled", self.points("2026-09-16", "2026-10-13")[1])

    def test_pressure_loss_direction(self):
        r = self.points("2026-07-19", "2026-07-19")[0]
        moved = {c["signal"]: c["direction"] for c in r["changed_most"]}
        self.assertEqual((moved["Compactor 1 Pressure"], moved["Compactor 1 Gap"]), ("down", "up"))

    def test_quiet_day_points_nowhere(self):
        r, text, _ = self.points("2026-11-10", "2026-11-10")
        self.assertEqual(text, "")

    def test_why_questions_route(self):
        import planner
        for q in ("Why were compactor 2 amps so low yesterday?", "What caused the high product tph?",
                  "The signal looked odd. What is wrong with it?", "What is the root cause of the trip?"):
            self.assertEqual(planner.route(q)[0], "complex", q)


class TestChainAgent(unittest.TestCase):
    def _agent(self, replies, mode="auto"):
        tb = ChainToolbox(PLANT, get_source(HERE.parent / "PlantData" / "config.yaml"))
        llm = FakeLLM(replies)
        return Agent(llm, tb, mode=mode), llm

    def test_plan_with_references_and_compute(self):
        plan = {"goal": "amps before each trip", "steps": [
            {"id": "trips", "block": "find_stops", "args": {"asset": "compactor 2", "only_trips": True}},
            {"id": "win", "block": "event_window", "args": {"signals": ["compactor 2 amps"], "times": "$trips.events",
                                                            "before": "1h"}},
            {"id": "pct", "block": "compute", "args": {
                "expression": "$win.summary[0].mean_change_vs_baseline / $win.summary[0].mean_of_baseline_averages "
                              "* 100", "label": "percent change"}}]}
        agent, llm = self._agent([{"content": "", "tool_calls": [{"name": "run_plan", "arguments": plan}]},
                                  {"content": "Amps rose before the trips.", "tool_calls": []}])
        out = agent.ask("what happened to compactor 2 amps in the hour before each compactor 2 trip?")
        self.assertEqual(out["mode"], "complex")
        self.assertTrue(llm.seen[0]["think"])
        self.assertIn("run_plan", llm.seen[0]["tools"])
        self.assertIn("several connected steps", llm.seen[0]["messages"][0]["content"])
        self.assertEqual([s["id"] for s in out["trace"]], ["trips", "win", "pct"])
        self.assertTrue(all(s["ok"] for s in out["trace"]))
        self.assertEqual(out["trace"][1]["inputs_from"], ["trips"])
        self.assertEqual(out["trace"][2]["inputs_from"], ["win"])
        self.assertEqual(out["trace"][1]["plan"], "p1")
        self.assertEqual(out["trace"][1]["charts"], [0])
        s = out["trace"][1]["result"]["summary"][0]
        self.assertAlmostEqual(out["trace"][2]["result"]["value"],
                               s["mean_change_vs_baseline"] / s["mean_of_baseline_averages"] * 100, places=3)
        self.assertTrue(out["plans"][0]["ok"])

    def test_bad_plan_is_not_run_and_error_goes_back(self):
        plan = {"steps": [{"id": "w", "block": "event_window", "args": {"signals": ["c1 amps"], "times": "$x.events"}}]}
        agent, llm = self._agent([{"content": "", "tool_calls": [{"name": "run_plan", "arguments": plan}]},
                                  {"content": "Sorry.", "tool_calls": []}])
        out = agent.ask("compare amps before each trip vs after")
        self.assertEqual(out["trace"], [])
        self.assertIn("not run", llm.seen[1]["messages"][-1]["content"])
        self.assertFalse(out["plans"][0]["ok"])

    def test_failed_step_stops_the_plan_and_later_call_reuses_finished_steps(self):
        plan = {"steps": [{"id": "t", "block": "find_stops", "args": {"asset": "compactor 2", "only_trips": True}},
                          {"id": "w", "block": "event_window", "args": {"signals": ["crusher amps"], "times": "$t.events"}},
                          {"id": "z", "block": "compute", "args": {"expression": "$t.count"}}]}
        fix = {"name": "event_window", "arguments": {"signals": ["compactor 2 amps"], "times": "$t.events"}}
        agent, llm = self._agent([{"content": "", "tool_calls": [{"name": "run_plan", "arguments": plan}]},
                                  {"content": "", "tool_calls": [fix]},
                                  {"content": "Done.", "tool_calls": []}])
        out = agent.ask("what did amps do before each trip?")
        self.assertEqual([(s["id"], s["ok"]) for s in out["trace"]], [("t", True), ("w", False), ("s1", True)])
        self.assertIn("did not run", llm.seen[1]["messages"][-1]["content"])
        self.assertEqual(out["trace"][2]["inputs_from"], ["t"])

    def test_simple_questions_keep_the_quick_path(self):
        agent, llm = self._agent([
            {"content": "", "tool_calls": [{"name": "statistics", "arguments": {"signal": "product tph",
                                                                                "start": "*-7d"}}]},
            {"content": "See the figures.", "tool_calls": []}])
        out = agent.ask("average product tph last week")
        self.assertEqual(out["mode"], "simple")
        self.assertFalse(llm.seen[0]["think"])
        self.assertNotIn("run_plan", llm.seen[0]["tools"])
        self.assertNotIn("step", json.loads(llm.seen[1]["messages"][-1]["content"]))
        self.assertEqual(out["trace"][0]["id"], "s1")

    def test_context_is_kept_inside_num_ctx(self):
        agent, llm = self._agent([])
        llm.num_ctx = 6000
        for i in range(6):
            agent.messages += [{"role": "user", "content": f"q{i}"},
                               {"role": "tool", "content": "x" * 4000},
                               {"role": "assistant", "content": f"a{i}"}]
        agent.turn_start = len(agent.messages)
        agent.messages.append({"role": "user", "content": "now"})
        agent._fit_context([])
        self.assertEqual(agent.messages[0]["role"], "system")
        self.assertEqual(agent.messages[-1]["content"], "now")
        self.assertLess(len(json.dumps(agent.messages)), (6000 - 1500) * 3.2)


if __name__ == "__main__":
    unittest.main()
