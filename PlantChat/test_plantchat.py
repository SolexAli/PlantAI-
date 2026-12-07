"""
Tests that need no LLM:  python PlantChat/test_plantchat.py

Checks name resolution, the function blocks against the planted ground truth in
PlantData/data/events.csv, and the agent loop with a scripted fake LLM.
"""

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PlantData")]

import pandas as pd  # noqa: E402

from agent import Agent  # noqa: E402
from datasource import get_source  # noqa: E402
from plant import Plant, ResolveError  # noqa: E402
from tools import Toolbox, ToolError  # noqa: E402

PLANT = Plant(HERE.parent / "PlantData" / "demo" / "plant.yaml")
EVENTS = HERE.parent / "PlantData" / "data" / "events.csv"


class TestResolve(unittest.TestCase):
    def test_names(self):
        cases = {
            "compactor 1 amps": "DEMO.CP301.AMPS", "C2 temp": "DEMO.CP302.TEMP",
            "comp 1 pressure": "DEMO.CP301.PRES", "compactor 2 roll gap": "DEMO.CP302.GAP",
            "elevator current": "DEMO.EL101.AMPS", "product tph": "DEMO.WB502.TPH",
            "overs": "DEMO.WB501.TPH", "the screen": "DEMO.SC401.LOAD", "gate 2": "DEMO.GT202.STATE",
            "compactor 1": "DEMO.CP301.AMPS", "DEMO.CP302.PRES": "DEMO.CP302.PRES",
        }
        for text, tag in cases.items():
            self.assertEqual(PLANT.resolve(text).tag, tag, text)

    def test_unknown(self):
        with self.assertRaises(ResolveError):
            PLANT.resolve("crusher amps")
        with self.assertRaises(ResolveError):
            PLANT.resolve("compactor 1 vibration")


@unittest.skipUnless(EVENTS.exists(), "run PlantData/demo/simulate.py first")
class TestBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tb = Toolbox(PLANT, get_source(HERE.parent / "PlantData" / "config.yaml"))
        cls.events = pd.read_csv(EVENTS)

    def test_trips_match_ground_truth(self):
        for n in (1, 2):
            truth = self.events[(self.events.scenario == "compactor_amps_trip")
                                & (self.events.asset == f"compactor{n}")]
            expected = sorted(pd.Timestamp(json.loads(d)["trip_time"]).strftime("%Y-%m-%d %H:%M")
                              for d in truth.details)
            result, _ = self.tb.find_stops(f"compactor {n}", only_trips=True)
            found = sorted(e["stopped_at"] for e in result["events"])
            self.assertEqual(found, expected, f"compactor {n}")

    def test_trend_makes_chart(self):
        result, charts = self.tb.trend(["compactor 1 amps", "compactor 1 pressure"], "*-2d")
        self.assertEqual(len(charts), 1)
        self.assertTrue(charts[0].startswith(b"\x89PNG"))
        self.assertEqual(len(result["statistics"]), 2)

    def test_bad_args(self):
        with self.assertRaises(ToolError):
            self.tb.trend(["crusher amps"], "*-1d")
        with self.assertRaises(ToolError):
            self.tb.statistics("product tph", "next tuesday")
        with self.assertRaises(ToolError):
            self.tb.statistics("product tph", "*-365d", interval="1h")


class FakeLLM:
    """Plays back scripted replies so the loop can be tested without a model."""
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(list(messages))
        return self.replies.pop(0)


@unittest.skipUnless(EVENTS.exists(), "run PlantData/demo/simulate.py first")
class TestAgent(unittest.TestCase):
    def test_loop_with_error_and_retry(self):
        tb = Toolbox(PLANT, get_source(HERE.parent / "PlantData" / "config.yaml"))
        llm = FakeLLM([
            {"content": "", "tool_calls": [{"name": "trend", "arguments": {"signals": "crusher amps", "start": "*-1d"}}]},
            {"content": "", "tool_calls": [{"name": "trend", "arguments": {"signals": ["compactor 1 amps"], "start": "*-1d"}}]},
            {"content": "Compactor 1 amps averaged about 100 A.", "tool_calls": []},
        ])
        out = Agent(llm, tb).ask("trend compactor 1 amps today")
        self.assertEqual([s["ok"] for s in out["trace"]], [False, True])
        self.assertEqual(len(out["charts"]), 1)
        self.assertIn("100 A", out["answer"])
        # the error was sent back to the model as a tool message
        self.assertIn("No asset matches", llm.seen[1][-1]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
