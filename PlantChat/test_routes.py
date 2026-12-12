"""
Tests for switched routes (duties), the template library and the plant model's new fields.

Run:  python -m pytest test_routes.py -q
Uses examples/switched_routes.yaml (a made-up plant) and a small synthetic data source,
so no mock history is needed.
"""

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PlantData")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import library  # noqa: E402
import plant as pm  # noqa: E402
import routes  # noqa: E402
from datasource.base import DataSource  # noqa: E402
from tools import Toolbox, ToolError  # noqa: E402

EXAMPLE = HERE / "examples" / "switched_routes.yaml"
START = pd.Timestamp("2026-01-01", tz="UTC")
DAYS = 10


def primary_at(t):
    """Trap number 1..5 that is primary: rotates every 2 days; the secondary is the next one."""
    return int(((t - START) / pd.Timedelta("1D")) // 2) % 5 + 1


class FakeSource(DataSource):
    """Valve positions and trap temperatures that follow the rotation above (1-min data)."""
    tz = "UTC"
    data_start = START

    def __init__(self):
        idx = pd.date_range(START, START + pd.Timedelta(days=DAYS), freq="1min", inclusive="left")
        prim = np.array([primary_at(t) for t in idx[::60]]).repeat(60)[:len(idx)]
        sec = prim % 5 + 1
        self.data = {}
        for i in range(1, 6):
            self.data[f"EX.XV{i}1.ZS"] = pd.Series((prim == i).astype(float), idx)
            self.data[f"EX.XV{i}2.ZS"] = pd.Series((sec == i).astype(float), idx)
            self.data[f"EX.CT0{i}.TT"] = pd.Series(np.where(prim == i, -50.0, np.where(sec == i, -40.0, 20.0)), idx)
        self.tags = list(self.data)

    def now(self):
        return START + pd.Timedelta(days=DAYS)

    def search(self, pattern="*"):
        import fnmatch
        return [t for t in self.tags if fnmatch.fnmatch(t, pattern)]

    def recorded_values(self, tag, start, end):
        s = self.data[tag]
        return s[(s.index >= start) & (s.index <= end)]

    def interpolated_values(self, tag, start, end, interval):
        grid = pd.date_range(start, end, freq=interval)
        return self.data[tag].reindex(self.data[tag].index.union(grid)).ffill().reindex(grid)

    def summaries(self, *a, **k):
        raise NotImplementedError

    def get_data(self, *a, **k):
        raise NotImplementedError

    def _times(self, start, end):
        from datasource import parse_time
        return parse_time(start, self.now(), self.tz), parse_time(end, self.now(), self.tz)


class TestRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = pm.Plant(EXAMPLE)
        cls.src = FakeSource()
        cls.tb = Toolbox(cls.plant, cls.src)

    def test_example_model_is_clean(self):
        self.assertEqual(pm.check(pm.load_model(EXAMPLE)), [])
        self.assertEqual([d.id for d in self.plant.duties], ["primary", "secondary"])

    def test_valves_are_gates(self):
        self.assertIsNotNone(self.plant.match_asset("trap 1 primary inlet valve").position())
        self.assertIsNone(self.plant.match_asset("cold trap 1").position())

    def test_paths_stop_at_other_candidates(self):
        d = self.plant.duties[0]
        ps = routes.paths(self.plant.links, d.source, "CT03", stop_at=d.candidates)
        self.assertEqual(ps, [["R01", "H01", "XV31", "CT03"]])

    def test_is_open(self):
        valve = self.plant.match_asset("trap 1 primary inlet valve").position()
        self.assertEqual(list(routes.is_open(valve, pd.Series([0, 1, np.nan, 1.0]))), [False, True, False, True])
        cv = pm.Attribute(name="Position", tag="x", unit="%", role="position")
        self.assertEqual(list(routes.is_open(cv, pd.Series([0, 4, 6, 100]))), [False, False, True, True])
        cv.open_above = 50
        self.assertEqual(list(routes.is_open(cv, pd.Series([0, 49, 51]))), [False, False, True])

    def test_duty_history_spans(self):
        r, charts = self.tb.call("duty_history", duty="primary", start="2026-01-01", end="2026-01-06")
        self.assertEqual(len(charts), 1)
        self.assertEqual([s["unit"] for s in r["spans"]], ["Cold trap 1", "Cold trap 2", "Cold trap 3"])
        self.assertEqual(r["spans"][1]["from"], "2026-01-03 00:00")
        self.assertEqual(r["changes"], 2)
        self.assertNotIn("warning", r)

    def test_duty_at_a_time(self):
        r, _ = self.tb.call("duty_history", duty="secondary cold trap", at="2026-01-05 12:00")
        self.assertEqual(r["at"]["unit"], "Cold trap 4")      # primary is 3 on days 4-5, secondary the next one
        r, _ = self.tb.call("duty_history", duty="primary trap", at="2026-01-09 23:00")
        self.assertEqual(r["at"]["unit"], "Cold trap 5")

    def test_follow_duty_in_a_signal(self):
        r, _ = self.tb.call("statistics", signal="primary trap temperature", start="2026-01-01", end="2026-01-10")
        self.assertEqual((r["minimum"], r["maximum"]), (-50.0, -50.0))   # always the primary trap's temperature
        self.assertIn("follows the duty Primary trap", " ".join(r["important"]))
        r, _ = self.tb.call("trend", signals=["secondary trap temperature - primary trap temperature"],
                            start="2026-01-01", end="2026-01-05")
        self.assertAlmostEqual(r["statistics"][0]["average"], 10.0, places=3)

    def test_unknown_duty(self):
        with self.assertRaises(ToolError):
            self.tb.call("duty_history", duty="tertiary")

    def test_selector_tag_duty(self):
        model = pm.load_model(EXAMPLE)
        model["duties"].append({"id": "sel", "name": "Selected trap", "candidates": ["CT01", "CT02"],
                                "decided_by": "tag", "tag": "EX.XV21.ZS", "values": {0: "CT01", 1: "CT02"}})
        with tempfile.TemporaryDirectory() as d:
            pm.save_model(Path(d) / "m.yaml", model)
            tb = Toolbox(pm.Plant(Path(d) / "m.yaml"), self.src)
            r, _ = tb.call("duty_history", duty="selected trap", start="2026-01-01", end="2026-01-06")
        self.assertEqual([s["unit"] for s in r["spans"]], ["Cold trap 1", "Cold trap 2", "Cold trap 1"])

    def test_checks(self):
        model = pm.load_model(EXAMPLE)
        model["links"].append({"from": "H01", "to": "CT05"})          # bypass with no valve
        model["duties"].append({"id": "bad", "name": "Bad", "candidates": ["CT01", "NOPE"], "from": "R01"})
        texts = [p["text"] for p in pm.check(model)]
        self.assertTrue(any("has no valve on it" in t and "Cold trap 5" in t for t in texts), texts)
        self.assertTrue(any("'NOPE' is not an asset" in t for t in texts), texts)
        self.assertTrue(any(p["level"] == "error" and p["where"] == "duty:bad" for p in pm.check(model)))

    def test_catalog_mentions_duties(self):
        cat = self.plant.catalog()
        self.assertIn("Primary trap", cat)
        self.assertIn("duty_history", cat)

    def test_save_keeps_duties_and_open_when(self):
        with tempfile.TemporaryDirectory() as d:
            model = pm.load_model(EXAMPLE)
            model["duties"][0]["values"] = {"1": "CT01"}               # JSON from the builder: string keys
            pm.save_model(Path(d) / "m.yaml", model)
            back = pm.load_model(Path(d) / "m.yaml")
        self.assertEqual(back["duties"][0]["values"], {1: "CT01"})
        valve = next(t for t in back["templates"] if t["id"] == "on_off_valve")
        self.assertEqual(valve["attributes"][0]["open_when"], ["OPEN"])


class TestLibrary(unittest.TestCase):
    def test_built_in_library(self):
        lib = library.load(local=Path(tempfile.gettempdir()) / "no_such_library.yaml")
        ids = [t["id"] for t in lib]
        self.assertEqual(len(ids), len(set(ids)))
        for want in ("on_off_valve", "control_valve", "centrifugal_pump", "heat_exchanger", "cold_trap",
                     "condenser", "stirred_reactor", "filter", "compressor", "pressure_transmitter"):
            self.assertIn(want, ids)
        # every template is a valid plant model template
        model = {"format": 2, "templates": [dict(t) for t in lib], "assets": [], "links": []}
        self.assertEqual([p for p in pm.check(model) if p["level"] == "error"], [])
        for t in lib:
            self.assertIn("category", t)
            for a in t.get("attributes", []):
                self.assertIn(a.get("role"), pm.ROLES, (t["id"], a))

    def test_valves_have_a_position(self):
        lib = {t["id"]: t for t in library.load()}
        for vid in ("on_off_valve", "control_valve"):
            self.assertTrue(any(a.get("role") == "position" for a in lib[vid]["attributes"]))

    def test_save_local(self):
        with tempfile.TemporaryDirectory() as d:
            local = Path(d) / "library.local.yaml"
            library.save_local({"id": "my_type", "name": "My type", "attributes": [{"name": "X", "unit": "A"}],
                                "_new": True, "color": "#fff"}, local=local)
            library.save_local({"id": "my_type", "name": "My type v2", "attributes": []}, local=local)
            lib = library.load(local=local)
        mine = [t for t in lib if t["source"] == "mine"]
        self.assertEqual([t["name"] for t in mine], ["My type v2"])
        self.assertEqual(mine[0]["category"], "My templates")


if __name__ == "__main__":
    unittest.main()
