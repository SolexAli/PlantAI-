"""
Tests for the PI source, auto-detection and the AF import, on a fake AF SDK (no PI needed):

    python PlantData/test_pi_source.py

The fake behaves like the parts of the AF SDK that PISource uses: AFTime from a UTC
DateTime, InterpolatedValues / RecordedValues / Summaries on a PIPoint, system states
for bad data, digital states, a server-side limit on values per call (ArcMaxCollect),
PIServers with a default, and an AF element tree.
"""

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from datasource import Unavailable, afsdk, load_config, open_source, save_local  # noqa: E402
from datasource import af_browse  # noqa: E402
from datasource.pi_source import PIConnectionError, PISource  # noqa: E402

EPOCH = 621355968000000000
T0 = pd.Timestamp("2025-01-01", tz="UTC").value // 10**9


# ---------------------------------------------------------------------------------------
# a fake AF SDK
# ---------------------------------------------------------------------------------------
class DateTime:
    def __init__(self, ticks, kind):
        assert kind == "Utc", "PISource must build UTC DateTimes"
        self.ticks = ticks


class AFTime:
    def __init__(self, dt):
        self.UtcSeconds = (dt.ticks - EPOCH) / 1e7


class AFTimeRange:
    def __init__(self, a, b):
        self.a, self.b = a.UtcSeconds, b.UtcSeconds


class AFTimeSpan:
    def __init__(self, s):
        self.s = s

    @staticmethod
    def Parse(text):
        n, unit = int(text[:-1]), text[-1]
        return AFTimeSpan(n * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit])


class State:
    def __init__(self, name, code):
        self.Name, self.Value = name, code


class Value:
    def __init__(self, t, v, good=True):
        self.Timestamp = NS(UtcSeconds=t)
        self.Value, self.IsGood = v, good


class Point:
    """f(t) for analog tags; digital tags give State('OFF'/'ON'). Bad between bad=(a, b) seconds."""

    def __init__(self, name, f, digital=False, bad=None, server=None):
        self.Name, self.f, self.digital, self.bad, self.server = name, f, digital, bad, server
        self.calls = 0

    def _value(self, t):
        if self.bad and self.bad[0] <= t <= self.bad[1]:
            return Value(t, State("Bad Input", 307), good=False)
        v = self.f(t)
        if self.digital:
            return Value(t, State("ON" if v else "OFF", int(v)))
        return Value(t, float(v))

    def InterpolatedValues(self, rng, span, flt, incl):
        self.calls += 1
        n = int(round((rng.b - rng.a) / span.s)) + 1
        if n > self.server.max_collect:
            raise RuntimeError("PIException: Event collection exceeds ArcMaxCollect [-11091]")
        return [self._value(rng.a + i * span.s) for i in range(n)]

    def RecordedValues(self, rng, boundary, flt, incl):
        self.calls += 1
        assert boundary == "Inside"
        ts = [t for t in range(int(math.ceil(rng.a / 600) * 600), int(rng.b) + 1, 600)]   # one value per 10 min
        if len(ts) > self.server.max_collect:
            raise RuntimeError("PIException: Event collection exceeds ArcMaxCollect [-11091]")
        return [self._value(t) for t in ts]

    def Summaries(self, rng, span, flags, basis, stamp):
        self.calls += 1
        out = {}
        starts = np.arange(rng.a, rng.b, span.s)
        for code, fn in ((2, np.mean), (8, np.max)):
            if flags & code:
                vals = [Value(a, float(fn([self.f(t) for t in np.arange(a, min(a + span.s, rng.b), 60)]))) for a in starts]
                out[code] = vals
        return [NS(Key=k, Value=v) for k, v in out.items()]


class Server:
    def __init__(self, name, points, fail=None):
        self.Name, self.fail, self.max_collect = name, fail, 5000
        self.points = {p.Name.upper(): p for p in points}
        for p in points:
            p.server = self
        self.ConnectionInfo = NS(ConnectionTimeOut=None, OperationTimeOut=None, IsConnected=False)
        self.ServerVersion = "3.4.445"

    def Connect(self, force=True):
        if self.fail:
            raise RuntimeError(self.fail)
        self.ConnectionInfo.IsConnected = True


class Servers(list):
    DefaultPIServer = None


class PIPointCls:
    @staticmethod
    def FindPIPoint(server, tag):
        try:
            return server.points[tag.upper()]
        except KeyError:
            raise RuntimeError(f"PIPointInvalidException: PI Point not found '{tag}'") from None

    @staticmethod
    def FindPIPoints(server, pattern, source, attrs):
        import fnmatch
        return [p for k, p in server.points.items() if fnmatch.fnmatch(k, pattern.upper())]


class Flags(int):
    pass


class Elem:
    def __init__(self, name, template=None, attrs=(), kids=()):
        self.Name, self.Description = name, ""
        self.Template = NS(Name=template, Description="") if template else None
        self.Attributes, self.Elements = list(attrs), list(kids)
        self.HasChildren = bool(kids)


def attr(name, tag=None, uom="", states=None):
    return NS(Name=name, Description="", DefaultUOM=NS(Abbreviation=uom) if uom else None,
              DataReference=NS(PIPoint=NS(Name=tag)) if tag else None, DataReferencePlugIn=None, ConfigString="",
              TypeQualifier=NS(Values=[NS(Name=n, Value=c) for c, n in states.items()]) if states else None,
              Attributes=None)


def fake_sdk(servers, af_db=None):
    db = NS(Name="Plant DB", Elements=af_db or [])
    dbs = Servers([db]); dbs.DefaultDatabase = db
    system = NS(Name="AFSRV", Databases=dbs, Connect=lambda: None)
    systems = Servers([system]); systems.DefaultPISystem = system; systems.Version = "2.10.11"
    AF = NS(
        PI=NS(PIServers=lambda: servers, PIPoint=PIPointCls),
        Time=NS(AFTime=AFTime, AFTimeRange=AFTimeRange, AFTimeSpan=AFTimeSpan),
        Data=NS(AFBoundaryType=NS(Inside="Inside"), AFSummaryTypes=Flags, AFCalculationBasis=NS(TimeWeighted=0),
                AFTimestampCalculation=NS(EarliestTime=1)),
        PISystems=lambda: systems,
    )
    System = NS(DateTime=DateTime, DateTimeKind=NS(Utc="Utc"), TimeSpan=lambda h, m, s: s)
    return afsdk.SDK(AF, System, "fake", "0.0-test")


def ramp(t):
    return (t - T0) / 60.0          # minutes since 2025-01-01: the value says which minute it is


def gate(t):
    return int(((t - T0) // 3600) % 2)   # ON / OFF every other hour


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.points = [Point("AREA.FLOW", ramp, bad=(T0 + 600, T0 + 900)), Point("AREA.GATE", gate, digital=True)]
        self.server = Server("PISRV01", self.points)
        servers = Servers([self.server, Server("OTHER", [])])
        servers.DefaultPIServer = self.server
        self.servers = servers
        afsdk.use(fake_sdk(servers, [Elem("Area", "Area", kids=[
            Elem("Pump 1", "Pump", [attr("Motor Current", "AREA.FLOW", "A"), attr("Duty", None)]),
            Elem("Valve 1", "Valve", [attr("Position", "AREA.GATE", states={0: "OFF", 1: "ON"})]),
        ])]))
        self.cfg = self.tmp / "config.yaml"
        self.cfg.write_text(yaml.safe_dump({"source": "auto", "timezone": "Europe/Amsterdam", "mock": {"data_dir": "nodata"},
                                            "pi": {"server": None, "cache_dir": "cache", "max_points": 1000}}))

    def tearDown(self):
        afsdk.reset()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def src(self, **kw):
        args = dict(tz="Europe/Amsterdam", max_points=1000, cache_dir=self.tmp / "cache")
        args.update(kw)
        return PISource(**args)


class TestPISource(Base):
    def test_interpolated_exact_times_timezone_and_pieces(self):
        s = self.src().interpolated_values("AREA.FLOW", "2025-01-01 01:00", "2025-01-02 01:00", "1min")
        self.assertEqual(str(s.index.tz), "Europe/Amsterdam")          # local 01:00 = 00:00 UTC
        self.assertEqual(len(s), 1441)
        self.assertEqual(s.iloc[0], 0.0)                                # minute 0 UTC
        self.assertEqual(s.iloc[-1], 1440.0)
        self.assertTrue(s.iloc[10:16].isna().all())                      # Bad Input -> NaN (min 10..15)
        self.assertFalse(s.iloc[16:].isna().any())
        self.assertGreaterEqual(self.points[0].calls, 2)                 # 1441 points > 1000 per call

    def test_across_months_and_disk_cache(self):
        src = self.src(cache_settle="0s")
        a = src.interpolated_values("AREA.FLOW", "2025-01-31 22:00", "2025-02-01 03:00", "5min")
        self.assertEqual(len(a), 61)
        self.assertTrue(np.allclose(a.values, ramp(np.array([t.value // 10**9 for t in a.index]))))
        files = list((self.tmp / "cache").rglob("*.parquet"))
        self.assertEqual(len(files), 2)                                  # January and February, whole months
        calls = self.points[0].calls
        fresh = self.src(cache_settle="0s")                              # a new PlantChat run: reads from disk only
        b = fresh.interpolated_values("AREA.FLOW", "2025-01-15", "2025-02-10", "5min")
        self.assertEqual(self.points[0].calls, calls)
        self.assertTrue(np.allclose(b.dropna().values, ramp(np.array([t.value // 10**9 for t in b.dropna().index]))))

    def test_recent_data_is_not_cached_on_disk(self):
        src = self.src()
        src.interpolated_values("AREA.FLOW", "*-2h", "*", "1min")
        self.assertEqual(list((self.tmp / "cache").rglob("*.parquet")), [])

    def test_digital_states(self):
        src = self.src()
        s = src.interpolated_values("AREA.GATE", "2025-01-01 01:00", "2025-01-01 03:00", "30min")
        self.assertEqual(list(s.values), [0, 0, 1, 1, 0])
        self.assertEqual(src.states["AREA.GATE"], {0: "OFF", 1: "ON"})

    def test_recorded_values_halve_when_too_big(self):
        self.server.max_collect = 300                                    # 7 days of 10-min values is 1008
        s = self.src().recorded_values("AREA.FLOW", "2025-01-01 01:00", "2025-01-09 01:00")
        self.assertEqual(len(s), 8 * 144 + 1)
        self.assertTrue(s.index.is_monotonic_increasing)
        self.assertEqual(str(s.index.tz), "Europe/Amsterdam")

    def test_summaries(self):
        df = self.src().summaries("AREA.FLOW", "2025-01-01 01:00", "2025-01-01 03:00", "1h", ["AVERAGE", "MAXIMUM"])
        self.assertEqual(list(df.columns), ["AVERAGE", "MAXIMUM"])
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df["MAXIMUM"].iloc[0], 59.0)
        one = self.src().summary("AREA.FLOW", "2025-01-01 01:00", "2025-01-01 02:00", ["MAXIMUM"])
        self.assertEqual(len(one), 1)

    def test_unknown_tag_and_search(self):
        src = self.src()
        with self.assertRaises(KeyError):
            src.interpolated_values("NOPE", "*-1h", "*", "1min")
        self.assertEqual(src.search("area.*"), ["AREA.FLOW", "AREA.GATE"])
        self.assertEqual(src.search("*", limit=1), ["AREA.FLOW"])

    def test_server_choice(self):
        self.assertEqual(self.src(server="other").server_name, "OTHER")
        with self.assertRaises(PIConnectionError) as cm:
            self.src(server="TYPO")                                      # never a silent switch to the default
        self.assertIn("PISRV01", str(cm.exception))
        self.servers.DefaultPIServer = None
        with self.assertRaises(PIConnectionError):
            self.src()

    def test_connect_error_has_a_hint(self):
        self.server.fail = "PIConnectionException: [-10401] No Write Access - Secure Object"
        with self.assertRaises(PIConnectionError) as cm:
            self.src()
        self.assertIn("PI mapping", str(cm.exception))

    def test_now_and_history_start(self):
        src = self.src()
        self.assertEqual(src.now().second, 0)
        self.assertAlmostEqual((src.now() - src.data_start).days, 365, delta=1)


class TestAutoDetect(Base):
    def test_auto_uses_pi_when_reachable(self):
        src, status = open_source(self.cfg)
        self.assertIsInstance(src, PISource)
        self.assertEqual((status["kind"], status["server"], status["mode"]), ("pi", "PISRV01", "auto"))
        self.assertEqual(src.disk.folder.parent, self.tmp / "cache")

    def test_auto_falls_back_to_demo_data(self):
        mock = HERE / "data"
        if not list(mock.glob("history_*.parquet")):
            self.skipTest("no demo data (run demo/simulate.py)")
        self.cfg.write_text(yaml.safe_dump({"source": "auto", "mock": {"data_dir": str(mock)}, "pi": {}}))
        self.server.fail = "timed out"
        src, status = open_source(self.cfg)
        self.assertEqual(status["kind"], "mock")
        self.assertIn("could not be reached", status["note"])
        self.assertIn("timed out", status["pi_error"])
        self.assertEqual(str(src.tz), "UTC")                             # auto time zone for the demo data
        afsdk.reset()                                                    # a home PC: no AF SDK at all
        src, status = open_source(self.cfg)
        self.assertEqual(status["kind"], "mock")
        self.assertIn("no PI software", status["note"])

    def test_pi_only_never_shows_demo_data(self):
        self.server.fail = "timed out"
        save_local({"source": "pi"}, self.cfg)
        src, status = open_source(self.cfg)
        self.assertIsInstance(src, Unavailable)
        with self.assertRaises(RuntimeError) as cm:
            src.interpolated_values("AREA.FLOW", "*-1h", "*", "1min")
        self.assertIn("timed out", str(cm.exception))

    def test_local_config_overrides(self):
        path = save_local({"pi": {"server": "OTHER"}}, self.cfg)
        self.assertEqual(path.name, "config.local.yaml")
        cfg = load_config(self.cfg)
        self.assertEqual(cfg["pi"]["server"], "OTHER")
        self.assertEqual(cfg["pi"]["max_points"], 1000)                  # the rest of config.yaml is kept
        src, status = open_source(self.cfg)
        self.assertEqual(status["server"], "OTHER")


class TestAF(Base):
    def test_browse(self):
        top = af_browse.children(None, None, [])
        self.assertEqual([c["name"] for c in top["children"]], ["Area"])
        area = af_browse.children(None, None, ["Area"])
        self.assertEqual([c["name"] for c in area["children"]], ["Pump 1", "Valve 1"])
        pump = af_browse.children("afsrv", "plant db", ["Area", "Pump 1"])
        self.assertEqual(pump["tags"], 1)
        self.assertEqual(pump["attributes"][0], {"name": "Motor Current", "tag": "AREA.FLOW", "unit": "A", "description": ""})

    def test_to_model_is_a_valid_circuit(self):
        sys.path.insert(0, str(HERE.parent / "PlantChat"))
        import plant as pm
        model = af_browse.to_model(None, None, ["Area"], name="Imported area")
        self.assertEqual(model["plant"]["name"], "Imported area")
        self.assertEqual([a["name"] for a in model["assets"]], ["Pump 1", "Valve 1"])
        self.assertEqual({t["id"] for t in model["templates"]}, {"pump", "valve"})
        valve = next(t for t in model["templates"] if t["id"] == "valve")
        self.assertEqual(valve["attributes"][0]["states"], {0: "OFF", 1: "ON"})
        self.assertEqual(valve["attributes"][0]["role"], "state")
        pump = next(t for t in model["templates"] if t["id"] == "pump")
        self.assertEqual(pump["attributes"][0]["role"], "running")
        self.assertFalse([p for p in pm.check(pm.migrate(model)) if p["level"] == "error"])
        path = self.tmp / "c.yaml"
        pm.save_model(path, pm.migrate(model))
        plant = pm.Plant(path)
        self.assertEqual(plant.resolve("pump 1 motor current").tag, "AREA.FLOW")


if __name__ == "__main__":
    unittest.main(verbosity=2)
