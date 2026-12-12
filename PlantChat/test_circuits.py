"""
Tests for several circuits and the active-circuit picker (no LLM needed):  python PlantChat/test_circuits.py
"""

import json
import shutil
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "PlantData")]

from circuits import Circuits, is_model_file, running_now  # noqa: E402
from plant import Plant, load_model, save_model  # noqa: E402

DEMO = HERE.parent / "PlantData" / "demo" / "plant.yaml"
DATA = HERE.parent / "PlantData" / "data" / "events.csv"


class TestCircuits(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.default = self.tmp / "main" / "plant.yaml"           # a copy, so the demo file is never touched
        self.default.parent.mkdir()
        shutil.copy(DEMO, self.default)
        self.dir = self.tmp / "circuits"
        self.state = self.tmp / "active.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, start=None):
        return Circuits(self.default, self.dir, self.state, start=start)

    def test_default_only_when_folder_missing(self):
        c = self.make()
        self.assertEqual([x["active"] for x in c.describe()], [True])
        self.assertEqual(c.active_path, self.default.resolve())
        self.assertFalse(c.describe()[0]["can_delete"])

    def test_new_empty_templates_and_copy(self):
        c = self.make()
        main = c.id_of(self.default)
        empty = c.create("Second circuit")
        tpl = c.create("Third", templates_from=main)
        cp = c.create("Fourth", copy_from=main)
        names = [x["name"] for x in c.describe()]
        self.assertEqual(names[1:], ["Fourth", "Second circuit", "Third"])   # by file name after the default
        m_empty, m_tpl, m_cp, m_main = (load_model(c.path_of(i)) for i in (empty, tpl, cp, main))
        self.assertEqual((m_empty["assets"], m_empty["templates"]), ([], []))
        self.assertEqual(m_tpl["assets"], [])
        self.assertEqual([t["id"] for t in m_tpl["templates"]], [t["id"] for t in m_main["templates"]])
        self.assertEqual(len(m_cp["assets"]), len(m_main["assets"]))
        self.assertEqual(m_cp["plant"]["name"], "Fourth")
        self.assertEqual(m_tpl["plant"].get("tag_prefix"), m_main["plant"].get("tag_prefix"))
        # every new file loads in the chatbot and lives in circuits_dir
        for i in (empty, tpl, cp):
            Plant(c.path_of(i))
            self.assertEqual(c.path_of(i).parent, self.dir.resolve())
        with self.assertRaises(ValueError):
            c.create("second CIRCUIT")      # same name
        with self.assertRaises(ValueError):
            c.create("  ")

    def test_active_is_remembered(self):
        c = self.make()
        new = c.create("Other")
        c.set_active(new)
        self.assertEqual(self.make().active_path, c.path_of(new))
        # --plant wins over the remembered choice
        self.assertEqual(self.make(start=self.default).active_path, self.default.resolve())
        with self.assertRaises(KeyError):
            c.set_active("nope")

    def test_bad_file_is_not_picked(self):
        c = self.make()
        self.dir.mkdir(exist_ok=True)
        (self.dir / "broken.yaml").write_text("assets:\n  - {name: no id}\n", encoding="utf-8")
        cid = c.id_of(self.dir / "broken.yaml")
        self.assertIsNotNone(cid)
        with self.assertRaises(Exception):
            c.set_active(cid)
        self.assertEqual(c.active_path, self.default.resolve())

    def test_delete_keeps_the_file(self):
        c = self.make()
        new = c.create("Gone soon")
        path = c.path_of(new)
        c.set_active(new)
        with self.assertRaises(ValueError):
            c.delete(new)                    # the active one
        c.set_active(c.id_of(self.default))
        with self.assertRaises(ValueError):
            c.delete(c.id_of(self.default))  # plant_file from config
        c.delete(new)
        self.assertFalse(path.exists())
        self.assertTrue(path.with_name(path.name + ".deleted").exists())
        self.assertEqual(len(c.describe()), 1)

    def test_other_yaml_is_not_a_circuit(self):
        self.assertTrue(is_model_file(DEMO))
        self.assertFalse(is_model_file(DEMO.with_name("scenarios.yaml")))
        # circuits_dir may be the plant_file's own folder (e.g. PlantData/local at work)
        shutil.copy(DEMO.with_name("scenarios.yaml"), self.default.with_name("scenarios.yaml"))
        c = Circuits(self.default, self.default.parent, self.state)
        self.assertEqual(len(c.describe()), 1)

    def test_same_file_name_in_two_folders(self):
        self.dir.mkdir()
        shutil.copy(self.default, self.dir / "plant.yaml")
        ids = [x["id"] for x in self.make().describe()]
        self.assertEqual(len(set(ids)), 2)

    @unittest.skipUnless(DATA.exists(), "run PlantData/demo/simulate.py first")
    def test_running_now(self):
        from datasource import get_source
        src = get_source(HERE.parent / "PlantData" / "config.yaml")
        r = running_now(Plant(self.default), src)
        self.assertGreater(r["known"], 0)
        self.assertLessEqual(r["running"], r["known"])
        # a circuit whose tags are not in the data has nothing known
        model = load_model(self.default)
        for a in model["assets"]:
            for x in a["attributes"]:
                x["tag"] = "NOPE." + x["tag"]
        save_model(self.dir / "x.yaml", model)
        self.assertEqual(running_now(Plant(self.dir / "x.yaml"), src)["known"], 0)


class FakeLLM:
    model = "fake"

    def chat(self, messages, tools=None):
        return {"content": "ok", "tool_calls": []}


@unittest.skipUnless(DATA.exists(), "run PlantData/demo/simulate.py first")
class TestCircuitApi(unittest.TestCase):
    """The web server's circuit endpoints, the way the sidebar picker uses them."""

    def setUp(self):
        import app
        from advanced import ChainToolbox
        from agent import Agent
        from datasource import get_source
        self.tmp = Path(tempfile.mkdtemp())
        default = self.tmp / "plant.yaml"
        shutil.copy(DEMO, default)
        self.circuits = Circuits(default, self.tmp / "circuits", self.tmp / "active.json")
        tb = ChainToolbox(Plant(default), get_source(HERE.parent / "PlantData" / "config.yaml"))
        self.agent = Agent(FakeLLM(), tb)
        self.server, self.url = app.start_server(self.agent, "127.0.0.1", 0, self.tmp / "reports", self.circuits)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, path, body=None):
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_new_select_and_builder_follow(self):
        _, out = self.call("/api/circuits")
        main = out["circuits"][0]
        self.assertTrue(main["active"])
        demo_name = self.agent.tb.plant.name

        code, out = self.call("/api/circuits/new", {"name": "Line B", "start": "templates", "source": main["id"]})
        self.assertEqual(code, 200)
        active = next(c for c in out["circuits"] if c["active"])
        self.assertEqual(active["name"], "Line B")
        # the chat now answers about the new circuit, in a fresh conversation
        self.assertEqual(self.agent.tb.plant.name, "Line B")
        self.assertIn("Line B", self.agent.messages[0]["content"])
        self.assertEqual(len(self.agent.messages), 1)
        _, info = self.call("/api/info")
        self.assertEqual((info["plant"], info["examples"]), ("Line B", []))
        # the builder opens the new circuit
        _, m = self.call("/api/model")
        self.assertEqual((m["circuit"], m["model"]["plant"]["name"], m["model"]["assets"]), (active["id"], "Line B", []))

        # a builder still showing the old circuit can't overwrite the new one
        model = load_model(main["path"])
        code, out = self.call("/api/model/save", {"model": model, "path": main["path"]})
        self.assertEqual(code, 409)
        self.assertEqual(load_model(active["path"])["assets"], [])

        # back to the first circuit
        code, _ = self.call("/api/circuits/select", {"id": main["id"]})
        self.assertEqual(code, 200)
        self.assertEqual(self.agent.tb.plant.name, demo_name)
        _, info = self.call("/api/info")
        self.assertEqual(len(info["examples"]), 4)

        _, run = self.call("/api/circuits/running")
        self.assertGreater(run["running"][main["id"]]["known"], 0)
        self.assertEqual(run["running"][active["id"]]["known"], 0)

        # errors come back as 400 with the list
        code, out = self.call("/api/circuits/select", {"id": "nope"})
        self.assertEqual(code, 400)
        self.assertIn("circuits", out)
        code, out = self.call("/api/circuits/new", {"name": "line b"})
        self.assertEqual(code, 400)
        self.assertIn("already", out["error"])
        code, out = self.call("/api/circuits/delete", {"id": active["id"]})
        self.assertEqual(code, 200)
        self.assertEqual(len(out["circuits"]), 1)


if __name__ == "__main__":
    unittest.main()
