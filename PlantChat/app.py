"""
PlantChat: a local chat window over plant data.

    python PlantChat/app.py                 # opens PlantChat in its own desktop window
    python PlantChat/app.py --browser       # or in the web browser instead
    python PlantChat/app.py --ask "when did compactor 2 trip?"   # one question in the terminal
    python PlantChat/app.py --builder       # same window, starting in the Plant builder (the semantic layer)
    python PlantChat/app.py --plant PlantData/local/plant.yaml   # start on another plant model file

Several circuits (plant model files) can be kept; the sidebar picks the active one, which the
chat answers about and the builder edits (circuits.py).

Settings are in config.yaml. A config.local.yaml next to it (not in git) overrides
any of them, e.g. plant_file for the real plant model at work.

The page is served by a small standard-library web server; pywebview shows it in a native window.
One window holds every mode (Chat, Plant builder, Artifacts); a sidebar on the left switches between them.
Every answer also gets a calculation report (report.py) in reports_dir, listed in the Artifacts mode.
"""

import argparse
import base64
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

import yaml  # noqa: E402


def _merge(base, extra):
    for k, v in (extra or {}).items():
        base[k] = _merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load_config(config_path=HERE / "config.yaml"):
    """config.yaml, with config.local.yaml (kept out of git) on top."""
    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    local = config_path.with_name("config.local.yaml")
    if local.exists():
        _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")))
    return cfg


def build(config_path=HERE / "config.yaml", plant_file=None, background=False):
    cfg = load_config(config_path)
    ds_config = (Path(config_path).parent / cfg["datasource_config"]).resolve()
    sys.path.insert(0, str(ds_config.parent))  # the folder that holds the datasource package
    sys.path.insert(0, str(HERE))
    from agent import Agent
    from datalink import DataLink
    from llm import make_llm
    from model_server import ModelServer
    from plant import Plant
    from circuits import Circuits
    from advanced import ChainToolbox as Toolbox   # the original blocks plus the chainable ones

    base = Path(config_path).parent
    default_path = (base / cfg["plant_file"]).resolve()
    if plant_file and not Path(plant_file).exists():
        raise SystemExit(f"Plant model file not found: {Path(plant_file).resolve()}")
    circuits = Circuits(default_path, (base / cfg["circuits_dir"]) if cfg.get("circuits_dir") else None,
                        state_file=base / "active_circuit.local.json", start=plant_file)
    plant_path = circuits.active_path
    if not plant_path.exists():
        raise SystemExit(f"Plant model file not found: {plant_path}\n"
                         f"Set plant_file in config.yaml or config.local.yaml, or pass --plant.")
    plant = Plant(plant_path)
    plant.mtime = plant_path.stat().st_mtime
    toolbox = Toolbox(plant, None)
    link = DataLink(ds_config, toolbox)       # auto: PI when this PC reaches it, else the demo data
    link.start(background)
    cfg["datalink"] = link
    server = ModelServer(cfg["llm"])          # the project's own llama-server, or the server at llm.url
    llm = make_llm(dict(cfg["llm"], url=server.url))
    llm.server = server
    cfg["reports_path"] = (Path(config_path).parent / cfg.get("reports_dir", "reports")).resolve()
    cfg["circuits"] = circuits
    return cfg, Agent(llm, toolbox, mode=(cfg.get("agent") or {}).get("mode", "auto")), llm


def save_report(agent, out, question, folder):
    """Write the calculation report of one answer. Returns its summary, or {'error': ...}; never raises."""
    import report
    try:
        rec = {k: v for k, v in out.items() if k != "charts"}
        rec = json.loads(json.dumps(rec, default=str))      # numpy numbers, timestamps -> plain JSON
        rec.setdefault("question", question)
        rec.setdefault("model", getattr(agent.llm, "model", ""))
        rec.update(plant=agent.tb.plant.name, plant_file=str(agent.tb.plant.path), data_now=str(agent.tb.src.now())[:16], charts=out.get("charts") or [])
        return report.save(rec, folder)
    except Exception as exc:  # a report problem must never lose the answer
        return {"error": f"{type(exc).__name__}: {exc}"}


# the app window (sidebar + modes) and the page of each mode
PAGES = {"/": "index.html", "/index.html": "index.html", "/chat": "chat.html", "/builder": "builder.html",
         "/artifacts": "artifacts.html", "/datasource": "datasource.html"}
REPORT_TYPES = {".pdf": "application/pdf", ".html": "text/html; charset=utf-8", ".png": "image/png",
                ".json": "application/json"}


def _plant_module():
    import plant
    return plant


class Handler(BaseHTTPRequestHandler):
    agent = None
    circuits = None
    link = None
    reports = HERE / "reports"
    llm_status = "ready"
    lock = threading.Lock()

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # -- plant model (builder) ------------------------------------------------------
    def _known_tags(self, tags):
        """The subset of tags that exist in the data source (one search per tag; fine for mock and PI)."""
        src, found = self.agent.tb.src, set()
        all_tags = getattr(src, "tags", None)  # the mock source has the full list in memory
        if all_tags is not None:
            return set(all_tags) & set(tags)
        for t in tags:
            try:
                if src.search(t):
                    found.add(t)
            except Exception:
                pass
        return found

    def _model_reply(self, model, problems=None):
        pm = _plant_module()
        path = self.agent.tb.plant.path
        return {"path": str(path), "circuit": self.circuits.id_of(path) if self.circuits else None, "model": model,
                "problems": problems if problems is not None else pm.check(model), "roles": pm.ROLES}

    def _reload_plant(self, force=False):
        """Use the plant file as it is on disk now (it may have been saved by a builder in another window)."""
        pm, plant = _plant_module(), self.agent.tb.plant
        try:
            mtime = plant.path.stat().st_mtime
        except OSError:
            return
        if force or mtime != getattr(plant, "mtime", None):
            new = pm.Plant(plant.path)
            new.mtime = mtime
            self.agent.tb.plant = new
            # new system prompt (names, links, notes); the conversation so far is kept
            self.agent.messages[0] = {"role": "system", "content": self.agent.system_prompt()}

    def _switch_circuit(self, cid):
        """Make another circuit the active one: the chat starts a new conversation about it."""
        path = self.circuits.set_active(cid)
        new = _plant_module().Plant(path)
        new.mtime = path.stat().st_mtime
        self.agent.tb.plant = new
        self.agent.reset()

    def _circuits_reply(self, **extra):
        return {"circuits": self.circuits.describe(), "folder": str(self.circuits.dir), **extra}

    def _tags_in(self, model):
        pm = _plant_module()
        return {x["tag"] for a in model.get("assets", []) for x in pm.merged_attributes(model, a) if x.get("tag")}

    def do_GET(self):
        path, _, query = self.path.partition("?")
        page = PAGES.get(path)
        if page:
            self._send(200, (HERE / "static" / page).read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/model":
            pm = _plant_module()
            try:
                model = pm.load_model(self.agent.tb.plant.path)
            except Exception as exc:
                self._send(500, {"error": f"Could not read {self.agent.tb.plant.path}: {exc}"})
                return
            self._send(200, self._model_reply(model))
        elif path == "/api/tags":
            from urllib.parse import parse_qs
            q = (parse_qs(query).get("q") or [""])[0].strip()
            pattern = q if "*" in q or "?" in q else f"*{q}*"
            try:
                tags = self.agent.tb.src.search(pattern)[:50] if len(q) >= 2 else []
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"tags": tags})
        elif path == "/api/library":
            import library
            try:
                self._send(200, {"templates": library.load()})
            except Exception as exc:
                self._send(500, {"error": f"Could not read the template library: {exc}"})
        elif path.startswith("/api/source") and self.link is not None:
            code, out = self.link.handle_get(path, query)
            self._send(code, out)
        elif path == "/api/circuits":
            self._send(200, self._circuits_reply())
        elif path == "/api/circuits/running":
            from circuits import running_now  # what each circuit's running signals say now (slower: reads data)
            out = {}
            for c in self.circuits.describe():
                try:
                    out[c["id"]] = running_now(_plant_module().Plant(c["path"]), self.agent.tb.src)
                except Exception as exc:
                    out[c["id"]] = {"error": str(exc)}
            self._send(200, {"running": out})
        elif path == "/api/artifacts":
            import report
            self._send(200, {"reports": report.list_reports(self.reports), "folder": str(self.reports)})
        elif path.startswith("/api/artifacts/"):
            import report
            parts = path.split("/")
            f = report.report_file(self.reports, *parts[3:5]) if len(parts) == 5 else None
            if f is None:
                self._send(404, {"error": "no such report file"})
            else:
                self._send(200, f.read_bytes(), REPORT_TYPES[f.suffix])
        elif path == "/api/info":
            plant = self.agent.tb.plant
            self._send(200, {"plant": plant.name, "model": self.agent.llm.model,
                             "circuit": self.circuits.id_of(plant.path) if self.circuits else None,
                             "now": str(self.agent.tb.src.now()), "status": self.llm_status,
                             "source": self.link.summary() if self.link else None,
                             "examples": [{"asset": a.name, "attribute": a.primary().name}
                                          for a in plant.assets if a.primary()][:4]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path in ("/api/model/check", "/api/model/save"):
            pm = _plant_module()
            model = pm.migrate(body.get("model") or {})
            tags = self._tags_in(model)
            problems = pm.check(model, self._known_tags(tags) if body.get("check_tags") else None)
            if self.path.endswith("/check"):
                self._send(200, self._model_reply(model, problems))
                return
            if any(p["level"] == "error" for p in problems):
                self._send(400, {**self._model_reply(model, problems), "error": "Fix the errors before saving."})
                return
            path = self.agent.tb.plant.path
            if body.get("path") and Path(body["path"]).resolve() != Path(path).resolve():
                # the builder still shows a circuit that is no longer the active one
                self._send(409, {**self._model_reply(model, problems),
                                 "error": "Another circuit was picked since this one was opened. Reload the builder."})
                return
            try:
                pm.save_model(path, model)
                with self.lock:  # the chatbot uses the new model from the next question on
                    self._reload_plant(force=True)
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._send(200, {**self._model_reply(pm.load_model(path), problems), "saved": True})
        elif self.path == "/api/library/save":
            import library
            try:
                t = library.save_local(body.get("template"))
            except Exception as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, {"saved": t["id"], "templates": library.load()})
        elif self.path.startswith("/api/artifacts/") and self.path.endswith("/open"):
            import report  # open the report in the PC's own PDF viewer (or its folder)
            parts = self.path.split("/")
            rid = parts[3] if len(parts) == 5 else ""
            name = body.get("file") or "report.pdf"
            f = report.report_file(self.reports, rid, name) if name != "folder" else (
                report.report_file(self.reports, rid, "record.json"))
            if f is None:
                self._send(404, {"error": "no such report"})
                return
            target = f.parent if name == "folder" else f
            try:
                if hasattr(os, "startfile"):
                    os.startfile(str(target))  # Windows: the default app for the file
                else:
                    webbrowser.open(target.as_uri())
            except Exception as exc:
                self._send(500, {"error": str(exc)})
                return
            self._send(200, {"ok": True, "path": str(target)})
        elif self.path in ("/api/circuits/select", "/api/circuits/new", "/api/circuits/delete"):
            if self.circuits is None:
                self._send(404, {"error": "circuits are not set up"})
                return
            try:
                with self.lock:
                    if self.path.endswith("/new"):
                        start = body.get("start") or "empty"   # empty | templates | copy
                        cid = self.circuits.create(body.get("name"),
                                                   copy_from=body.get("source") if start == "copy" else None,
                                                   templates_from=body.get("source") if start == "templates" else None)
                        self._switch_circuit(cid)
                    elif self.path.endswith("/select"):
                        self._switch_circuit(body.get("id"))
                    else:
                        self.circuits.delete(body.get("id"))
            except (KeyError, ValueError) as exc:
                self._send(400, {"error": str(exc).strip("'\""), **self._circuits_reply()})
                return
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}", **self._circuits_reply()})
                return
            self._send(200, self._circuits_reply(ok=True))
        elif self.path in ("/api/source/test", "/api/source/apply") and self.link is not None:
            if self.link.busy:
                self._send(409, {"error": "Still connecting, wait a moment."})
                return
            try:
                if self.path.endswith("/test"):
                    self._send(200, self.link.test(body))
                else:
                    self.link.busy = True
                    try:
                        with self.lock:     # not in the middle of an answer
                            out = self.link.apply(body)
                    finally:
                        self.link.busy = False
                    self._send(200, out)
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
        elif self.path == "/api/source/af/import" and self.link is not None:
            from datasource import af_browse   # a new circuit from a piece of PI AF
            try:
                parts = [p for p in (body.get("path") or "").split("\\") if p]
                model = af_browse.to_model(body.get("system") or None, body.get("database") or None, parts,
                                           depth=int(body.get("depth") or 3), name=(body.get("name") or "").strip() or None)
                with self.lock:
                    cid = self.circuits.create(model["plant"]["name"], model=model)
                    self._switch_circuit(cid)
            except (KeyError, ValueError) as exc:
                self._send(400, {"error": str(exc).strip("'\"")})
                return
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._send(200, {"ok": True, "circuit": cid, "assets": len(model["assets"]),
                             "signals": sum(len(a["attributes"]) for a in model["assets"])})
        elif self.path == "/api/reset":
            with self.lock:
                self.agent.reset()
            self._send(200, {"ok": True})
        elif self.path == "/api/chat":
            question = (body.get("message") or "").strip()
            if not question:
                self._send(400, {"error": "empty message"})
                return
            try:
                with self.lock:
                    self._reload_plant()
                    self.agent.tb.theme = "dark" if body.get("theme") == "dark" else "light"
                    out = self.agent.ask(question)
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            artifact = save_report(self.agent, out, question, self.reports)
            charts = [base64.b64encode(png).decode("ascii") for png in out["charts"]]
            out = json.loads(json.dumps({k: v for k, v in out.items() if k != "charts"}, default=str))
            self._send(200, {**out, "charts": charts, "artifact": artifact})
        else:
            self._send(404, {"error": "not found"})


class Server(ThreadingHTTPServer):
    # Off, so a second copy can't silently share the port with one already running (Windows allows that).
    allow_reuse_address = False
    daemon_threads = True


def start_server(agent, host, port, reports=None, circuits=None, link=None):
    """Run the web server in a background thread. Falls back to a free port if the port is busy."""
    Handler.agent = agent
    Handler.circuits = circuits
    Handler.link = link
    if reports:
        Handler.reports = Path(reports)
    try:
        server = Server((host, port), Handler)
    except OSError:  # port taken (maybe another PlantChat window): use any free port
        server = Server((host, 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


def start_model(llm):
    """Start the project's own model server if that is the one in use (no-op for an external server)."""
    server = getattr(llm, "server", None)
    if server is not None:
        if server.problem():
            raise RuntimeError(server.problem())
        server.start()


def warm_up(llm):
    """Start the model server if needed, then load the model into memory so the first answer is quick."""
    Handler.llm_status = "loading model"
    try:
        start_model(llm)
        llm.check()
        llm.warmup()
        Handler.llm_status = "ready"
    except Exception as exc:
        Handler.llm_status = str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ask", help="ask one question in the terminal instead of opening the window")
    parser.add_argument("--browser", action="store_true", help="open in the web browser instead of a desktop window")
    parser.add_argument("--no-window", action="store_true", help="only run the server")
    parser.add_argument("--builder", action="store_true", help="start in the Plant builder instead of the chat")
    parser.add_argument("--plant", help="plant model file (circuit) to start on, instead of the last one picked")
    args = parser.parse_args()

    cfg, agent, llm = build(plant_file=args.plant, background=not args.ask)
    status = cfg["datalink"].summary()
    print(f"Data: {status['label']}" + (f"  ({status['note']})" if status["note"] and status["kind"] != "connecting" else "")
          + (f"\n  PI: {status['error']}" if status["error"] and status["kind"] != "pi" else ""))

    if args.ask:
        try:
            start_model(llm)
            llm.check()
        except Exception as exc:
            print(f"WARNING: {exc}")
        out = agent.ask(args.ask)
        print(f"[{out['mode']} mode: {out['mode_reason']}]")
        for th in out.get("thinking", []):
            print(f"  (thought {len(th['text'])} chars in round {th['round']})")
        for step in out["trace"]:
            print(f"  -> {step['id']}", step["tool"], json.dumps(step["arguments"], default=str),
                  "" if step["ok"] else f"ERROR {step['error']}")
        print(out["answer"])
        print(f"({out['seconds']} s, {len(out['charts'])} chart(s))")
        art = save_report(agent, out, args.ask, cfg["reports_path"])
        print("Calculation report:", cfg["reports_path"] / art["id"] / art["file"] if "id" in art else art["error"])
        return

    threading.Thread(target=warm_up, args=(llm,), daemon=True).start()
    server, url = start_server(agent, cfg["web"]["host"], cfg["web"]["port"], cfg["reports_path"], cfg["circuits"],
                               cfg["datalink"])
    print(f"PlantChat running at {url}  (model {llm.model}). Close the window or press Ctrl+C to stop.")

    page = url + ("/#builder" if args.builder else "/")
    if args.browser or args.no_window:
        if args.browser:
            webbrowser.open(page)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return

    try:
        import webview  # pywebview: a native window around the same page (Edge WebView2 on Windows)
        win = cfg.get("window", {})
        bg = "#1a1b1e" if win.get("dark", True) else "#f7f7f5"
        webview.create_window("PlantChat", page, width=win.get("width", 1280), height=win.get("height", 820),
                              min_size=(760, 560), on_top=win.get("on_top", False), background_color=bg,
                              maximized=win.get("maximized", True))
        webview.start()
    except Exception as exc:      # e.g. WebView2 missing or blocked on a managed PC: the browser works the same
        webbrowser.open(page)
        tell(f"PlantChat could not open its own window ({type(exc).__name__}: {exc}), so it is open in your web "
             f"browser instead:\n\n{page}\n\nKeep this message open while you use it. Click OK to stop PlantChat.")
    server.shutdown()


def tell(text):
    """A message the user sees, also when started without a console (pythonw). Waits until it is closed."""
    print(text)
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "PlantChat", 0x40)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # started by a double-click there is no console: without this the app would just not appear
        import traceback
        text = traceback.format_exc()
        log = HERE.parent / "runtime" / "plantchat-error.log"
        try:
            log.parent.mkdir(exist_ok=True)
            log.write_text(text, encoding="utf-8")
        except OSError:
            pass
        if sys.stdout is None:
            tell(f"PlantChat could not start.\n\n{text[-900:]}\n\nDetails: {log}")
        raise
