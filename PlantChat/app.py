"""
PlantChat: a local chat window over plant data.

    python PlantChat/app.py                 # opens the chat in its own desktop window
    python PlantChat/app.py --browser       # or in the web browser instead
    python PlantChat/app.py --ask "when did compactor 2 trip?"   # one question in the terminal

The page is served by a small standard-library web server; pywebview shows it in a native window.
"""

import argparse
import base64
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

import yaml  # noqa: E402


def build(config_path=HERE / "config.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ds_config = (Path(config_path).parent / cfg["datasource_config"]).resolve()
    sys.path.insert(0, str(ds_config.parent))  # the folder that holds the datasource package
    sys.path.insert(0, str(HERE))
    from agent import Agent
    from datasource import get_source
    from llm import make_llm
    from plant import Plant
    from tools import Toolbox

    plant = Plant((Path(config_path).parent / cfg["plant_file"]).resolve())
    toolbox = Toolbox(plant, get_source(ds_config))
    llm = make_llm(cfg["llm"])
    return cfg, Agent(llm, toolbox), llm


class Handler(BaseHTTPRequestHandler):
    agent = None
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

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            plant = self.agent.tb.plant
            self._send(200, {"plant": plant.name, "model": self.agent.llm.model,
                             "now": str(self.agent.tb.src.now()), "status": self.llm_status})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/reset":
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
                    self.agent.tb.theme = "dark" if body.get("theme") == "dark" else "light"
                    out = self.agent.ask(question)
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            out["charts"] = [base64.b64encode(png).decode("ascii") for png in out["charts"]]
            self._send(200, out)
        else:
            self._send(404, {"error": "not found"})


class Server(ThreadingHTTPServer):
    # Off, so a second copy can't silently share the port with one already running (Windows allows that).
    allow_reuse_address = False
    daemon_threads = True


def start_server(agent, host, port):
    """Run the web server in a background thread. Falls back to a free port if the port is busy."""
    Handler.agent = agent
    try:
        server = Server((host, port), Handler)
    except OSError:  # port taken (maybe another PlantChat window): use any free port
        server = Server((host, 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


def warm_up(llm):
    """Load the model into GPU memory in the background so the first answer is quick."""
    Handler.llm_status = "loading model"
    try:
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
    args = parser.parse_args()

    cfg, agent, llm = build()

    if args.ask:
        try:
            llm.check()
        except Exception as exc:
            print(f"WARNING: {exc}")
        out = agent.ask(args.ask)
        for step in out["trace"]:
            print("  ->", step["tool"], json.dumps(step["arguments"]), "" if step["ok"] else f"ERROR {step['error']}")
        print(out["answer"])
        print(f"({out['seconds']} s, {len(out['charts'])} chart(s))")
        return

    threading.Thread(target=warm_up, args=(llm,), daemon=True).start()
    server, url = start_server(agent, cfg["web"]["host"], cfg["web"]["port"])
    print(f"PlantChat running at {url}  (model {llm.model}). Close the window or press Ctrl+C to stop.")

    if args.browser or args.no_window:
        if args.browser:
            webbrowser.open(url)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return

    import webview  # pywebview: a native window around the same page (Edge WebView2 on Windows)
    win = cfg.get("window", {})
    webview.create_window("PlantChat", url, width=win.get("width", 560), height=win.get("height", 820),
                          min_size=(420, 560), on_top=win.get("on_top", False),
                          background_color="#1a1b1e" if win.get("dark", True) else "#f7f7f5")
    webview.start()
    server.shutdown()


if __name__ == "__main__":
    main()
