"""
PlantChat: a local chat window over plant data.

    python PlantChat/app.py                 # opens http://127.0.0.1:8765 in the browser
    python PlantChat/app.py --ask "when did compactor 2 trip?"   # one question in the terminal

Only the Python standard library is used for the web server, so nothing extra to install.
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
                             "now": str(self.agent.tb.src.now())})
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
                    out = self.agent.ask(question)
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            out["charts"] = [base64.b64encode(png).decode("ascii") for png in out["charts"]]
            self._send(200, out)
        else:
            self._send(404, {"error": "not found"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ask", help="ask one question in the terminal instead of opening the window")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    cfg, agent, llm = build()
    try:
        llm.check()
    except Exception as exc:
        print(f"WARNING: {exc}")

    if args.ask:
        out = agent.ask(args.ask)
        for step in out["trace"]:
            print("  ->", step["tool"], json.dumps(step["arguments"]), "" if step["ok"] else f"ERROR {step['error']}")
        print(out["answer"])
        print(f"({out['seconds']} s, {len(out['charts'])} chart(s))")
        return

    Handler.agent = agent
    host, port = cfg["web"]["host"], cfg["web"]["port"]
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"PlantChat running at {url}  (model {llm.model}). Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
