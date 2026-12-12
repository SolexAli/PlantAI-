"""
The link between PlantChat and its data source: which one is in use, and switching it live.

At start PlantChat opens the source from PlantData/config.yaml (+ config.local.yaml). With
source: auto it uses PI when this PC can reach a PI server and the demo data otherwise, so
the same folder works at home and at the plant without edits. On a PI laptop the connection
is made in the background, so the window opens straight away.

The Data source page (static/datasource.html) uses this to show the status, run the setup
checklist, test a server, save the choice and switch to it without a restart, and to browse
PI AF for a new circuit.
"""

import os
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs


class DataLink:
    def __init__(self, ds_config, toolbox=None):
        self.config = Path(ds_config)
        self.tb = toolbox
        self.status = {"kind": "connecting", "note": "Opening the data source…"}
        self.lock = threading.Lock()
        self.busy = False

    # -- opening ------------------------------------------------------------------------
    def _set(self, src, status):
        status = {**status, "since": time.strftime("%H:%M")}
        with self.lock:
            self.status = status
            if self.tb is not None:
                self.tb.src = src
        return src

    def open(self, overrides=None):
        """Open the configured source now (blocking). Returns the source."""
        from datasource import open_source
        src, status = open_source(self.config, overrides)
        return self._set(src, status)

    def start(self, background):
        """Open the source; on a Windows PC that may reach PI, in the background (the window opens at once)."""
        from datasource import Unavailable, load_config
        mode = str(load_config(self.config).get("source", "auto")).lower()
        if not background or mode == "mock" or os.name != "nt":
            return self.open()
        src = self._set(Unavailable("still connecting to PI, try again in a few seconds"),
                        {"kind": "connecting", "mode": mode, "note": "Connecting to PI…"})
        self.busy = True

        def run():
            try:
                self.open()
            finally:
                self.busy = False
        threading.Thread(target=run, daemon=True).start()
        return src

    def summary(self):
        """Short status for the sidebar."""
        s = self.status
        kind = s.get("kind")
        if kind == "pi":
            label, level = f"PI · {s.get('server')}", "ok"
        elif kind == "mock":
            label, level = "Demo data", "warn" if s.get("pi_error") and s.get("pi_software") else "info"
        elif kind == "connecting":
            label, level = "Connecting to PI…", "busy"
        else:
            label, level = "No data source", "error"
        return {"kind": kind, "label": label, "level": level, "note": s.get("note", ""),
                "error": s.get("error") or s.get("pi_error") or ""}

    # -- the Data source page ---------------------------------------------------------------
    def handle_get(self, path, query):
        """(code, body) for GET /api/source/..."""
        from datasource import load_config, local_path
        q = {k: v[0] for k, v in parse_qs(query).items()}
        if path == "/api/source":
            cfg = load_config(self.config)
            src = self.tb.src if self.tb is not None else None
            now = None
            try:
                now = str(src.now())[:16] if src is not None else None
            except Exception:
                pass
            return 200, {**self.summary(), "status": self.status, "now": now,
                         "config": {"source": cfg.get("source"), "timezone": cfg.get("timezone", "auto"),
                                    "pi": {k: v for k, v in cfg["pi"].items()},
                                    "file": str(self.config), "local_file": str(local_path(self.config)),
                                    "local_exists": local_path(self.config).exists()}}
        if path == "/api/source/checks":
            from datasource import pi_check
            return 200, {"checks": pi_check.environment()}
        if path == "/api/source/servers":
            from datasource import pi_check
            return 200, pi_check.servers()
        if path == "/api/source/af":
            from datasource import af_browse
            parts = [p for p in (q.get("path") or "").split("\\") if p]
            try:
                return 200, af_browse.children(q.get("system") or None, q.get("database") or None, parts)
            except Exception as exc:
                return 400, {"error": f"{type(exc).__name__}: {exc}"}
        return 404, {"error": "not found"}

    def test(self, body):
        """Run the connection checks on the server/settings in body, without switching."""
        from datasource import pi_check
        checks, src = pi_check.connection(self.config, server=body.get("server"), tag=body.get("tag") or None,
                                          timezone=body.get("timezone") or None)
        return {"checks": checks, "ok": src is not None and all(c["ok"] is not False for c in checks)}

    def apply(self, body):
        """Save the picked settings into PlantData/config.local.yaml and switch to them now."""
        from datasource import save_local
        changes = {}
        if body.get("source") in ("auto", "pi", "mock"):
            changes["source"] = body["source"]
        if "timezone" in body and body["timezone"]:
            changes["timezone"] = body["timezone"]
        pi = {k: (body[k] or None) for k in ("server", "af_server", "af_database") if k in body}
        for k in ("history_start",):
            if body.get(k):
                pi[k] = body[k]
        if pi:
            changes["pi"] = pi
        if changes:
            save_local(changes, self.config)
        self.open()
        return {**self.summary(), "status": self.status, "saved": bool(changes)}
