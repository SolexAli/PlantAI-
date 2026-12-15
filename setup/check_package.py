"""
Check the PlantAI folder on the PC it runs on ("Check PlantAI.cmd" runs this; run it again any time):

    runtime\\python\\python.exe setup\\check_package.py

Starts the project's own model server on 127.0.0.1, asks one question, says whether the graphics
card is used and how fast answers come, and whether this PC has what reading PI needs.
Changes nothing outside the PlantAI folder.
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "PlantChat"), str(ROOT / "PlantData")]


def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return json.loads(resp.read())


def webview2():
    """True when Edge WebView2 (the app's window) is installed, None when unknown."""
    if os.name != "nt":
        return None
    import winreg
    key = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for hive, path in ((winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + key),
                       (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + key), (winreg.HKEY_CURRENT_USER, "Software\\" + key)):
        try:
            with winreg.OpenKey(hive, path) as k:
                if winreg.QueryValueEx(k, "pv")[0] not in ("", "0.0.0.0"):
                    return True
        except OSError:
            continue
    return False


def main():
    import model_server as ms
    from app import load_config
    cfg = load_config()["llm"]
    print(f"  Python {sys.version.split()[0]} in {sys.prefix}")
    gpu = ms.gpu_memory_gb()
    print(f"  Graphics card: {'NVIDIA, %.0f GB' % gpu if gpu else 'no NVIDIA card found, the model runs on the processor'}")
    srv = ms.ModelServer(dict(cfg, server="bundled", bundled_port=int(cfg.get("bundled_port", 11435)) + 2))
    if srv.problem():
        print("  PROBLEM:", srv.problem())
        return 1
    print(f"  Model server: {ms.find_runtime(cfg.get('gpu', 'auto'))}")
    try:
        url = srv.start()
        t = time.time()
        ms.wait_ready(url, 900)
        print(f"  The model loaded in {time.time() - t:.0f} s")
        t = time.time()
        out = call(url + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "In about 80 words, what does a roll compactor do?"}],
            "max_tokens": 400, "chat_template_kwargs": {"reasoning_effort": "low"}})
        speed = (out.get("timings") or {}).get("predicted_per_second") or 0
        print(f"  It answered in {time.time() - t:.0f} s, {speed:.0f} tokens a second"
              + (" (on the graphics card)" if "cuda" in str(ms.find_runtime(cfg.get("gpu", "auto"))) else " (on the processor)"))
        if not gpu and speed and speed < 5:
            print("  NOTE: that is slow. Close other programs; answers that need several steps will take minutes.")
    except Exception as exc:
        print(f"  PROBLEM: {type(exc).__name__}: {exc}")
        print(f"  If Windows or company rules blocked llama-server.exe, IT has to allow it. Log: {ms.LOG_FILE}")
        return 1
    finally:
        srv.stop()
    if webview2() is False:
        print("  NOTE: Edge WebView2 is not on this PC: PlantChat opens in your web browser instead of its own window.")
    try:
        from datasource import pi_check
        bad = [c for c in pi_check.environment() if c["ok"] is False]
        if bad:
            print("  Reading PI: not possible on this PC yet, so PlantChat shows the demo data:")
            for c in bad:
                print(f"    {c['label']}: {c['detail']}" + (f"\n      -> {c['fix']}" if c.get("fix") else ""))
        else:
            print("  Reading PI: the PI software is here. PlantChat connects to the default PI server by itself.")
    except Exception as exc:
        print(f"  Reading PI: could not check ({exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
