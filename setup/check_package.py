"""
Check a work package on the PC it runs on (UNPACK.cmd runs this; run it again any time):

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
    ctx = ms.pick_num_ctx(cfg.get("num_ctx"), gpu)
    print(f"  Graphics card: {'NVIDIA, %.0f GB' % gpu if gpu else 'no NVIDIA card found, the model runs on the processor'}")
    srv = ms.ModelServer(dict(cfg, server="bundled", bundled_port=int(cfg.get("bundled_port", 11435)) + 2))
    if srv.problem():
        print("  PROBLEM:", srv.problem())
        return 1
    try:
        url = srv.start()
        t = time.time()
        out = call(url + "/api/generate", {"model": srv.model, "stream": False, "think": False,
                                           "prompt": "In about 80 words, what does a roll compactor do?",
                                           "options": {"num_ctx": ctx, "num_predict": 120}})
        speed = out["eval_count"] / max(out["eval_duration"] / 1e9, 1e-6)
        loaded = call(url + "/api/ps")["models"]
        share = loaded[0]["size_vram"] / max(loaded[0]["size"], 1) if loaded else 0
        print(f"  The model answered in {time.time() - t:.0f} s (the first answer includes loading it)")
        print(f"  Speed: {speed:.0f} tokens a second, "
              + (f"{100 * share:.0f}% of the model on the graphics card" if share > 0.01 else "on the processor"))
        if gpu and share < 0.01:
            print("  NOTE: the card is not used. Update its driver, or see runtime\\ollama-server.log.")
        elif gpu and share < 0.95:
            print("  NOTE: part of the model did not fit on the card. Closing other programs that use it makes answers faster.")
        elif not gpu:
            print("  NOTE: without a graphics card simple questions take about a minute and 'why' questions several.")
    except Exception as exc:
        print(f"  PROBLEM: {type(exc).__name__}: {exc}")
        print(f"  If Windows or company rules blocked ollama.exe, IT has to allow it. Log: {ms.LOG_FILE}")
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
