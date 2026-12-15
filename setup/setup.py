"""
One-time setup of the project folder, so PlantChat runs from this folder alone.

    Setup.cmd                          (double-click; same as: python setup/setup.py)
    python setup/setup.py --from E:\\PlantAI      take the model from a USB stick / another copy
    python setup/setup.py --portable-python      also put a complete Python in runtime/python (for the work zip)

What it does (each step is skipped when already done, so it is safe to run again):
  1. Python packages: makes .venv and installs the requirements
     (offline from wheels/ when that folder is there).
  2. Model server: llama.cpp's llama-server in runtime/llama (CPU build, ~30 MB; no install, no admin
     rights), and with an NVIDIA card also the CUDA build in runtime/llama-cuda (~780 MB).
  3. Model weights: models/gpt-oss-20b-MXFP4.gguf (12.1 GB), from --from <folder> or a download.
  4. Check: starts the server, loads the model and asks it one short question.

The downloads themselves are in setup/fetch.py. Standard library only: it runs with any Python 3.10+.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "PlantChat"), str(ROOT / "setup")]
import fetch  # noqa: E402
import model_server as ms  # noqa: E402

REQUIREMENTS = [ROOT / "PlantData" / "requirements.txt", ROOT / "PlantChat" / "requirements.txt"]
WHEELS = ROOT / "wheels"
VENV = ROOT / ".venv"


def say(msg=""):
    print(msg, flush=True)


def step(n, title):
    say(f"\n[{n}/4] {title}")


def gb(n):
    return f"{n / 2**30:.2f} GB"


# ---------------------------------------------------------------- 1. Python packages

def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def wheel_python_tag():
    """The cpXY tag of the wheels in wheels/ (None if there are none with one)."""
    for w in sorted(WHEELS.glob("*.whl")):
        m = re.search(r"-(cp\d+)-cp\d+-", w.name)
        if m:
            return m.group(1)
    return None


def setup_python():
    py = venv_python()
    tag = wheel_python_tag() if WHEELS.is_dir() else None       # offline bundle: its wheels fix the version
    if not py.exists():
        maker = [sys.executable]
        if tag and tag != "cp%d%d" % sys.version_info[:2] and shutil.which("py"):
            maker = ["py", f"-{tag[2]}.{tag[3:]}"]                 # the Windows launcher picks that version
        say(f"  making {VENV}")
        subprocess.check_call(maker + ["-m", "venv", str(VENV)])
    have = subprocess.run([str(py), "-c", "import sys; print('cp%d%d' % sys.version_info[:2])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    cmd = [str(py), "-m", "pip", "install", "--disable-pip-version-check", "-q"]
    for r in REQUIREMENTS:
        cmd += ["-r", str(r)]
    if tag:
        if tag != have:
            raise SystemExit(f"  The wheels in {WHEELS} are for Python {tag[2]}.{tag[3:]}, .venv has "
                             f"{have[2]}.{have[3:]}.\n  Install Python {tag[2]}.{tag[3:]} from python.org, delete "
                             f".venv and run Setup.cmd again (or rebuild the bundle with --python {have[2]}.{have[3:]}).")
        say(f"  installing packages offline from {WHEELS}")
        cmd += ["--no-index", "--find-links", str(WHEELS)]
    else:
        say("  installing packages (pip)")
    subprocess.check_call(cmd)
    say("  packages ready")


# ---------------------------------------------------------------- 3. model weights

def setup_model(args, server):
    dest = server.model_file
    known = dest.name == fetch.MODEL["file"]
    if dest.is_file() and (not known or dest.stat().st_size == fetch.MODEL["size"]):
        say(f"  already there: {dest} ({gb(dest.stat().st_size)})")
        return
    if args.source:
        src = next((p for p in (Path(args.source) / "models" / dest.name, Path(args.source) / "PlantAI" / "models" / dest.name,
                                Path(args.source) / dest.name) if p.is_file()), None)
        if src is None:
            raise SystemExit(f"  {dest.name} is not in {args.source} (looked in models\\ too)")
        say(f"  copying {src} ({gb(src.stat().st_size)})")
        tmp = dest.with_name(dest.name + ".copying")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
        return
    if dest.name != fetch.MODEL["file"]:
        raise SystemExit(f"  {dest} is missing, and setup/fetch.py only knows how to download {fetch.MODEL['file']}")
    say(f"  downloading {dest.name} ({gb(fetch.MODEL['size'])}); it goes on where it stopped if interrupted")
    fetch.fetch_model()


# ---------------------------------------------------------------- 4. check

def ask(url, question, max_tokens=200, effort="low"):
    body = {"messages": [{"role": "user", "content": question}], "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return json.loads(resp.read())


def check(server):
    url = server.start()
    say(f"  server answers at {url}; loading the model (a minute or two) and asking one question...")
    t = time.time()
    ms.wait_ready(url, 900)
    reply = ask(url, "Reply with the single word OK.")
    text = (reply["choices"][0]["message"].get("content") or "").strip()
    speed = (reply.get("timings") or {}).get("predicted_per_second")
    say(f"  model answered {text!r} after {time.time() - t:.0f} s" + (f" ({speed:.0f} tokens a second)" if speed else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", help="folder to copy the model from (USB stick, another PlantAI copy)")
    ap.add_argument("--cpu-only", action="store_true", help="don't get the NVIDIA CUDA build of llama-server")
    ap.add_argument("--portable-python", action="store_true",
                    help="also a complete Python with every package in runtime/python (for a PC without Python)")
    ap.add_argument("--skip-python", action="store_true", help="don't touch .venv")
    ap.add_argument("--skip-check", action="store_true", help="don't load the model at the end")
    args = ap.parse_args(argv)

    say(f"PlantAI setup in {ROOT}")
    step(1, "Python packages")
    if args.skip_python:
        say("  skipped")
    else:
        setup_python()
    if args.portable_python:
        say("  portable Python in runtime\\python")
        fetch.fetch_python()
    server = ms.ModelServer(dict(load_llm_config(), server="bundled"))
    try:
        step(2, "Model server (llama-server, in runtime\\llama)")
        fetch.fetch_llama("llama")
        if not args.cpu_only and ms.gpu_memory_gb() > 0:
            say("  NVIDIA card found: also the CUDA build (runtime\\llama-cuda)")
            fetch.fetch_llama("cuda")
        step(3, f"Model weights ({server.model_file.name}, in models)")
        setup_model(args, server)
        step(4, "Check")
        if args.skip_check:
            say("  skipped")
        else:
            check(server)
    finally:
        server.stop()
    say("\nAll set. Start PlantChat with PlantChat\\PlantChat.cmd")


def load_llm_config():
    """The llm section of PlantChat/config.yaml + config.local.yaml (read with the venv's PyYAML if needed)."""
    try:
        from app import load_config
        return load_config()["llm"]
    except ImportError:          # this Python has no PyYAML: ask the venv's
        code = "import json, app; print(json.dumps(app.load_config()['llm']))"
        out = subprocess.run([str(venv_python()), "-c", code], cwd=ROOT / "PlantChat",
                             capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(f"  Could not read PlantChat/config.yaml: {out.stderr.strip()[-300:]}")
        return json.loads(out.stdout)


if __name__ == "__main__":
    main()
