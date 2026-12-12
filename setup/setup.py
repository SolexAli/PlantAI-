"""
One-time setup of the project folder, so PlantChat runs from this folder alone.

    Setup.cmd                          (double-click; same as: python setup/setup.py)
    python setup/setup.py --from E:\\PlantAI      take the model from a USB stick / another copy
    python setup/setup.py --ollama-zip C:\\Downloads\\ollama-windows-amd64.zip

What it does (each step is skipped when already done, so it is safe to run again):
  1. Python packages: makes .venv and installs the requirements
     (offline from wheels/ when that folder is there, as in an offline bundle).
  2. Model server: a portable Ollama in runtime/ollama (no install, no admin rights).
     Downloads only the parts this PC needs (~50 MB download on a laptop without an NVIDIA GPU).
  3. Model weights: into models/ollama (~5 GB). Taken from, in this order:
     --from <folder>, an Ollama already installed on this PC, or a download.
  4. Check: starts the server, loads the model and asks it one short question.

Standard library only: it runs with any Python 3.10+ before the venv exists.
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "PlantChat"))
import model_server as ms  # noqa: E402

OLLAMA_VERSION = "v0.40.22"      # tested; --ollama-version latest takes the newest
OLLAMA_ZIP = "https://github.com/ollama/ollama/releases/{}/ollama-windows-amd64.zip"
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


# ---------------------------------------------------------------- 2. model server (portable Ollama)

class HTTPRange(io.RawIOBase):
    """A remote file read with HTTP range requests, so zipfile can pull single members out of it."""

    def __init__(self, url):
        resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        if resp.status != 206:
            raise OSError("the server does not support partial downloads")
        self.url = resp.geturl()                     # the final (redirected) address
        self.size = int(resp.headers["Content-Range"].split("/")[1])
        self.pos = 0
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = urllib.request.urlopen(req, timeout=120).read()
        buf[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def nvidia_cuda_major():
    """The CUDA version the NVIDIA driver supports (12, 13...), or None without an NVIDIA GPU."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return None
    m = re.search(r"CUDA Version:\s*(\d+)", out)
    return int(m.group(1)) if m else None


def wanted_member(name, gpu):
    """Which files of the Ollama zip to unpack: drop the GPU libraries that this PC cannot use."""
    m = re.match(r"lib/ollama/(cuda_v\d+|rocm)/", name)
    if not m:
        return True
    return gpu is not None and m.group(1) == f"cuda_v{12 if gpu < 13 else 13}"


def extract(zf, dest, gpu):
    members = [i for i in zf.infolist() if not i.is_dir() and wanted_member(i.filename, gpu)]
    total = sum(i.file_size for i in members)
    say(f"  unpacking {len(members)} files ({total / 2**20:.0f} MB)")
    done = 0
    for i in members:
        target = dest / i.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(i) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out, 8 << 20)
        done += i.file_size
        if i.file_size > 20 << 20:
            say(f"    {i.filename} ({done * 100 // max(total, 1)}%)")


def setup_runtime(args):
    exe = ms.RUNTIME_DIR / ms.EXE
    if exe.exists() and not args.reinstall_runtime:
        say(f"  already there: {exe}")
        return
    if os.name != "nt" and not args.ollama_zip:
        found = shutil.which("ollama")
        if found:
            say(f"  not Windows: using the installed {found}")
            return
        raise SystemExit("  On Linux/macOS install Ollama (https://ollama.com); the app then starts it with this "
                         "folder's model store.")
    gpu = None if args.cpu_only else nvidia_cuda_major()
    say("  NVIDIA GPU found (CUDA %s): keeping its GPU libraries" % gpu if gpu else
        "  no NVIDIA GPU: the model runs on the CPU, GPU libraries are left out")
    tmp = ms.RUNTIME_DIR.with_name("ollama.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if args.ollama_zip:
        say(f"  from {args.ollama_zip}")
        with zipfile.ZipFile(args.ollama_zip) as zf:
            extract(zf, tmp, gpu)
    else:
        url = OLLAMA_ZIP.format("latest/download" if args.ollama_version == "latest"
                                else f"download/{args.ollama_version}")
        say(f"  Ollama {args.ollama_version} from {url}")
        try:
            remote = HTTPRange(url)
            with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=8 << 20)) as zf:
                extract(zf, tmp, gpu)
            say(f"  downloaded {remote.fetched / 2**20:.0f} MB of the {remote.size / 2**20:.0f} MB zip")
        except OSError as exc:
            if "partial downloads" not in str(exc):
                raise SystemExit(f"  Download failed ({exc}).\n  If the network blocks GitHub, download {url}\n"
                                 f"  in a browser and run:  Setup.cmd --ollama-zip <the zip>")
            whole = ms.RUNTIME_DIR.parent / "ollama-windows-amd64.zip"
            say("  the network does not allow partial downloads: getting the whole zip (~1.8 GB)")
            urllib.request.urlretrieve(url, whole)
            with zipfile.ZipFile(whole) as zf:
                extract(zf, tmp, gpu)
            whole.unlink()
    shutil.rmtree(ms.RUNTIME_DIR, ignore_errors=True)
    os.replace(tmp, ms.RUNTIME_DIR)
    say(f"  ready: {exe}")


# ---------------------------------------------------------------- 3. model weights

def candidate_stores(src):
    """Model stores inside a folder the user points at: a project copy, a bundle, or an Ollama store."""
    src = Path(src)
    return [p for p in (src / "models" / "ollama", src / "PlantAI" / "models" / "ollama", src / "models", src)
            if (p / "manifests").is_dir()]


def pull(server, model):
    """Download the model through the project's own server (resumes if stopped)."""
    req = urllib.request.Request(server.url + "/api/pull", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
    last = 0
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            msg = json.loads(line)
            if msg.get("error"):
                raise RuntimeError(msg["error"])
            if msg.get("total") and msg.get("completed") is not None:
                if time.time() - last > 5:
                    last = time.time()
                    say(f"    {msg['status']}: {gb(msg['completed'])} of {gb(msg['total'])}")
            elif msg.get("status"):
                say(f"    {msg['status']}")


def setup_model(args, server):
    dest = server.models_dir
    model = server.model
    if ms.has_model(dest, model):
        say(f"  already there: {model} in {dest} ({gb(ms.model_size(dest, model))})")
        return
    stores = []
    if args.source:
        stores = candidate_stores(args.source)
        if not stores:
            raise SystemExit(f"  No Ollama model store in {args.source} (looked for models/ollama/manifests)")
    stores += [] if args.no_reuse else ms.installed_stores()
    for store in stores:
        if ms.has_model(store, model):
            say(f"  copying {model} ({gb(ms.model_size(store, model))}) from {store}")
            ms.copy_model(store, dest, model, progress=say)
            say("  done")
            return
    say(f"  downloading {model} (~5 GB) from the Ollama library; it resumes if interrupted")
    server.start()
    try:
        pull(server, model)
    except Exception as exc:
        raise SystemExit(f"  Download failed: {exc}\n"
                         "  If the network blocks it, build an offline bundle at home (setup/make_bundle.py)\n"
                         "  or copy the model with:  Setup.cmd --from <folder with models\\ollama>")
    say("  done")


# ---------------------------------------------------------------- 4. check

def check(server):
    url = server.start()
    names = ms.listed_models(url)
    if not any(n == server.model for n in names):
        raise SystemExit(f"  The server does not list {server.model} (it has: {names})")
    say(f"  {server.model} listed by the server at {url}; loading it and asking one question...")
    t = time.time()
    body = {"model": server.model, "prompt": "Reply with the single word OK.", "stream": False, "think": False,
            "options": {"num_predict": 8, "num_ctx": 2048}, "keep_alive": 0}
    req = urllib.request.Request(url + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            reply = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"  The model did not load: {exc.read().decode('utf-8', 'replace')[:300]}\n"
                         f"  Server log: {ms.LOG_FILE}. A damaged copy is fixed by deleting models\\ollama "
                         "and running Setup.cmd again.")
    say(f"  model answered {reply.get('response', '').strip()!r} in {time.time() - t:.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="source", help="folder to copy the model from (USB stick, another PlantAI copy, "
                                                  "an Ollama models folder)")
    ap.add_argument("--ollama-zip", help="use this ollama-windows-amd64.zip instead of downloading it")
    ap.add_argument("--ollama-version", default=OLLAMA_VERSION, help=f"Ollama release (default {OLLAMA_VERSION}, or latest)")
    ap.add_argument("--cpu-only", action="store_true", help="leave out the NVIDIA GPU libraries")
    ap.add_argument("--reinstall-runtime", action="store_true", help="unpack the model server again")
    ap.add_argument("--no-reuse", action="store_true", help="don't copy the model from an Ollama installed on this PC")
    ap.add_argument("--skip-python", action="store_true", help="don't touch .venv")
    ap.add_argument("--skip-check", action="store_true", help="don't load the model at the end")
    args = ap.parse_args(argv)

    say(f"PlantAI setup in {ROOT}")
    step(1, "Python packages")
    if args.skip_python:
        say("  skipped")
    else:
        setup_python()
    server = ms.ModelServer(dict(load_llm_config(), server="bundled"))
    try:
        step(2, "Model server (portable Ollama, in runtime\\ollama)")
        setup_runtime(args)
        step(3, f"Model weights ({server.model}, in models\\ollama)")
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
