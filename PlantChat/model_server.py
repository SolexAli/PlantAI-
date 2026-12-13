"""
The project's own copy of the AI model: find it, start it with the app, stop it on close.

The model and the program that runs it live inside the project folder, so the folder works on
its own (no Ollama install, nothing in the user profile):

    runtime/ollama/ollama.exe        the model server (portable Ollama, unpacked by Setup.cmd)
    models/ollama/                   its model store (OLLAMA_MODELS): manifests/ + blobs/

Neither folder is in git (the weights are ~5 GB, over GitHub's limits); Setup.cmd fills them
once, by download, by copying from an Ollama already on this PC, or from an offline bundle.
See setup/README.md.

config.yaml, llm section:
    server: auto       auto     = use the project copy when it is there; else start our own server from the Ollama
                                  program and model already on the PC (nothing is copied; the server_env settings
                                  apply, which an already running Ollama would ignore); else the Ollama at url
                       bundled  = always the project copy (error if Setup.cmd has not run)
                       external = never start anything, only talk to url
    url:               an Ollama installed on the PC, e.g. http://localhost:11434
    bundled_port:      port of the project's own server (11435, so it never clashes with an installed Ollama)
    server_env:        extra settings for the project's server, e.g. OLLAMA_KV_CACHE_TYPE: q8_0

Only the standard library, so setup/setup.py can use it before the venv exists.
"""

import atexit
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the project folder
RUNTIME_DIR = ROOT / "runtime" / "ollama"
MODELS_DIR = ROOT / "models" / "ollama"
LOG_FILE = ROOT / "runtime" / "ollama-server.log"
EXE = "ollama.exe" if os.name == "nt" else "ollama"
DEFAULT_REGISTRY = "registry.ollama.ai"


class ModelServerError(RuntimeError):
    pass


# ---------------------------------------------------------------- the model store (manifests + blobs)

def manifest_path(models_dir, model):
    """Where an Ollama store keeps the manifest of a model name such as 'qwen3:8b' or 'user/name:tag'."""
    name, _, tag = model.partition(":")
    tag = tag or "latest"
    parts = name.split("/")
    if len(parts) == 1:
        parts = [DEFAULT_REGISTRY, "library", parts[0]]
    elif len(parts) == 2:
        parts = [DEFAULT_REGISTRY] + parts
    return Path(models_dir, "manifests", *parts, tag)


def blob_path(models_dir, digest):
    return Path(models_dir, "blobs", digest.replace(":", "-"))


def model_files(models_dir, model):
    """The manifest and every blob of a model, or None if the store does not hold it complete."""
    man = manifest_path(models_dir, model)
    if not man.is_file():
        return None
    try:
        data = json.loads(man.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    digests = [layer["digest"] for layer in data.get("layers", [])]
    if data.get("config", {}).get("digest"):
        digests.append(data["config"]["digest"])
    blobs = [blob_path(models_dir, d) for d in digests]
    if not all(b.is_file() for b in blobs):
        return None
    return [man] + blobs


def has_model(models_dir, model):
    return model_files(models_dir, model) is not None


def model_size(models_dir, model):
    files = model_files(models_dir, model) or []
    return sum(f.stat().st_size for f in files)


def copy_model(src_dir, dst_dir, model, progress=print):
    """Copy one model (manifest + blobs) from one Ollama store into another. Skips blobs already there."""
    files = model_files(src_dir, model)
    if files is None:
        raise ModelServerError(f"{model} is not (completely) in {src_dir}")
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    for f in files[1:] + files[:1]:           # blobs first, manifest last: a half copy is never "there"
        dst = dst_dir / f.relative_to(src_dir)
        if dst.is_file() and dst.stat().st_size == f.stat().st_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        progress(f"  copying {f.name} ({f.stat().st_size / 2**30:.2f} GB)")
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(f, tmp)
        os.replace(tmp, dst)


def installed_stores():
    """Model stores of an Ollama installed on this PC (to reuse a model already downloaded there)."""
    out = []
    if os.environ.get("OLLAMA_MODELS"):
        out.append(Path(os.environ["OLLAMA_MODELS"]))
    out.append(Path.home() / ".ollama" / "models")
    if os.name != "nt":
        out.append(Path("/usr/share/ollama/.ollama/models"))
    return [p for p in out if p.is_dir() and p.resolve() != MODELS_DIR.resolve()]


# ---------------------------------------------------------------- the server program

def gpu_memory_gb():
    """Memory of the biggest NVIDIA GPU in GB, or 0 without one."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return 0
    try:
        out = subprocess.run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20, creationflags=0x08000000 if os.name == "nt" else 0).stdout
        return max(float(x) for x in out.split()) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def pick_num_ctx(wanted, gpu_gb=None):
    """The context size: the number in the config, or for 'auto' what keeps an 8B model fast on this PC.
    On an 8 GB GPU 32k does not fit next to the model, part of it runs on the CPU and answers take several
    times longer; without a GPU a big context only costs memory. So 32k needs a GPU of 12 GB or more."""
    if str(wanted or "auto").lower() != "auto":
        return int(wanted)
    return 32768 if (gpu_memory_gb() if gpu_gb is None else gpu_gb) >= 11.5 else 16384

def find_runtime():
    """The project's portable Ollama, else one installed on the PC, else None."""
    exe = RUNTIME_DIR / EXE
    if exe.is_file():
        return exe
    found = shutil.which("ollama")
    if not found and os.name == "nt":       # the Windows installer's default place
        guess = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        found = str(guess) if guess.is_file() else None
    return Path(found) if found else None


def tie_to_this_process(proc):
    """Windows: put the server in a job that ends with this app. Ollama runs the model in a child process that
    would otherwise stay behind, holding the graphics card's memory, when the server is stopped or the app is
    closed from Task Manager. Returns the job handle (keep it), or None when Windows refuses."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("a", w.LARGE_INTEGER), ("b", w.LARGE_INTEGER), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_ulonglong * 6), ("m1", ctypes.c_size_t),
                    ("m2", ctypes.c_size_t), ("m3", ctypes.c_size_t), ("m4", ctypes.c_size_t)]
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k.CloseHandle.argtypes = [w.HANDLE]
        job = k.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000                        # kill everything in the job when its handle closes
        if job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
                and k.AssignProcessToJobObject(job, int(proc._handle)):
            return job
        if job:
            k.CloseHandle(job)
    except (OSError, AttributeError, ctypes.ArgumentError):
        pass
    return None


def close_job(job):
    if job:
        import ctypes
        from ctypes import wintypes as w
        k = ctypes.WinDLL("kernel32")
        k.CloseHandle.argtypes = [w.HANDLE]
        k.CloseHandle(job)


def answers(url, timeout=2):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/version", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def listed_models(url, timeout=5):
    with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as resp:
        return [m["name"] for m in json.loads(resp.read())["models"]]


class ModelServer:
    """Decides which Ollama the app talks to, and starts the project's own one when that is the choice."""

    def __init__(self, llm_cfg, models_dir=MODELS_DIR, runtime=None, stores=None):
        """stores: model stores of an installed Ollama to look in (default: the ones on this PC)."""
        self.cfg = llm_cfg or {}
        self.model = self.cfg.get("model", "qwen3:8b")
        self.mode = str(self.cfg.get("server", "auto")).lower()
        self.models_dir = Path(models_dir)
        self.runtime = runtime
        self.port = int(self.cfg.get("bundled_port", 11435))
        self.proc = self.job = None
        if self.mode not in ("auto", "bundled", "external"):
            raise ModelServerError(f"llm.server must be auto, bundled or external, not {self.mode!r}")
        self.bundled = self.mode == "bundled" or (self.mode == "auto" and has_model(self.models_dir, self.model))
        self.borrowed = False       # our own server, on the installed Ollama's program and model files
        if self.mode == "auto" and not self.bundled and (runtime or find_runtime()):
            store = next((p for p in (installed_stores() if stores is None else stores) if has_model(p, self.model)), None)
            if store:
                self.models_dir, self.bundled, self.borrowed = Path(store), True, True
        self.url = f"http://127.0.0.1:{self.port}" if self.bundled else self.cfg.get("url", "http://localhost:11434")

    def describe(self):
        if self.borrowed:
            return f"own server at {self.url} on the installed Ollama's model ({self.models_dir})"
        if self.bundled:
            return f"project copy ({self.models_dir}) at {self.url}"
        return f"Ollama installed on this PC at {self.url}"

    def start(self, wait=120):
        """Make sure the chosen server answers. Starts the project's own one if needed. Returns the url."""
        if not self.bundled or answers(self.url):
            return self.url        # an installed Ollama runs itself; a running project server is reused
        exe = self.runtime or find_runtime()
        if exe is None:
            raise ModelServerError("No model server found. Run Setup.cmd in the project folder "
                                   "(it puts a portable Ollama in runtime\\ollama).")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({"OLLAMA_HOST": f"127.0.0.1:{self.port}", "OLLAMA_MODELS": str(self.models_dir),
                    "OLLAMA_NOPRUNE": "1"})
        env.update({k: str(v) for k, v in (self.cfg.get("server_env") or {}).items()})
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.log = log = open(LOG_FILE, "ab")
        flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW: no console pops up
        cmd = list(exe) if isinstance(exe, (list, tuple)) else [str(exe)]     # a list: tests use a stand-in
        self.proc = subprocess.Popen(cmd + ["serve"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)
        self.job = tie_to_this_process(self.proc)
        atexit.register(self.stop)
        end = time.time() + wait
        while time.time() < end:
            if answers(self.url, timeout=1):
                return self.url
            if self.proc.poll() is not None:
                raise ModelServerError(f"The model server stopped at start (exit code {self.proc.returncode}). "
                                       f"See {LOG_FILE}")
            time.sleep(0.3)
        raise ModelServerError(f"The model server did not answer within {wait} s. See {LOG_FILE}")

    def stop(self):
        """Stop the server if this app started it (an installed Ollama is left alone)."""
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        close_job(self.job)                        # also ends the model's own process (see tie_to_this_process)
        self.proc = self.job = None
        if getattr(self, "log", None):
            self.log.close()
            self.log = None

    def problem(self):
        """A plain hint when the model is missing, else None."""
        if self.bundled and not has_model(self.models_dir, self.model):
            return f"Model {self.model} is not in {self.models_dir}. Run Setup.cmd in the project folder."
        return None


def main(argv=None):
    """python PlantChat/model_server.py [--serve]: show which model server the app would use."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app import load_config
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--serve", action="store_true", help="start it and keep it running until Ctrl+C")
    args = ap.parse_args(argv)
    srv = ModelServer(load_config()["llm"])
    print("Model:", srv.model, "|", srv.describe())
    print("Runtime:", find_runtime() or "none")
    if srv.problem():
        print("Problem:", srv.problem())
    if args.serve:
        print("Started at", srv.start(), "(Ctrl+C stops it)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            srv.stop()


if __name__ == "__main__":
    main()
