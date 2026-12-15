"""
The project's own copy of the AI model: find it, start it with the app, stop it on close.

The model and the program that runs it live inside the project folder, so the folder works on
its own (nothing installed, nothing in the user profile, no admin rights):

    runtime/llama/llama-server.exe        llama.cpp's server, CPU build (runs on any x64 PC)
    runtime/llama-cuda/llama-server.exe   the same with NVIDIA CUDA (optional; used when the PC has an NVIDIA card)
    models/gpt-oss-20b-MXFP4.gguf         the weights (OpenAI gpt-oss-20b, 12.1 GB)

Neither folder is in git (the weights are over GitHub's limits); setup/fetch.py (Setup.cmd) fills them.

config.yaml, llm section:
    model:          the name the app shows and sends (any text; llama-server serves one model)
    model_file:     the .gguf in models/ (or a full path)
    server:         auto     = start the project's llama-server when runtime/ and the model file are there, else url
                    bundled  = always the project's own (error if they are missing)
                    external = never start anything, only talk to url (any OpenAI-compatible server)
    url:            the external server, e.g. http://localhost:8080
    bundled_port:   port of the project's own server (11435)
    gpu:            auto = the CUDA build when it is there and the PC has an NVIDIA card; cpu; cuda
    server_args:    extra llama-server options, e.g. ["--threads", "8"]

Only the standard library, so setup/ can use it before any packages are installed.
"""

import atexit
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the project folder
RUNTIME_DIR = ROOT / "runtime" / "llama"
CUDA_DIR = ROOT / "runtime" / "llama-cuda"
MODELS_DIR = ROOT / "models"
LOG_FILE = ROOT / "runtime" / "llama-server.log"
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
DEFAULT_MODEL_FILE = "gpt-oss-20b-MXFP4.gguf"


class ModelServerError(RuntimeError):
    pass


# ---------------------------------------------------------------- this PC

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
    """The context size: the number in the config, or for 'auto' 16384, and 32768 on a GPU of 12 GB or more.
    Without a GPU a bigger context mostly means longer prompts, which the processor reads slowly."""
    if str(wanted or "auto").lower() != "auto":
        return int(wanted)
    return 32768 if (gpu_memory_gb() if gpu_gb is None else gpu_gb) >= 11.5 else 16384


def model_path(cfg, models_dir=MODELS_DIR):
    name = (cfg or {}).get("model_file") or DEFAULT_MODEL_FILE
    p = Path(name)
    return p if p.is_absolute() else Path(models_dir) / p


def find_runtime(gpu="auto", gpu_gb=None):
    """llama-server: the CUDA build when wanted and usable, else the CPU build, else one on PATH, else None."""
    gpu = str(gpu or "auto").lower()
    cuda = CUDA_DIR / EXE
    if cuda.is_file() and (gpu == "cuda" or (gpu == "auto" and (gpu_memory_gb() if gpu_gb is None else gpu_gb) > 0)):
        return cuda
    cpu = RUNTIME_DIR / EXE
    if cpu.is_file():
        return cpu
    found = shutil.which("llama-server")
    return Path(found) if found else None


# ---------------------------------------------------------------- tie the server's life to the app's

def tie_to_this_process(proc):
    """Windows: put the server in a job that ends with this app, so it never stays behind holding the model's
    memory when the app is closed from Task Manager. Returns the job handle (keep it), or None."""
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


# ---------------------------------------------------------------- talking to it

def health(url, timeout=2):
    """'ready' (model loaded), 'loading', or None when nothing answers."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as resp:
            return "ready" if resp.status == 200 else "loading"
    except urllib.error.HTTPError as exc:
        exc.close()
        return "loading" if exc.code == 503 else None
    except Exception:
        return None


def answers(url, timeout=2):
    return health(url, timeout) is not None


def wait_ready(url, wait=600):
    """Wait until the server has loaded the model. Raises ModelServerError when it does not."""
    end = time.time() + wait
    while time.time() < end:
        state = health(url, timeout=5)
        if state == "ready":
            return
        if state is None and time.time() > end - wait + 30:
            raise ModelServerError(f"The model server at {url} stopped answering while loading the model. See {LOG_FILE}")
        time.sleep(0.5)
    raise ModelServerError(f"The model server did not finish loading the model within {wait} s. See {LOG_FILE}")


class ModelServer:
    """Decides which server the app talks to, and starts the project's own llama-server when that is the choice."""

    def __init__(self, llm_cfg, models_dir=MODELS_DIR, runtime=None):
        self.cfg = llm_cfg or {}
        self.model = self.cfg.get("model", "gpt-oss-20b")
        self.mode = str(self.cfg.get("server", "auto")).lower()
        self.model_file = model_path(self.cfg, models_dir)
        self.runtime = runtime
        self.port = int(self.cfg.get("bundled_port", 11435))
        self.proc = self.job = self.log = None
        if self.mode not in ("auto", "bundled", "external"):
            raise ModelServerError(f"llm.server must be auto, bundled or external, not {self.mode!r}")
        have = self.model_file.is_file() and (runtime or find_runtime(self.cfg.get("gpu", "auto")))
        self.bundled = self.mode == "bundled" or (self.mode == "auto" and bool(have))
        self.url = f"http://127.0.0.1:{self.port}" if self.bundled else self.cfg.get("url", "http://localhost:8080")

    def describe(self):
        if self.bundled:
            return f"project copy ({self.model_file.name}) at {self.url}"
        return f"external server at {self.url}"

    def command(self, exe):
        cmd = list(exe) if isinstance(exe, (list, tuple)) else [str(exe)]       # a list: tests use a stand-in
        cmd += ["--model", str(self.model_file), "--alias", self.model,
                "--host", "127.0.0.1", "--port", str(self.port),
                "--ctx-size", str(pick_num_ctx(self.cfg.get("num_ctx", "auto"))),
                "--parallel", "1",          # one chat at a time: the whole context is for it
                "--jinja"]                  # the model's own chat template: tool calls and reasoning
        return cmd + [str(a) for a in (self.cfg.get("server_args") or [])]

    def start(self, wait=120):
        """Make sure the chosen server answers (it may still be loading the model). Returns the url."""
        if not self.bundled or answers(self.url):
            return self.url          # an external server runs itself; a running project server is reused
        exe = self.runtime or find_runtime(self.cfg.get("gpu", "auto"))
        if exe is None:
            raise ModelServerError("No model server found. Run Setup.cmd in the project folder "
                                   "(it puts llama-server in runtime\\llama).")
        if not self.model_file.is_file():
            raise ModelServerError(self.problem())
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(LOG_FILE, "ab")
        flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW: no console pops up
        self.proc = subprocess.Popen(self.command(exe), stdout=self.log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)
        self.job = tie_to_this_process(self.proc)
        atexit.register(self.stop)
        end = time.time() + wait
        while time.time() < end:
            if answers(self.url, timeout=1):
                return self.url
            if self.proc.poll() is not None:
                raise ModelServerError(self._stopped_message())
            time.sleep(0.3)
        raise ModelServerError(f"The model server did not answer within {wait} s. See {LOG_FILE}")

    def _stopped_message(self):
        code = self.proc.returncode
        text = f"The model server stopped at start (exit code {code}). See {LOG_FILE}"
        if os.name == "nt" and code is not None and (code & 0xFFFFFFFF) in (0xC0E90002, 0xC0000428, 0x800711C7):
            text += (". Windows blocked it: llama.cpp's files are not signed, and Smart App Control or a company "
                     "policy (WDAC, AppLocker) only lets signed programs run.")
        return text

    def stop(self):
        """Stop the server if this app started it (an external server is left alone)."""
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        close_job(self.job)
        self.proc = self.job = None
        if self.log:
            self.log.close()
            self.log = None

    def problem(self):
        """A plain hint when something is missing, else None."""
        if not self.bundled:
            return None
        if not self.model_file.is_file():
            return f"The model file {self.model_file.name} is not in {self.model_file.parent}. Run Setup.cmd in the project folder."
        if not (self.runtime or find_runtime(self.cfg.get("gpu", "auto"))):
            return f"llama-server is not in {RUNTIME_DIR}. Run Setup.cmd in the project folder."
        return None


def main(argv=None):
    """python PlantChat/model_server.py [--serve]: show which model server the app would use."""
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app import load_config
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--serve", action="store_true", help="start it and keep it running until Ctrl+C")
    args = ap.parse_args(argv)
    cfg = load_config()["llm"]
    srv = ModelServer(cfg)
    print("Model:", srv.model, "|", srv.describe())
    print("Runtime:", find_runtime(cfg.get("gpu", "auto")) or "none")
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
