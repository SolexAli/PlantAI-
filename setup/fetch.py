"""
Download everything PlantChat needs into the project folder, so the folder runs on its own:

    runtime/llama/          llama.cpp's llama-server, CPU build (any x64 PC, ~30 MB)
    runtime/llama-cuda/     the same with NVIDIA CUDA 12.4 (only with --cuda, ~780 MB)
    models/<file>.gguf      the model weights: OpenAI gpt-oss-20b, MXFP4 (12.1 GB)
    runtime/python/         the official python.org Python with every package installed (--python)

    python setup/fetch.py                     the server (CPU) and the model
    python setup/fetch.py --python            also a portable Python, for a PC without one (the work package)
    python setup/fetch.py --cuda              also the CUDA server, for a PC with an NVIDIA card
    python setup/fetch.py --only model        just one part: llama, cuda, model or python

Every file is pinned and checked against its sha256. A stopped download goes on where it stopped
when this runs again. Standard library only, and it imports nothing from the project, so a copy
of this file can run from anywhere inside the project folder (the 11 PM scheduled download runs
a copy in runtime/, so switching git branches cannot break it).
"""

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # setup/.. or runtime/..: the project folder

LLAMA_BUILD = "b13298"                                  # llama.cpp release, 14 Dec 2026
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{}/{}"
LLAMA = {
    "llama": [(f"llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip",
               "59fa70736edc9b6372ee84418c488d1c9b1251c290b017731d47039472afd8eb")],
    "cuda": [(f"llama-{LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip",
              "05433e4bc868041628ec751407c876ced20b61a9a991effc239906d080e7fb32"),
             ("cudart-llama-bin-win-cuda-12.4-x64.zip",
              "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6")],
}
MODEL = {
    "file": "gpt-oss-20b-MXFP4.gguf",
    "url": "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
    "sha256": "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    "size": 12109566624,
}
PYTHON_VERSION = "3.15.2"                               # the version the tests run on
NUGET = "https://api.nuget.org/v3-flatcontainer/python/{0}/python.{0}.nupkg"
REQUIREMENTS = ["PlantData/requirements.txt", "PlantChat/requirements.txt", "PlantData/requirements-work.txt"]


def run(cmd, check=True):
    """A child process whose output goes to our log (also under pythonw, which has no console)."""
    out = subprocess.run(cmd, stdout=sys.stdout, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=0x08000000 if os.name == "nt" else 0)
    if check and out.returncode:
        raise SystemExit(f"  failed ({out.returncode}): {' '.join(map(str, cmd[:6]))} ...")
    return out.returncode


def say(msg=""):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def sha256_of(path, h=None):
    h = h or hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h


def download(url, dest, sha256, size=None, tries=40):
    """url -> dest, resuming a .partial left by an earlier run. Checks the sha256; returns dest."""
    dest = Path(dest)
    if dest.is_file() and (dest.stat().st_size == size if size else sha256_of(dest).hexdigest() == sha256):
        say(f"  already there: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".partial")
    h = hashlib.sha256()
    done = 0
    if part.is_file():
        done = part.stat().st_size
        say(f"  going on from {done / 2**30:.2f} GB (checking what is there first)")
        sha256_of(part, h)
    failures, last = 0, 0
    while size is None or done < size:
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={done}-", "User-Agent": "PlantAI-fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                if done and resp.status != 206:           # the server sent the whole file again
                    h, done = hashlib.sha256(), 0
                    part.unlink()
                total = size or done + int(resp.headers.get("Content-Length") or 0)
                with open(part, "ab") as out:
                    for block in iter(lambda: resp.read(8 << 20), b""):
                        out.write(block)
                        h.update(block)
                        done += len(block)
                        if time.time() - last > 30:
                            last = time.time()
                            say(f"    {dest.name}: {done / 2**30:.2f} of {total / 2**30:.2f} GB")
            if size is None:
                break
        except OSError as exc:
            failures += 1
            if failures > tries:
                raise SystemExit(f"  {dest.name}: gave up after {tries} failed tries ({exc}). Run this again later: "
                                 "it goes on where it stopped.")
            wait = min(300, 10 * failures)
            say(f"  connection problem at {done / 2**30:.2f} GB ({exc}); trying again in {wait} s")
            time.sleep(wait)
    if h.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(f"  {dest.name} arrived damaged (sha256 {h.hexdigest()}, expected {sha256}). "
                         "It was deleted; run this again.")
    os.replace(part, dest)
    say(f"  {dest.name}: {dest.stat().st_size / 2**30:.2f} GB, sha256 matches")
    return dest


def fetch_llama(kind):
    """kind 'llama' (CPU) or 'cuda': unpack the pinned llama.cpp release into runtime/<folder>."""
    target = ROOT / "runtime" / ("llama" if kind == "llama" else "llama-cuda")
    stamp = target / "BUILD.txt"
    if (target / "llama-server.exe").is_file() and stamp.is_file() and stamp.read_text().strip() == LLAMA_BUILD:
        say(f"  already there: {target} ({LLAMA_BUILD})")
        return
    cache = ROOT / "runtime" / "downloads"
    tmp = target.with_name(target.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, sha in LLAMA[kind]:
        zpath = download(LLAMA_URL.format(LLAMA_BUILD, name), cache / name, sha)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(tmp)
    (tmp / "BUILD.txt").write_text(LLAMA_BUILD + "\n")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    for name, _ in LLAMA[kind]:
        (cache / name).unlink(missing_ok=True)
    say(f"  ready: {target / 'llama-server.exe'}")


def fetch_model():
    download(MODEL["url"], ROOT / "models" / MODEL["file"], MODEL["sha256"], MODEL["size"])


def fetch_python(version=PYTHON_VERSION):
    """The official Python (python.org's build, published on NuGet as a plain zip) with every package."""
    dest = ROOT / "runtime" / "python"
    exe = dest / "python.exe"
    if not exe.is_file():
        say(f"  Python {version} from nuget.org")
        with urllib.request.urlopen(NUGET.format(version), timeout=300) as resp:
            data = resp.read()
        tmp = dest.with_name("python.partial")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for i in zf.infolist():
                if i.filename.startswith("tools/") and not i.is_dir():
                    target = tmp / i.filename[len("tools/"):]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(i))
        os.replace(tmp, dest)
    if run([str(exe), "-m", "pip", "--version"], check=False):
        run([str(exe), "-m", "ensurepip", "--upgrade"])
    say("  installing the packages into it")
    cmd = [str(exe), "-m", "pip", "install", "--disable-pip-version-check", "-q", "--no-warn-script-location"]
    run(cmd + sum((["-r", str(ROOT / r)] for r in REQUIREMENTS), []))
    run([str(exe), "-c", "import numpy, pandas, pyarrow.parquet, matplotlib.pyplot, yaml, webview, "
                                           "fpdf, clr_loader, tzlocal"])
    say(f"  ready: {exe}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", action="store_true", help="also a portable Python with the packages (runtime/python)")
    ap.add_argument("--cuda", action="store_true", help="also llama-server with NVIDIA CUDA (runtime/llama-cuda)")
    ap.add_argument("--only", choices=["llama", "cuda", "model", "python"], help="fetch just this part")
    ap.add_argument("--log", help="append everything to this file (for the scheduled download)")
    args = ap.parse_args(argv)
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log, "a", encoding="utf-8", buffering=1)
    parts = [args.only] if args.only else ["llama"] + (["cuda"] if args.cuda else []) + ["model"] + \
        (["python"] if args.python else [])
    say(f"PlantAI downloads into {ROOT}: {', '.join(parts)}")
    t = time.time()
    for p in parts:
        say(f"[{p}]")
        if p in LLAMA:
            fetch_llama(p)
        elif p == "model":
            fetch_model()
        else:
            fetch_python()
    say(f"All done in {(time.time() - t) / 60:.0f} min.")
    if args.log:
        (ROOT / "runtime" / "FETCH-DONE.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")


if __name__ == "__main__":
    main()
