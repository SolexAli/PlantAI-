"""
Build the work package: everything PlantChat needs, for a PC where you have no admin rights.

    python setup/make_package.py --out C:/pkg                 # all files
    python setup/make_package.py --out C:/pkg --app-only      # only PlantAI-app.zip (a code update)

It writes the files of one GitHub Release (each under GitHub's 2 GB limit per file):

    PlantAI-app.zip             the code, a complete Python with every package, the demo data
    ollama-windows-amd64.zip    the official Ollama release zip, as published (checked against its sha256)
    PlantAI-model.001 ...       the model weights, cut into parts
    UNPACK.cmd                  run on the target PC: puts it all together, checks it, no admin rights
    READ-ME-FIRST.txt

.github/workflows/package.yml runs this on GitHub and attaches the files to a release, so nothing
has to be uploaded from home. The Python is the official python.org build from NuGet (a plain zip,
no installer); the packages are installed into it here, so the target PC needs no pip.
Run it on Windows (the packages must be the Windows builds). Standard library only.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION = "3.15.2"                # the version the tests run on
OLLAMA_VERSION = re.search(r'OLLAMA_VERSION = "([^"]+)"', (ROOT / "setup" / "setup.py").read_text(encoding="utf-8")).group(1)
MODEL = "qwen3:8b"                       # llm.model in PlantChat/config.yaml
REGISTRY = "https://registry.ollama.ai/v2/library"
NUGET = "https://api.nuget.org/v3-flatcontainer/python/{0}/python.{0}.nupkg"
OLLAMA = "https://github.com/ollama/ollama/releases/download/{}/{}"
REQUIREMENTS = ["PlantData/requirements.txt", "PlantChat/requirements.txt", "PlantData/requirements-work.txt"]
PART = 1900 << 20                        # GitHub: under 2 GiB per release file
SKIP_IN_PYTHON = {"test", "idlelib", "tkinter", "ensurepip", "turtledemo"}


def say(msg):
    print(msg, flush=True)


def fetch(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120)


def chunks(resp, size=8 << 20):
    while True:
        block = resp.read(size)
        if not block:
            return
        yield block


# ---------------------------------------------------------------- the app zip

def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [f for f in out.decode("utf-8").split("\0") if f and (ROOT / f).is_file()]


def make_python(dest, version):
    """The official Python from NuGet, with every requirement installed into it."""
    say(f"Python {version} from nuget.org")
    with fetch(NUGET.format(version)) as resp, zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
        for i in zf.infolist():
            if i.filename.startswith("tools/") and not i.is_dir():
                target = dest / i.filename[len("tools/"):]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(i))
    exe = dest / "python.exe"
    if subprocess.run([str(exe), "-m", "pip", "--version"], capture_output=True).returncode:
        subprocess.check_call([str(exe), "-m", "ensurepip", "--upgrade"])
    say("installing the packages into it")
    cmd = [str(exe), "-m", "pip", "install", "--disable-pip-version-check", "-q", "--no-warn-script-location"]
    subprocess.check_call(cmd + sum((["-r", str(ROOT / r)] for r in REQUIREMENTS), []))
    subprocess.check_call([str(exe), "-c", "import numpy, pandas, pyarrow.parquet, matplotlib.pyplot, yaml, webview, fpdf, "
                                           "clr_loader, tzlocal"])
    return exe


def demo_data(exe):
    data = ROOT / "PlantData" / "data"
    if not (data / "events.csv").is_file():
        say("making the demo data (4 years of 1-minute values)")
        subprocess.check_call([str(exe), "demo/simulate.py"], cwd=ROOT / "PlantData")
    return [f for f in data.rglob("*") if f.is_file()]


def write_app_zip(out, python_dir, data, manifest):
    path = out / "PlantAI-app.zip"
    n = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        def add(src, rel):
            nonlocal n
            stored = src.suffix in (".parquet", ".png", ".whl", ".zip")
            zf.write(src, "PlantAI/" + rel, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
            n += 1
        for f in tracked_files():
            if not f.startswith(".github/"):
                add(ROOT / f, f)
        for f in data:
            add(f, f.relative_to(ROOT).as_posix())
        for f in python_dir.rglob("*"):
            rel = f.relative_to(python_dir)
            if f.is_file() and _wanted(rel):
                add(f, "runtime/python/" + rel.as_posix())
        for name, body in manifest.items():          # the model's small files; UNPACK.cmd adds the weights
            zf.writestr("PlantAI/models/ollama/" + name, body)
        zf.writestr("PlantAI/Start PlantChat.cmd", "@echo off\r\ncall \"%~dp0PlantChat\\PlantChat.cmd\" %*\r\n")
        zf.writestr("PlantAI/Start PlantChat in the browser.cmd",
                    "@echo off\r\nrem The same app in your web browser. Close this window to stop it.\r\n"
                    "\"%~dp0runtime\\python\\python.exe\" \"%~dp0PlantChat\\app.py\" --browser\r\npause\r\n")
    say(f"  {path.name}: {n} files, {path.stat().st_size / 2**20:.0f} MB")


def _wanted(rel):
    """Leaves out caches, pip and the standard library's own tests and tkinter. The packages' test folders stay:
    some are imported at run time (numpy's, for one)."""
    if "__pycache__" in rel.parts:
        return False
    if "site-packages" in rel.parts:
        return not rel.parts[rel.parts.index("site-packages") + 1].startswith("pip")
    return not SKIP_IN_PYTHON & set(rel.parts[:-1])


# ---------------------------------------------------------------- the model server and the model

def ollama_zip(out, version):
    name = "ollama-windows-amd64.zip"
    with fetch(OLLAMA.format(version, "sha256sum.txt")) as resp:
        want = next(line.split()[0] for line in resp.read().decode().splitlines() if line.strip().endswith(name))
    say(f"Ollama {version}")
    sha = hashlib.sha256()
    with fetch(OLLAMA.format(version, name)) as resp, open(out / name, "wb") as f:
        for block in chunks(resp):
            sha.update(block)
            f.write(block)
    if sha.hexdigest() != want:
        raise SystemExit(f"{name}: sha256 is {sha.hexdigest()}, the release says {want}")
    if (out / name).stat().st_size >= 2 << 30:
        raise SystemExit(f"{name} is over GitHub's 2 GB limit per release file")
    say(f"  {name}: {(out / name).stat().st_size / 2**20:.0f} MB, sha256 matches")


def model_manifest(model):
    """{path in the store: bytes} of the model's small files, and the digest and size of the weights."""
    name, tag = model.split(":")
    with fetch(f"{REGISTRY}/{name}/manifests/{tag}") as resp:
        raw = resp.read()
    man = json.loads(raw)
    files = {f"manifests/registry.ollama.ai/library/{name}/{tag}": raw}
    big = max(man["layers"], key=lambda x: x["size"])
    for layer in man["layers"] + [man["config"]]:
        if layer["digest"] == big["digest"]:
            continue
        with fetch(f"{REGISTRY}/{name}/blobs/{layer['digest']}") as resp:
            body = resp.read()
        if "sha256:" + hashlib.sha256(body).hexdigest() != layer["digest"]:
            raise SystemExit(f"{layer['digest']} arrived damaged")
        files["blobs/" + layer["digest"].replace(":", "-")] = body
    return files, big["digest"].split(":")[1], big["size"]


def part_names(size):
    return [f"PlantAI-model.{i + 1:03d}" for i in range((size + PART - 1) // PART)]


def model_parts(out, model, sha, size):
    """Download the weights straight into parts (no full copy on disk), and check the whole."""
    name = model.split(":")[0]
    say(f"{model}: {size / 2**30:.2f} GB")
    total, done, tries = hashlib.sha256(), 0, 0
    names = part_names(size)
    f, left = None, 0
    while done < size:
        try:
            with fetch(f"{REGISTRY}/{name}/blobs/sha256:{sha}", {"Range": f"bytes={done}-"}) as resp:
                if done and resp.status != 206:
                    raise SystemExit("the registry does not resume downloads")
                for block in chunks(resp):
                    total.update(block)
                    done += len(block)
                    while block:
                        if not left:
                            if f:
                                f.close()
                            f, left = open(out / names[(done - len(block)) // PART], "wb"), PART
                        f.write(block[:left])
                        block, left = block[left:], left - len(block[:left])
        except OSError as exc:
            tries += 1
            if tries > 20:
                raise
            say(f"  connection lost at {done / 2**30:.2f} GB ({exc}); going on")
            time.sleep(5)
    f.close()
    if total.hexdigest() != sha:
        raise SystemExit("the weights arrived damaged")
    say(f"  {len(names)} parts, sha256 matches")


def write_unpack(out, sha, size):
    names = part_names(size)
    text = (ROOT / "setup" / "UNPACK.cmd").read_text(encoding="utf-8")
    for key, value in {"@SHA@": sha, "@PARTS@": " ".join(names), "@JOIN@": "+".join(names),
                       "@PARTBYTES@": str(PART)}.items():
        text = text.replace(key, value)
    (out / "UNPACK.cmd").write_bytes("\r\n".join(text.splitlines()).encode("ascii") + b"\r\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for the files")
    ap.add_argument("--python", default=PYTHON_VERSION)
    ap.add_argument("--app-only", action="store_true", help="leave out the model server and the weights")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest, sha, size = model_manifest(MODEL)
    work = out / "_python"
    shutil.rmtree(work, ignore_errors=True)
    exe = make_python(work, args.python)
    write_app_zip(out, work, demo_data(exe), manifest)
    shutil.rmtree(work, ignore_errors=True)
    if not args.app_only:
        ollama_zip(out, OLLAMA_VERSION)
        model_parts(out, MODEL, sha, size)
    write_unpack(out, sha, size)
    shutil.copy2(ROOT / "setup" / "READ-ME-FIRST.txt", out / "READ-ME-FIRST.txt")
    for f in sorted(out.iterdir()):
        say(f"{f.stat().st_size:>14,}  {f.name}")


if __name__ == "__main__":
    main()
