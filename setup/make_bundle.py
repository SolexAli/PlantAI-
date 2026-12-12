"""
Build an offline bundle: one zip with everything PlantChat needs, for a PC whose network
blocks the downloads (carry it on a USB stick, or upload the parts as GitHub Release assets).

    python setup/make_bundle.py                       # dist/PlantAI-offline-<date>.zip (+ split parts)
    python setup/make_bundle.py --python 3.12         # wheels for the Python version on the target PC
    python setup/make_bundle.py --with-mock-data      # also the demo's generated data (PlantData/data)

The zip holds the code (the files git tracks, as they are in this folder now), the portable
model server (runtime/ollama), the model weights (models/ollama, only the configured model),
and the Python packages as wheels (wheels/). On the target PC: unzip, double-click Setup.cmd.
It installs from the zip's contents and downloads nothing.

Run setup/setup.py here first, so runtime/ and models/ are filled. Run this with the
project's .venv Python on Windows (wheels are built for the platform it runs on).

Big zips are split into parts (default 1900 MB): FAT32 sticks take at most 4 GB per file and
GitHub Release assets at most 2 GB. JOIN.cmd next to the parts puts them back together.
"""

import argparse
import datetime
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "PlantChat"))
sys.path.insert(0, str(ROOT / "setup"))
import model_server as ms  # noqa: E402
from setup import REQUIREMENTS, load_llm_config  # noqa: E402

TOP = "PlantAI"                                     # the folder the zip unpacks into
NEVER = {".git", ".venv", "runtime", "models", "wheels", "dist", "__pycache__"}

README = """PlantAI offline bundle ({date})

1. Unzip this anywhere (for example Documents\\PlantAI). If it came in parts, run JOIN.cmd first.
2. Install Python {py} if the PC has none (python.org; tick "Add python.exe to PATH").
3. Double-click Setup.cmd in the PlantAI folder. It sets up the Python packages, the model
   server and the model from this bundle, without downloading anything.
4. Start PlantChat with PlantChat\\PlantChat.cmd.

Model: {model} ({size}). Model server: Ollama, portable, in runtime\\ollama.
"""


def tracked_files():
    """The code: files git tracks (with their current content), else every file outside the big folders."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
        files = [ROOT / f for f in out.decode("utf-8").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in ROOT.rglob("*") if p.is_file()]
    return [f for f in files if f.is_file() and not NEVER & set(f.relative_to(ROOT).parts)]


def build_wheels(dest, python_version):
    """Wheels for the requirements, for Windows x64 and the given Python version."""
    reqs = sum((["-r", str(r)] for r in REQUIREMENTS), [])
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "-q"]
    if python_version == "%d.%d" % sys.version_info[:2] and os.name == "nt":
        print(f"  building wheels for this Python ({python_version})")
        subprocess.check_call(pip + ["wheel", "-w", str(dest)] + reqs)
        return
    # another Python version: download binary wheels for it; packages that only ship source
    # (pure Python, e.g. proxy_tools) are built into wheels first so pip can use them
    print(f"  downloading wheels for Python {python_version}, Windows x64")
    if os.name != "nt":
        print("  WARNING: not on Windows, so Windows-only dependencies (pywebview's pythonnet) are missed;"
              " build the bundle on a Windows PC")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.check_call(pip + ["download", "-d", tmp] + reqs)
        for sdist in Path(tmp).glob("*.tar.gz"):
            subprocess.check_call(pip + ["wheel", "--no-deps", "-w", str(dest), str(sdist)])
    subprocess.check_call(pip + ["download", "--only-binary=:all:", "--platform", "win_amd64",
                                 "--python-version", python_version, "--find-links", str(dest),
                                 "-d", str(dest)] + reqs)


def split(path, part_mb):
    """Cut a file into .001, .002... parts and write JOIN.cmd next to them. Returns the parts."""
    size = part_mb << 20
    if path.stat().st_size <= size:
        return [path]
    parts = []
    with open(path, "rb") as src:
        while True:
            part = path.with_name(f"{path.name}.{len(parts) + 1:03d}")
            with open(part, "wb") as out:
                left = size
                while left:
                    chunk = src.read(min(left, 16 << 20))
                    if not chunk:
                        break
                    out.write(chunk)
                    left -= len(chunk)
            if part.stat().st_size == 0:
                part.unlink()
                break
            parts.append(part)
    names = "+".join(p.name for p in parts)
    (path.parent / "JOIN.cmd").write_text(
        "@echo off\r\nrem Puts the parts back into one zip, then unzip it.\r\ncd /d \"%~dp0\"\r\n"
        f"copy /b {names} {path.name}\r\npause\r\n", encoding="utf-8")
    path.unlink()
    return parts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist"), help="folder for the bundle (default dist/)")
    ap.add_argument("--python", default="%d.%d" % sys.version_info[:2],
                    help="Python version on the target PC (default: this one)")
    ap.add_argument("--split-mb", type=int, default=1900, help="part size in MB, 0 = one file")
    ap.add_argument("--with-mock-data", action="store_true", help="include PlantData/data (the demo's data)")
    ap.add_argument("--gpu-libs", action="store_true", help="keep the NVIDIA libraries (target PC has a GPU)")
    ap.add_argument("--no-wheels", action="store_true", help="leave out the Python packages")
    args = ap.parse_args(argv)

    model = load_llm_config().get("model", "qwen3:8b")
    model_files = ms.model_files(ms.MODELS_DIR, model)
    runtime = ms.RUNTIME_DIR / ms.EXE
    if model_files is None or not runtime.exists():
        raise SystemExit(f"Run Setup.cmd first: the bundle takes the model server from {ms.RUNTIME_DIR}\n"
                         f"and {model} from {ms.MODELS_DIR}.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.date.today().isoformat()
    zpath = out_dir / f"PlantAI-offline-{date}.zip"
    entries = [(f, f.relative_to(ROOT)) for f in tracked_files()]
    for f in ms.RUNTIME_DIR.rglob("*"):
        rel = f.relative_to(ROOT)
        if f.is_file() and (args.gpu_libs or not any(p.startswith(("cuda_v", "rocm")) for p in rel.parts)):
            entries.append((f, rel))
    entries += [(f, f.relative_to(ROOT)) for f in model_files]
    if args.with_mock_data:
        data = ROOT / "PlantData" / "data"
        entries += [(f, f.relative_to(ROOT)) for f in data.rglob("*") if f.is_file()]

    with tempfile.TemporaryDirectory() as tmp:
        wheels = []
        if not args.no_wheels:
            build_wheels(Path(tmp), args.python)
            wheels = [(w, Path("wheels") / w.name) for w in Path(tmp).glob("*.whl")]
        total = sum(f.stat().st_size for f, _ in entries + wheels)
        print(f"Writing {zpath} ({len(entries) + len(wheels)} files, {total / 2**30:.2f} GB)")
        with zipfile.ZipFile(zpath, "w", allowZip64=True) as zf:
            zf.writestr(f"{TOP}/OFFLINE_BUNDLE.txt", README.format(
                date=date, py=args.python, model=model, size=f"{ms.model_size(ms.MODELS_DIR, model) / 2**30:.1f} GB"))
            for f, rel in entries + wheels:
                big = f.stat().st_size > (32 << 20) or f.suffix in (".whl", ".zip", ".parquet")
                zf.write(f, f"{TOP}/{rel.as_posix()}",
                         compress_type=zipfile.ZIP_STORED if big else zipfile.ZIP_DEFLATED)
    parts = split(zpath, args.split_mb) if args.split_mb else [zpath]
    for p in parts:
        print(f"  {p}  ({p.stat().st_size / 2**30:.2f} GB)")
    if len(parts) > 1:
        print(f"  {out_dir / 'JOIN.cmd'}  (run on the target PC to rebuild the zip)")


if __name__ == "__main__":
    main()
