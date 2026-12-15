"""
Put the whole project folder, with the model, into one zip to carry to another PC (Google Drive,
USB disk). On the other PC: unzip, double-click "Check PlantAI.cmd", then "Start PlantChat.cmd".
Nothing to install there: no Python, no admin rights, no internet.

    .venv\\Scripts\\python.exe setup\\make_zip.py                 dist\\PlantAI-work-<date>.zip
    .venv\\Scripts\\python.exe setup\\make_zip.py --out D:\\       somewhere else (e.g. a USB disk)

First fill the folder (the 11 PM scheduled download does this):  python setup/fetch.py --python

The zip holds, under one PlantAI\\ folder:
    the code (the files git tracks, as they are in this folder now)
    runtime\\llama\\           llama-server, CPU build
    runtime\\python\\          a complete Python with every package (also the PI ones)
    models\\<model>.gguf       the weights (12.1 GB, stored as is: they do not compress)
    PlantData\\data\\          the demo data, when it is there
    Start PlantChat.cmd, Start PlantChat in the browser.cmd, Check PlantAI.cmd

Left out: .venv (made for this PC's Python), runtime\\llama-cuda (the work PC has no NVIDIA card;
--cuda keeps it), logs and half downloads, and your own local files (config.local.yaml, circuits,
reports; --with-local keeps the circuits and config.local.yaml).
ZIP64, so files over 4 GB are fine; Windows' own "Extract all" and tar -xf both open it.
Standard library only.
"""

import argparse
import datetime
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "PlantAI"
STORED = {".gguf", ".parquet", ".whl", ".zip", ".png", ".jpg", ".pdf"}
LAUNCHERS = {
    "Start PlantChat.cmd": '@echo off\r\ncall "%~dp0PlantChat\\PlantChat.cmd" %*\r\n',
    "Start PlantChat in the browser.cmd": (
        "@echo off\r\nrem The same app in your web browser. Close this window to stop it.\r\n"
        '"%~dp0runtime\\python\\python.exe" "%~dp0PlantChat\\app.py" --browser\r\npause\r\n'),
    "Check PlantAI.cmd": (
        "@echo off\r\nrem Starts the model once, asks it one question and says how fast it is. Changes nothing.\r\n"
        '"%~dp0runtime\\python\\python.exe" "%~dp0setup\\check_package.py"\r\npause\r\n'),
}
LOCAL = ["PlantChat/config.local.yaml", "PlantData/config.local.yaml", "PlantChat/library.local.yaml"]
LOCAL_DIRS = ["PlantData/local", "PlantData/circuits"]


def tracked_files(root=ROOT):
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [f for f in out.decode("utf-8").split("\0") if f]


def _tree(root, rel):
    base = Path(root) / rel
    if not base.is_dir():
        return []
    return [p for p in sorted(base.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith((".partial", ".log", ".pyc"))]


def collect(root, tracked, model_file, cuda=False, local=False):
    """[(file, name in the zip)] for the project at root."""
    root = Path(root)
    files = [root / f for f in tracked if not f.startswith(".github/") and (root / f).is_file()]
    for rel in ["runtime/llama", "runtime/python", "PlantData/data"] + (["runtime/llama-cuda"] if cuda else []):
        files += _tree(root, rel)
    model = root / "models" / model_file
    if model.is_file():
        files.append(model)
    if local:
        files += [root / f for f in LOCAL if (root / f).is_file()]
        for d in LOCAL_DIRS:
            files += _tree(root, d)
    seen, out = set(), []
    for f in files:
        rel = f.relative_to(root).as_posix()
        if rel not in seen:
            seen.add(rel)
            out.append((f, f"{TOP}/{rel}"))
    return out


def write(files, path, progress=lambda msg: None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as zf:
        for f, name in files:
            big = f.stat().st_size > (64 << 20) or f.suffix.lower() in STORED
            if f.stat().st_size > (1 << 30):
                progress(f"  adding {name} ({f.stat().st_size / 2**30:.1f} GB, a few minutes)")
            zf.write(f, name, compress_type=zipfile.ZIP_STORED if big else zipfile.ZIP_DEFLATED)
        for name, body in LAUNCHERS.items():
            zf.writestr(f"{TOP}/{name}", body)
    tmp.replace(path)
    return path


def main(argv=None):
    sys.path.insert(0, str(ROOT / "PlantChat"))
    import model_server as ms
    from fetch import MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist"), help="folder for the zip (default dist\\)")
    ap.add_argument("--model-file", default=MODEL["file"], help="the .gguf in models\\ to take")
    ap.add_argument("--cuda", action="store_true", help="also runtime\\llama-cuda (for a PC with an NVIDIA card)")
    ap.add_argument("--with-local", action="store_true", help="also config.local.yaml and your circuits")
    args = ap.parse_args(argv)

    lacking = [p for p in (ROOT / "models" / args.model_file, ms.RUNTIME_DIR / ms.EXE, ROOT / "runtime" / "python" / "python.exe")
               if not p.is_file()]
    if lacking:
        raise SystemExit("Not there yet:\n  " + "\n  ".join(map(str, lacking)) +
                         "\nRun  python setup\\fetch.py --python  first (the scheduled download does this).")
    files = collect(ROOT, tracked_files(), args.model_file, cuda=args.cuda, local=args.with_local)
    total = sum(f.stat().st_size for f, _ in files)
    out = Path(args.out) / f"PlantAI-work-{datetime.date.today().isoformat()}.zip"
    print(f"Writing {out}: {len(files)} files, {total / 2**30:.2f} GB", flush=True)
    write(files, out, progress=lambda m: print(m, flush=True))
    size = out.stat().st_size
    print(f"Done: {out} ({size / 2**30:.2f} GB, {size:,} bytes)")
    print("Google Drive: a free account holds 15 GB in all (Gmail and Photos count too); this zip needs "
          f"{size / 2**30:.1f} GB of it.\nOn the work PC: unzip it (right-click > Extract All, or  tar -xf <zip>), "
          "then double-click Check PlantAI.cmd.")


if __name__ == "__main__":
    main()
