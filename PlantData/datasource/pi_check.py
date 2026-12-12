"""
The first-run checklist for PI: is everything there that PlantChat needs to read PI on this PC?

Used by check_pi.py (the command line) and by PlantChat's Data source page. Every check
gives ok = True / False / None (skipped, because an earlier step failed), what was found,
and what to do when it fails. Nothing here changes the PC.
"""

import importlib.util
import os
import platform
import struct
import sys
import time

from . import afsdk


def _version(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def check(label, ok, detail="", fix=""):
    return {"label": label, "ok": ok, "detail": detail, "fix": fix if ok is False else ""}


def environment():
    """Checks that need no PI server: Windows, Python, pythonnet, PIconnect, the AF SDK."""
    out = []
    bits = struct.calcsize("P") * 8
    win = os.name == "nt"
    out.append(check("Windows", win, platform.platform(),
                     "PI is read through the AF SDK, a Windows library. Use the work laptop."))
    out.append(check("Python", sys.version_info >= (3, 9) and bits == 64,
                     f"{platform.python_version()} {bits}-bit ({sys.executable})",
                     "Use 64-bit Python 3.10 or newer (3.11+ for the newest PIconnect)."))
    pn = _version("pythonnet")
    out.append(check("pythonnet (talks to .NET)", bool(pn) or importlib.util.find_spec("clr") is not None,
                     pn or "not installed", "pip install pythonnet   (setup_work.cmd does this)"))
    pc = _version("PIconnect") or _version("piconnect")
    out.append(check("PIconnect", True, pc) if pc else
               check("PIconnect", None, "not installed: pythonnet alone loads the AF SDK (pip install PIconnect to use it)"))
    folder = afsdk.sdk_folder() if win else None
    out.append(check("PI AF SDK installed", bool(folder), folder or "PIPC\\AF\\PublicAssemblies\\4.0 not found",
                     "Install PI AF Client (comes with PI System Explorer). IT or the PI admin has the installer."))
    if not win or not folder:
        out.append(check("AF SDK loads in Python", None, "skipped"))
        return out
    try:
        sdk = afsdk.load()
        out.append(check("AF SDK loads in Python", True, f"AF SDK {sdk.version}, loaded through {sdk.via}"))
    except Exception as exc:
        out.append(check("AF SDK loads in Python", False, str(exc),
                         "Reinstall pythonnet (pip install --force-reinstall pythonnet); check the Python is 64-bit."))
    tz = _version("tzlocal")
    out.append(check("tzlocal (the PC's time zone)", bool(tz), tz or "not installed",
                     "pip install tzlocal   (without it, times use a fixed UTC offset: no daylight saving)"))
    return out


def servers():
    """{'pi': {'servers': [...], 'default': ...}, 'af': {'systems': [{'name', 'databases', 'default_db'}], 'default': ...}}"""
    out = {"pi": {"servers": [], "default": None}, "af": {"systems": [], "default": None}}
    try:
        from .pi_source import known_servers
        names, default = known_servers()
        out["pi"] = {"servers": names, "default": default}
    except Exception as exc:
        out["pi"]["error"] = str(exc)
    try:
        sdk = afsdk.load()
        systems = sdk.AF.PISystems()
        try:
            out["af"]["default"] = str(systems.DefaultPISystem.Name) if systems.DefaultPISystem is not None else None
        except Exception:
            pass
        for s in systems:
            entry = {"name": str(s.Name), "databases": [], "default_db": None}
            try:   # listing databases may need a connection; keep it best effort
                entry["databases"] = [str(d.Name) for d in s.Databases]
                d = s.Databases.DefaultDatabase
                entry["default_db"] = str(d.Name) if d is not None else None
            except Exception as exc:
                entry["error"] = str(exc)
            out["af"]["systems"].append(entry)
    except Exception as exc:
        out["af"]["error"] = str(exc)
    return out


def connection(config_path=None, server=None, tag=None, timezone=None):
    """Connect, search, read: the checks that need the PI server. Returns (checks, source or None)."""
    from . import _open_pi, load_config, resolve_timezone
    cfg = load_config(config_path)
    if server is not None:
        cfg["pi"]["server"] = server or None
    if timezone:
        cfg["timezone"] = timezone
    out = []
    try:
        from .pi_source import known_servers
        names, default = known_servers()
    except Exception as exc:
        out.append(check("PI servers known to this PC", False, str(exc), "Fix the steps above first."))
        return out, None
    want = cfg["pi"].get("server") or default
    out.append(check("PI servers known to this PC", bool(names),
                     f"{', '.join(names) or 'none'}; default: {default or 'none'}",
                     "Add the plant's PI server in PI System Explorer (File > Connections), and make it the default."))
    if not want:
        out.append(check("Connect", False, "no server picked and no default server",
                         "Pick a server on the Data source page, or set pi.server in PlantData/config.local.yaml."))
        return out, None
    t0 = time.monotonic()
    try:
        src = _open_pi(cfg, cfg["_path"])
    except Exception as exc:
        out.append(check(f"Connect to {want}", False, str(exc), "See the hint in the message; PI System Explorer "
                         "on this laptop must be able to open the same server."))
        return out, None
    d = src.describe()
    out.append(check(f"Connect to {src.server_name}", True,
                     f"{time.monotonic() - t0:.1f} s; server version {d.get('server_version', '?')}"))
    try:
        sample = src.search(tag or "*", limit=5)
        out.append(check("Tag search", bool(sample), ", ".join(sample) or "no tags returned",
                         "Your account may not see any points: ask the PI admin for read access."))
    except Exception as exc:
        out.append(check("Tag search", False, str(exc), "Ask the PI admin for read access to the points."))
        return out, src
    probe = tag or (sample[0] if sample else None)
    if probe:
        try:
            t0 = time.monotonic()
            s = src.interpolated_values(probe, "*-1h", "*", "1min")
            good = int(s.notna().sum())
            last = s.dropna()
            out.append(check(f"Read last hour of {probe}", True,
                             f"{good}/{len(s)} good values in {time.monotonic() - t0:.1f} s"
                             + (f"; latest {last.iloc[-1]:g} at {last.index[-1]:%H:%M}" if len(last) else "")))
        except Exception as exc:
            out.append(check(f"Read last hour of {probe}", False, str(exc), "Try another tag (check_pi.py --tag NAME)."))
    tzname = resolve_timezone(cfg.get("timezone", "auto"), "pi")
    out.append(check("Time zone", True, f"{tzname} (timezone: {cfg.get('timezone', 'auto')} in the config); "
                     f"PI stores UTC, PlantChat shows this zone"))
    return out, src
