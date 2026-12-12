"""
Pick the data source from config.yaml (with config.local.yaml on top, kept out of git):

    from datasource import get_source
    src = get_source()                       # reads config.yaml next to this folder
    df = src.get_data(["DEMO.EL101.AMPS"], "*-7d", "*", interval="5min")

source: auto  (the default) uses PI when this PC can reach a PI server, and the demo data
              otherwise, so the same checkout works at home and at work with no edits.
source: pi    PI only: if PI can't be reached, every read fails with the reason (never demo data).
source: mock  the demo data only.

open_source() does the same and also says what happened (for the status shown in PlantChat).
"""

from pathlib import Path

import yaml

from .base import DataSource, parse_time
from .mock_source import MockSource

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, extra):
    for k, v in (extra or {}).items():
        base[k] = _merge(dict(base.get(k) or {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def local_path(config_path=None):
    config_path = Path(config_path) if config_path else ROOT / "config.yaml"
    return config_path.with_name("config.local.yaml")


def load_config(config_path=None):
    """config.yaml, with config.local.yaml next to it on top (the work laptop's own settings)."""
    config_path = Path(config_path) if config_path else ROOT / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    local = local_path(config_path)
    if local.exists():
        _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    cfg.setdefault("source", "auto")
    cfg.setdefault("mock", {}).setdefault("data_dir", "data")
    cfg.setdefault("pi", {})
    cfg["_path"] = str(config_path)
    return cfg


def save_local(changes, config_path=None):
    """Write settings into config.local.yaml (merged with what is there). Returns its path."""
    local = local_path(config_path)
    old = yaml.safe_load(local.read_text(encoding="utf-8")) if local.exists() else {}
    new = _merge(old or {}, changes)
    header = ("# This PC's own data-source settings (written by PlantChat's Data source page or check_pi.py).\n"
              "# Kept out of git. Anything here overrides config.yaml.\n")
    local.write_text(header + yaml.safe_dump(new, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return local


def resolve_timezone(name, kind):
    """'auto' = UTC for the demo data, the PC's own time zone for PI."""
    if name and str(name).lower() not in ("auto", "local"):
        return str(name)
    if kind != "pi" and str(name).lower() != "local":
        return "UTC"
    try:
        import tzlocal
        return str(tzlocal.get_localzone_name() or tzlocal.get_localzone())
    except Exception:
        import datetime
        return datetime.datetime.now().astimezone().tzinfo   # fixed offset (no daylight saving); pip install tzlocal


class Unavailable(DataSource):
    """Stands in when no data source could be opened: every read says why."""
    kind = "none"

    def __init__(self, reason, tz="UTC"):
        self.reason, self.tz = reason, tz

    def now(self):
        import pandas as pd
        return pd.Timestamp.now(tz=self.tz).floor("min")

    def _fail(self, *_, **__):
        raise RuntimeError(f"No plant data: {self.reason}")

    search = recorded_values = interpolated_values = summaries = _fail

    def describe(self):
        return {"kind": "none", "error": self.reason}


def _open_mock(cfg, config_path):
    data_dir = Path(cfg["mock"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = Path(config_path).parent / data_dir
    src = MockSource(data_dir, now=cfg["mock"].get("now"), tz=resolve_timezone(cfg.get("timezone", "auto"), "mock"))
    src.kind = "mock"
    return src


def _open_pi(cfg, config_path, connect=True):
    from .pi_source import PISource
    pi = cfg["pi"]
    cache = pi.get("cache_dir", "local/pi_cache")
    if cache:
        cache = Path(cache) if Path(cache).is_absolute() else Path(config_path).parent / cache
    return PISource(server=pi.get("server") or None, tz=resolve_timezone(cfg.get("timezone", "auto"), "pi"),
                    timeout=pi.get("timeout", 10), history_start=pi.get("history_start", "*-365d"),
                    max_points=pi.get("max_points", 50000), cache_dir=cache or None,
                    cache_settle=pi.get("cache_settle", "1D"), connect=connect)


def open_source(config_path=None, overrides=None):
    """(source, status). Never raises: a source that can't be opened gives Unavailable and the reason.

    status: {'kind': 'pi'|'mock'|'none', 'mode': 'auto'|'pi'|'mock', 'note': why this source,
             'pi_error': why PI was not used (if it was tried), plus the source's own describe()}
    """
    from . import afsdk
    config_path = Path(config_path) if config_path else ROOT / "config.yaml"
    cfg = load_config(config_path)
    if overrides:
        _merge(cfg, overrides)
    mode = str(cfg.get("source", "auto")).lower()
    status = {"mode": mode}
    if mode not in ("auto", "pi", "mock"):
        reason = f"Unknown source {mode!r} in {config_path} (use auto, pi or mock)"
        return Unavailable(reason), {**status, "kind": "none", "error": reason}

    pi_error = None
    if mode in ("auto", "pi"):
        try:
            src = _open_pi(cfg, config_path)
            return src, {**status, **src.describe(), "note": "Connected to PI"}
        except afsdk.SDKMissing as exc:
            pi_error, sdk_missing = str(exc), True
        except Exception as exc:
            pi_error, sdk_missing = (str(exc) if type(exc).__name__ == "PIConnectionError"
                                     else f"{type(exc).__name__}: {exc}"), False
        if mode == "pi":
            return Unavailable(f"PI: {pi_error}"), {**status, "kind": "none", "error": pi_error, "pi_error": pi_error}
        status["pi_error"] = pi_error
        status["pi_software"] = not sdk_missing

    try:
        src = _open_mock(cfg, config_path)
    except Exception as exc:
        reason = f"demo data: {exc}"
        if pi_error:
            reason = f"PI: {pi_error} | {reason}"
        return Unavailable(reason), {**status, "kind": "none", "error": reason}
    note = "Demo data (source: mock)" if mode == "mock" else (
        "Demo data: no PI software on this PC" if not status.get("pi_software") else "Demo data: PI could not be reached")
    return src, {**status, **src.describe(), "note": note}


def get_source(config_path=None):
    """The data source the config asks for. Raises if it can't be opened (scripts want to know)."""
    src, status = open_source(config_path)
    if isinstance(src, Unavailable):
        raise RuntimeError(src.reason)
    return src


__all__ = ["DataSource", "MockSource", "Unavailable", "get_source", "open_source", "load_config",
           "save_local", "parse_time"]
