"""
Pick the data source from config.yaml:

    from datasource import get_source
    src = get_source()                       # reads config.yaml next to this folder
    df = src.get_data(["DEMO.EL101.AMPS"], "*-7d", "*", interval="5min")
"""

from pathlib import Path

import yaml

from .base import DataSource, parse_time
from .mock_source import MockSource

ROOT = Path(__file__).resolve().parent.parent


def get_source(config_path=None):
    config_path = Path(config_path) if config_path else ROOT / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    kind = cfg["source"].lower()
    tz = cfg.get("timezone", "UTC")
    if kind == "mock":
        data_dir = Path(cfg["mock"]["data_dir"])
        if not data_dir.is_absolute():
            data_dir = config_path.parent / data_dir
        return MockSource(data_dir, now=cfg["mock"].get("now"), tz=tz)
    if kind == "pi":
        from .pi_source import PISource
        return PISource(server=cfg["pi"].get("server"), tz=tz)
    raise ValueError(f"Unknown source {kind!r} in {config_path} (use 'mock' or 'pi')")


__all__ = ["DataSource", "MockSource", "get_source", "parse_time"]
