"""
The Plant builder's equipment template library.

library.yaml (in git) holds generic equipment types: valves, pumps, exchangers, reactors,
vessels, instruments. library.local.yaml (out of git) holds the user's own reusable
templates, saved from the builder; it may hold site details, so it never goes in the repo.
A template from the library is copied into a plant model when used, so later changes to
the library never change a saved model.
"""

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BUILT_IN = HERE / "library.yaml"
LOCAL = HERE / "library.local.yaml"


def _read(path):
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return []
    return [t for t in raw.get("templates", []) or [] if isinstance(t, dict) and t.get("id")]


def load(built_in=BUILT_IN, local=LOCAL):
    """Every library template; the user's own come first and win over a built-in with the same id."""
    mine = [dict(t, source="mine", category=t.get("category") or "My templates") for t in _read(local)]
    ids = {t["id"] for t in mine}
    return mine + [dict(t, source="built-in") for t in _read(built_in) if t["id"] not in ids]


def save_local(template, local=LOCAL):
    """Add or replace one template in the user's own library."""
    if not isinstance(template, dict) or not template.get("id"):
        raise ValueError("A template needs an id.")
    t = {k: v for k, v in template.items() if not str(k).startswith("_") and k != "source"}
    t.pop("color", None)
    t.setdefault("category", "My templates")
    current = [x for x in _read(local) if x.get("id") != t["id"]] + [t]
    import plant as pm
    text = ("# Your own templates for the Plant builder's library (saved from the builder).\n"
            "# Kept out of git: it may hold site details.\n\n"
            + yaml.dump({"templates": pm._clean(current)}, Dumper=pm._Dumper, sort_keys=False, allow_unicode=True,
                        width=110))
    yaml.safe_load(text)
    Path(local).write_text(text, encoding="utf-8")
    return t
