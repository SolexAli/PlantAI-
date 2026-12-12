"""
Several plant circuits, and which one is active.

A circuit is one plant model file (the same format the builder edits, see plant.py).
PlantChat knows these circuits:

  * the plant_file from config.yaml (the demo compaction circuit at home), always listed;
  * every plant model file in circuits_dir (config.yaml). New circuits made in the app go there.

One circuit is active at a time: the chat answers about it and the builder edits it. The
choice is kept in a small state file (active_circuit.local.json, out of git) so PlantChat
opens on the same circuit next time. --plant on the command line picks the start circuit.

Nothing here knows any plant names: a circuit's name is the plant name inside its file.
"""

import json
import re
from pathlib import Path

import pandas as pd
import yaml

import plant as pm


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "circuit"


def is_model_file(path):
    """True if the YAML file is a plant model (not, say, the simulator's scenarios.yaml)."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return False
    return (isinstance(raw, dict) and ("assets" in raw or "templates" in raw or raw.get("format") == 2)
            and isinstance(raw.get("plant", {}), dict))


def model_name(path):
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return str((raw.get("plant") or {}).get("name") or "").strip() or Path(path).stem
    except Exception:
        return Path(path).stem


class Circuits:
    def __init__(self, plant_file, circuits_dir, state_file=None, start=None):
        self.plant_file = Path(plant_file).resolve()
        self.dir = Path(circuits_dir).resolve() if circuits_dir else self.plant_file.parent
        self.state_file = Path(state_file) if state_file else None
        self.active_path = None
        wanted = Path(start).resolve() if start else self._saved_choice()
        self.active_path = wanted if wanted and wanted.exists() else self.plant_file

    # -- the list -------------------------------------------------------------
    def files(self):
        """The plant model files, the configured plant_file first, then circuits_dir by name."""
        out = [self.plant_file]
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("*.yaml"), key=lambda p: p.name.lower()):
                f = f.resolve()
                if f not in out and is_model_file(f):
                    out.append(f)
        if self.active_path and self.active_path not in out:   # started with --plant somewhere else
            out.append(self.active_path)
        return out

    def _ids(self):
        """A short unique id per file (its name without .yaml), stable while the files don't change."""
        ids, out = set(), {}
        for f in self.files():
            cid, n = f.stem, 2
            while cid in ids:
                cid, n = f"{f.stem}_{n}", n + 1
            ids.add(cid)
            out[cid] = f
        return out

    def path_of(self, cid):
        return self._ids().get(cid)

    def id_of(self, path):
        path = Path(path).resolve()
        return next((cid for cid, f in self._ids().items() if f == path), None)

    def describe(self):
        return [{"id": cid, "name": model_name(f), "path": str(f), "active": f == self.active_path,
                 "default": f == self.plant_file, "can_delete": f != self.plant_file and f != self.active_path}
                for cid, f in self._ids().items()]

    # -- active circuit ---------------------------------------------------------
    def _saved_choice(self):
        if not self.state_file or not self.state_file.exists():
            return None
        try:
            p = json.loads(self.state_file.read_text(encoding="utf-8")).get("active")
            return Path(p).resolve() if p else None
        except Exception:
            return None

    def set_active(self, cid):
        path = self.path_of(cid)
        if path is None:
            raise KeyError(f"No circuit '{cid}'")
        pm.Plant(path)   # raises if the file can't be used, before anything changes
        self.active_path = path
        if self.state_file:
            try:
                self.state_file.write_text(json.dumps({"active": str(path)}, indent=2), encoding="utf-8")
            except OSError:
                pass     # remembering the choice is a nicety
        return path

    # -- new / delete -------------------------------------------------------------
    def create(self, name, copy_from=None, templates_from=None, model=None):
        """A new circuit file in circuits_dir. Returns its id.

        copy_from: id of a circuit to copy whole (assets, links, notes).
        templates_from: id of a circuit whose equipment templates to reuse (no assets).
        model: a ready plant model (e.g. a draft made from PI AF).
        Otherwise the circuit starts empty.
        """
        name = (name or "").strip()
        if not name:
            raise ValueError("Give the circuit a name.")
        if any(c["name"].lower() == name.lower() for c in self.describe()):
            raise ValueError(f"There is already a circuit called '{name}'.")
        src = self.path_of(copy_from or templates_from) if (copy_from or templates_from) else None
        if (copy_from or templates_from) and src is None:
            raise KeyError(f"No circuit '{copy_from or templates_from}'")
        if model is not None:
            model = pm.migrate(model)
        elif src is None:
            model = pm.migrate({})
        else:
            model = pm.load_model(src)
            if not copy_from:   # templates only
                model = pm.migrate({"plant": {k: v for k, v in model["plant"].items() if k != "name"},
                                    "templates": model["templates"]})
        model["plant"] = {**(model.get("plant") or {}), "name": name}
        self.dir.mkdir(parents=True, exist_ok=True)
        path, n = self.dir / f"{_slug(name)}.yaml", 2
        while path.exists():
            path, n = self.dir / f"{_slug(name)}_{n}.yaml", n + 1
        pm.save_model(path, model)
        return self.id_of(path)

    def delete(self, cid):
        """Remove a circuit from the list. The file is kept as <name>.yaml.deleted, never erased."""
        path = self.path_of(cid)
        if path is None:
            raise KeyError(f"No circuit '{cid}'")
        if path == self.plant_file:
            raise ValueError("The plant_file from config.yaml can't be deleted here.")
        if path == self.active_path:
            raise ValueError("Pick another circuit before deleting this one.")
        target, n = path.with_name(path.name + ".deleted"), 2
        while target.exists():
            target, n = path.with_name(f"{path.name}.deleted{n}"), n + 1
        path.rename(target)
        return str(target)


def running_now(plant, src, minutes=15):
    """How many of the circuit's assets are running now, by each asset's running signal.

    The same rule find_stops uses: a state signal above 0, or a measured signal above 20 % of
    the bottom of its normal range. Returns {'running': n, 'known': m, 'assets': {name: bool}}.
    Assets whose signal is missing from the data source are left out of 'known'.
    """
    out = {}
    try:
        t = src.now()
    except Exception:
        return {"running": 0, "known": 0, "assets": {}}
    for asset in plant.assets:
        attr = asset.primary()
        if attr is None or (not attr.states and not attr.normal_range):
            continue
        try:
            ser = src.interpolated_values(attr.tag, t - pd.Timedelta(minutes=minutes), t, "1min").dropna()
        except Exception:
            continue
        if ser.empty:
            continue
        v = float(ser.iloc[-1])
        out[asset.name] = v > 0 if attr.states else v > 0.2 * attr.normal_range[0]
    return {"running": sum(out.values()), "known": len(out), "assets": out}
