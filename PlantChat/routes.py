"""
Switched routes ("duties"): which of several interchangeable units is doing a job at a given time.

Example (generic): a reactor feeds one of five cold traps. At any time one trap is the
"primary" (it receives from the reactor) and another is the "secondary" (it receives from a
clean-up line). Which trap that is changes every few days, by opening and closing valves.

The plant model says this in two parts:

  * Valves are ordinary assets placed in the flow (reactor -> valve -> trap) whose template
    has an attribute with role 'position'. Material passes a valve only while it is open:
    a state attribute is open when its state name is in open_when (default OPEN, ON, ...),
    a number (% open) is open above open_above (default 5 for %, else 0.5).
  * A duty names the job, where it comes from and the units that can take it:

        duties:
        - id: primary
          name: Primary trap
          nicknames: [primary]
          from: R01                         # the source asset
          candidates: [CT01, CT02, CT03, CT04, CT05]
          decided_by: valves                # or: tag
          # tag: X.PRIMARY.SEL              # decided_by: tag -> a selector tag whose value
          # values: {1: CT01, 2: CT02}      #   says which unit has the duty

With decided_by: valves the duty is found from the links: a candidate has the duty at a
time when some path of links from the source reaches it with every valve on the path open.
Paths stop at the first candidate they reach, and recycle links are not followed. A path
without any valve is always open (check() warns about it).

Nothing here knows any plant names: everything comes from the plant model file.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPEN_WORDS = {"open", "opened", "on", "in service", "online", "running", "active", "true", "yes", "1"}
MAX_DEPTH = 20       # links on one path
MAX_PATHS = 200      # paths per candidate


@dataclass
class Duty:
    id: str
    name: str
    candidates: list
    source: str = ""
    decided_by: str = "valves"      # "valves" or "tag"
    tag: str = ""
    values: dict = None
    nicknames: list = field(default_factory=list)
    note: str = ""

    def names(self):
        return [n for n in [self.name, self.id, *self.nicknames] if n]


def load_duties(raw, assets_by_id):
    """Duty objects for the valid entries of the model's duties list (check() reports the rest)."""
    out = []
    for d in raw or []:
        cands = [c for c in d.get("candidates") or [] if c in assets_by_id]
        if not d.get("id") or len(cands) < 1:
            continue
        values = {}
        for k, v in (d.get("values") or {}).items():
            try:
                values[int(k)] = str(v)
            except (TypeError, ValueError):
                values[str(k)] = str(v)
        out.append(Duty(id=str(d["id"]), name=str(d.get("name") or d["id"]), candidates=cands,
                        source=d.get("from") if d.get("from") in assets_by_id else "",
                        decided_by="tag" if d.get("decided_by") == "tag" else "valves",
                        tag=str(d.get("tag") or ""), values=values, nicknames=list(d.get("nicknames") or []),
                        note=str(d.get("note") or "")))
    return out


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def paths(links, source, target, stop_at=()):
    """Every simple path of links from source to target (lists of asset ids, both ends included).

    Recycle links are not followed; a path ends at the first asset in stop_at (the other candidates).
    """
    nxt = {}
    for l in links:
        if not l.get("recycle"):
            nxt.setdefault(l.get("from"), []).append(l.get("to"))
    found, stop = [], set(stop_at) - {target}

    def walk(node, trail):
        if len(found) >= MAX_PATHS or len(trail) > MAX_DEPTH:
            return
        for n in nxt.get(node, []):
            if n in trail:
                continue
            if n == target:
                found.append(trail + [n])
            elif n not in stop:
                walk(n, trail + [n])

    walk(source, [source])
    return found


def _gate_ids_model(model):
    """Ids of assets whose (template) attributes include a 'position' role, from a raw model dict."""
    import plant as pm
    return {a.get("id") for a in model.get("assets", [])
            if any(x.get("role") == "position" for x in pm.merged_attributes(model, a))}


def check_duties(model, asset_ids):
    """Problems with the duties of a raw model dict, in plant.check's format."""
    problems = []

    def add(level, where, text):
        problems.append({"level": level, "where": where, "text": text})

    names = {a.get("id"): a.get("name") or a.get("id") for a in model.get("assets", [])}
    gates = _gate_ids_model(model)
    seen = set()
    for d in model.get("duties", []) or []:
        did = d.get("id")
        where = f"duty:{did}"
        if not did:
            add("error", "duties", f"Duty {d.get('name')!r} has no id.")
            continue
        if did in seen:
            add("error", where, f"Two duties have the id {did!r}.")
        seen.add(did)
        label = d.get("name") or did
        cands = d.get("candidates") or []
        for c in cands:
            if c not in asset_ids:
                add("error", where, f"{label}: candidate {c!r} is not an asset.")
        if len(cands) < 2:
            add("warning", where, f"{label}: pick at least two units that can take this duty.")
        src = d.get("from")
        if src and src not in asset_ids:
            add("error", where, f"{label}: 'from' {src!r} is not an asset.")
        if d.get("decided_by") == "tag":
            if not d.get("tag"):
                add("warning", where, f"{label}: decided by a selector tag, but no tag is set.")
            vals = d.get("values") or {}
            if not vals:
                add("warning", where, f"{label}: say which tag value means which unit (e.g. 1 = first unit).")
            for k, v in vals.items():
                if v not in cands:
                    add("warning", where, f"{label}: tag value {k} points to {v!r}, which is not a candidate.")
        else:
            if not src:
                add("warning", where, f"{label}: decided by valves, but 'from' (where the material comes from) "
                                      "is not set.")
                continue
            links = model.get("links", []) or []
            for c in cands:
                if c not in asset_ids:
                    continue
                ps = paths(links, src, c, stop_at=cands)
                if not ps:
                    add("warning", where, f"{label}: no link path from {names.get(src, src)} to {names.get(c, c)}. "
                                          "Link them through the valve that feeds it.")
                elif any(not (set(p[1:-1]) & gates) for p in ps):
                    add("warning", where, f"{label}: a path from {names.get(src, src)} to {names.get(c, c)} has no "
                                          "valve on it, so that unit always counts as having the duty. Put the "
                                          "valve (a template with a 'position' attribute) between them.")
    return problems


# ---------------------------------------------------------------------------
# Over time
# ---------------------------------------------------------------------------

def is_open(attr, series):
    """True where a valve's position signal says open (NaN counts as closed)."""
    ser = pd.to_numeric(series, errors="coerce")
    if attr.states:
        wanted = {str(w).strip().lower() for w in (attr.open_when or [])} or OPEN_WORDS
        open_codes = [k for k, v in attr.states.items() if str(v).strip().lower() in wanted]
        return ser.round().isin(open_codes)
    limit = attr.open_above
    if limit is None:
        limit = 5.0 if str(attr.unit).strip() == "%" else 0.5
    return (ser > float(limit)).fillna(False)


def find_duty(plant, text):
    """The duty named in free text (longest name wins), or None."""
    import re
    t = " " + re.sub(r"\s+", " ", str(text).lower()) + " "
    best = None
    for d in getattr(plant, "duties", []) or []:
        for n in d.names():
            n_ = str(n).lower().strip()
            if n_ and re.search(rf"(?<![\w]){re.escape(n_)}(?![\w])", t):
                if best is None or len(n_) > len(best[1]):
                    best = (d, n_)
    return best


def activity(plant, src, duty, start, end, step):
    """DataFrame of bools on a time grid: one column per candidate id, True while it has the duty.

    Also returns notes (list of str) about how it was decided.
    """
    by_id = {a.id: a for a in plant.assets}
    notes = []
    if duty.decided_by == "tag":
        if not duty.tag:
            raise ValueError(f"{duty.name} is decided by a selector tag, but no tag is set in the plant model.")
        sel = pd.to_numeric(src.interpolated_values(duty.tag, start, end, step), errors="coerce").round()
        cols = {}
        for c in duty.candidates:
            codes = [k for k, v in (duty.values or {}).items() if v == c]
            cols[c] = sel.isin(codes)
        notes.append(f"decided by the selector tag {duty.tag}")
        return pd.DataFrame(cols), notes

    if not duty.source:
        raise ValueError(f"{duty.name} has no 'from' asset in the plant model, so its route cannot be found.")
    cache = {}

    def gate_open(aid):
        if aid not in cache:
            attr = by_id[aid].position()
            ser = src.interpolated_values(attr.tag, start, end, step)
            cache[aid] = is_open(attr, ser)
        return cache[aid]

    cols, index = {}, None
    for c in duty.candidates:
        ps = paths(plant.links, duty.source, c, stop_at=duty.candidates)
        on = None
        for p in ps:
            gates = [a for a in p[1:-1] if by_id.get(a) and by_id[a].position() is not None]
            if not gates:
                path_on = True
                notes.append(f"the path {' -> '.join(by_id[a].name for a in p)} has no valve, so "
                             f"{by_id[c].name} always counts as on duty")
            else:
                path_on = None
                for g in gates:
                    o = gate_open(g)
                    index = o.index
                    path_on = o if path_on is None else (path_on & o)
            on = path_on if on is None else (on | path_on)
        cols[c] = on if on is not None else False
        if not ps:
            notes.append(f"no link path from {by_id[duty.source].name} to {by_id[c].name}")
    if index is None:
        index = pd.date_range(start, end, freq=step)
    df = pd.DataFrame({c: (v.reindex(index).fillna(False) if isinstance(v, pd.Series)
                           else pd.Series(bool(v), index=index)) for c, v in cols.items()}).astype(bool)
    gates_used = sorted(by_id[g].name for g in cache)
    notes.insert(0, f"decided by valve positions ({', '.join(gates_used)})" if gates_used else
                 "no valves found on the paths")
    return df, notes


def holder(df, names):
    """Series of the unit name holding the duty at each time ('none', or 'A + B' when several)."""
    cols = list(df.columns)
    arr = df.to_numpy()
    labels = []
    for row in arr:
        on = [names[c] for c, v in zip(cols, row) if v]
        labels.append(" + ".join(on) if on else "none")
    return pd.Series(labels, index=df.index)


def spans(labels, end):
    """Run-length spans of a label series: [(label, t0, t1)], t1 = start of the next span (or end)."""
    if labels.empty:
        return []
    change = labels.ne(labels.shift())
    starts = list(labels.index[change.to_numpy()])
    out = []
    for i, t0 in enumerate(starts):
        t1 = starts[i + 1] if i + 1 < len(starts) else end
        out.append((labels.loc[t0], t0, t1))
    return out


def follow(plant, src, duty, rest, start, end, step):
    """One attribute of whichever unit had the duty, stitched over time ('primary trap pressure').

    rest: the attribute words. Returns (series, signals used, attribute of the first candidate, holder labels).
    """
    import plant as pm
    df, _ = activity(plant, src, duty, start, end, step)
    by_id = {a.id: a for a in plant.assets}
    out, used, attr = None, [], None
    for c in duty.candidates:
        try:
            sig = plant.resolve(f"{by_id[c].name} {rest}")
        except pm.ResolveError:
            raise
        if sig.asset.id != c:
            raise pm.ResolveError(f"{rest!r} does not name one attribute of {by_id[c].name}.")
        ser = src.interpolated_values(sig.tag, start, end, step).astype("float64")
        mask = df[c].reindex(ser.index).fillna(False).astype(bool)
        part = ser.where(mask)
        out = part if out is None else out.combine_first(part)
        used.append(sig)
        attr = attr or sig.attribute
    if out is None:
        out = pd.Series(np.nan, index=df.index)
    return out, used, attr, df
