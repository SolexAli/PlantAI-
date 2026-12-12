"""
The plant's semantic layer (the plant model file) and name resolution.

The chatbot never hardcodes plant names. Everything it knows about assets,
attributes, tags, units and limits comes from the plant file named in
config.yaml. At work that file is swapped for the real semantic layer, which
is built in the Plant model builder and never goes into the repo.

File format (format: 2), the same file the builder loads and saves:

    plant:      name, timezone, tag_prefix, ...
    templates:  equipment types. Each has nicknames and attributes
                (name, unit, role, normal_range, trip_high, states, nicknames, tag_suffix, description)
    assets:     instances of a template: id, name, nicknames, location, notes, pos,
                and per attribute the tag (plus optional overrides of the template values)
    links:      directed material links: from, to, stream, lag_min, recycle, note
    duties:     switched routes: a job (e.g. 'primary trap') that moves between interchangeable
                units over time, found from valve positions or from a selector tag (see routes.py)
    notes:      known relationships in plain words, given to the model as background

A template may carry a category and an icon (the builder's library uses them). An
attribute with role 'position' makes its asset a gate (a valve): material passes
through it only while it is open (open_when: state names, or open_above: a number).

The old flat format (attributes written out in full on every asset, no
templates) still loads: migrate() turns it into format 2.

Resolution is done here in plain Python, not by the LLM:
    plant.resolve("compactor 1 amps")  -> Signal(asset=Compactor 1, attribute=Motor Amps)
"""

import copy
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Generic words people use for common measurement kinds. These are not plant
# names, just English. Matched against attribute names, units and tag suffixes.
GENERIC_SYNONYMS = {
    "amps": ["amps", "amp", "current", "a", "motor current", "draw"],
    "pressure": ["pressure", "pres", "bar", "psi"],
    "temperature": ["temperature", "temp", "degc", "heat", "hot"],
    "gap": ["gap", "mm", "roll gap"],
    "load": ["load", "%", "motor load"],
    "tph": ["tph", "t/h", "tonnes", "tons", "rate", "throughput", "feed rate", "weight", "flow"],
    "state": ["state", "status", "position", "on", "off", "open", "closed"],
}

# Words that say nothing about which attribute is meant ('the elevator motor', 'average c1 amps').
FILLER_WORDS = {"the", "a", "an", "of", "for", "on", "in", "at", "its", "value", "values", "signal", "reading",
                "readings", "data", "average", "avg", "mean", "actual", "pv", "measured", "motor", "tag", "trend",
                "plot", "now", "current value", "level"}

# What an attribute is for. "running" marks the signal that says whether the asset is running.
# "position" marks a valve's open/closed (or % open) signal: material passes the asset only while it is open.
ROLES = ["running", "process", "state", "quality", "setpoint", "position"]

# Fields an asset may override per attribute; everything else comes from the template.
TEMPLATE_ATTR_FIELDS = ["name", "unit", "role", "normal_range", "trip_high", "states",
                        "nicknames", "tag_suffix", "description", "open_when", "open_above"]


def _norm(text):
    return re.sub(r"\s+", " ", str(text).lower().strip())


def _contains_word(haystack, needle):
    """True if needle appears in haystack as whole word(s)."""
    return re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", haystack) is not None


def _states(raw):
    """{0: 'OFF'} with int keys, whether the file (or JSON from the builder) used int or str keys."""
    if not raw:
        return None
    out = {}
    for k, v in raw.items():
        try:
            out[int(k)] = str(v)
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def _limits(attr):
    """' (normal 90-125, trip 160)' for the catalog, so the model never has to guess a limit."""
    parts = []
    if attr.normal_range:
        parts.append(f"normal {attr.normal_range[0]:g}-{attr.normal_range[1]:g}")
    if attr.trip_high is not None:
        parts.append(f"trip {attr.trip_high:g}")
    return f" ({', '.join(parts)})" if parts else ""


@dataclass
class Attribute:
    name: str
    tag: str
    unit: str = ""
    description: str = ""
    normal_range: list = None
    trip_high: float = None
    states: dict = None
    role: str = ""
    nicknames: list = field(default_factory=list)
    open_when: list = None      # position attributes: the state names that mean open
    open_above: float = None    # position attributes without states: open above this value

    def keywords(self):
        words = {_norm(self.name), _norm(self.unit), _norm(self.tag.split(".")[-1])}
        words |= {_norm(w) for w in self.name.split()}
        words |= {_norm(n) for n in self.nicknames}
        for group in GENERIC_SYNONYMS.values():
            if words & {_norm(g) for g in group}:
                words |= {_norm(g) for g in group}
        words.discard("")
        return words


@dataclass
class Asset:
    id: str
    name: str
    type: str = ""
    nicknames: list = field(default_factory=list)
    attributes: list = field(default_factory=list)
    type_name: str = ""
    type_nicknames: list = field(default_factory=list)
    location: str = ""
    notes: str = ""

    def names(self):
        return {_norm(n) for n in [self.name, self.id, *self.nicknames] if n}

    def position(self):
        """The open/closed signal if this asset is a gate (a valve), else None."""
        return next((a for a in self.attributes if a.role == "position"), None)

    def primary(self):
        """The attribute that best says whether the asset is running (None if no tags are assigned)."""
        for a in self.attributes:
            if a.role == "running":
                return a
        for kw in ("amps", "load", "tph", "state"):
            for a in self.attributes:
                if kw in a.keywords():
                    return a
        return self.attributes[0] if self.attributes else None


@dataclass
class Signal:
    asset: Asset
    attribute: Attribute

    @property
    def tag(self):
        return self.attribute.tag

    @property
    def label(self):
        return f"{self.asset.name} {self.attribute.name}"


class ResolveError(ValueError):
    pass


# ---------------------------------------------------------------------------
# The model file: load, migrate, check, save (used by Plant and the builder)
# ---------------------------------------------------------------------------

def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "type"


def migrate(raw):
    """Turn the old flat format into format 2 (templates + instances). Format 2 is returned as is."""
    raw = copy.deepcopy(raw or {})
    if raw.get("format") == 2 or "templates" in raw:
        raw.setdefault("format", 2)
        for key, default in (("plant", {}), ("templates", []), ("assets", []), ("links", []), ("duties", []),
                             ("notes", "")):
            raw.setdefault(key, default)
        return raw

    templates, by_id = [], {}
    for asset in raw.get("assets", []):
        tid = _slug(asset.get("type") or asset.get("name"))
        if tid not in by_id:
            by_id[tid] = {"id": tid, "name": tid.replace("_", " ").title(), "nicknames": [],
                          "description": "", "attributes": []}
            templates.append(by_id[tid])
        tpl = by_id[tid]
        new_attrs = []
        for att in asset.get("attributes", []):
            t_att = next((x for x in tpl["attributes"] if x["name"] == att["name"]), None)
            if t_att is None:  # first asset of this type defines the template attribute
                t_att = {k: att[k] for k in TEMPLATE_ATTR_FIELDS if k in att}
                tpl["attributes"].append(t_att)
            inst = {"name": att["name"], "tag": att.get("tag", "")}
            for k, v in att.items():  # keep the simulator's 'sim' and anything that differs from the template
                if k not in ("name", "tag") and t_att.get(k) != v:
                    inst[k] = v
            new_attrs.append(inst)
        asset["template"] = tid
        asset.pop("type", None)
        asset["attributes"] = new_attrs
    return {"format": 2, "plant": raw.get("plant", {}), "templates": templates,
            "assets": raw.get("assets", []), "links": raw.get("links", []), "duties": raw.get("duties", []),
            "notes": raw.get("notes", "")}


def load_model(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return migrate(raw)


def merged_attributes(model, asset):
    """The asset's attributes: template values with the asset's tag and overrides on top.

    Returns a list of dicts. Attributes the asset has that its template does not
    (an old file, or a template attribute that was removed) come last.
    """
    tpl = next((t for t in model.get("templates", []) if t.get("id") == asset.get("template")), None)
    own = {a.get("name"): a for a in asset.get("attributes", []) or []}
    out = []
    for t_att in (tpl or {}).get("attributes", []) or []:
        merged = dict(t_att)
        merged.update({k: v for k, v in own.pop(t_att.get("name"), {}).items() if v not in (None, "", [])})
        out.append(merged)
    out.extend(dict(a, orphan=bool(tpl)) for a in own.values())
    return out


def check(model, known_tags=None):
    """Problems in a model. Each is {'level': 'error'|'warning', 'where': ..., 'text': ...}.

    Errors stop a save (the chatbot could not use the file); warnings do not.
    known_tags: optional set of tag names that exist in the data source.
    """
    problems = []

    def add(level, where, text):
        problems.append({"level": level, "where": where, "text": text})

    tpl_ids = set()
    for t in model.get("templates", []):
        tid = t.get("id")
        if not tid:
            add("error", "templates", f"Template {t.get('name')!r} has no id.")
        elif tid in tpl_ids:
            add("error", f"template:{tid}", f"Two templates have the id {tid!r}.")
        tpl_ids.add(tid)
        names = [a.get("name") for a in t.get("attributes", [])]
        for n in {n for n in names if names.count(n) > 1}:
            add("error", f"template:{tid}", f"{t.get('name')} has two attributes called {n!r}.")
        if any(not n for n in names):
            add("error", f"template:{tid}", f"{t.get('name')} has an attribute without a name.")

    asset_ids, owner = set(), {}
    for a in model.get("assets", []):
        aid, where = a.get("id"), f"asset:{a.get('id')}"
        if not aid:
            add("error", "assets", f"Asset {a.get('name')!r} has no id.")
        elif aid in asset_ids:
            add("error", where, f"Two assets have the id {aid!r}.")
        asset_ids.add(aid)
        if not a.get("name"):
            add("error", where, f"Asset {aid} has no main name.")
        if a.get("template") and a.get("template") not in tpl_ids:
            add("error", where, f"{a.get('name')} uses template {a.get('template')!r}, which does not exist.")
        for nick in {_norm(n) for n in [a.get("name"), aid, *(a.get("nicknames") or [])] if n}:
            if nick in owner and owner[nick] != a.get("name"):
                add("warning", where, f"The name {nick!r} is used by both {owner[nick]} and {a.get('name')}; "
                                      f"the chatbot can't tell them apart.")
            owner.setdefault(nick, a.get("name"))
        attrs = merged_attributes(model, a)
        missing = [x.get("name") for x in attrs if not x.get("tag")]
        if missing:
            add("warning", where, f"{a.get('name')}: no tag for {', '.join(missing)} (the chatbot skips these).")
        for x in attrs:
            if x.get("orphan"):
                add("warning", where, f"{a.get('name')}: {x.get('name')!r} is not in its template any more.")
            if known_tags is not None and x.get("tag") and x["tag"] not in known_tags:
                add("warning", where, f"{a.get('name')} {x.get('name')}: tag {x['tag']} not found in the data source.")

    for i, link in enumerate(model.get("links", [])):
        for end in ("from", "to"):
            if link.get(end) not in asset_ids:
                add("error", f"link:{i}", f"A link {end} {link.get(end)!r} points to an asset that does not exist.")
        if link.get("from") == link.get("to"):
            add("error", f"link:{i}", f"A link goes from {link.get('from')} to itself.")

    import routes  # the duty checks need the path search
    problems.extend(routes.check_duties(model, asset_ids))
    return problems


HEADER = """\
# Plant model (the semantic layer). Edited with the Plant model builder in PlantChat;
# hand edits are fine too. Format 2:
#   templates: equipment types with their attributes (unit, role, normal range, nicknames)
#   assets:    instances of a template, with main name, nicknames and a tag per attribute
#   links:     directed material links between assets (stream, lag in minutes)
#   duties:    switched routes: which of several units does a job, from valves or a selector tag
#   notes:     known relationships, given to the chatbot as background
"""


def _clean(obj):
    """Drop empty values so the saved file stays short and readable."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if str(k).startswith("_"):  # the builder's own working flags
                continue
            v = _clean(v)
            if v in (None, "", [], {}) and k not in ("from", "to"):
                continue
            out[k] = v
        return out
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


class _Dumper(yaml.SafeDumper):
    pass


def _represent_list(dumper, data):
    # short lists of plain values on one line: [a, b, c]
    flow = all(isinstance(x, (str, int, float)) for x in data) and len(data) <= 12
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


def _represent_str(dumper, data):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


def _represent_dict(dumper, data):
    # a link on one line: {from: A, to: B, stream: feed, lag_min: 1}
    flow = "from" in data and "to" in data and all(isinstance(v, (str, int, float, bool)) for v in data.values())
    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=flow)


_Dumper.add_representer(list, _represent_list)
_Dumper.add_representer(dict, _represent_dict)
_Dumper.add_representer(str, _represent_str)


def save_model(path, model):
    """Write the model, keeping the previous file as <name>.bak."""
    path = Path(path)
    model = _clean(migrate(model))
    for a in model.get("assets", []):
        for x in a.get("attributes", []):
            x.pop("orphan", None)
    for x in [x for t in model.get("templates", []) for x in t.get("attributes", [])] +              [x for a in model.get("assets", []) for x in a.get("attributes", [])]:
        if x.get("states"):
            x["states"] = _states(x["states"])  # JSON from the builder turns 0: into "0":
    for d in model.get("duties", []):
        if d.get("values"):
            d["values"] = _states(d["values"])
    text = HEADER + "\n" + yaml.dump(model, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=110)
    yaml.safe_load(text)  # never write a file that would not load back
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# What the chatbot uses
# ---------------------------------------------------------------------------

class Plant:
    def __init__(self, path):
        self.path = Path(path)
        self.model = load_model(self.path)
        info = self.model.get("plant", {}) or {}
        self.name = info.get("name", "Plant")
        self.timezone = info.get("timezone", "UTC")
        self.notes = (self.model.get("notes") or "").strip()
        templates = {t.get("id"): t for t in self.model.get("templates", [])}
        self.assets = []
        for a in self.model.get("assets", []):
            tpl = templates.get(a.get("template"), {})
            attrs = [
                Attribute(
                    name=x["name"], tag=x["tag"], unit=x.get("unit", "") or "",
                    description=x.get("description", "") or "", normal_range=x.get("normal_range") or None,
                    trip_high=x.get("trip_high"), states=_states(x.get("states")),
                    role=x.get("role", "") or "", nicknames=x.get("nicknames") or [],
                    open_when=x.get("open_when") or None, open_above=x.get("open_above"),
                )
                for x in merged_attributes(self.model, a) if x.get("tag") and x.get("name")
            ]
            self.assets.append(Asset(
                id=a["id"], name=a.get("name") or a["id"], type=a.get("template") or a.get("type", ""),
                nicknames=a.get("nicknames") or [], attributes=attrs,
                type_name=tpl.get("name", ""), type_nicknames=tpl.get("nicknames") or [],
                location=a.get("location", "") or "", notes=a.get("notes", "") or ""))
        by_id = {a.id: a for a in self.assets}
        self.links = [l for l in self.model.get("links", []) if l.get("from") in by_id and l.get("to") in by_id]
        import routes
        self.duties = routes.load_duties(self.model.get("duties") or [], by_id)

    # -- lookup ----------------------------------------------------------------
    def assets_in(self, text, by_type=True):
        """Every asset named in free text (by name, id or nickname, as whole words).

        A short name inside a longer name of another asset does not count ('product' inside
        'product weighbelt' only names the weighbelt). If no asset name appears, a template
        nickname ('the weighbelt') names every asset of that template.
        """
        text = _norm(text)
        hits = []
        for asset in self.assets:
            for nick in asset.names():
                for m in re.finditer(rf"(?<![\w]){re.escape(nick)}(?![\w])", text):
                    hits.append((m.start(), m.end(), asset))
        hits = [h for h in hits if not any(o[2] is not h[2] and o[0] <= h[0] and h[1] <= o[1]
                                           and o[1] - o[0] > h[1] - h[0] for o in hits)]
        found = []
        for h in sorted(hits, key=lambda h: h[0]):
            if not any(f is h[2] for f in found):
                found.append(h[2])
        if found or not by_type:
            return found
        for asset in self.assets:
            type_names = {_norm(n) for n in [asset.type_name, *asset.type_nicknames] if n}
            if any(_contains_word(text, n) for n in type_names):
                found.append(asset)
        return found

    def find_asset(self, text):
        """The one asset named in free text, or None when none or several are named."""
        found = self.assets_in(text)
        return found[0] if len(found) == 1 else None

    def match_asset(self, text):
        """Like find_asset, but says what went wrong: no asset, or several (ambiguous)."""
        found = self.assets_in(text)
        if not found:
            raise ResolveError(f"No asset matches {text!r}. Known assets: {self.asset_names()}. If the user named "
                               "an asset that is not in this list, tell them it does not exist.")
        if len(found) > 1:
            if not self.assets_in(text, by_type=False):    # only a kind of equipment was named ('compactor 3')
                raise ResolveError(f"{text!r} does not name one asset. Assets of that kind: "
                                   f"{[a.name for a in found]}. Ask the user which one they mean; if they named one "
                                   "that is not in this list, tell them it does not exist.")
            raise ResolveError(f"{text!r} names several assets: {[a.name for a in found]}. Do not pick one "
                               f"yourself: use each of them as a separate signal, or ask the user.")
        return found[0]

    def resolve(self, text, attribute=None):
        """Turn 'compactor 1 amps' (or asset='compactor 1', attribute='amps') into a Signal.

        Refuses instead of guessing: an attribute the asset does not have ('elevator pressure'),
        two attributes at once ('compactor 1 temp amps') or two assets in one signal.
        """
        full = _norm(f"{text} {attribute or ''}")
        # exact tag name given
        for asset in self.assets:
            for attr in asset.attributes:
                if _contains_word(full, _norm(attr.tag)):
                    return Signal(asset, attr)
        asset = self.match_asset(full)
        if not asset.attributes:
            raise ResolveError(f"{asset.name} has no tags assigned in the plant model yet.")
        rest = full
        names = asset.names() | {_norm(n) for n in [asset.type_name, *asset.type_nicknames] if n}
        for nick in sorted(names, key=len, reverse=True):
            rest = re.sub(rf"(?<![\w]){re.escape(nick)}(?![\w])", " ", rest)
        rest = _norm(rest)
        scored = []
        for attr in asset.attributes:
            covered = set()
            for k in attr.keywords():
                for m in re.finditer(rf"(?<![\w]){re.escape(k)}(?![\w])", rest):
                    if len(k) > 1:      # one-letter units ('a', '%') are too easily an ordinary word
                        covered |= set(range(m.start(), m.end()))
            scored.append((len(covered), covered, attr))
        scored.sort(key=lambda s: -s[0])
        best_score, best_cov, best = scored[0]
        has = [a.name for a in asset.attributes]
        if best_score == 0:
            words = [w for w in re.findall(r"[\w%/.]+", rest) if w not in FILLER_WORDS]
            if not words:
                return Signal(asset, asset.primary())
            raise ResolveError(f"{asset.name} has no attribute matching {' '.join(words)!r}. It has: {has}. "
                               f"Do not use another attribute instead: tell the user it is not measured.")
        others = [a.name for sc, cov, a in scored[1:] if sc and not cov <= best_cov]
        if others:
            raise ResolveError(f"{text!r} names more than one attribute of {asset.name}: "
                               f"{[best.name, *others]}. Use one signal per attribute.")
        return Signal(asset, best)

    def asset_names(self):
        return [a.name for a in self.assets]

    def catalog(self):
        """Short text listing of the plant for the LLM's system prompt (names only, no data)."""
        lines = []
        for a in self.assets:
            attrs = ", ".join(f"{x.name} [{x.unit}]" + _limits(x) for x in a.attributes) or "no tags yet"
            nicks = ", ".join(n for n in a.nicknames if _norm(n) != _norm(a.name))
            kind = a.type_name or a.type
            also = f"; also called: {nicks}" if nicks else ""
            line = f"- {a.name} ({kind}{also}): {attrs}"
            if a.notes:
                line += f". Note: {a.notes.strip()}"
            lines.append(line)
        if self.links:
            name = {a.id: a.name for a in self.assets}
            flow = []
            for l in self.links:
                extra = ", ".join(x for x in (l.get("stream"), f"{l['lag_min']} min" if l.get("lag_min") else "",
                                              "recycle" if l.get("recycle") else "") if x)
                flow.append(f"{name[l['from']]} -> {name[l['to']]}" + (f" ({extra})" if extra else ""))
            lines.append("Material flow: " + "; ".join(flow) + ".")
        if self.duties:
            name = {a.id: a.name for a in self.assets}
            rows = []
            for d in self.duties:
                how = "from valve positions" if d.decided_by == "valves" else f"from the selector tag {d.tag}"
                src = f"{name.get(d.source, d.source)} feeds " if d.source else ""
                nick = f" (also: {', '.join(d.nicknames)})" if d.nicknames else ""
                rows.append(f"  {d.name}{nick}: {src}one of {', '.join(name[c] for c in d.candidates)}; which one "
                            f"changes over time, found {how}.")
            lines.append("Duties (switched routes). Use duty_history for which unit had the duty when; put the duty "
                         "name in a signal ('" + self.duties[0].name.lower() + " <attribute>') to follow whichever unit "
                         "had it:\n" + "\n".join(rows))
        if self.notes:
            lines.append("Known relationships:\n" + "\n".join(f"  {n}" for n in self.notes.splitlines() if n.strip()))
        return "\n".join(lines)
