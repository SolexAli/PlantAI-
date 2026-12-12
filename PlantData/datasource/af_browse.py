"""
Browse PI AF (Asset Framework) and turn a piece of it into a PlantChat circuit draft.

    children(system, database, path)   -> the child elements and the attributes of one element
    to_model(system, database, path)   -> a plant model (format 2, as the builder edits) made from the
                                          element and its children: AF element templates become
                                          equipment templates, elements become assets, attributes
                                          that point at a PI tag become the asset's signals.

The draft is a start, not the finished semantic layer: nicknames, normal ranges, roles and
links are added in the Plant builder. Nothing plant-specific is written anywhere but the
circuit file on the work laptop (circuits_dir, kept out of git).
"""

import re

from . import afsdk

RUNNING_WORDS = re.compile(r"\b(amps?|current|load|kw|power|speed|rpm|running|run status|status|state|on/off)\b", re.I)


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "x"


def _pick(collection, name):
    for item in collection:
        if str(item.Name).lower() == str(name).lower():
            return item
    return None


def open_database(system=None, database=None):
    """(PISystem, AFDatabase); the defaults of this PC when not given."""
    sdk = afsdk.load()
    systems = sdk.AF.PISystems()
    s = _pick(systems, system) if system else systems.DefaultPISystem
    if s is None:
        raise ValueError(f"AF server {system!r} is not known on this PC." if system else
                         "This PC has no default AF server. Pick one on the Data source page.")
    s.Connect()
    db = _pick(s.Databases, database) if database else s.Databases.DefaultDatabase
    if db is None:
        raise ValueError(f"AF database {database!r} not found on {s.Name}." if database else
                         f"{s.Name} has no default AF database. Pick one.")
    return s, db


def _element(db, path):
    el, coll = None, db.Elements
    for name in path or []:
        el = _pick(coll, name)
        if el is None:
            raise KeyError(f"No element {name!r} under {'/'.join(path[:path.index(name)]) or 'the database'}")
        coll = el.Elements
    return el, coll


def _get(obj, *names):
    for n in names:
        try:
            obj = getattr(obj, n)
        except Exception:
            return None
        if obj is None:
            return None
    return obj


def tag_of(attr):
    """The PI tag an AF attribute reads, or None (static values, formulas, tables...)."""
    point = _get(attr, "DataReference", "PIPoint")
    if point is not None:
        try:
            return str(point.Name)
        except Exception:
            pass
    plugin = str(_get(attr, "DataReferencePlugIn", "Name") or "")
    config = str(_get(attr, "ConfigString") or "")
    if plugin and plugin.lower() != "pi point":
        return None
    m = re.match(r"^\\\\[^\\]+\\([^;?%]+)", config)        # \\server\TAG;ReadOnly=False
    return m.group(1).strip() if m else None


def states_of(attr):
    enum = _get(attr, "TypeQualifier")
    values = getattr(enum, "Values", None) or (enum if enum is not None and hasattr(enum, "__iter__") else None)
    out = {}
    try:
        for v in values or []:
            if getattr(v, "Name", None) is not None and getattr(v, "Value", None) is not None:
                out[int(v.Value)] = str(v.Name)
    except Exception:
        return None
    return out or None


def _attributes(el, prefix=""):
    """Every attribute of an element (child attributes as 'Parent|Child'), with its tag, unit and states."""
    out = []
    for a in el.Attributes or []:
        name = f"{prefix}{a.Name}"
        item = {"name": name, "tag": tag_of(a), "unit": str(_get(a, "DefaultUOM", "Abbreviation") or ""),
                "description": str(_get(a, "Description") or "")}
        states = states_of(a)
        if states:
            item["states"] = states
        out.append(item)
        try:
            if a.Attributes is not None and a.Attributes.Count:
                out += _attributes(a, f"{name}|")
        except Exception:
            pass
    return out


def children(system=None, database=None, path=None):
    """One level of the AF tree: the element at `path` (a list of names) and its child elements."""
    s, db = open_database(system, database)
    el, coll = _element(db, path)
    kids = []
    for c in coll:
        try:
            has = bool(c.HasChildren)
        except Exception:
            has = True
        kids.append({"name": str(c.Name), "template": str(_get(c, "Template", "Name") or ""),
                     "description": str(_get(c, "Description") or ""), "has_children": has})
    attrs = _attributes(el) if el is not None else []
    return {"system": str(s.Name), "database": str(db.Name), "path": list(path or []),
            "children": kids, "attributes": attrs, "tags": sum(1 for a in attrs if a["tag"])}


def _guess_role(name, states):
    if states:
        return "state"
    return "running" if RUNNING_WORDS.search(name) else "process"


def to_model(system=None, database=None, path=None, depth=3, name=None):
    """A plant model draft from the element at `path` and its children (up to `depth` levels down)."""
    s, db = open_database(system, database)
    root, _ = _element(db, path)
    if root is None:
        raise ValueError("Pick an element (not the whole database) to make a circuit from.")
    templates, assets, ids = {}, [], set()

    def visit(el, level, where):
        attrs = [a for a in _attributes(el) if a["tag"]]
        if attrs:
            tname = str(_get(el, "Template", "Name") or "") or f"{el.Name} type"
            tid = _slug(tname)
            tpl = templates.setdefault(tid, {"id": tid, "name": tname, "nicknames": [], "description":
                                             str(_get(el, "Template", "Description") or ""), "attributes": []})
            have = {a["name"] for a in tpl["attributes"]}
            for a in attrs:
                if a["name"] not in have:
                    t = {"name": a["name"], "unit": a["unit"], "role": _guess_role(a["name"], a.get("states"))}
                    if a.get("states"):
                        t["states"] = a["states"]
                    if a["description"]:
                        t["description"] = a["description"]
                    tpl["attributes"].append(t)
                    have.add(a["name"])
            aid, n = _slug(el.Name).upper(), 2
            base = aid
            while aid in ids:
                aid, n = f"{base}_{n}", n + 1
            ids.add(aid)
            assets.append({"id": aid, "name": str(el.Name), "template": tid, "nicknames": [],
                           "location": where, "pos": [40 + 240 * (len(assets) % 5), 80 + 160 * (len(assets) // 5)],
                           "attributes": [{"name": a["name"], "tag": a["tag"]} for a in attrs]})
        if level < depth:
            for c in el.Elements:
                visit(c, level + 1, f"{where}\\{c.Name}")

    visit(root, 0, "\\".join([str(s.Name), str(db.Name), *map(str, path)]))
    if not assets:
        raise ValueError(f"No attribute under {root.Name} (down to {depth} levels) points at a PI tag.")
    return {"format": 2,
            "plant": {"name": name or str(root.Name),
                      "af": {"system": str(s.Name), "database": str(db.Name), "path": list(map(str, path))}},
            "templates": list(templates.values()), "assets": assets, "links": [],
            "notes": f"Imported from PI AF ({s.Name} / {db.Name} / {' / '.join(map(str, path))}). "
                     f"Add nicknames, normal ranges and links in the Plant builder."}
