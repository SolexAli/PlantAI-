"""
The plant's semantic layer (plant.yaml) and name resolution.

The chatbot never hardcodes plant names. Everything it knows about assets,
attributes, tags, units and limits comes from the plant file named in
config.yaml. At work that file is swapped for the real semantic layer.

Resolution is done here in plain Python, not by the LLM:
    plant.resolve("compactor 1 amps")  -> Signal(asset=Compactor 1, attribute=Motor Amps)
"""

import re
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


def _norm(text):
    return re.sub(r"\s+", " ", str(text).lower().strip())


def _contains_word(haystack, needle):
    """True if needle appears in haystack as whole word(s)."""
    return re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", haystack) is not None


@dataclass
class Attribute:
    name: str
    tag: str
    unit: str = ""
    description: str = ""
    normal_range: list = None
    trip_high: float = None
    states: dict = None

    def keywords(self):
        words = {_norm(self.name), _norm(self.unit), _norm(self.tag.split(".")[-1])}
        words |= {_norm(w) for w in self.name.split()}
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

    def names(self):
        return {_norm(n) for n in [self.name, self.id, *self.nicknames]}

    def primary(self):
        """The attribute that best says whether the asset is running."""
        for kw in ("amps", "load", "tph", "state"):
            for a in self.attributes:
                if kw in a.keywords():
                    return a
        return self.attributes[0]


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


class Plant:
    def __init__(self, path):
        self.path = Path(path)
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.name = raw.get("plant", {}).get("name", "Plant")
        self.timezone = raw.get("plant", {}).get("timezone", "UTC")
        self.assets = []
        for a in raw["assets"]:
            attrs = [
                Attribute(
                    name=x["name"], tag=x["tag"], unit=x.get("unit", ""),
                    description=x.get("description", ""), normal_range=x.get("normal_range"),
                    trip_high=x.get("trip_high"), states=x.get("states"),
                )
                for x in a.get("attributes", [])
            ]
            self.assets.append(Asset(id=a["id"], name=a["name"], type=a.get("type", ""),
                                     nicknames=a.get("nicknames", []), attributes=attrs))
        self.links = raw.get("links", [])

    # -- lookup ----------------------------------------------------------------
    def find_asset(self, text):
        """Best asset for free text: the longest nickname that appears in it."""
        text = _norm(text)
        best, best_len = None, 0
        for asset in self.assets:
            for nick in asset.names():
                if _contains_word(text, nick) and len(nick) > best_len:
                    best, best_len = asset, len(nick)
        return best

    def resolve(self, text, attribute=None):
        """Turn 'compactor 1 amps' (or asset='compactor 1', attribute='amps') into a Signal."""
        full = _norm(f"{text} {attribute or ''}")
        # exact tag name given
        for asset in self.assets:
            for attr in asset.attributes:
                if _norm(attr.tag) in full:
                    return Signal(asset, attr)
        asset = self.find_asset(full)
        if asset is None:
            raise ResolveError(f"No asset matches {text!r}. Known assets: {self.asset_names()}")
        if len(asset.attributes) == 1:
            return Signal(asset, asset.attributes[0])
        rest = full
        for nick in sorted(asset.names(), key=len, reverse=True):
            rest = re.sub(rf"(?<![\w]){re.escape(nick)}(?![\w])", " ", rest)
        rest = _norm(rest)
        scored = []
        for attr in asset.attributes:
            score = sum(len(k) for k in attr.keywords() if k and _contains_word(rest, k))
            scored.append((score, attr))
        scored.sort(key=lambda s: -s[0])
        if scored[0][0] == 0:
            if not rest:
                return Signal(asset, asset.primary())
            raise ResolveError(
                f"{asset.name} has no attribute matching {rest!r}. "
                f"It has: {[a.name for a in asset.attributes]}")
        return Signal(asset, scored[0][1])

    def asset_names(self):
        return [a.name for a in self.assets]

    def catalog(self):
        """Short text listing of the plant for the LLM's system prompt (names only, no data)."""
        lines = []
        for a in self.assets:
            attrs = ", ".join(f"{x.name} [{x.unit}]" for x in a.attributes)
            nicks = ", ".join(a.nicknames)
            lines.append(f"- {a.name} ({a.type}; also called: {nicks}): {attrs}")
        return "\n".join(lines)
