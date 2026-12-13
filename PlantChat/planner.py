"""
Chaining function blocks: step references, multi-step plans, safe arithmetic and the
simple/complex router. No plant knowledge and no language model in here.

Every block call gets a step id ('s1', 's2', ... or the id the model gave it in a plan).
A later call can use an earlier result as an argument with a reference:

    "$s1.last_event.stopped_at"        one value
    "$s1.events[0].stopped_at"         the first event's stop time
    "$s1.events[*].stopped_at"         a list: every event's stop time
    "$s1.events"                       the whole list (event_window takes it as is)
    "$s1.last_event.stopped_at - 2h"   a time two hours before it

A whole-string reference becomes the value itself (a number, a list, ...). A reference
inside a longer string is replaced by its text. So values flow from block to block in
Python and are never copied, rounded or invented by the language model.
"""

import ast
import json
import math
import re

import numpy as np
import pandas as pd

REF = re.compile(r"\$([A-Za-z_]\w*)((?:\.[A-Za-z_]\w*|\[(?:-?\d+|\*)\])*)")
_WHOLE = re.compile(r"\s*" + REF.pattern + r"\s*")
_TIME_SHIFT = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?)\s*([+-])\s*(\d+(?:\.\d+)?)\s*"
                         r"(s|sec|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?|w|weeks?)\s*$", re.I)


class PlanError(ValueError):
    """A plan or a reference the model can fix."""


# -- references ------------------------------------------------------------------------
def _walk(value, path, ref):
    """Follow '.key', '[0]', '[*]' through dicts and lists."""
    for m in re.finditer(r"\.([A-Za-z_]\w*)|\[(-?\d+|\*)\]", path):
        key, idx = m.group(1), m.group(2)
        if isinstance(value, list) and key is not None and value and isinstance(value[0], dict):
            # '$s1.events.stopped_at' = every item's stopped_at (a forgiving form of [*])
            value = [v.get(key) for v in value if isinstance(v, dict)]
            continue
        if key is not None:
            if not isinstance(value, dict) or key not in value:
                have = sorted(value) if isinstance(value, dict) else type(value).__name__
                raise PlanError(f"{ref}: there is no {key!r} here. Available: {have}")
            value = value[key]
        elif idx == "*":
            if not isinstance(value, list):
                raise PlanError(f"{ref}: [*] needs a list, this is a {type(value).__name__}")
            value = list(value)
            rest = path[m.end():]
            return [_walk(v, rest, ref) for v in value] if rest else value
        else:
            if not isinstance(value, list):
                raise PlanError(f"{ref}: [{idx}] needs a list, this is a {type(value).__name__}")
            try:
                value = value[int(idx)]
            except IndexError:
                raise PlanError(f"{ref}: the list has only {len(value)} items")
    return value


def lookup(ref_id, path, store):
    if ref_id not in store:
        known = ", ".join(store) or "none yet"
        raise PlanError(f"${ref_id} is not a step of this conversation (steps so far: {known}). Use the id of a step "
                        "that has already run.")
    return _walk(store[ref_id], path, f"${ref_id}{path}")


def shift_time(text):
    """'2026-11-30 14:05 - 2h' -> '2026-11-30 12:05'. Other text is returned unchanged."""
    if not isinstance(text, str):
        return text
    m = _TIME_SHIFT.match(text)
    if not m:
        return text
    base, sign, amount, unit = m.groups()
    u = unit.lower()[0]
    delta = pd.Timedelta(**{{"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}[u]: float(amount)})
    t = pd.Timestamp(base) + (delta if sign == "+" else -delta)
    return t.strftime("%Y-%m-%d %H:%M")


def resolve(value, store, used):
    """Replace references in a value (any nesting). `used` collects the step ids that were read."""
    if isinstance(value, str):
        whole = _WHOLE.fullmatch(value)
        if whole:
            used.add(whole.group(1))
            return lookup(whole.group(1), whole.group(2), store)
        if "$" not in value:
            return value

        def text(m):
            used.add(m.group(1))
            v = lookup(m.group(1), m.group(2), store)
            if isinstance(v, (dict, list)):
                raise PlanError(f"{m.group(0)} is a {type(v).__name__}; inside a longer text only single values "
                                "can be used")
            return str(v)
        return shift_time(REF.sub(text, value))
    if isinstance(value, list):
        return [resolve(v, store, used) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, store, used) for k, v in value.items()}
    return value


def references(value):
    """Step ids a value refers to, without resolving."""
    found = set()
    if isinstance(value, str):
        found |= {m.group(1) for m in REF.finditer(value)}
    elif isinstance(value, list):
        for v in value:
            found |= references(v)
    elif isinstance(value, dict):
        for v in value.values():
            found |= references(v)
    return found


# -- plans --------------------------------------------------------------------------------
def check_plan(steps, blocks, known_ids):
    """Static checks before anything runs: known blocks, unique ids, references only backwards.
    Returns a list of problems (empty = fine)."""
    problems = []
    if not isinstance(steps, list) or not steps:
        return ["steps must be a non-empty list of {id, block, args}"]
    if len(steps) > 12:
        problems.append(f"{len(steps)} steps is too many; use at most 12")
    seen = set(known_ids)
    for i, st in enumerate(steps):
        if not isinstance(st, dict):
            problems.append(f"step {i + 1} is not an object with id, block and args")
            continue
        sid, block = st.get("id"), st.get("block") or st.get("name")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z_]\w*", sid or ""):
            problems.append(f"step {i + 1}: id must be a short name like 'stops' or 's1', got {sid!r}")
        elif sid in seen:
            problems.append(f"step {i + 1}: id {sid!r} is already used; pick a new one")
        if block not in blocks:
            problems.append(f"step {i + 1}: unknown block {block!r}. Available: {sorted(blocks)}")
        args = st.get("args", st.get("arguments", {}))
        if not isinstance(args, dict):
            problems.append(f"step {i + 1}: args must be an object")
            args = {}
        for ref in sorted(references(args)):
            if ref not in seen:
                problems.append(f"step {i + 1} ({sid}): ${ref} is not an earlier step. A step can only use the "
                                "results of steps before it")
        if isinstance(sid, str):
            seen.add(sid)
    return problems


def normalize_steps(steps):
    """Small models write steps in several shapes: accept {id, block|name|tool, args|arguments}."""
    if isinstance(steps, str):
        try:
            steps = json.loads(steps)
        except json.JSONDecodeError:
            raise PlanError("steps is not valid JSON")
    if isinstance(steps, dict) and "steps" in steps:
        steps = steps["steps"]
    out = []
    for st in steps or []:
        if isinstance(st, dict):
            st = dict(st)
            st["block"] = st.get("block") or st.get("name") or st.get("tool")
            args = st.get("args", st.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            st["args"] = args
        out.append(st)
    return out


# -- keeping tool results short for the model ---------------------------------------------
def summarize(result, limit=3500, ref_id=None):
    """A copy of a block result that fits in `limit` characters of JSON: long lists keep their
    first and last items, with a note that the whole list is still available by reference."""
    text = json.dumps(result, default=str)
    if len(text) <= limit or not isinstance(result, dict):
        return result
    out = dict(result)
    lists = sorted(((k, v) for k, v in out.items() if isinstance(v, list) and len(v) > 6),
                   key=lambda kv: -len(json.dumps(kv[1], default=str)))
    for key, val in lists:
        out[key] = val[:3] + [f"... {len(val) - 6} more ..."] + val[-3:]
        where = f" as ${ref_id}.{key}" if ref_id else ""
        out.setdefault("shortened", []).append(f"{key}: {len(val)} items, only the first and last 3 shown here; "
                                               f"every item is still available to later steps{where}")
        if len(json.dumps(out, default=str)) <= limit:
            return out
    for key, val in list(out.items()):
        if isinstance(val, str) and len(val) > 400:
            out[key] = val[:400] + " ..."
    return out


# -- safe arithmetic on step results --------------------------------------------------------
def _num(v):
    """A number from a value: 12.3, '12.3 A', '45 min' (minutes), '2.5 h' (-> minutes), True."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*(min|h|days)?\b", v)
        if m:
            x = float(m.group(1))
            return x * {"h": 60, "days": 1440}.get(m.group(2), 1) if m.group(2) else x
    raise PlanError(f"{v!r} is not a number")


def _flat(args):
    out = []
    for a in args:
        if isinstance(a, (list, tuple)):
            out.extend(_num(x) for x in a if x is not None and not (isinstance(x, str) and x.startswith("...")))
        else:
            out.append(_num(a))
    return out


def _std(*a):
    v = _flat(a)
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


CALC_FUNCTIONS = {
    "abs": lambda x: abs(_num(x)), "round": lambda x, n=2: round(_num(x), int(_num(n))),
    "sqrt": lambda x: math.sqrt(_num(x)), "log": lambda x: math.log(_num(x)), "ln": lambda x: math.log(_num(x)),
    "log10": lambda x: math.log10(_num(x)), "exp": lambda x: math.exp(_num(x)),
    "min": lambda *a: min(_flat(a)), "max": lambda *a: max(_flat(a)), "sum": lambda *a: sum(_flat(a)),
    "mean": lambda *a: float(np.mean(_flat(a))), "avg": lambda *a: float(np.mean(_flat(a))),
    "median": lambda *a: float(np.median(_flat(a))), "std": _std,
    "count": lambda *a: float(len(_flat(a))), "len": lambda *a: float(len(_flat(a))),
}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b}


def calculate(expression, values):
    """Evaluate arithmetic like 'v1 / v2 * 100' or 'mean(v1)'. values: {name: number or list}.
    Only numbers, + - * / ** %, parentheses and CALC_FUNCTIONS are allowed: nothing else runs."""
    try:
        tree = ast.parse(str(expression), mode="eval")
    except SyntaxError:
        raise PlanError(f"Cannot read the expression {expression!r}. Use numbers, references, + - * / ( ) and "
                        f"functions {sorted(CALC_FUNCTIONS)}.")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise PlanError(f"Unknown name {node.id!r} in the expression. Use $step.field references.")
            v = values[node.id]
            return v if isinstance(v, list) else _num(v)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = _num(ev(node.operand))
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = ev(node.left), ev(node.right)
            if isinstance(a, list) or isinstance(b, list):
                raise PlanError("Use mean(), sum(), min(), max() or count() to turn a list into one number first.")
            try:
                return _BIN[type(node.op)](a, b)
            except ZeroDivisionError:
                raise PlanError("Division by zero in the expression.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALC_FUNCTIONS \
                and not node.keywords:
            try:
                return CALC_FUNCTIONS[node.func.id](*[ev(a) for a in node.args])
            except (ValueError, TypeError) as exc:
                raise PlanError(f"{node.func.id}(): {exc}")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(e) for e in node.elts]
        raise PlanError(f"{ast.unparse(node)!r} is not allowed in an expression.")

    out = ev(tree)
    if isinstance(out, list):
        raise PlanError("The expression gives a list, not one number. Wrap it in mean(), sum(), max() ...")
    if not math.isfinite(out):
        raise PlanError("The result is not a finite number.")
    return out


# questions about a cause: the answer is in other signals than the one the question names
WHY = re.compile(r"\broot cause\b|\bwhy (?:did|do|does|is|are|was|were|has|have|had|would)\b|\bwhat (?:has |had |is |was )?"
                 r"caus(?:ed|es|ing)\b|\b(?:cause of|reason for|reason why|explain why)\b|\binvestigat"
                 r"|\bwhat (?:is|was|went|'s) wrong with\b|\bwhat's wrong with\b", re.I)


# -- simple or complex? ------------------------------------------------------------------------
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
          r"(?:\s+\d{4})?")
_COMPLEX = [
    r"\b(?:before|after|around|during|leading up to|ahead of|prior to)\s+(?:each|every|all|the last|the first|"
    r"the latest|those|these|the)\s+(?:[\w-]+\s+){0,3}(?:trips?|stops?|events?|excursions?|shutdowns?|outages?|spikes?)",
    r"\beach time\b|\bevery time\b|\bwhenever\b",
    r"\bthen (?:check|compare|calculate|find|use|work out|look at|see if|see whether|count|rank)\b|\bafter that\b"
    r"|\bnext,|\bfor each of (?:them|those|these)\b|\busing (?:that|those|these|the result)",
    WHY.pattern,
    r"\bcompare\b.*\b(?:with|to|against|vs\.?|versus)\b|\bversus\b|\bvs\.?\b|\bpercent(?:age)? change\b|% change",
    rf"\bcompare\b.*\b{_MONTH}\b.*\band\s+{_MONTH}\b",
    r"\bpercentiles?\b|\bdistribution\b|\bhistogram\b|\bP\d{1,2}\b|\bspread\b",
    r"\bexcursions?\b|\bepisodes?\b|\bhow many times\b.*\b(?:above|below|over|under|exceed)",
    r"\bwhen (?:was|were|did)\b.*\b(?:above|below|over|under|exceed)", r"\bstep change\b|\blevel shift\b|"
                                                                        r"\bchange ?points?\b|\bwhen did .* change\b",
    r"\brank\b|\branking\b|\bwhich (?:\w+ ){0,3}(?:has|had|was|ran|is)\b.*\b(?:most|highest|lowest|least|best|worst)\b",
    r"\bstep by step\b|\bthink (?:hard|carefully)\b|\bin detail\b|\bdeep dive\b|\banaly[sz]e\b.*\band\b",
    r"\bratio of the\b|\bdivided by the average\b|\bas a (?:percent|percentage|fraction) of\b",
]


# open "is anything wrong?" questions: a health scan, split equipment by equipment
_SCAN = [
    r"\bhealth ?(?:check|scan|report|status)\b|\b(?:full|plant|equipment|circuit)[- ](?:scan|check ?up|review)\b",
    r"\b(?:anything|something|what(?:'s| is)?|any(?:thing)?) (?:\w+ ){0,2}(?:abnormal|unusual|odd|strange|wrong|weird"
    r"|out of the ordinary)\b",
    r"\b(?:find|spot|see|notice|flag|report)\b.{0,30}\b(?:abnormal|unusual|anomal\w*|problems?|issues?)\b",
    r"\bany (?:problems|issues|anomal\w+|abnormalit\w+)\b|\banomal(?:y|ies)\b",
    r"\bhow (?:is|was|are|were) (?:the |my |our )?(?:plant|circuit|equipment)\b.{0,20}\b(?:doing|running|going)\b",
]


def route(question):
    """'scan' for open health-check questions, 'complex' when the question needs several chained steps or
    deeper reasoning, else 'simple'. Returns (mode, reason)."""
    q = question.strip()
    m = WHY.search(q)
    if m and not re.search(r"\bhealth ?(?:check|scan|report|status)\b|\bfull scan\b", q, re.I):
        return "complex", f"a question about a cause: matched {m.group(0)!r}"
    for pat in _SCAN:
        m = re.search(pat, q, re.I)
        if m:
            return "scan", f"health scan: matched {m.group(0)!r}"
    for pat in _COMPLEX:
        m = re.search(pat, q, re.I)
        if m:
            return "complex", f"matched {m.group(0)!r}"
    words = len(re.findall(r"\w+", q))
    if words > 35:
        return "complex", f"long question ({words} words)"
    if q.count("?") >= 2:
        return "complex", "several questions in one"
    return "simple", "one direct question"
