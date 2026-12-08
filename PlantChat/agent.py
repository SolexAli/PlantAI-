"""
The chat loop: question -> LLM picks function blocks -> Python runs them -> LLM explains.

Every tool call the LLM makes is checked against the schema before it runs:
unknown blocks and missing arguments are sent back to the LLM as errors so it
can fix them, and nothing the LLM writes is ever executed as code.
"""

import json
import re
import time

import pandas as pd

from tools import TOOL_SCHEMAS, ToolError

MAX_ROUNDS = 4

SYSTEM_PROMPT = """You are a process data assistant for the {plant_name}.
You answer questions about plant equipment using ONLY the tools below. Never invent numbers:
every value you mention must come from a tool result. If a tool returns an error, fix the
arguments and call it again, or tell the user what is missing.

The plant:
{catalog}

Time:
- "Now" is {now} ({tz}). History is available from {data_start} to {now}.
- Use PI-style times: '*' is now, '*-7d' is 7 days ago, '*-12h' is 12 hours ago,
  or dates like '2026-11-01 06:00'. "Last week" means start '*-7d', end '*'.
  "Today" or "so far today" means start '*-24h', end '*' (the history ends at midnight).
  "Yesterday" means start '{yesterday}', end '{today}'.
  "All the data", "all history", "since the start" means start 'all' (the history starts {data_start}).
  One day like 2026-11-30 means start '2026-11-30', end '2026-11-30' (a date-only end covers that whole day).
  A month like November 2026 means start '2026-11-01', end '2026-11-30'.

How to answer:
- Refer to equipment in plain words (e.g. 'compactor 1 amps'); the tools resolve names.
- If the user names equipment that is not in the list above, pass their words to the tool anyway.
  Never swap in a different asset. If the tool says it does not exist, tell the user which assets exist.
- For trend/plot/show questions call `trend`. The chart is shown to the user automatically.
- For "when did X trip/stop" call `find_stops` (only_trips=true for trips) with no start to search all history.
- Any signal argument can be a formula of signals with spaces around + - * /, for example
  'compactor 1 amps - compactor 2 amps' for a difference, or 'product tph / elevator amps' for a ratio.
  Write exactly the maths the user asked for: never add scaling such as * 100 on your own.
  "The difference between x and y" = ONE signal 'x - y', e.g. trend with signals ['compactor 1 amps - compactor 2 amps'].
  Never plot x and y separately when the user asked for their difference, sum or ratio.
- "Rolling average", "moving average", "smoothed" = the smoothing argument, e.g. smoothing '1min' or '1h'.
- "Does x correlate with / affect y" = `correlate`. "How long until y responds", "delay", "lag" = find_lag=true.
- "Regression", "model y from a, b and c", "what drives y" = `regression` with inputs [a, b, c] and output y.
- "Which curve fits best", "compare linear, log, exponential" = `compare_fits` (leave models empty for all).
- For correlate, regression and compare_fits with no period given, use start '*-30d'.
- Statistics such as r, R², coefficients and errors come only from tool results. Quote them, never estimate them.
- Write plain text with ordinary symbols (×, ², ·). Never use LaTeX such as $...$ or \\times.
- Describe only what the tool actually did: the period and the lines in its result. If that is not what the
  user asked for, call the tool again with corrected arguments instead of describing it as if it were.
- After the tool results arrive, answer in a few short sentences or a short list with times and units.
  Point out anything abnormal: a minimum or maximum well outside the normal range, values near a
  trip limit, or missing data. Do not call something normal if its minimum or maximum is far outside the range.
"""


def _strip_think(text):
    return _plain_maths(re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip())


def _plain_maths(text):
    """Small models write LaTeX ($x \\times y$) even when told not to; the chat shows plain text."""
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", text)
    for latex, plain in (("\\left", ""), ("\\right", ""), ("\\times", "×"), ("\\cdot", "·"), ("\\%", "%"),
                         ("\\approx", "≈"), ("\\leq", "≤"), ("\\geq", "≥"), ("\\le", "≤"), ("\\ge", "≥"),
                         ("\\pm", "±"), ("\\,", " "), ("^{2}", "²"), ("^2", "²")):
        text = text.replace(latex, plain)
    text = re.sub(r"\$\$(.+?)\$\$", r"\1", text, flags=re.S)
    text = re.sub(r"(?<![\w$])\$([^$\n]+?)\$(?![\w])", r"\1", text)   # $...$ but not prices like $5
    return text


class Agent:
    def __init__(self, llm, toolbox):
        self.llm = llm
        self.tb = toolbox
        self.schemas = {t["function"]["name"]: t["function"] for t in TOOL_SCHEMAS}
        self.reset()

    def system_prompt(self):
        src, plant = self.tb.src, self.tb.plant
        now = src.now()
        today = now.normalize()
        start = getattr(src, "data_start", None)
        return SYSTEM_PROMPT.format(
            plant_name=plant.name, catalog=plant.catalog(), tz=src.tz,
            now=now.strftime("%Y-%m-%d %H:%M"),
            data_start=start.strftime("%Y-%m-%d") if start is not None else "unknown",
            today=today.strftime("%Y-%m-%d"),
            yesterday=(today - pd.Timedelta("1D")).strftime("%Y-%m-%d"),
        )

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt()}]

    # -- validation of one planned call ---------------------------------------------
    def _validate(self, call):
        name = call.get("name")
        if name not in self.schemas:
            raise ToolError(f"Unknown tool {name!r}. Available: {list(self.schemas)}")
        params = self.schemas[name]["parameters"]
        args = {k: v for k, v in (call.get("arguments") or {}).items()
                if k in params["properties"] and v not in (None, "")}
        missing = [k for k in params.get("required", []) if k not in args]
        if missing:
            raise ToolError(f"{name} needs {missing}.")
        # small models sometimes send "true" for true or one string for a list: fix the types
        for key, val in list(args.items()):
            kind = params["properties"][key].get("type")
            if kind == "array" and isinstance(val, str):
                args[key] = [val]
            elif kind == "boolean" and isinstance(val, str):
                args[key] = val.strip().lower() in ("true", "yes", "1")
            elif kind == "string" and not isinstance(val, str):
                args[key] = str(val)
        return name, args

    def ask(self, question):
        """Answer one user message. Returns {'answer', 'charts', 'trace', 'seconds'}."""
        t0 = time.time()
        self.messages.append({"role": "user", "content": question})
        charts, trace = [], []
        tools = list(TOOL_SCHEMAS)
        for round_no in range(MAX_ROUNDS + 1):
            reply = self.llm.chat(self.messages, tools=tools if round_no < MAX_ROUNDS else None)
            if not reply["tool_calls"]:
                answer = _strip_think(reply["content"]) or "(no answer)"
                self.messages.append({"role": "assistant", "content": answer})
                return {"answer": answer, "charts": charts, "trace": trace,
                        "seconds": round(time.time() - t0, 1)}
            self.messages.append({"role": "assistant", "content": reply["content"],
                                  "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                                 for c in reply["tool_calls"]]})
            for call in reply["tool_calls"]:
                step = {"tool": call.get("name"), "arguments": call.get("arguments")}
                try:
                    name, args = self._validate(call)
                    result, pngs = getattr(self.tb, name)(**args)
                    charts.extend(pngs)
                    step["ok"] = True
                except ToolError as exc:
                    result = {"error": str(exc)}
                    step["ok"] = False
                    step["error"] = str(exc)
                except Exception as exc:  # a bug in a block: report it, don't crash the chat
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                    step["ok"] = False
                    step["error"] = result["error"]
                trace.append(step)
                self.messages.append({"role": "tool", "tool_name": call.get("name"),
                                      "content": json.dumps(result, default=str)})
        return {"answer": "I could not finish that within the step limit.", "charts": charts,
                "trace": trace, "seconds": round(time.time() - t0, 1)}
