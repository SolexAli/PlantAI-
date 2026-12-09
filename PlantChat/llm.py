"""
The one place that talks to a language model.

The rest of the app only uses LLM.chat(messages, tools) and gets back a dict:
    {"content": "text", "tool_calls": [{"name": "trend", "arguments": {...}}, ...]}
To try another model or runtime, change config.yaml or add another adapter class here.
"""

import json
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    """Local model served by Ollama (https://ollama.com). Uses only the standard library."""

    def __init__(self, model="qwen3:8b", url="http://localhost:11434", temperature=0.2,
                 think=False, num_ctx=8192, timeout=300):
        self.model = model
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.think = think
        self.num_ctx = num_ctx
        self.timeout = timeout

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Ollama returned {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
        except urllib.error.URLError as exc:
            raise LLMError(f"Cannot reach Ollama at {self.url} ({exc.reason}). "
                           "Is Ollama running? Start it from the Start menu or run: ollama serve")

    def check(self):
        """Raise LLMError with a helpful message if the server or model is missing."""
        req = urllib.request.Request(self.url + "/api/tags")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                names = [m["name"] for m in json.loads(resp.read())["models"]]
        except Exception as exc:
            raise LLMError(f"Cannot reach Ollama at {self.url} ({exc}). Install it from https://ollama.com "
                           "or start it with: ollama serve")
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            raise LLMError(f"Model {self.model!r} is not pulled yet. Run: ollama pull {self.model}  "
                           f"(installed: {names or 'none'})")

    def warmup(self):
        """Load the model into memory now (an empty request makes Ollama load it)."""
        self._post("/api/generate", {"model": self.model, "keep_alive": "30m", "options": {"num_ctx": self.num_ctx}})

    def chat(self, messages, tools=None):
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        if tools:
            body["tools"] = tools
        msg = self._post("/api/chat", body).get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_unparsed": args}
            calls.append({"name": fn.get("name"), "arguments": args})
        return {"content": (msg.get("content") or "").strip(), "tool_calls": calls}


def make_llm(cfg):
    kind = cfg.get("provider", "ollama").lower()
    if kind == "ollama":
        return OllamaLLM(model=cfg.get("model", "qwen3:8b"), url=cfg.get("url", "http://localhost:11434"),
                         temperature=cfg.get("temperature", 0.2), think=cfg.get("think", False),
                         num_ctx=cfg.get("num_ctx", 8192))
    raise ValueError(f"Unknown LLM provider {kind!r}")
