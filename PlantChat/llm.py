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
                 think="auto", num_ctx=32768, timeout=900, num_predict=-1):
        self.model = model
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.think = think          # True, False, or "auto": the agent turns it on for complex questions
        self.num_ctx = int(num_ctx)  # Qwen3 8B's native context is 32768 tokens
        self.timeout = timeout
        self.num_predict = num_predict   # -1 = no cap: the model may think until the context is full

    def _post(self, path, body, retry=True):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Ollama returned {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
        except urllib.error.URLError as exc:
            server = getattr(self, "server", None)
            if retry and server is not None and server.bundled:
                server.start()         # our server is gone (another PlantChat window that started it was closed)
                return self._post(path, body, retry=False)
            raise LLMError(f"Cannot reach Ollama at {self.url} ({exc.reason}). "
                           "Is the model server running? Restart PlantChat, or run Setup.cmd in the project folder.")

    def check(self):
        """Raise LLMError with a helpful message if the server or model is missing."""
        req = urllib.request.Request(self.url + "/api/tags")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                names = [m["name"] for m in json.loads(resp.read())["models"]]
        except Exception as exc:
            raise LLMError(f"Cannot reach the model server at {self.url} ({exc}). "
                           "Run Setup.cmd in the project folder (it sets up the model), then restart PlantChat.")
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            raise LLMError(f"Model {self.model!r} is not set up yet. Run Setup.cmd in the project folder  "
                           f"(found: {names or 'none'})")

    def warmup(self):
        """Load the model into memory now (an empty request makes Ollama load it)."""
        self._post("/api/generate", {"model": self.model, "keep_alive": "30m", "options": {"num_ctx": self.num_ctx}})

    def thinks(self, wanted):
        """Whether a request thinks: the config wins when it is true/false, 'auto' follows the agent."""
        if isinstance(self.think, bool):
            return self.think
        return bool(wanted)

    def chat(self, messages, tools=None, think=None):
        """think: True/False for this request (used when the config says 'auto')."""
        thinking = self.thinks(think)
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": thinking,
            "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        if tools:
            body["tools"] = tools
        reply = self._post("/api/chat", body)
        msg = reply.get("message", {})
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
        return {"content": (msg.get("content") or "").strip(), "tool_calls": calls,
                "thinking": (msg.get("thinking") or "").strip(), "think": thinking,
                "tokens": {"prompt": reply.get("prompt_eval_count"), "output": reply.get("eval_count"),
                           "seconds": round((reply.get("total_duration") or 0) / 1e9, 1)}}


def make_llm(cfg):
    from model_server import pick_num_ctx
    kind = cfg.get("provider", "ollama").lower()
    if kind == "ollama":
        return OllamaLLM(model=cfg.get("model", "qwen3:8b"), url=cfg.get("url", "http://localhost:11434"),
                         temperature=cfg.get("temperature", 0.2), think=cfg.get("think", "auto"),
                         num_ctx=pick_num_ctx(cfg.get("num_ctx", "auto")), timeout=cfg.get("timeout", 900),
                         num_predict=cfg.get("num_predict", -1))
    raise ValueError(f"Unknown LLM provider {kind!r}")
