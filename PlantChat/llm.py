"""
The one place that talks to a language model.

The rest of the app only uses LLM.chat(messages, tools) and gets back a dict:
    {"content": "text", "tool_calls": [{"name": "trend", "arguments": {...}}, ...]}
The default is the project's own llama-server (LlamaServerLLM); OllamaLLM stays for an Ollama
installed on the PC. To try another model or runtime, change config.yaml or add an adapter here.
"""

import json
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    """A model served by an installed Ollama (provider: ollama, server: external). Standard library only."""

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


class LlamaServerLLM:
    """A model served by llama.cpp's llama-server (or any OpenAI-compatible server), through its
    /v1/chat/completions. Uses only the standard library.

    The app keeps its messages in Ollama's shape (tool calls with arguments as a dict, tool results
    with tool_name); they are turned into the OpenAI shape here. llama-server, started with --jinja,
    applies the model's own chat template and constrains each tool call's arguments to the tool's
    JSON schema, so run_plan's plans stay schema-checked as before.

    gpt-oss always reasons before it answers; think=True/False picks its reasoning effort."""

    def __init__(self, model="gpt-oss-20b", url="http://127.0.0.1:11435", temperature=1.0, think="auto",
                 num_ctx=16384, timeout=900, num_predict=-1, effort=None, top_p=None):
        self.model = model
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.think = think
        self.num_ctx = int(num_ctx)
        self.timeout = timeout
        self.num_predict = num_predict
        self.effort = {"on": "medium", "off": "low", **(effort or {})}     # reasoning effort when thinking / not

    def _request(self, path, body=None, timeout=None, retry=True):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8") if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code == 503 and retry:          # still loading the model
                self.warmup()
                return self._request(path, body, timeout, retry=False)
            raise LLMError(f"The model server returned {exc.code}: {detail}")
        except urllib.error.URLError as exc:
            server = getattr(self, "server", None)
            if retry and server is not None and server.bundled:
                server.start()         # our server is gone (another PlantChat window that started it was closed)
                self.warmup()
                return self._request(path, body, timeout, retry=False)
            raise LLMError(f"Cannot reach the model server at {self.url} ({exc.reason}). "
                           "Restart PlantChat, or run Setup.cmd in the project folder.")

    def check(self):
        """Raise LLMError with a helpful message if the server does not answer."""
        from model_server import health
        if health(self.url, timeout=5) is None:
            raise LLMError(f"Cannot reach the model server at {self.url}. "
                           "Run Setup.cmd in the project folder (it sets up the model), then restart PlantChat.")

    def warmup(self, wait=900):
        """Wait until the server has loaded the model (llama-server loads it when it starts)."""
        from model_server import ModelServerError, wait_ready
        try:
            wait_ready(self.url, wait)
        except ModelServerError as exc:
            raise LLMError(str(exc))

    def thinks(self, wanted):
        if isinstance(self.think, bool):
            return self.think
        return bool(wanted)

    @staticmethod
    def openai_messages(messages):
        """Ollama-shaped messages -> OpenAI-shaped: tool calls get ids, results point back at them."""
        out, pending = [], []
        for n, m in enumerate(messages):
            m = dict(m)
            if m.get("role") == "assistant" and m.get("tool_calls"):
                calls = []
                for i, c in enumerate(m["tool_calls"]):
                    fn = c.get("function", c)
                    args = fn.get("arguments") or {}
                    cid = c.get("id") or f"call_{n}_{i}"
                    calls.append({"id": cid, "type": "function", "function": {
                        "name": fn.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args)}})
                pending = [(c["id"], c["function"]["name"]) for c in calls]
                m["tool_calls"] = calls
                m["content"] = m.get("content") or ""
            elif m.get("role") == "tool":
                name = m.pop("tool_name", None)
                if not m.get("tool_call_id"):
                    hit = next((p for p in pending if p[1] == name), pending[0] if pending else None)
                    if hit:
                        pending.remove(hit)
                    m["tool_call_id"] = hit[0] if hit else f"call_{n}"
            m.pop("thinking", None)
            out.append(m)
        return out

    def chat(self, messages, tools=None, think=None):
        thinking = self.thinks(think)
        body = {"model": self.model, "messages": self.openai_messages(messages), "stream": False,
                "temperature": self.temperature,
                "chat_template_kwargs": {"reasoning_effort": self.effort["on" if thinking else "off"]}}
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.num_predict and int(self.num_predict) > 0:
            body["max_tokens"] = int(self.num_predict)
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        t = time.time()
        reply = self._request("/v1/chat/completions", body)
        msg = (reply.get("choices") or [{}])[0].get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_unparsed": args}
            calls.append({"name": fn.get("name"), "arguments": args})
        usage = reply.get("usage") or {}
        return {"content": (msg.get("content") or "").strip(), "tool_calls": calls,
                "thinking": (msg.get("reasoning_content") or "").strip(), "think": thinking,
                "tokens": {"prompt": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
                           "seconds": round(time.time() - t, 1)}}


def make_llm(cfg):
    from model_server import pick_num_ctx
    kind = cfg.get("provider", "llamacpp").lower()
    if kind in ("llamacpp", "llama-server", "openai"):
        return LlamaServerLLM(model=cfg.get("model", "gpt-oss-20b"), url=cfg.get("url", "http://127.0.0.1:11435"),
                              temperature=cfg.get("temperature", 1.0), top_p=cfg.get("top_p"),
                              think=cfg.get("think", "auto"), num_ctx=pick_num_ctx(cfg.get("num_ctx", "auto")),
                              timeout=cfg.get("timeout", 900), num_predict=cfg.get("num_predict", -1),
                              effort=cfg.get("reasoning_effort"))
    if kind == "ollama":
        return OllamaLLM(model=cfg.get("model", "qwen3:8b"), url=cfg.get("url", "http://localhost:11434"),
                         temperature=cfg.get("temperature", 0.2), think=cfg.get("think", "auto"),
                         num_ctx=pick_num_ctx(cfg.get("num_ctx", "auto")), timeout=cfg.get("timeout", 900),
                         num_predict=cfg.get("num_predict", -1))
    raise ValueError(f"Unknown LLM provider {kind!r}")
