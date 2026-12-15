"""
Tests for the project's own model copy (model_server.py, llm.py's LlamaServerLLM, setup/fetch.py,
setup/make_zip.py):  python PlantChat/test_model_server.py
No model or llama.cpp needed: a small stand-in server plays llama-server.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "setup")]

import model_server as ms  # noqa: E402
from llm import LlamaServerLLM  # noqa: E402

# plays llama-server: /health says 503 while "loading" (the first half second), then 200;
# /v1/chat/completions answers with a tool call and echoes what it was sent in the reasoning
FAKE_LLAMA = textwrap.dedent('''
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1])
    t0 = time.time()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            ready = time.time() - t0 > 0.5
            self.reply(200 if ready else 503, {"status": "ok" if ready else "loading model"})
        def do_POST(self):
            sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply(200, {"choices": [{"message": {"role": "assistant", "content": "",
                "reasoning_content": json.dumps({"args": args, "sent": sent}),
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "trend", "arguments": json.dumps({"tag": "FT-101"})}}]}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3}})
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestChoice(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "m.gguf").write_bytes(b"gguf")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_choice_of_server(self):
        cfg = {"model": "gpt-oss-20b", "model_file": "m.gguf", "url": "http://localhost:8080", "bundled_port": 11435}
        full = ms.ModelServer(cfg, models_dir=self.tmp, runtime="x")
        self.assertTrue(full.bundled)
        self.assertEqual(full.url, "http://127.0.0.1:11435")
        self.assertIsNone(full.problem())
        missing = ms.ModelServer(dict(cfg, model_file="other.gguf"), models_dir=self.tmp, runtime="x")
        self.assertFalse(missing.bundled)                       # auto without the model: the external url
        self.assertEqual(missing.url, "http://localhost:8080")
        self.assertFalse(ms.ModelServer(dict(cfg, server="external"), models_dir=self.tmp, runtime="x").bundled)
        forced = ms.ModelServer(dict(cfg, server="bundled", model_file="other.gguf"), models_dir=self.tmp)
        self.assertTrue(forced.bundled)
        self.assertIn("Setup.cmd", forced.problem())
        with self.assertRaises(ms.ModelServerError):
            ms.ModelServer(dict(cfg, server="cloud"))

    def test_command(self):
        cfg = {"model": "gpt-oss-20b", "model_file": "m.gguf", "bundled_port": 1234, "num_ctx": 8192,
               "server_args": ["--threads", 8]}
        cmd = ms.ModelServer(cfg, models_dir=self.tmp, runtime="x").command("llama-server")
        self.assertEqual(cmd[0], "llama-server")
        for a, b in (("--model", str(self.tmp / "m.gguf")), ("--port", "1234"), ("--ctx-size", "8192"),
                     ("--host", "127.0.0.1"), ("--alias", "gpt-oss-20b"), ("--threads", "8")):
            self.assertEqual(cmd[cmd.index(a) + 1], b)
        self.assertIn("--jinja", cmd)

    def test_context_size_fits_the_gpu(self):
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=8), 16384)      # RTX 3070
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=0), 16384)      # laptop without a GPU
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=16), 32768)
        self.assertEqual(ms.pick_num_ctx(24576, gpu_gb=8), 24576)       # a number in the config wins

    def test_runtime_choice(self):
        old = ms.RUNTIME_DIR, ms.CUDA_DIR
        try:
            ms.RUNTIME_DIR, ms.CUDA_DIR = self.tmp / "cpu", self.tmp / "cuda"
            for d in (ms.RUNTIME_DIR, ms.CUDA_DIR):
                d.mkdir()
                (d / ms.EXE).write_bytes(b"")
            self.assertEqual(ms.find_runtime("auto", gpu_gb=8).parent.name, "cuda")
            self.assertEqual(ms.find_runtime("auto", gpu_gb=0).parent.name, "cpu")
            self.assertEqual(ms.find_runtime("cpu", gpu_gb=8).parent.name, "cpu")
            (ms.CUDA_DIR / ms.EXE).unlink()
            self.assertEqual(ms.find_runtime("auto", gpu_gb=8).parent.name, "cpu")
        finally:
            ms.RUNTIME_DIR, ms.CUDA_DIR = old

    @unittest.skipUnless(os.name == "nt", "Windows job objects")
    def test_the_servers_children_end_with_it(self):
        code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
                "print(p.pid, flush=True); time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", "input(); exec(" + repr(code) + ")"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)
        job = ms.tie_to_this_process(proc)
        self.assertTrue(job)
        proc.stdin.write("\n")
        proc.stdin.flush()
        child = proc.stdout.readline().strip()
        listed = lambda: child in subprocess.run(["tasklist", "/FI", f"PID eq {child}"], capture_output=True, text=True).stdout
        self.assertTrue(listed())
        proc.terminate()
        proc.wait(10)
        ms.close_job(job)
        end = time.time() + 10
        while listed() and time.time() < end:
            time.sleep(0.2)
        self.assertFalse(listed(), "the model process stayed behind")
        proc.stdin.close()
        proc.stdout.close()


class TestServerAndChat(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "m.gguf").write_bytes(b"gguf")
        fake = self.tmp / "fake_llama.py"
        fake.write_text(FAKE_LLAMA)
        cfg = {"model": "gpt-oss-20b", "model_file": "m.gguf", "bundled_port": free_port(), "num_ctx": 4096}
        self.srv = ms.ModelServer(cfg, models_dir=self.tmp, runtime=[sys.executable, str(fake)])

    def tearDown(self):
        self.srv.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_start_wait_chat_stop(self):
        url = self.srv.start(wait=60)
        self.assertTrue(ms.answers(url))
        self.assertEqual(self.srv.start(), url)              # already running: reused, not started twice
        llm = LlamaServerLLM(url=url, num_ctx=4096, effort={"on": "high"})
        llm.check()
        llm.warmup(wait=30)
        self.assertEqual(ms.health(url), "ready")
        history = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"function": {"name": "trend", "arguments": {"tag": "A"}}},
                       {"function": {"name": "stats", "arguments": {"tag": "B"}}}]},
                   {"role": "tool", "tool_name": "stats", "content": "{}"},
                   {"role": "tool", "tool_name": "trend", "content": "{}"}]
        reply = llm.chat(history, tools=[{"type": "function", "function": {"name": "trend"}}], think=True)
        self.assertEqual(reply["tool_calls"], [{"name": "trend", "arguments": {"tag": "FT-101"}}])
        seen = json.loads(reply["thinking"])
        self.assertIn("--jinja", seen["args"])
        sent = seen["sent"]
        self.assertEqual(sent["chat_template_kwargs"], {"reasoning_effort": "high"})
        calls = sent["messages"][2]["tool_calls"]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"tag": "A"})
        # each tool result points at the call of the same name, in order
        self.assertEqual(sent["messages"][3]["tool_call_id"], calls[1]["id"])
        self.assertEqual(sent["messages"][4]["tool_call_id"], calls[0]["id"])
        self.assertNotIn("tool_name", sent["messages"][3])
        self.assertEqual(llm.chat(history[:2], think=False)["tokens"]["prompt"], 12)
        self.srv.stop()
        self.assertFalse(ms.answers(url, timeout=1))


class FileServer:
    """Serves bytes over HTTP with Range support (and can drop the connection halfway once)."""

    def __init__(self, data, cut_at=None):
        outer = self
        self.cut_at = cut_at

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0] or 0)
                body = data[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.cut_at and start < outer.cut_at:
                    self.wfile.write(body[:outer.cut_at - start])
                    outer.cut_at = None
                    self.close_connection = True
                    return
                self.wfile.write(body)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/f"

    def close(self):
        self.httpd.shutdown()


class TestFetch(unittest.TestCase):
    def setUp(self):
        import fetch
        self.fetch = fetch
        fetch.say = lambda *a: None
        fetch.time.sleep = lambda s: None
        self.tmp = Path(tempfile.mkdtemp())
        self.data = os.urandom(3 << 20)
        self.sha = hashlib.sha256(self.data).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_download_goes_on_after_a_cut(self):
        srv = FileServer(self.data, cut_at=1 << 20)
        try:
            out = self.fetch.download(srv.url, self.tmp / "w.gguf", self.sha, len(self.data))
        finally:
            srv.close()
        self.assertEqual(out.read_bytes(), self.data)
        self.assertFalse((self.tmp / "w.gguf.partial").exists())

    def test_download_resumes_a_partial_file(self):
        (self.tmp / "w.gguf.partial").write_bytes(self.data[:12345])
        srv = FileServer(self.data)
        try:
            self.fetch.download(srv.url, self.tmp / "w.gguf", self.sha, len(self.data))
        finally:
            srv.close()
        self.assertEqual((self.tmp / "w.gguf").read_bytes(), self.data)

    def test_damaged_download_is_refused(self):
        srv = FileServer(self.data)
        try:
            with self.assertRaises(SystemExit):
                self.fetch.download(srv.url, self.tmp / "w.gguf", "0" * 64, len(self.data))
        finally:
            srv.close()
        self.assertFalse((self.tmp / "w.gguf").exists())


class TestZip(unittest.TestCase):
    def test_zip_layout(self):
        import make_zip
        tmp = Path(tempfile.mkdtemp())
        try:
            root = tmp / "proj"
            for rel in ("PlantChat/app.py", "runtime/llama/llama-server.exe", "runtime/llama-cuda/big.dll",
                        "runtime/python/python.exe", "runtime/python/Lib/__pycache__/x.pyc", "runtime/fetch.log",
                        "models/gpt-oss-20b-MXFP4.gguf", "models/old.gguf.partial", "PlantData/data/a.parquet",
                        ".venv/Scripts/python.exe", "PlantChat/config.local.yaml"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"x")
            files = make_zip.collect(root, ["PlantChat/app.py"], model_file="gpt-oss-20b-MXFP4.gguf")
            out = make_zip.write(files, tmp / "out.zip")
            with zipfile.ZipFile(out) as zf:
                names = sorted(zf.namelist())
            self.assertEqual(names, sorted([
                "PlantAI/PlantChat/app.py", "PlantAI/runtime/llama/llama-server.exe", "PlantAI/runtime/python/python.exe",
                "PlantAI/models/gpt-oss-20b-MXFP4.gguf", "PlantAI/PlantData/data/a.parquet",
                "PlantAI/Start PlantChat.cmd", "PlantAI/Start PlantChat in the browser.cmd", "PlantAI/Check PlantAI.cmd"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
