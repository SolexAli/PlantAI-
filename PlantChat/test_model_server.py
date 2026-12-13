"""
Tests for the project's own model copy (model_server.py, setup/):  python PlantChat/test_model_server.py
No model or Ollama needed: a small stand-in server plays Ollama. Set OLLAMA_BIN to a real
ollama binary to also check that a real server lists a model copied into the project store.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "setup")]

import model_server as ms  # noqa: E402

FAKE_OLLAMA = textwrap.dedent('''
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path
    host, port = os.environ["OLLAMA_HOST"].split(":")
    store = Path(os.environ["OLLAMA_MODELS"])
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path == "/api/version":
                body = {"version": "fake"}
            else:
                root = store / "manifests"
                names = [f"{p.parent.name}:{p.name}" for p in root.rglob("*") if p.is_file()] if root.exists() else []
                body = {"models": [{"name": n} for n in names]}
            data = json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)
    HTTPServer((host, int(port)), H).serve_forever()
''')


def make_store(root, model="qwen3:8b", weights=b"w" * 1000):
    """A tiny Ollama-style store holding one model: a manifest and two blobs."""
    import hashlib
    blobs = {}
    for content in (weights, json.dumps({"model_format": "gguf", "model_family": "qwen3"}).encode()):
        digest = "sha256:" + hashlib.sha256(content).hexdigest()
        p = ms.blob_path(root, digest)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        blobs[digest] = len(content)
    (w, ws), (c, cs) = blobs.items()
    man = ms.manifest_path(root, model)
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({"schemaVersion": 2, "config": {"digest": c, "size": cs},
                               "layers": [{"digest": w, "size": ws,
                                           "mediaType": "application/vnd.ollama.image.model"}]}))
    return root


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestStore(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_manifest_paths(self):
        self.assertEqual(ms.manifest_path("m", "qwen3:8b").parts[-4:], ("registry.ollama.ai", "library", "qwen3", "8b"))
        self.assertEqual(ms.manifest_path("m", "qwen3").name, "latest")
        self.assertEqual(ms.manifest_path("m", "me/mine:q4").parts[-4:], ("registry.ollama.ai", "me", "mine", "q4"))

    def test_copy_model(self):
        src = make_store(self.tmp / "src")
        dst = self.tmp / "dst"
        self.assertFalse(ms.has_model(dst, "qwen3:8b"))
        ms.copy_model(src, dst, "qwen3:8b", progress=lambda m: None)
        self.assertTrue(ms.has_model(dst, "qwen3:8b"))
        self.assertEqual(ms.model_size(dst, "qwen3:8b"), ms.model_size(src, "qwen3:8b"))
        self.assertFalse(ms.has_model(dst, "qwen3:14b"))

    def test_missing_blob_means_not_there(self):
        store = make_store(self.tmp / "s")
        next((store / "blobs").iterdir()).unlink()
        self.assertFalse(ms.has_model(store, "qwen3:8b"))
        with self.assertRaises(ms.ModelServerError):
            ms.copy_model(store, self.tmp / "d", "qwen3:8b", progress=lambda m: None)

    def test_choice_of_server(self):
        empty, full = self.tmp / "empty", make_store(self.tmp / "full")
        cfg = {"model": "qwen3:8b", "url": "http://localhost:11434", "bundled_port": 11435}
        auto_empty = ms.ModelServer(cfg, models_dir=empty, stores=[])
        self.assertFalse(auto_empty.bundled)                   # no project copy yet: the installed Ollama
        self.assertEqual(auto_empty.url, "http://localhost:11434")
        # an installed Ollama that has the model: our own server on its files, with our fast settings
        own = ms.ModelServer(cfg, models_dir=empty, stores=[self.tmp / "none", make_store(self.tmp / "inst")], runtime="x")
        self.assertEqual((own.borrowed, own.url, own.models_dir),
                         (True, "http://127.0.0.1:11435", self.tmp / "inst"))
        self.assertIsNone(own.problem())
        auto_full = ms.ModelServer(cfg, models_dir=full)
        self.assertTrue(auto_full.bundled)
        self.assertEqual(auto_full.url, "http://127.0.0.1:11435")
        self.assertIsNone(auto_full.problem())
        self.assertFalse(ms.ModelServer(dict(cfg, server="external"), models_dir=full).bundled)
        forced = ms.ModelServer(dict(cfg, server="bundled"), models_dir=empty)
        self.assertTrue(forced.bundled)
        self.assertIn("Setup.cmd", forced.problem())
        with self.assertRaises(ms.ModelServerError):
            ms.ModelServer(dict(cfg, server="cloud"))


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

    def test_context_size_fits_the_gpu(self):
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=8), 16384)      # RTX 3070
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=0), 16384)      # laptop without a GPU
        self.assertEqual(ms.pick_num_ctx("auto", gpu_gb=16), 32768)
        self.assertEqual(ms.pick_num_ctx(24576, gpu_gb=8), 24576)       # a number in the config wins


class TestServer(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        make_store(self.tmp / "store")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_server(self, runtime):
        cfg = {"model": "qwen3:8b", "bundled_port": free_port()}
        srv = ms.ModelServer(cfg, models_dir=self.tmp / "store", runtime=runtime)
        try:
            url = srv.start(wait=60)
            self.assertTrue(ms.answers(url))
            self.assertIn("qwen3:8b", ms.listed_models(url))
            self.assertEqual(srv.start(), url)                   # already running: reused, not started twice
        finally:
            srv.stop()
        self.assertFalse(ms.answers(url, timeout=1))

    def test_start_and_stop_stand_in(self):
        fake = self.tmp / "fake_ollama.py"
        fake.write_text(FAKE_OLLAMA)
        self.run_server([sys.executable, str(fake)])

    @unittest.skipUnless(os.environ.get("OLLAMA_BIN"), "set OLLAMA_BIN to test a real Ollama")
    def test_real_ollama_lists_copied_model(self):
        self.run_server(os.environ["OLLAMA_BIN"])


class TestSetupHelpers(unittest.TestCase):
    def test_which_runtime_files_to_unpack(self):
        import setup
        self.assertTrue(setup.wanted_member("ollama.exe", None))
        self.assertTrue(setup.wanted_member("lib/ollama/ggml-cpu-haswell.dll", None))
        self.assertFalse(setup.wanted_member("lib/ollama/cuda_v12/cublas.dll", None))
        self.assertTrue(setup.wanted_member("lib/ollama/cuda_v12/cublas.dll", 12))
        self.assertFalse(setup.wanted_member("lib/ollama/cuda_v13/cublas.dll", 12))
        self.assertTrue(setup.wanted_member("lib/ollama/cuda_v13/cublas.dll", 13))

    def test_extract_leaves_out_gpu_libraries(self):
        import setup
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name in ("ollama.exe", "lib/ollama/ggml-base.dll", "lib/ollama/cuda_v12/big.dll"):
                zf.writestr(name, b"x")
        with tempfile.TemporaryDirectory() as tmp:
            setup.say = lambda *a: None
            with zipfile.ZipFile(buf) as zf:
                setup.extract(zf, Path(tmp), None)
            got = sorted(p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file())
        self.assertEqual(got, ["lib/ollama/ggml-base.dll", "ollama.exe"])

    def test_split_and_join(self):
        import make_bundle
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "b.zip"
            data = os.urandom((5 << 20) + 123)
            f.write_bytes(data)
            parts = make_bundle.split(f, 2)
            self.assertEqual([p.name for p in parts], ["b.zip.001", "b.zip.002", "b.zip.003"])
            self.assertEqual(b"".join(p.read_bytes() for p in parts), data)
            self.assertIn("copy /b b.zip.001+b.zip.002+b.zip.003 b.zip", (Path(tmp) / "JOIN.cmd").read_text())


if __name__ == "__main__":
    unittest.main()
