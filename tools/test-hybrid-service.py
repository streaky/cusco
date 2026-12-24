#!/usr/bin/env python3
"""Run model-free boundary checks against an already-built real Cusco service.

Pass the service executable as the first argument or use CUSCO_SERVICE_BIN
from tools/host-env.sh. The native libraries must be on the loader path.
"""
import http.client
import json
import os
from openai import OpenAI
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import unittest

if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    BINARY = Path(sys.argv.pop(1)).resolve()
elif os.environ.get("CUSCO_SERVICE_BIN"):
    BINARY = Path(os.environ["CUSCO_SERVICE_BIN"]).resolve()
else:
    sys.exit("Pass the service executable or run cusco_host_cpu_build from tools/host-env.sh")


class HybridServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cusco-hybrid-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("db", "models", "spill", "local"):
            (self.root / name).mkdir()
        (self.root / "user.yaml").write_text("models: []\n")
        self.config = {
            "version": 1,
            "listen": "127.0.0.1:0",
            "paths": {
                "database": str(self.root / "db/catalog.sqlite"),
                "models": str(self.root / "models"),
                "spill": str(self.root / "spill"),
                "user_models": str(self.root / "local"),
                "user_config": str(self.root / "user.yaml"),
            },
            "execution": {
                "device_capacity": "64 MiB", "host_capacity": "64 MiB",
                "storage_capacity": "128 MiB", "context_reserve": "1 MiB",
                "context_tokens": 128, "gpu_layers": 0,
            },
            "server": {
                "active_requests": 4, "queue_count": 32, "queue_bytes": 16777216,
                "request_bytes": 1048576, "pre_queue_concurrency": 16,
                "default_output_tokens": 1024, "header_bytes": 32768,
                "body_timeout_ms": 10000, "wall_time_ms": 300000,
                "active_time_ms": 240000, "stream_buffer": 8,
                "shutdown_grace_ms": 30000, "compaction_enabled": True,
                "compaction_workers": 1, "compaction_declarations": 128,
                "compaction_declaration_rate_per_minute": 32,
                "compaction_declaration_lifetime_ms": 3600000,
            },
            "scheduler": {
                "version": 1, "interactive_weight": 4, "standard_weight": 2,
                "batch_weight": 1, "deficit_refill": 1, "prefill_tokens": 32,
                "promotion_rounds": 64, "diagnostics_enabled": False,
                "diagnostic_capacity": 1024,
            },
            "vision": {
                "max_images": 8, "max_encoded_bytes": 16777216,
                "max_decoded_bytes": 12582912, "max_dimension": 8192,
                "max_total_pixels": 32000000, "retention_capacity": "256 MiB",
                "metadata_allowlist": [],
            },
        }
        self.path = self.root / "config.yaml"
        self.environment = os.environ.copy()
        self.environment.pop("CUSCO_HTTP_DEBUG", None)
        self.environment["CUSCO_BEARER_TOKEN"] = "hybrid-test-token"

    def write_config(self):
        self.path.write_text(json.dumps(self.config))

    def launch(self, *arguments):
        self.write_config()
        self.errors = (self.root / "stderr").open("w+")
        self.addCleanup(self.errors.close)
        process = subprocess.Popen([str(BINARY), "--config", str(self.path), *arguments], env=self.environment,
                                   stdout=subprocess.PIPE, stderr=self.errors, text=True)
        self.addCleanup(self.stop, process)
        with selectors.DefaultSelector() as ready:
            ready.register(process.stdout, selectors.EVENT_READ)
            self.assertTrue(ready.select(15), "service did not report its bound address")
        line = process.stdout.readline().strip()
        if not line.startswith("Cusco listening on "):
            self.errors.seek(0)
            self.fail(f"service did not start: {line}\n{self.errors.read()}")
        self.host, port = line.removeprefix("Cusco listening on ").rsplit(":", 1)
        self.port = int(port)
        self.assertGreater(self.port, 0)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        process.stdout.close()

    def request(self, method, path, body=None, authenticated=False):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        headers = {}
        if authenticated:
            headers["Authorization"] = "Bearer hybrid-test-token"
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_terrane_frontend_and_authenticated_rust_api_share_listener(self):
        process = self.launch()
        status, headers, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn(b"<title>Cusco</title>", page)
        self.assertIn(b"/openai/v1/openapi.json", page)
        status, headers, dashboard = self.request("GET", "/admin")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn(b"Cusco dashboard", dashboard)
        self.assertEqual(self.request("GET", "/health")[::2], (200, b"ready\n"))
        for path in ("/", "/admin", "/health"):
            with self.subTest(path=path):
                self.assertEqual(self.request("HEAD", path)[::2], (200, b""))
        self.assertEqual(self.request("GET", "/cusco/v1/status")[0], 401)
        client = OpenAI(
            base_url=f"http://{self.host}:{self.port}/openai/v1",
            api_key="hybrid-test-token",
            max_retries=0,
        )
        self.assertEqual([model.id for model in client.models.list().data], [])
        status, _, payload = self.request("POST", "/cusco/v1/contexts", authenticated=True)
        self.assertEqual(status, 200)
        context = json.loads(payload)
        status, _, payload = self.request("GET", "/cusco/v1/contexts/" + context["id"], authenticated=True)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["id"], context["id"])
        self.assertEqual(self.request("GET", "/cusco/v1/capabilities", authenticated=True)[0], 200)
        self.assertEqual(self.request("GET", "/openai/v1/openapi.json")[0], 200)
        self.assertEqual(self.request("GET", "/cusco/v1/openapi.json")[0], 200)
        self.assertEqual(self.request("GET", "/openapi.json")[0], 404)
        self.assertEqual(self.request("GET", "/does-not-exist")[0], 404)
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=10), 0)
        self.assertTrue((self.root / "db/catalog.sqlite").is_file())

    def test_http_listener_is_exclusive_and_restarts_after_server_closes_connection(self):
        process = self.launch()
        self.config["listen"] = f"{self.host}:{self.port}"
        self.write_config()
        duplicate = subprocess.run([BINARY, "--config", self.path], env=self.environment,
                                   capture_output=True, text=True, timeout=10)
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn("Address already in use", duplicate.stderr)
        # Wait for the server's FIN before closing our socket: it, not the
        # client, must be the endpoint in TIME_WAIT when the next daemon binds.
        with socket.create_connection((self.host, self.port), timeout=5) as client:
            client.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            with client.makefile("rb") as stream:
                self.assertIn(b"ready\n", stream.read())
        process.terminate()
        self.assertEqual(process.wait(timeout=10), 0)
        self.launch()
        self.assertEqual(self.request("GET", "/health")[::2], (200, b"ready\n"))

    def test_explicit_debug_override_wins_over_invalid_environment(self):
        self.environment["CUSCO_HTTP_DEBUG"] = "not-a-level"
        self.launch("--http-debug", "off")
        self.assertEqual(self.request("GET", "/health")[0], 200)

    def test_anonymous_binding_accepts_ipv4_loopback_range(self):
        self.environment.pop("CUSCO_BEARER_TOKEN")
        self.config["listen"] = "127.0.0.2:0"
        self.launch()
        self.assertEqual(self.host, "127.0.0.2")
        self.assertEqual(self.request("GET", "/health")[0], 200)

    def test_public_anonymous_binding_is_rejected_before_startup(self):
        self.environment.pop("CUSCO_BEARER_TOKEN")
        self.config["listen"] = "0.0.0.0:0"
        self.write_config()
        result = subprocess.run([str(BINARY), "--config", str(self.path)], env=self.environment,
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsafe unauthenticated listener: 0.0.0.0:0", result.stderr)
        self.assertNotIn("Cusco listening", result.stdout)


if __name__ == "__main__":
    unittest.main()
