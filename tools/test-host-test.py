#!/usr/bin/env python3
"""Exercise host-test ownership against real loopback sockets, without a model or build."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest


HARNESS = Path(__file__).with_name('host-test.sh')
SERVICE = '''#!/usr/bin/env python3
import json, os, pathlib, time
from http.server import BaseHTTPRequestHandler, HTTPServer

data = pathlib.Path(os.environ['CUSCO_DATA_DIR'])
listen = next(line.split(maxsplit=1)[1] for line in (data / 'config.yaml').read_text().splitlines()
              if line.startswith('listen:'))
host, port = listen.split(':')
pull = data / 'pull.json'

class Handler(BaseHTTPRequestHandler):
    def respond(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        if self.headers.get('Authorization') != 'Bearer ' + os.environ['CUSCO_BEARER_TOKEN']:
            self.send_error(401)
        elif self.path.endswith('/tags'):
            payload = json.loads(pull.read_text())
            digest = '0' * 64 if os.getenv('BAD_DIGEST') else payload['sha256']
            self.respond({'models': [{'id': payload['model'], 'revision': payload['model'], 'sha256': digest}]})
        elif os.getenv('STALL_READINESS'):
            (data / 'probing').touch()
            time.sleep(60)
        else:
            self.respond({'status': 'ready'})

    def do_POST(self):
        if self.headers.get('Authorization') != 'Bearer ' + os.environ['CUSCO_BEARER_TOKEN']:
            self.send_error(401)
        else:
            pull.write_bytes(self.rfile.read(int(self.headers['Content-Length'])))
            self.respond({'status': 'success'})

with HTTPServer((host, int(port)), Handler) as server:
    (data / 'service.pid').write_text(str(os.getpid()))
    if not os.getenv('SUPPRESS_BIND_NOTICE'):
        print('Cusco listening on', listen, flush=True)
    server.serve_forever()
'''


class HostTestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='cusco harness ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / 'data'
        self.checkout = self.fixture('checkout')
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(('CUSCO_', 'PYTHONOPTIMIZE'))}
        self.env.update(CUSCO_TEST_DATA_DIR=str(self.data), CUSCO_TEST_START_TIMEOUT='4',
                        CUSCO_TEST_TOKEN='managed-token', CUSCO_TEST_MODEL_URI='hf://owner/repo/model.gguf')

    def fixture(self, name):
        root = self.root / name
        (root / 'tools').mkdir(parents=True)
        (root / 'config').mkdir()
        shutil.copy(HARNESS, root / 'tools')
        (root / 'tools/host-env.sh').write_text('''
            cusco_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
            cusco_canonical_model=unused
            cusco_fail() { echo "$*" >&2; exit 1; }
            cusco_select_gpu() { :; }
            cusco_host_build() {
                if [ -n "${BLOCK_BUILD:-}" ]; then
                    touch "$BLOCK_BUILD/started"
                    until [ -e "$BLOCK_BUILD/proceed" ]; do sleep .03; done
                fi
            }
            cusco_host_python() { :; }
            cusco_model_cache() { mkdir -p "$1"; }
        ''')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        (root / 'config/test.yaml').write_text(
            f'listen: 127.0.0.1:{port}\nexecution:\n  context_tokens: 4096\n'
        )
        runner = root / 'run-host.trn'
        runner.write_text(SERVICE)
        runner.chmod(0o755)
        return root

    def start(self, client='pass', checkout=None, **env):
        checkout = self.checkout if checkout is None else checkout
        process = subprocess.Popen(
            ['bash', checkout / 'tools/host-test.sh', sys.executable, '-c', client],
            env=self.env | env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(self.cleanup_process, process)
        return process

    @staticmethod
    def cleanup_process(process):
        if process.poll() is None:
            process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=5)

    def await_file(self, path, process):
        deadline = time.monotonic() + 5
        while not path.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                self.fail(f'harness did not create {path}; status={process.poll()}')
            time.sleep(0.02)

    def test_smoke_ignores_ambient_endpoint_credentials_model_and_proxy(self):
        with socket.socket() as other:
            other.bind(('127.0.0.1', 0))
            other.listen()
            other.setblocking(False)
            url = f'http://127.0.0.1:{other.getsockname()[1]}'
            client = '''
import json, os, urllib.request
base, token, model = (os.environ['CUSCO_SMOKE_' + key] for key in ('BASE_URL', 'TOKEN', 'MODEL'))
request = urllib.request.Request(base + '/cusco/v1/status', headers={'Authorization': 'Bearer ' + token})
with urllib.request.urlopen(request, timeout=2) as response:
    print(json.dumps([token, model, json.load(response)['status']]))
'''
            run = self.start(client, CUSCO_SMOKE_BASE_URL=url, CUSCO_SMOKE_TOKEN='ambient-token',
                             CUSCO_SMOKE_MODEL='ambient-model', http_proxy=url, no_proxy='example.invalid')
            output, errors = run.communicate(timeout=8)
            self.assertEqual(run.returncode, 0, errors)
            self.assertEqual(json.loads(output), ['managed-token', self.env['CUSCO_TEST_MODEL_URI'], 'ready'])
            with self.assertRaises(BlockingIOError):
                other.accept()

    def test_context_override_only_changes_the_disposable_config(self):
        template = self.checkout / 'config/test.yaml'
        original = template.read_text()
        run = self.start(CUSCO_TEST_CONTEXT_TOKENS='32768')
        _, errors = run.communicate(timeout=8)
        self.assertEqual(run.returncode, 0, errors)
        self.assertEqual(template.read_text(), original)
        self.assertEqual((self.data / 'config.yaml').read_text(),
                         original.replace('context_tokens: 4096', 'context_tokens: 32768'))

    def test_context_override_requires_the_template_setting(self):
        template = self.checkout / 'config/test.yaml'
        template.write_text(template.read_text().replace('  context_tokens: 4096\n', ''))
        run = self.start(CUSCO_TEST_CONTEXT_TOKENS='32768')
        _, errors = run.communicate(timeout=8)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('config/test.yaml must contain one context_tokens setting', errors)
        self.assertFalse((self.data / 'service.pid').exists())

    def test_smoke_and_lens_compete_before_build_and_preserve_active_data(self):
        other_checkout = self.fixture('other-checkout')
        # A smoke run owns both resources even while its build has not finished.
        client = 'import time; time.sleep(60)'
        smoke = self.start(client, BLOCK_BUILD=str(self.root))
        self.addCleanup((self.root / 'proceed').touch)
        self.await_file(self.root / 'started', smoke)
        lens = self.start('raise AssertionError("lens ran unexpectedly")',
                          CUSCO_TEST_DATA_DIR=str(self.root / 'other-data'))
        _, errors = lens.communicate(timeout=3)
        self.assertEqual(lens.returncode, 1, errors)
        self.assertIn('another host test owns listen:', errors)
        self.assertFalse((self.root / 'other-data').exists())
        (self.root / 'proceed').touch()
        self.await_file(self.data / 'pull.json', smoke)
        original = (self.data / 'pull.json').stat().st_ino
        alias = self.root / 'alias'
        alias.symlink_to(self.root, target_is_directory=True)
        lens = self.start(checkout=other_checkout, CUSCO_TEST_DATA_DIR=str(alias / 'data'))
        _, errors = lens.communicate(timeout=3)
        self.assertEqual(lens.returncode, 1, errors)
        self.assertIn('another host test owns data:', errors)
        self.assertEqual((self.data / 'pull.json').stat().st_ino, original)
        smoke.terminate()
        _, errors = smoke.communicate(timeout=5)
        self.assertEqual(smoke.returncode, 143, errors)
        retry = self.start(checkout=other_checkout)
        _, errors = retry.communicate(timeout=5)
        self.assertEqual(retry.returncode, 0, errors)

    def test_stalled_readiness_is_bounded_and_service_is_reaped(self):
        run = self.start('raise AssertionError("client ran before readiness")',
                         STALL_READINESS='1', CUSCO_TEST_START_TIMEOUT='2')
        self.await_file(self.data / 'probing', run)
        _, errors = run.communicate(timeout=4)
        self.assertEqual(run.returncode, 1, errors)
        self.assertIn('service was not ready after 2s', errors)
        self.assertFalse(Path(f'/proc/{(self.data / "service.pid").read_text()}').exists())

    def test_http_success_without_launcher_bind_notice_is_not_readiness(self):
        run = self.start(SUPPRESS_BIND_NOTICE='1', CUSCO_TEST_START_TIMEOUT='2')
        self.await_file(self.data / 'service.pid', run)
        _, errors = run.communicate(timeout=4)
        self.assertEqual(run.returncode, 1, errors)
        self.assertIn('service was not ready after 2s', errors)
        self.assertFalse((self.data / 'pull.json').exists())
        self.assertNotIn('GET /cusco/v1/status', (self.data / 'service.log').read_text())

    def test_term_stops_client_group_and_reaps_launcher(self):
        client = '''
import os, pathlib, signal, subprocess, sys
root = pathlib.Path(os.environ['CUSCO_TEST_DATA_DIR'])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
(root / 'client.pid').write_text(str(os.getpid()))
subprocess.Popen([sys.executable, '-c', """
import pathlib, signal
root = pathlib.Path.cwd()
def term(*_):
    (root / 'descendant-stopped').touch()
    raise SystemExit
signal.signal(signal.SIGTERM, term)
(root / 'descendant-ready').touch()
while True:
    signal.pause()
"""], cwd=root)
while True:
    signal.pause()
'''
        run = self.start(client)
        self.await_file(self.data / 'descendant-ready', run)
        run.terminate()
        _, errors = run.communicate(timeout=5)
        self.assertEqual(run.returncode, 143, errors)
        self.assertTrue((self.data / 'descendant-stopped').exists())
        for pidfile in ('client.pid', 'service.pid'):
            pid = (self.data / pidfile).read_text()
            self.assertFalse(Path(f'/proc/{pid}').exists(), pidfile)

    def test_pin_controls_install_and_is_verified_before_launching_client(self):
        uri = f'hf://owner/repo@{"a" * 40}/model.gguf'
        digest = 'b' * 64
        pin = dict(CUSCO_PINNED_MODEL_URI=uri, CUSCO_PINNED_MODEL_SHA256=digest)
        command = 'import os; print(os.environ["CUSCO_SMOKE_MODEL"])'
        run = self.start(command, **pin)
        output, errors = run.communicate(timeout=6)
        self.assertEqual(run.returncode, 0, errors)
        self.assertEqual(output.strip(), uri)
        self.assertEqual(json.loads((self.data / 'pull.json').read_text()),
                         {'model': uri, 'sha256': digest, 'stream': False})
        run = self.start(command, BAD_DIGEST='1', **pin)
        output, errors = run.communicate(timeout=6)
        self.assertEqual(run.returncode, 1, errors)
        self.assertIn('installed model does not match the acceptance pin', errors)
        self.assertEqual(output, '')

    def test_rejects_incomplete_pin_before_starting_service(self):
        run = self.start(CUSCO_PINNED_MODEL_SHA256='a' * 64)
        _, errors = run.communicate(timeout=3)
        self.assertEqual(run.returncode, 1, errors)
        self.assertIn('must be a pinned HF URI and its SHA-256', errors)
        self.assertFalse(self.data.exists())


if __name__ == '__main__':
    unittest.main()
