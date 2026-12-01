#!/usr/bin/env python3
"""Exercise the development shebang without a GPU, network or native build."""
import errno
import os
from pathlib import Path
import pty
import shutil
import select
import signal
import sqlite3
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HostLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='cusco host ')
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.service = self.data / 'test service'
        self.env = dict(os.environ, CUSCO_DATA_DIR=str(self.data), CUSCO_SERVICE_BIN=str(self.service))
        self.config = self.data / 'config.yaml'
        self.config.write_bytes((ROOT / 'config.host.example.yaml').read_bytes())

    def test_wrong_directory_rejected_before_data_lookup(self):
        env = dict(self.env, CUSCO_DATA_DIR=str(self.data / 'missing'))
        result = subprocess.run([ROOT / 'run-host.trn'], cwd=self.data, env=env, capture_output=True, timeout=180)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'Run this launcher from the Cusco repository root', result.stderr)

    def test_container_catalog_refused_before_start(self):
        db = self.data / 'db/catalog.sqlite'
        db.parent.mkdir()
        with sqlite3.connect(db) as conn:
            conn.execute('CREATE TABLE models(path TEXT)')
            conn.execute("INSERT INTO models VALUES('/data/models/model.gguf')")
        before = db.read_bytes()
        result = subprocess.run(['./run-host.trn'], cwd=ROOT, env=self.env, capture_output=True, timeout=180)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'/data', result.stderr)
        self.assertIn(b'catalog', result.stderr)
        self.assertEqual(db.read_bytes(), before)

    def test_terminal_interrupt_waits_for_service(self):
        self.service.write_text('''#!/usr/bin/env python3
import os, signal, sys, time
from pathlib import Path
data = Path(os.environ['CUSCO_DATA_DIR'])
assert Path.cwd() != data
assert sys.argv[1:] == ['--config', str(data / 'config.yaml'), '--http-debug', 'safe']
assert not sys.stdin.buffer.read(1)
def drain(*_):
    time.sleep(.25)
    (data / 'drained').touch()
    sys.stderr.write('drain complete\\n')
    sys.exit(23)
signal.signal(signal.SIGTERM, drain)
print('ready for interrupt', flush=True)
signal.pause()
''')
        self.service.chmod(0o755)
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(ROOT)
            os.execve('./run-host.trn', ['./run-host.trn', '--http-debug', 'safe'], self.env)
        output = bytearray()
        interrupted = reaped = False
        deadline = time.monotonic() + 180
        try:
            while time.monotonic() < deadline:
                if select.select([fd], [], [], .2)[0]:
                    try:
                        part = os.read(fd, 8192)
                    except OSError as error:
                        if error.errno != errno.EIO:
                            raise
                        part = b''
                    if not part:
                        break
                    output.extend(part)
                    if not interrupted and b'ready for interrupt' in output:
                        os.write(fd, b'\x03')
                        interrupted = True
            else:
                self.fail(f'timed out: {output[-2000:]!r}')
            _, status = os.waitpid(pid, 0)
            reaped = True
            self.assertEqual(os.waitstatus_to_exitcode(status), 23, output[-2000:])
            self.assertTrue((self.data / 'drained').is_file())
            self.assertIn(b'drain complete', output)
        finally:
            if not reaped:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            os.close(fd)

    def test_build_only_rejects_other_arguments_before_building(self):
        result = subprocess.run(['./run-host.trn', '--build-only', '--http-debug', 'safe'], cwd=ROOT, env=self.env, capture_output=True, timeout=180)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'--build-only takes no other arguments', result.stderr)
        self.assertEqual(result.stdout, b'')


class HostLauncherPinTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='cusco-pin-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pin = self.root / 'llama.cpp-version.txt'
        self.env = dict(os.environ, CUSCO_GGML_CUDA='OFF', TERRANE_SCCACHE='0',
                        GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_NOSYSTEM='1',
                        GIT_CONFIG_GLOBAL=os.devnull)
        self.env.pop('CUSCO_RESIDENT_KV_BRANCHES', None)
        terrane = shutil.which('terrane')
        self.assertIsNotNone(terrane, 'the host launcher tests require terrane on PATH')
        self.env['TEST_REAL_TERRANE'] = str(Path(terrane).resolve())
        self.env['TEST_PAGING_GENERATOR'] = str(ROOT / 'native' / 'paging')

        # Run the real launcher, Git and CMake. Only the separate Terrane service
        # build is replaced so no toolchain install, fetch or daemon is needed.
        tools = self.root / 'bin'
        tools.mkdir()
        wrapper = tools / 'terrane'
        wrapper.write_text('''#!/bin/sh
case "$*" in
    'toolchain install'|'fetch server') exit 0 ;;
    'build --release server') printf '%s\\n' "$PWD/bin/terrane" ;;
    *) exec "$TEST_REAL_TERRANE" "$@" ;;
esac
''')
        wrapper.chmod(0o755)
        self.env['PATH'] = str(tools) + os.pathsep + self.env['PATH']

        upstream = self.root / 'upstream'
        upstream.mkdir()
        self.git(upstream, 'init', '-q')
        (upstream / '.gitignore').write_text('ignored.tmp\n')
        (upstream / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(pin_fixture NONE)
configure_file(pin.txt bin/pin.txt COPYONLY)
file(GLOB cuda_sources RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/ggml/src/ggml-cuda"
     "ggml/src/ggml-cuda/*.cu")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bin/cuda-sources.txt" "${cuda_sources}")
add_custom_target(mtmd)
''')
        sources = self.root / 'target' / 'llama-src'
        sources.mkdir(parents=True)
        cuda = upstream / 'ggml/src/ggml-cuda'
        cuda.mkdir(parents=True)
        (cuda / 'cusco-paged-upstream.cu').touch()
        for tag in ('pin-a', 'pin-b'):
            (upstream / 'pin.txt').write_text(tag + '\n')
            self.git(upstream, 'add', '.')
            self.git(upstream, '-c', 'user.name=Cusco', '-c', 'user.email=test@example.invalid',
                     'commit', '-qm', tag)
            self.git(upstream, 'tag', tag)
            self.git(self.root, 'clone', '-q', '--branch', tag, str(upstream), str(sources / tag))

        native = self.root / 'native'
        native.mkdir()
        (native / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.16)
project(shim_fixture NONE)
configure_file("${LLAMA_BUILD_DIR}/bin/pin.txt" libcusco_executor.a COPYONLY)
add_custom_target(cusco_executor)
''')
        paging = native / 'paging'
        paging.mkdir()
        (paging / 'prepare.py').write_text('''from pathlib import Path
import os
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ['TEST_PAGING_GENERATOR'])
import prepare

source, overlay = map(Path, sys.argv[1:])
prepare.PIN = subprocess.check_output(['git', '-C', source, 'rev-parse', 'HEAD']).decode().strip()
unit = Path('paging-unit.txt')
name = unit.read_text().strip() if unit.exists() else 'cusco-paged-fixture-64.cu'
prepare.patched_files = lambda _: {f'{prepare.CUDA}/{name}': '// generated\\n'}
prepare.prepare(source, overlay)
''')

    def git(self, cwd, *args):
        subprocess.run(['git', *args], cwd=cwd, env=self.env, check=True, timeout=10)

    def build(self):
        return subprocess.run([ROOT / 'run-host.trn', '--build-only'], cwd=self.root,
                              env=self.env, capture_output=True, text=True, timeout=180)

    def test_pin_switch_keeps_incremental_cmake_trees_separate(self):
        builds = []
        # Both invocations use one host workspace with the first CMake cache
        # still present when the second checkout is selected.
        for tag in ('pin-a', 'pin-b'):
            self.pin.write_text(tag + '\n')
            result = self.build()
            self.assertEqual(result.returncode, 0, result.stderr)
            report = dict(line.split('=', 1) for line in result.stdout.splitlines())
            libraries = Path(report['CUSCO_LLAMA_LIB_DIR'])
            archive = Path(report['CUSCO_NATIVE_LIB_DIR']) / 'libcusco_executor.a'
            self.assertEqual((libraries / 'pin.txt').read_text(), tag + '\n')
            self.assertEqual(archive.read_text(), tag + '\n')
            self.assertTrue((libraries.parent / 'CMakeCache.txt').is_file())
            builds.append((libraries, archive))

        first, second = builds
        self.assertNotEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])
        self.assertEqual((first[0] / 'pin.txt').read_text(), 'pin-a\n')
        self.assertEqual(first[1].read_text(), 'pin-a\n')

    def test_paging_defaults_follow_backend_and_explicit_overrides(self):
        self.pin.write_text('pin-a\n')
        cases = (
            (None, None, 'ON', '1'),
            ('ON', '0', 'ON', '0'),
            ('ON', '1', 'ON', '1'),
            ('OFF', None, 'OFF', '0'),
            ('OFF', '0', 'OFF', '0'),
        )
        for setting, paging, backend, expected in cases:
            with self.subTest(backend=setting, paging=paging):
                for key, value in (('CUSCO_GGML_CUDA', setting),
                                   ('CUSCO_RESIDENT_KV_BRANCHES', paging)):
                    if value is None:
                        self.env.pop(key, None)
                    else:
                        self.env[key] = value
                result = self.build()
                self.assertEqual(result.returncode, 0, result.stderr)
                report = dict(line.split('=', 1) for line in result.stdout.splitlines())
                native = Path(report['CUSCO_NATIVE_LIB_DIR'])
                llama = Path(report['CUSCO_LLAMA_LIB_DIR']).parent
                self.assertEqual(native.parent, llama.parent)
                self.assertEqual(native.parent.parent.name, 'host-' + backend)
                self.assertEqual(native.parent.name.endswith('-resident'), expected == '1')
                self.assertIn(f'GGML_CUDA:UNINITIALIZED={backend}\n',
                              (llama / 'CMakeCache.txt').read_text())
                self.assertIn(f'CUSCO_RESIDENT_KV_BRANCHES:UNINITIALIZED={expected}\n',
                              (native / 'CMakeCache.txt').read_text())
                source = (native.parent / 'source' if expected == '1'
                          else self.root / 'target' / 'llama-src' / 'pin-a')
                self.assertIn(f'CMAKE_HOME_DIRECTORY:INTERNAL={source}\n',
                              (llama / 'CMakeCache.txt').read_text())
                self.assertEqual((source / 'ggml/src/ggml-cuda/cusco-paged-fixture-64.cu').exists(),
                                 expected == '1')

        self.env['CUSCO_RESIDENT_KV_BRANCHES'] = '1'
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')
        self.assertIn('resident KV branches require the CUDA backend', result.stderr)

    def test_removed_overlay_units_disappear_from_incremental_cmake_glob(self):
        self.pin.write_text('pin-a\n')
        self.env['CUSCO_GGML_CUDA'] = 'ON'
        first = self.build()
        self.assertEqual(first.returncode, 0, first.stderr)
        report = dict(line.split('=', 1) for line in first.stdout.splitlines())
        libraries = Path(report['CUSCO_LLAMA_LIB_DIR'])
        cuda = libraries.parents[1] / 'source' / 'ggml/src/ggml-cuda'
        inventory = libraries / 'cuda-sources.txt'
        kept = {'cusco-paged-upstream.cu'}
        self.assertEqual(set(inventory.read_text().split(';')),
                         kept | {'cusco-paged-fixture-64.cu'})

        # Include an obsolete file from an overlay created before pruning.
        (cuda / 'cusco-paged-legacy-128.cu').touch()
        (cuda / 'unrelated.cu').touch()
        (self.root / 'paging-unit.txt').write_text('cusco-paged-fixture-256.cu\n')
        second = self.build()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        self.assertFalse((cuda / 'cusco-paged-fixture-64.cu').exists())
        self.assertFalse((cuda / 'cusco-paged-legacy-128.cu').exists())
        self.assertEqual(set(inventory.read_text().split(';')),
                         kept | {'cusco-paged-fixture-256.cu', 'unrelated.cu'})

    def test_overlay_prune_refuses_stale_symlink(self):
        source = self.root / 'target' / 'llama-src' / 'pin-a'
        overlay = self.root / 'overlay'
        cuda = overlay / 'ggml/src/ggml-cuda'
        cuda.mkdir(parents=True)
        target = source / 'pin.txt'
        stale = cuda / 'cusco-paged-legacy-128.cu'
        stale.symlink_to(target)
        result = subprocess.run(
            ['python3', self.root / 'native/paging/prepare.py', source, overlay],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('refusing a nonregular stale overlay path', result.stderr)
        self.assertTrue(stale.is_symlink())
        self.assertEqual(target.read_text(), 'pin-a\n')

    def test_dirty_pinned_checkout_is_rejected_before_configuration(self):
        tag = 'pin-a'
        self.pin.write_text(tag + '\n')
        source = self.root / 'target' / 'llama-src' / tag
        for name, original in (('pin.txt', tag + '\n'), ('untracked.tmp', None),
                               ('ignored.tmp', None)):
            with self.subTest(path=name):
                dirty = source / name
                dirty.write_text('dirty\n')
                try:
                    result = self.build()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, '')
                    self.assertIn(f'llama.cpp checkout is not clean: {source}', result.stderr)
                    self.assertIn(name, result.stderr)
                    self.assertFalse((self.root / 'target' / 'host-OFF').exists())
                finally:
                    if original is None:
                        dirty.unlink()
                    else:
                        dirty.write_text(original)


if __name__ == '__main__':
    unittest.main()
