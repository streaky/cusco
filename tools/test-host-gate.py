#!/usr/bin/env python3
"""Host gate preflights without building native code or contacting a GPU."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class HostGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cusco-gate ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        for name in ("host-gate.sh", "host-env.sh", "host-requirements.txt"):
            shutil.copy2(ROOT / "tools" / name, self.tools / name)
        self.results = self.root / "results"
        self.results.mkdir()
        self.env = {"PATH": os.environ["PATH"], "CUSCO_RESULT_DIR": str(self.results)}

    def gate(self, name, **env):
        return subprocess.run(
            ["bash", self.tools / "host-gate.sh", name], cwd=self.root,
            env=self.env | env, text=True, capture_output=True, timeout=5,
        )

    def git(self, repo, *args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True, timeout=5).strip()

    def test_bare_cpu_gates_disable_cuda_before_the_build(self):
        launcher = self.root / "run-host.trn"
        launcher.write_text('''#!/bin/sh
printf '%s\n' "$CUSCO_GGML_CUDA" "$CUDA_VISIBLE_DEVICES" "${CUSCO_SERVICE_BIN-unset}" >build-env
exit 1
''')
        launcher.chmod(0o755)
        for gate in ("coverage", "acceptance-model-free"):
            with self.subTest(gate=gate):
                result = self.gate(
                    gate, CUSCO_GGML_CUDA="ON", CUDA_VISIBLE_DEVICES="0",
                    CUSCO_SERVICE_BIN="cuda-service", CUSCO_NATIVE_LIB_DIR="cuda-shim",
                    CUSCO_LLAMA_LIB_DIR="cuda-llama",
                )
                self.assertIn("host build failed", result.stderr)
                self.assertEqual((self.root / "build-env").read_text(), "OFF\n\nunset\n")

    def test_prebuilt_cpu_outputs_still_export_loader_paths(self):
        result = subprocess.run(
            ["bash", "-eu", "-c", 'source "$1"; cusco_host_cpu_build; cusco_host_build; printf "%s\\n" "$LD_LIBRARY_PATH"',
             "bash", self.tools / "host-env.sh"],
            env=self.env | {"CUSCO_GGML_CUDA": "OFF", "CUSCO_SERVICE_BIN": "prebuilt",
                            "CUSCO_NATIVE_LIB_DIR": "/shim dir", "CUSCO_LLAMA_LIB_DIR": "/llama dir",
                            "LD_LIBRARY_PATH": "/other"},
            text=True, capture_output=True, check=True, timeout=5,
        )
        self.assertEqual(result.stdout, "/shim dir:/llama dir:/other\n")

    def test_report_collisions_fail_before_build_or_gpu_setup(self):
        for gate, output in (
            ("coverage", self.root / "target/llvm-cov.json"),
            ("acceptance-model-free", self.results / "acceptance-model-free-report.json"),
            ("scheduler-proof", self.results / "scheduler-proof.json"),
            ("api-smoke", self.root / "custom/smoke.json"),
            *(("oai-lens", self.results / name) for name in (
                "oai-lens-config.yaml", "oai-lens-report.json", "oai-lens-gate.json",
            )),
        ):
            with self.subTest(gate=gate, output=output):
                output.mkdir(parents=True)
                result = self.gate(gate, CUSCO_SMOKE_OUTPUT=str(output))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"cannot write report to {output}", result.stderr)
                output.rmdir()

    def test_acceptance_preflights_manifest_and_fixed_artifacts(self):
        manifest = self.root / "acceptance.json"
        manifest.write_text(json.dumps({"real_model": [{"artifact": "{results}/custom/proof.json"}]}))
        for name in ("acceptance-real-model-report.json", "acceptance-report.json", "smoke-report.json", "custom/proof.json"):
            with self.subTest(name=name):
                output = self.results / name
                output.mkdir(parents=True, exist_ok=True)
                result = subprocess.run(
                    [sys.executable, ROOT / "tools/acceptance-report.py", "--mode", "real-model", "--preflight-outputs"],
                    cwd=self.root, env=self.env | {"CUSCO_ACCEPTANCE_MANIFEST": str(manifest)},
                    text=True, capture_output=True, timeout=5,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"cannot write report to {output}", result.stderr)
                output.rmdir()

    def pinned_lens(self):
        lens = self.root / ".tools/oai-lens"
        lens.mkdir(parents=True)
        self.git(lens, "init", "-q")
        probe = lens / "probe.py"
        probe.write_text("original\n")
        (lens / ".gitignore").write_text("ignored.py\n")
        self.git(lens, "add", ".gitignore", "probe.py")
        self.git(lens, "-c", "user.name=Cusco", "-c", "user.email=test@example.invalid", "commit", "-qm", "pin")
        (self.root / "oai-lens-version.txt").write_text(self.git(lens, "rev-parse", "HEAD") + "\n")
        return lens, probe

    def test_lens_refuses_worktree_changes_at_the_pinned_commit(self):
        lens, probe = self.pinned_lens()
        for dirty in (probe, lens / "untracked.py"):
            with self.subTest(dirty=dirty):
                dirty.write_text("changed\n")
                result = self.gate("oai-lens")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("refusing to run a dirty oai-lens checkout", result.stderr)
                self.git(lens, "restore", "probe.py")

    def test_lens_installation_uses_the_archive_not_the_worktree(self):
        lens, _ = self.pinned_lens()
        (lens / "ignored.py").write_text("must not enter the snapshot\n")
        uv = self.tools / "uv"
        uv.write_text('''#!/bin/sh
set -eu
while [ "$1" != --project ]; do shift; done
test -f "$2/probe.py"
test ! -e "$2/ignored.py"
test ! -e "$2/.git"
test "$3" = --no-editable
cp "$2/probe.py" archived-probe
exit 1
''')
        uv.chmod(0o755)
        result = self.gate("oai-lens", PATH=f"{self.tools}:{self.env['PATH']}")
        self.assertIn("cannot prepare the pinned oai-lens environment", result.stderr)
        self.assertEqual((self.root / "archived-probe").read_text(), "original\n")


if __name__ == "__main__":
    unittest.main()
