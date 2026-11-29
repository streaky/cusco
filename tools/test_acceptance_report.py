import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("acceptance_report", ROOT / "tools/acceptance-report.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


class AcceptanceReportTests(unittest.TestCase):
    def invoke(self, listed, executed="test result: ok. 1 passed; 0 failed; 0 ignored;"):
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=listed if command[-1] == "--list" else executed, stderr="")

        with patch.object(REPORT.subprocess, "run", side_effect=run), patch.object(
            REPORT, "write_report", side_effect=lambda mode, manifest, gates: gates
        ):
            rows = REPORT.model_free({"model_free": [{"crate": "cusco-server", "test": "gone", "contract": "x"}]})
        return rows, calls

    def test_deleted_rust_filter_is_a_failure_and_does_not_execute(self):
        rows, calls = self.invoke("\n")
        self.assertFalse(rows[0]["passed"])
        self.assertEqual(rows[0]["matched_tests"], 0)
        self.assertEqual(rows[0]["error"], "Rust test filter matched zero tests")
        self.assertEqual(len(calls), 1)

    def test_existing_rust_filter_executes_after_listing(self):
        rows, calls = self.invoke("present_test: test\n")
        self.assertTrue(rows[0]["passed"])
        self.assertEqual(rows[0]["matched_tests"], 1)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--list", calls[1])

    def test_ignored_only_rust_filter_is_not_a_passing_gate(self):
        rows, _ = self.invoke("ignored_test: test\n", "test result: ok. 0 passed; 0 failed; 1 ignored;")
        self.assertFalse(rows[0]["passed"])
        self.assertEqual(rows[0]["executed_tests"], 0)
        self.assertEqual(rows[0]["error"], "Rust test filter executed zero tests")

    def test_execution_totals_include_all_binaries_and_doctests(self):
        rows, _ = self.invoke(
            "unit_case: test\nintegration_case: test\ndoc_case: test\n",
            "running 0 tests\n"
            "test result: ok. 0 passed; 0 failed; 2 ignored;\n"
            "test result: ok. 2 passed; 0 failed; 1 ignored;\n"
            "   Doc-tests example\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored;\n",
        )
        self.assertTrue(rows[0]["passed"])
        self.assertEqual(rows[0]["matched_tests"], 3)
        self.assertEqual(rows[0]["executed_tests"], 3)

    def test_failed_results_still_count_executed_tests_across_binaries(self):
        listed = "unit_case: test\nintegration_case: test\n"
        output = (
            "test result: ok. 1 passed; 0 failed; 0 ignored;\n"
            "test result: FAILED. 2 passed; 1 failed; 3 ignored;\n"
        )

        def run(command, **kwargs):
            listing = command[-1] == "--list"
            return subprocess.CompletedProcess(
                command, 0 if listing else 101,
                stdout=listed if listing else output, stderr="",
            )

        with patch.object(REPORT.subprocess, "run", side_effect=run), patch.object(
            REPORT, "write_report", side_effect=lambda mode, manifest, gates: gates
        ):
            rows = REPORT.model_free({"model_free": [
                {"crate": "example", "test": "case", "contract": "aggregate"}
            ]})
        self.assertFalse(rows[0]["passed"])
        self.assertEqual(rows[0]["executed_tests"], 4)

    def test_protocol_suite_is_invoked_as_an_executable_gate(self):
        calls = []
        command_result = subprocess.CompletedProcess(
            ["python3", "server/tests/test_protocol_service.py"], 0, stdout="", stderr=""
        )
        with patch.object(REPORT.subprocess, "run", side_effect=lambda command, **kwargs: calls.append(command) or command_result), patch.object(
            REPORT, "write_report", side_effect=lambda mode, manifest, gates: gates
        ):
            rows = REPORT.model_free({"model_free": [
                {"protocol_suite": "server/tests/test_protocol_service.py", "contract": "protocol"}
            ]})
        self.assertEqual(calls, [["python3", "server/tests/test_protocol_service.py"]])
        self.assertTrue(rows[0]["passed"])

    def test_real_model_resolves_once_and_passes_the_pin_to_every_stage(self):
        requested = "hf://org/override/weights.gguf"
        identity = f"hf://org/override@{'a' * 40}/weights.gguf"
        sha256 = "b" * 64
        resolver_result = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps({
                "identity": identity, "sha256": sha256, "path": "/store/model.gguf", "size": 17,
            }),
        )
        manifest = json.loads(REPORT.MANIFEST.read_text())
        with patch.object(REPORT.sys, "argv", ["acceptance-report.py", "--mode", "real-model", "--model", requested]), \
                patch.dict(REPORT.os.environ, {"CUSCO_TEST_MODEL_URI": "hf://other/model/other.gguf"}), \
                patch.object(REPORT.subprocess, "run", return_value=resolver_result) as resolver, \
                patch.object(REPORT, "run_gate", return_value={"passed": True}) as gate, \
                patch.object(REPORT, "write_report", return_value=0) as report:
            self.assertEqual(REPORT.main(), 0)

        resolver.assert_called_once()
        self.assertEqual(resolver.call_args.args[0][-1], requested)
        self.assertEqual(len(gate.call_args_list), len(manifest["real_model"]) + 1)
        for call in gate.call_args_list:
            self.assertEqual(call.kwargs["env"]["CUSCO_PINNED_MODEL_URI"], identity)
            self.assertEqual(call.kwargs["env"]["CUSCO_PINNED_MODEL_SHA256"], sha256)
            if call.args[0] != "api-smoke":
                self.assertIn(identity, call.args[1])
        self.assertEqual(gate.call_args.args[0], "api-smoke")
        with patch.object(REPORT, "capture", return_value=None):
            provenance = REPORT.provenance(manifest, report.call_args.args[3])
        self.assertEqual(provenance["model"], {
            "requested": requested, "identity": identity, "path": "/store/model.gguf",
            "bytes": 17, "sha256": sha256,
        })

    def test_symbolic_resolver_result_cannot_start_a_gate(self):
        result = subprocess.CompletedProcess([], 0, stdout=json.dumps({
            "identity": "hf://org/model/weights.gguf", "sha256": "a" * 64,
            "path": "/store/model.gguf", "size": 17,
        }))
        argv = ["acceptance-report.py", "--mode", "real-model"]
        with patch.object(REPORT.sys, "argv", argv), \
                patch.object(REPORT.subprocess, "run", return_value=result), \
                patch.object(REPORT, "real_model") as gate, \
                self.assertRaises(SystemExit) as error:
            REPORT.main()
        self.assertEqual(error.exception.code, 1)
        gate.assert_not_called()

    def test_last_failed_proof_skips_smoke(self):
        manifest = {"real_model": [{"name": "scheduler", "command": ["proof"], "artifact": "proof.json"}]}
        with patch.object(REPORT, "run_gate", return_value={"passed": False}), \
                patch.object(REPORT, "api_smoke_gate") as smoke, \
                patch.object(REPORT, "write_report", return_value=1):
            pin = {"identity": "hf://org/model@abcdef/file.gguf", "sha256": "a" * 64}
            self.assertEqual(REPORT.real_model(manifest, pin), 1)
        smoke.assert_not_called()

    def test_clean_dirty_and_unavailable_git_status_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(REPORT, "ROOT", Path(temp)):
            self.assertIsNone(REPORT.provenance({})["source_dirty"])
            subprocess.run(["git", "init", "--quiet", temp], check=True)
            self.assertIs(REPORT.provenance({})["source_dirty"], False)
            (Path(temp) / "change").touch()
            self.assertIs(REPORT.provenance({})["source_dirty"], True)

    def test_summary_names_the_failure_skipped_gates_gpu_and_report(self):
        manifest = {
            "model": "hf://org/model/file.gguf",
            "real_model": [{"name": "executor"}, {"name": "mapped"}],
        }
        report = {
            "mode": "real-model",
            "passed": False,
            "gates": [
                {"name": "executor", "passed": True, "duration_ms": 1500, "exit_code": 0},
                {"name": "mapped", "passed": False, "duration_ms": 250, "exit_code": 0,
                 "artifact_assertion": False},
            ],
            "provenance": {
                "source_revision": "0123456789abcdef", "source_dirty": True,
                "requested_host_gpu": "1",
                "gpu": "GPU-a, Tesla PG500-216, 7.0, 580\nGPU-b, NVIDIA GeForce GTX 1080 Ti, 6.1, 580",
            },
            "advisory_evidence": {"oai_lens": {"classification": "not_run"}},
        }
        lines = REPORT.summary(report, manifest, "results/acceptance-report.json").splitlines()
        self.assertIn("Cusco acceptance (real-model): FAILED", lines)
        self.assertRegex("\n".join(lines), r"PASS  executor .*1\.5s")
        self.assertRegex("\n".join(lines), r"FAIL  mapped .*artifact reports failure")
        self.assertRegex("\n".join(lines), r"SKIP  api-smoke .*not run")
        self.assertIn("Source: 0123456789ab (uncommitted changes)", lines)
        self.assertIn("GPU: index 1 (NVIDIA GeForce GTX 1080 Ti)", lines)
        self.assertIn("Report: results/acceptance-report.json", lines)


if __name__ == "__main__":
    unittest.main()
