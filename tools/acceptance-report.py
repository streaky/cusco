#!/usr/bin/env python3
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("CUSCO_RESULT_DIR", ROOT / "results")).resolve()
MANIFEST = Path(os.environ.get("CUSCO_ACCEPTANCE_MANIFEST", ROOT / "config/acceptance.json"))


def checkout_path(path):
    """Resolve manifest-relative paths against the checkout, not the caller's cwd."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def digest(path):
    path = checkout_path(path)
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": value.hexdigest()}


def capture(command):
    try:
        return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run_gate(name, command, contract=None, artifact=None, workload=None, env=None, capture_output=False):
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    started = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, text=True, env=env, capture_output=capture_output)
    elapsed = round((time.monotonic() - started) * 1000, 3)
    row = {
        "name": name,
        "contract": contract,
        "command": command,
        "started_at": started_at,
        "duration_ms": elapsed,
        "exit_code": result.returncode,
        "passed": result.returncode == 0,
        **({"output": result.stdout + result.stderr} if capture_output else {}),
    }
    if workload:
        row["workload"] = digest(workload)
    if artifact and result.returncode == 0:
        try:
            body = json.loads(checkout_path(artifact).read_text())
            asserted = body.get("passed", body.get("stats", {}).get("failed", 0) == 0)
            row["artifact"] = digest(artifact)
            row["artifact_assertion"] = bool(asserted)
            row["passed"] = row["passed"] and bool(asserted)
        except (OSError, ValueError) as error:
            row["artifact_error"] = str(error)
            row["passed"] = False
    return row


def provenance(manifest, model=None):
    revision = capture(["git", "rev-parse", "HEAD"])
    dirty = capture(["git", "status", "--porcelain"])
    value = {
        "source_revision": revision,
        "source_dirty": None if dirty is None else bool(dirty),
        "python": sys.version.split()[0],
        "rustc": capture(["rustc", "--version"]),
        "platform": platform.platform(),
        "cuda_architectures": os.environ.get("CUSCO_CUDA_ARCHITECTURES"),
        "requested_host_gpu": os.environ.get("CUSCO_REQUESTED_HOST_GPU"),
        "gpu": capture(["nvidia-smi", "--query-gpu=uuid,name,compute_cap,driver_version", "--format=csv,noheader"]),
        "manifest": digest(MANIFEST),
    }
    for item in manifest.get("real_model", []):
        workload = item.get("workload")
        if workload:
            value.setdefault("workloads", []).append(digest(workload))
    semantic_workload = manifest.get("semantic_workload")
    if semantic_workload:
        value.setdefault("workloads", []).append(digest(semantic_workload))
    if model:
        value["model"] = model
    return value

def advisory_evidence():
    gate_path = RESULTS / "oai-lens-gate.json"
    upstream_path = RESULTS / "oai-lens-report.json"
    if not gate_path.is_file():
        return {"oai_lens": {"classification": "not_run"}}
    try:
        gate = json.loads(gate_path.read_text())
        evidence = {
            "classification": gate["classification"],
            "runner_revision": gate["runner_revision"],
            "probe_counts": gate.get("probe_counts"),
            "deltas": gate.get("deltas"),
            "gate_report": digest(gate_path),
        }
        if upstream_path.is_file():
            evidence["upstream_report"] = digest(upstream_path)
        return {"oai_lens": evidence}
    except (KeyError, OSError, ValueError) as error:
        return {
            "oai_lens": {
                "classification": "invalid_artifact",
                "error": str(error),
                "gate_report": digest(gate_path),
            }
        }



def planned_gates(mode, manifest, host_branch_proof=False):
    """Labels of every gate the mode runs, in order, for reporting skipped ones."""
    if mode == "model-free":
        return [item["contract"] for item in manifest["model_free"]]
    return (["branch-proof"] if host_branch_proof else []) + [
        item["name"] for item in manifest["real_model"]
    ] + ["api-smoke"]


def summary(report, manifest, output, host_branch_proof=False):
    """Render the report for a person; the JSON file remains the evidence."""
    gates = report["gates"]
    planned = planned_gates(report["mode"], manifest, host_branch_proof)
    label_width = max(len(label) for label in planned)
    lines = ["", f"Cusco acceptance ({report['mode']}): {'PASSED' if report['passed'] else 'FAILED'}"]
    for gate in gates:
        label = gate.get("contract") if report["mode"] == "model-free" else gate["name"]
        notes = [f"{gate.get('duration_ms', 0) / 1000:.1f}s"]
        if "executed_tests" in gate:
            notes.append(f"{gate['executed_tests']} tests")
        if gate.get("exit_code"):
            notes.append(f"exit {gate['exit_code']}")
        if gate.get("artifact_assertion") is False:
            notes.append("artifact reports failure")
        for key in ("error", "artifact_error"):
            if gate.get(key):
                notes.append(gate[key])
        lines.append(f"  {'PASS' if gate['passed'] else 'FAIL'}  {label:<{label_width}}  {', '.join(notes)}")
    for label in planned[len(gates):]:
        lines.append(f"  SKIP  {label:<{label_width}}  not run after the earlier failure")
    source = report["provenance"]
    revision = (source.get("source_revision") or "unknown")[:12]
    state = {True: "uncommitted changes", False: "clean", None: "worktree state unknown"}
    lines.append(f"Source: {revision} ({state[source.get('source_dirty')]})")
    if report["mode"] == "real-model":
        model = source.get("model", {})
        lines.append(f"Model: {model.get('identity', manifest['model'])}")
        if model.get("sha256"):
            lines.append(f"Model SHA-256: {model['sha256']}")
        requested = source.get("requested_host_gpu")
        gpu = "all visible devices"
        if requested:
            gpu = f"index {requested}"
            # nvidia-smi lists every device in index order: "uuid, name, capability, driver".
            listed = (source.get("gpu") or "").splitlines()
            if requested.isdigit() and int(requested) < len(listed):
                gpu += f" ({listed[int(requested)].split(', ')[1]})"
        lines.append(f"GPU: {gpu}")
        lens = report["advisory_evidence"]["oai_lens"]
        counts = lens.get("probe_counts") or {}
        advisory = lens["classification"]
        if counts:
            advisory += f", {counts.get('passed', 0)}/{counts.get('total', 0)} probes passed"
        lines.append(f"Advisory oai-lens evidence (separate run): {advisory}")
    lines.append(f"Report: {output}")
    return "\n".join(lines)


def write_report(mode, manifest, gates, model=None, *, host_branch_proof=False):
    report = {
        "schema_version": 1,
        "test_set_version": manifest["test_set_version"],
        "mode": mode,
        "passed": all(gate["passed"] for gate in gates),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "provenance": provenance(manifest, model),
        "gates": gates,
        "advisory_evidence": advisory_evidence(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"acceptance-{mode}-report.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    if mode == "real-model":
        output = RESULTS / "acceptance-report.json"
        shutil.copyfile(RESULTS / f"acceptance-{mode}-report.json", output)
    print(summary(report, manifest, output, host_branch_proof))
    return 0 if report["passed"] else 1


def model_free(manifest):
    gates = []
    for item in manifest["model_free"]:
        if "protocol_suite" in item:
            command = ["python3", item["protocol_suite"]]
        else:
            command = ["cargo", "test", "-p", item["crate"], item["test"], "--", "--list"]
        gate = run_gate(item.get("test", "protocol-suite"), command, item["contract"], capture_output="crate" in item)
        if "crate" in item and gate["passed"]:
            listed = gate.pop("output", "")
            matched = [line for line in listed.splitlines() if line.rstrip().endswith(": test")]
            gate["matched_tests"] = len(matched)
            if not matched:
                gate["passed"] = False
                gate["error"] = "Rust test filter matched zero tests"
            else:
                command = ["cargo", "test", "-p", item["crate"], item["test"]]
                gate = run_gate(item["test"], command, item["contract"], capture_output=True)
                output = gate.pop("output", "")
                print(output, end="")
                gate["matched_tests"] = len(matched)
                counts = re.findall(r"test result: [^.]+\. (\d+) passed; (\d+) failed;", output)
                gate["executed_tests"] = sum(int(passed) + int(failed) for passed, failed in counts)
                if gate["passed"] and not gate["executed_tests"]:
                    gate["passed"] = False
                    gate["error"] = "Rust test filter executed zero tests"
        gates.append(gate)
        if not gate["passed"]:
            break
    return write_report("model-free", manifest, gates)


def resolve_model(requested):
    cache = os.environ.get("CUSCO_MODEL_CACHE", "/models/cache")
    result = subprocess.run(
        ["cargo", "run", "-p", "cusco", "--", "fetch", "--cache", cache, "--", requested],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True,
    )
    record = json.loads(result.stdout)
    if (not re.fullmatch(r"hf://[^/@]+/[^/@]+@[0-9a-f]{40}/[^/]+", record["identity"])
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            or not Path(record["path"]).is_absolute() or record["size"] <= 0):
        raise ValueError("model resolver did not return a revision and blob digest")
    return {
        "requested": requested,
        "identity": record["identity"],
        "path": record["path"],
        "bytes": record["size"],
        "sha256": record["sha256"],
    }


def pinned_model_env(model):
    return os.environ | {
        "CUSCO_PINNED_MODEL_URI": model["identity"],
        "CUSCO_PINNED_MODEL_SHA256": model["sha256"],
    }


def api_smoke_gate(semantic_workload, model):
    # The harness verifies that the API installed this exact revision and digest.
    env = pinned_model_env(model) | {
        "CUSCO_RESULT_DIR": str(RESULTS),
        "CUSCO_SMOKE_OUTPUT": str(RESULTS / "smoke-report.json"),
        "CUSCO_SEMANTIC_WORKLOAD": str(checkout_path(semantic_workload)),
    }
    script = digest(ROOT / "tools/smoke-report.py")
    row = run_gate(
        "api-smoke",
        ["tools/host-test.sh", "python3", "tools/smoke-report.py"],
        "real-model API, streaming, continuation, compaction, and semantic fidelity",
        str(RESULTS / "smoke-report.json"),
        workload=semantic_workload,
        env=env,
    )
    return row | {"script": script}


def real_model(manifest, model, *, host_branch_proof=False):
    gates = []
    env = pinned_model_env(model)
    if host_branch_proof:
        branch = run_gate(
            "branch-proof",
            ["tools/branch-verify.sh", "--canonical", model["path"]],
            "automatic KV mode and branch logits against independent fresh prefill",
            env=env,
            capture_output=True,
        )
        print(branch["output"], end="")
        gates.append(branch)
        if not branch["passed"]:
            return write_report("real-model", manifest, gates, model, host_branch_proof=True)
    for item in manifest["real_model"]:
        command = [part.format(model=model["identity"], results=RESULTS) for part in item["command"]]
        artifact = item["artifact"].format(results=RESULTS)
        gates.append(run_gate(item["name"], command, artifact=artifact, workload=item.get("workload"), env=env))
        if not gates[-1]["passed"]:
            break
    else:
        gates.append(api_smoke_gate(manifest["semantic_workload"], model))
    return write_report("real-model", manifest, gates, model, host_branch_proof=host_branch_proof)


def preflight_outputs(mode, manifest):
    outputs = [RESULTS / f"acceptance-{mode}-report.json"]
    if mode == "real-model":
        outputs.extend((RESULTS / "acceptance-report.json", RESULTS / "smoke-report.json"))
        outputs.extend(checkout_path(item["artifact"].format(results=RESULTS)) for item in manifest["real_model"])
    for output in outputs:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            if (
                not os.access(output.parent, os.W_OK | os.X_OK, effective_ids=True)
                or output.is_symlink()
                or (output.exists() and (not output.is_file() or not os.access(output, os.W_OK, effective_ids=True)))
            ):
                raise PermissionError(output)
        except OSError as error:
            raise OSError(f"cannot write report to {output} (use a writable report path or CUSCO_RESULT_DIR)") from error


def main():
    parser = argparse.ArgumentParser(description="Run Cusco's versioned acceptance test set")
    parser.add_argument("--mode", choices=("model-free", "real-model"), required=True)
    parser.add_argument("--model")
    parser.add_argument("--host-branch-proof", action="store_true")
    parser.add_argument("--preflight-outputs", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    try:
        preflight_outputs(args.mode, manifest)
    except OSError as error:
        parser.exit(1, f"cusco: {error}\n")
    if args.preflight_outputs:
        return 0
    if args.mode == "model-free":
        return model_free(manifest)
    try:
        model = resolve_model(args.model if args.model is not None else manifest["model"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"cusco: cannot resolve acceptance model: {error}\n")
    return real_model(manifest, model, host_branch_proof=args.host_branch_proof)


if __name__ == "__main__":
    raise SystemExit(main())
