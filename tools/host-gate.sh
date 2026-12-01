#!/usr/bin/env bash
# Run a Cusco verification gate on the host, against the in-place build that
# ./run-host.trn produces. Results go to CUSCO_RESULT_DIR (default ./results).
#
#   tools/host-gate.sh coverage               GPU-less Rust/protocol coverage gate
#   tools/host-gate.sh acceptance-model-free  canonical GPU-less contract gate
#   tools/host-gate.sh acceptance             canonical real-model/GPU gate
#   tools/host-gate.sh executor-proof         focused real-model proofs
#   tools/host-gate.sh mapped-proof
#   tools/host-gate.sh representation-proof
#   tools/host-gate.sh scheduler-proof
#   tools/host-gate.sh api-smoke              real-model HTTP API smoke
#   tools/host-gate.sh oai-lens               pinned SDK-conformance gate
#   tools/host-gate.sh cargo ARGS...          Cargo with the in-place native libraries
#   tools/host-gate.sh branch-proof           real-model GPU branch/oracle parity
#
# Set CUSCO_GPU_DEVICE_ID to the nvidia-smi index of the GPU that real-model
# gates may use. GPU-less gates hide every GPU.
set -euo pipefail

# shellcheck source=tools/host-env.sh
. "$(dirname -- "$0")/host-env.sh"
cd -- "$cusco_root"
results=${CUSCO_RESULT_DIR:-$cusco_root/results}
mkdir -p -- "$results" 2>/dev/null && [ -w "$results" ] ||
    cusco_fail "cannot write results to $results (a container run may have left it owned by root)"
results=$(cd -- "$results" && pwd)
export CUSCO_RESULT_DIR=$results

usage() {
    sed -n '5,15s/^#   //p' "$0" >&2
    exit 2
}

# A fresh registry cache over the persistent model store, for Cargo proofs.
proof_cache() {
    local cache
    cache=$(mktemp -d "${TMPDIR:-/tmp}/cusco-model-cache.XXXXXX")
    # shellcheck disable=SC2064 # expand now: the path is fixed for this run
    trap "rm -rf -- '$cache'" EXIT
    cusco_model_cache "$cache"
    export CUSCO_MODEL_CACHE=$cache
}

# Coverage instruments its own builds; install its pinned tool into .trn/.
coverage_tools() {
    local tools=$cusco_root/.trn/host-tools version=0.6.16
    if [ "$("$tools/bin/cargo-llvm-cov" llvm-cov --version 2>/dev/null)" != "cargo-llvm-cov $version" ]; then
        echo "cusco: installing cargo-llvm-cov $version into $tools" >&2
        cargo install --quiet --locked --root "$tools" cargo-llvm-cov --version "$version" ||
            cusco_fail "cannot install cargo-llvm-cov"
    fi
    rustup component add llvm-tools-preview >/dev/null 2>&1 ||
        cusco_fail "cannot add the llvm-tools-preview toolchain component"
    export PATH=$tools/bin:$PATH
}

# Run one CLI proof; $1 is its subcommand and $2 its result file name.
proof() {
    cusco_preflight_outputs "$results/$2.json"
    cusco_select_gpu required
    cusco_host_build
    proof_cache
    cargo run -p cusco -- "$1" "$cusco_canonical_model" --output "$results/$2.json"
}

if [ "${1:-}" = cargo ]; then
    shift
    cusco_host_build
    exec cargo "$@"
fi
[ "$#" -eq 1 ] || usage
case $1 in
coverage)
    cusco_preflight_outputs "$cusco_root/target/llvm-cov.json"
    cusco_host_cpu_build
    cusco_host_python
    coverage_tools
    exec tools/coverage.sh
    ;;
acceptance-model-free)
    cusco_preflight_outputs "$results/acceptance-model-free-report.json"
    cusco_host_cpu_build
    cusco_host_python
    exec python3 tools/acceptance-report.py --mode model-free
    ;;
acceptance)
    cusco_host_python
    python3 tools/acceptance-report.py --mode real-model --preflight-outputs
    cusco_select_gpu required
    cusco_host_build
    proof_cache
    branch=()
    # The branch oracle requires one GPU and the paging-enabled native build.
    if [[ $CUSCO_REQUESTED_HOST_GPU != all ]] &&
        ! grep -Eq '^CUSCO_RESIDENT_KV_BRANCHES:BOOL=(0|OFF)$' "$CUSCO_NATIVE_LIB_DIR/CMakeCache.txt"; then
        branch=(--host-branch-proof)
    fi
    python3 tools/acceptance-report.py --mode real-model "${branch[@]}"
    ;;
executor-proof) proof proof executor-proof ;;
mapped-proof | representation-proof | scheduler-proof) proof "$1" "$1" ;;
branch-proof)
    report=$results/branch-proof.log
    cusco_preflight_outputs "$report"
    [[ ${CUSCO_GPU_DEVICE_ID:-0} != all ]] || cusco_fail "branch-proof requires exactly one GPU"
    cusco_select_gpu required
    cusco_host_build
    proof_cache
    record=$(cargo run -p cusco -- fetch --cache "$CUSCO_MODEL_CACHE" -- "$cusco_canonical_model")
    model=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["path"])' <<< "$record")
    tools/branch-verify.sh --canonical "$model" 2>&1 | tee "$report"
    ;;
api-smoke)
    cusco_preflight_outputs "${CUSCO_SMOKE_OUTPUT:-$results/smoke-report.json}"
    cusco_select_gpu required
    exec tools/host-test.sh python3 tools/smoke-report.py
    ;;
oai-lens)
    lens=$cusco_root/.tools/oai-lens
    config=$results/oai-lens-config.yaml
    report=$results/oai-lens-report.json
    gate_report=$results/oai-lens-gate.json
    cusco_preflight_outputs "$config" "$report" "$gate_report"
    [ -d "$lens/.git" ] || cusco_fail "fetch oai-lens first with tools/fetch-oai-lens.sh"
    revision=$(tr -d '\r\n' <oai-lens-version.txt)
    [ "$(git -C "$lens" rev-parse --verify HEAD)" = "$revision" ] ||
        cusco_fail "$lens is not at the pinned oai-lens-version.txt revision; rerun tools/fetch-oai-lens.sh"
    lens_status=$(git -C "$lens" status --porcelain --untracked-files=all) ||
        cusco_fail "cannot inspect the oai-lens checkout at $lens"
    [ -z "$lens_status" ] || cusco_fail "refusing to run a dirty oai-lens checkout at $lens"
    venv=$cusco_root/.trn/oai-lens-venv
    echo "cusco: preparing $venv" >&2
    (
        # Install from the commit, not the worktree: ignored files and edits
        # made after this check cannot influence the installed probe code.
        snapshot=$(mktemp -d "${TMPDIR:-/tmp}/cusco-oai-lens.XXXXXX") || exit
        trap 'rm -rf -- "$snapshot"' EXIT
        git -C "$lens" archive "$revision" | tar -xf - -C "$snapshot" || exit
        UV_PROJECT_ENVIRONMENT=$venv env -u PYTHONPATH -u PYTHONHOME uv sync --quiet --locked --no-dev --python 3.12 \
            --project "$snapshot" --no-editable --reinstall-package oai-lens
    ) || cusco_fail "cannot prepare the pinned oai-lens environment"
    listen=$(sed -n 's/^listen:[[:space:]]*//p' config/test.yaml)
    env -u PYTHONPATH -u PYTHONHOME "$venv/bin/python" - "$listen" "$config" "$report" <<'PY'
from pathlib import Path
import sys
import yaml

listen, output_config, output_report = sys.argv[1:]
config = yaml.safe_load(Path("config/oai-lens.yaml").read_text())
config["target"]["base_url"] = f"http://{listen}/openai/v1"
config["output"]["report"] = output_report
Path(output_config).write_text(yaml.safe_dump(config))
PY
    export CANDIDATE_API_KEY=${CUSCO_TEST_TOKEN:-host-test-token}
    # The pinned long-cache fixture is about 19,500 tokens with the test model.
    export CUSCO_TEST_CONTEXT_TOKENS=32768
    exec tools/host-test.sh python3 tools/oai-lens-gate.py \
        --report "$report" \
        --gate-report "$gate_report" \
        --expectations config/oai-lens-expectations.json \
        --revision-file oai-lens-version.txt \
        -- env -u PYTHONPATH -u PYTHONHOME "$venv/bin/oai-lens" --config "$config" test
    ;;
*) usage ;;
esac
