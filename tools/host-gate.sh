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
    sed -n '5,14s/^#   //p' "$0" >&2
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
    cusco_select_gpu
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
    cusco_hide_gpus
    cusco_host_build
    cusco_host_python
    coverage_tools
    exec tools/coverage.sh
    ;;
acceptance-model-free)
    cusco_hide_gpus
    cusco_host_build
    cusco_host_python
    exec python3 tools/acceptance-report.py --mode model-free
    ;;
acceptance)
    cusco_select_gpu
    cusco_host_build
    cusco_host_python
    proof_cache
    python3 tools/acceptance-report.py --mode real-model --model "$cusco_canonical_model"
    ;;
executor-proof) proof proof executor-proof ;;
mapped-proof | representation-proof | scheduler-proof) proof "$1" "$1" ;;
api-smoke)
    exec tools/host-test.sh python3 tools/smoke-report.py
    ;;
oai-lens)
    lens=$cusco_root/.tools/oai-lens
    [ -d "$lens/.git" ] || cusco_fail "fetch oai-lens first with tools/fetch-oai-lens.sh"
    [ "$(git -C "$lens" rev-parse HEAD)" = "$(tr -d '\r\n' <oai-lens-version.txt)" ] ||
        cusco_fail "$lens is not at the pinned oai-lens-version.txt revision; rerun tools/fetch-oai-lens.sh"
    venv=$cusco_root/.trn/oai-lens-venv
    echo "cusco: preparing $venv" >&2
    UV_PROJECT_ENVIRONMENT=$venv uv sync --quiet --frozen --no-dev --python 3.12 --project "$lens" ||
        cusco_fail "cannot prepare the oai-lens environment"
    listen=$(sed -n 's/^listen:[[:space:]]*//p' config/test.yaml)
    config=$results/oai-lens-config.yaml
    sed -e "s#^\([[:space:]]*base_url:\).*#\1 http://$listen/openai/v1#" \
        -e "s#^\([[:space:]]*report:\).*#\1 $results/oai-lens-report.json#" \
        config/oai-lens.yaml >"$config"
    export CANDIDATE_API_KEY=${CUSCO_TEST_TOKEN:-host-test-token}
    exec tools/host-test.sh python3 tools/oai-lens-gate.py \
        --report "$results/oai-lens-report.json" \
        --gate-report "$results/oai-lens-gate.json" \
        --expectations config/oai-lens-expectations.json \
        --revision-file oai-lens-version.txt \
        -- "$venv/bin/oai-lens" --config "$config" test
    ;;
*) usage ;;
esac
