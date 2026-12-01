#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/host-env.sh"

canonical=0
if [[ $# -eq 2 && $1 == --canonical ]]; then
    canonical=1
    shift
elif [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    cusco_fail "usage: tools/branch-verify.sh MODEL.gguf CONTEXT SNAPSHOT_BUDGET_BYTES [ROUNDS [PREFIX_TOKENS]] | --canonical MODEL.gguf"
fi
[[ -f "$1" ]] || cusco_fail "GGUF file not found: $1"
[[ ${CUSCO_GPU_DEVICE_ID:-0} != all ]] || cusco_fail "branch verification requires exactly one GPU"
cusco_select_gpu required
# Derive the expected policy from the selected hardware, never from the
# executor under test. An unexpected resident selection or fallback fails.
cap=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=compute_cap --format=csv,noheader,nounits) ||
    cusco_fail "cannot query the selected GPU's compute capability"
[[ "$cap" =~ ^([1-9][0-9]*)\.([0-9]+)$ ]] || cusco_fail "invalid GPU compute capability: $cap"
if (( BASH_REMATCH[1] < 7 )); then
    export CUSCO_BRANCH_VERIFY_EXPECT=snapshot
else
    export CUSCO_BRANCH_VERIFY_EXPECT=resident
fi
echo "cusco: branch proof on GPU $CUSCO_REQUESTED_HOST_GPU (compute capability $cap), expecting $CUSCO_BRANCH_VERIFY_EXPECT" >&2
cusco_host_build
cmake --build "$CUSCO_NATIVE_LIB_DIR" --target cusco_branch_verify >&2
if (( canonical )); then
    for prefix in 256 273; do
        "$CUSCO_NATIVE_LIB_DIR/cusco_branch_verify" "$1" 1024 268435456 3 "$prefix"
    done
    exit 0
fi
exec "$CUSCO_NATIVE_LIB_DIR/cusco_branch_verify" "$@"
