#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/host-env.sh"

if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    cusco_fail "usage: tools/branch-verify.sh MODEL.gguf CONTEXT SNAPSHOT_BUDGET_BYTES [ROUNDS [PREFIX_TOKENS]]"
fi
[[ -f "$1" ]] || cusco_fail "GGUF file not found: $1"
[[ ${CUSCO_GPU_DEVICE_ID:-0} != all ]] || cusco_fail "branch verification requires exactly one GPU"
cusco_select_gpu required
export CUSCO_RESIDENT_KV_BRANCHES=1
cusco_host_build
cmake --build "$CUSCO_NATIVE_LIB_DIR" --target cusco_branch_verify >&2
exec "$CUSCO_NATIVE_LIB_DIR/cusco_branch_verify" "$@"
