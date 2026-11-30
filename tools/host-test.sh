#!/usr/bin/env bash
# Run the in-place host build of Cusco against a fresh test data directory,
# install the canonical model through the API, then optionally run a command
# against it.
#
#   tools/host-test.sh                                # serve until interrupted
#   tools/host-test.sh python3 tools/smoke-report.py  # run a client, then stop
#
# The service is built and started by ./run-host.trn. Model files persist in a
# reusable store (default ./test-models, Git-ignored), so only the first install
# downloads the model; later installs resolve its revision and reuse the file.
# The command runs with the pinned Python environment from tools/host-env.sh
# first on PATH.
#
# Environment:
#   CUSCO_TEST_DATA_DIR       test data directory, replaced on every run
#                             (default /tmp/cusco-test-data)
#   CUSCO_TEST_MODEL_STORE    persistent model file store (default ./test-models)
#   CUSCO_TEST_MODEL_URI      model to install (default: the canonical Gemma URI)
#   CUSCO_TEST_TOKEN          bearer token for the service (default host-test-token)
#   CUSCO_TEST_CONTEXT_TOKENS override context_tokens in the disposable config
#   CUSCO_TEST_START_TIMEOUT  seconds to wait for startup (default 300)
#   CUSCO_RESULT_DIR          where clients write results (default ./results)
#   CUSCO_GPU_DEVICE_ID       nvidia-smi index of the only GPU to expose
#   CUSCO_PINNED_MODEL_URI and CUSCO_PINNED_MODEL_SHA256
#                             immutable model override, supplied together
# Other variables, such as CUSCO_SERVICE_BIN, pass through to run-host.trn.
set -euo pipefail

# shellcheck source=tools/host-env.sh
. "$(dirname -- "$0")/host-env.sh"
root=$cusco_root
data=${CUSCO_TEST_DATA_DIR:-/tmp/cusco-test-data}
model=${CUSCO_TEST_MODEL_URI:-$cusco_canonical_model}
token=${CUSCO_TEST_TOKEN:-host-test-token}
pinned_model=${CUSCO_PINNED_MODEL_URI-}
pinned_sha256=${CUSCO_PINNED_MODEL_SHA256-}
if [[ -v CUSCO_PINNED_MODEL_URI || -v CUSCO_PINNED_MODEL_SHA256 ]]; then
    [[ $pinned_model =~ ^hf://[^@]+@[0-9a-f]{40}/.+$ && $pinned_sha256 =~ ^[0-9a-f]{64}$ ]] ||
        cusco_fail "CUSCO_PINNED_MODEL_URI and CUSCO_PINNED_MODEL_SHA256 must be a pinned HF URI and its SHA-256"
    model=$pinned_model
fi
context_tokens=${CUSCO_TEST_CONTEXT_TOKENS-}
if [[ -v CUSCO_TEST_CONTEXT_TOKENS && ! $context_tokens =~ ^[1-9][0-9]*$ ]]; then
    cusco_fail "CUSCO_TEST_CONTEXT_TOKENS must be a positive integer"
fi
start_timeout=${CUSCO_TEST_START_TIMEOUT:-300}
results=${CUSCO_RESULT_DIR:-$root/results}
marker=.cusco-test-data

case $data in
/*) ;;
*) cusco_fail "CUSCO_TEST_DATA_DIR must be an absolute path: $data" ;;
esac
[[ $start_timeout =~ ^[1-9][0-9]*$ ]] || cusco_fail "CUSCO_TEST_START_TIMEOUT must be a positive integer"
while [[ $data != / && $data == */ ]]; do data=${data%/}; done
[[ ${data##*/} != . && ${data##*/} != .. ]] || cusco_fail "refusing to replace $data"
[ ! -L "$data" ] || cusco_fail "refusing to replace a symlink: $data"
data=$(realpath -m -- "$data")
[ "$data" != / ] || cusco_fail "refusing to replace /"
mkdir -p -- "$results" 2>/dev/null && [ -w "$results" ] ||
    cusco_fail "cannot write results to $results (a container run may have left it owned by root)"

listen=$(sed -n 's/^listen:[[:space:]]*//p' "$root/config/test.yaml")
[ -n "$listen" ] || cusco_fail "config/test.yaml has no listen address"
base="http://$listen"
# Sidecar lock inodes live outside the data directory and are never deleted.
# Lock both resources: either could match an invocation in another checkout.
lock_file() {
    local key file
    key=$(printf '%s' "$1" | sha256sum)
    file=/tmp/cusco-host-test-${key%% *}.lock
    (umask 022; set -C; : >"$file") 2>/dev/null || true
    [[ -f $file && ! -L $file ]] || cusco_fail "invalid host-test lock: $file"
    printf '%s\n' "$file"
}
for resource in "listen:$listen" "data:$data"; do
    file=$(lock_file "$resource")
    if [[ $resource == listen:* ]]; then
        exec 8<"$file"
        flock -n 8 || cusco_fail "another host test owns $resource"
    else
        exec 9<"$file"
        flock -n 9 || cusco_fail "another host test owns $resource"
    fi
done

http() {
    curl -q --noproxy '*' "$@"
}
require_free_listener() {
    local probe=0
    http -s -o /dev/null --max-time 2 "$base/" || probe=$?
    [ "$probe" -eq 7 ] || cusco_fail "$listen is already in use; stop the other service first"
}
require_free_listener

[ -n "${CUSCO_SELECTED_GPU_PCI_IDS:-}" ] || cusco_select_gpu
cusco_host_build
cusco_host_python
require_free_listener

# Only ever delete a directory this script created.
if [ -e "$data" ] || [ -L "$data" ]; then
    [ -d "$data" ] && [ ! -L "$data" ] && [ -e "$data/$marker" ] ||
        cusco_fail "refusing to replace $data: it is not a Cusco test data directory (no $marker)"
    rm -rf -- "$data"
fi
mkdir -p -- "$data/db" "$data/spill" "$data/user-models"
touch -- "$data/$marker"
if [ -n "$context_tokens" ]; then
    awk -v tokens="$context_tokens" '
        /^  context_tokens: / { $0 = "  context_tokens: " tokens; replaced++ }
        { print }
        END { if (replaced != 1) exit 1 }
    ' "$root/config/test.yaml" >"$data/config.yaml" ||
        cusco_fail "config/test.yaml must contain one context_tokens setting"
else
    cp -- "$root/config/test.yaml" "$data/config.yaml"
fi
printf 'models: []\n' >"$data/user.yaml"
cusco_model_cache "$data/models"
log="$data/service.log"

cd -- "$root"
# Bash job control gives each asynchronous command a process group, so the
# supplied client and any subprocesses it starts can be cancelled together.
set -m
server= client= stop_status=0

stop() {
    trap '' INT TERM HUP
    if [ -n "$client" ]; then
        kill -TERM -- "-$client" 2>/dev/null || true
    fi
    if [ -n "$server" ]; then
        # The launcher forwards TERM to the service and waits for it.
        kill -TERM "$server" 2>/dev/null || true
    fi
    if [ -n "$client" ]; then
        local i
        for ((i=0; i<10; i++)); do
            kill -0 -- "-$client" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL -- "-$client" 2>/dev/null || true
        wait "$client" 2>/dev/null || true
    fi
    if [ -n "$server" ]; then
        wait "$server" 2>/dev/null || true
    fi
}
arm_signals() {
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
}
spawn() {
    local slot=$1
    shift
    # Defer termination only until cleanup can find the new child.
    trap 'stop_status=130' INT
    trap 'stop_status=143' TERM
    trap 'stop_status=129' HUP
    (exec "$@" 8<&- 9<&- </dev/null) &
    printf -v "$slot" '%d' "$!"
    arm_signals
    [ "$stop_status" -eq 0 ] || exit "$stop_status"
}
request() {
    local status=0
    spawn client curl -q --noproxy '*' -H "Authorization: Bearer $token" "$@"
    wait "$client" || status=$?
    client=
    return "$status"
}
trap stop EXIT
arm_signals
spawn server env "CUSCO_DATA_DIR=$data" "CUSCO_BEARER_TOKEN=$token" ./run-host.trn >"$log" 2>&1

service_failed() {
    echo "cusco: $1; last service output ($log):" >&2
    tail -n 40 -- "$log" >&2 || true
    exit 1
}

echo "cusco: starting the service (log: $log)" >&2
deadline=$((SECONDS + start_timeout))
while true; do
    kill -0 "$server" 2>/dev/null || service_failed "the service exited before becoming ready"
    remaining=$((deadline - SECONDS))
    [ "$remaining" -gt 0 ] || service_failed "the service was not ready after ${start_timeout}s"
    # A different process may have bound the port after the preflight.
    # Require evidence that this launcher bound it before trusting HTTP.
    if grep -Fxq "Cusco listening on $listen" "$log" &&
        request -sf -o /dev/null --max-time "$((remaining < 2 ? remaining : 2))" "$base/cusco/v1/status"; then
        kill -0 "$server" 2>/dev/null || service_failed "the service exited while becoming ready"
        break
    fi
    [ "$SECONDS" -ge "$deadline" ] || sleep 1
done

echo "cusco: installing $model" >&2
payload=$(python3 -c '
import json, sys
model, digest = sys.argv[1:]
body = {"model": model, "stream": False}
if digest:
    body["sha256"] = digest
print(json.dumps(body))
' "$model" "$pinned_sha256")
response=$data/pull-response.json
request -sS --fail-with-body -H 'Content-Type: application/json' -d "$payload" \
    "$base/cusco/v1/api/pull" >"$response" ||
    service_failed "model install failed: $(<"$response")"
if [ -n "$pinned_sha256" ]; then
    tags=$data/installed-models.json
    request -sSf --max-time 2 "$base/cusco/v1/api/tags" >"$tags" ||
        service_failed "cannot read installed model identity"
    python3 -c '
import json, sys
model, digest = sys.argv[1:]
if not any(row["id"] == model and row["revision"] == model and row["sha256"] == digest
           for row in json.load(sys.stdin)["models"]):
    sys.exit("installed model does not match the acceptance pin")
' "$model" "$pinned_sha256" <"$tags" ||
        service_failed "installed model does not match the acceptance pin"
fi

export CUSCO_TEST_BASE_URL=$base CUSCO_TEST_TOKEN=$token CUSCO_TEST_MODEL_URI=$model
export CUSCO_TEST_DATA_DIR=$data CUSCO_RESULT_DIR=$results
export CUSCO_SMOKE_BASE_URL=$base CUSCO_SMOKE_TOKEN=$token CUSCO_SMOKE_MODEL=$model
export CUSCO_SMOKE_OUTPUT=${CUSCO_SMOKE_OUTPUT:-$results/smoke-report.json}

if [ "$#" -eq 0 ]; then
    echo "cusco: serving $base (token $token); press Ctrl-C to stop" >&2
    wait "$server"
    exit
fi
status=0
# Do not let an ambient HTTP proxy route local smoke traffic elsewhere.
proxy_exceptions=${no_proxy:-${NO_PROXY:-}}
export no_proxy=${proxy_exceptions:+$proxy_exceptions,}${listen%:*}
export NO_PROXY=$no_proxy
spawn client "$@"
wait "$client" || status=$?
exit "$status"
