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
#   CUSCO_TEST_START_TIMEOUT  seconds to wait for startup (default 300)
#   CUSCO_RESULT_DIR          where clients write results (default ./results)
#   CUSCO_GPU_DEVICE_ID       nvidia-smi index of the only GPU to expose
# Other variables, such as CUSCO_SERVICE_BIN, pass through to run-host.trn.
set -euo pipefail

# shellcheck source=tools/host-env.sh
. "$(dirname -- "$0")/host-env.sh"
root=$cusco_root
data=${CUSCO_TEST_DATA_DIR:-/tmp/cusco-test-data}
model=${CUSCO_TEST_MODEL_URI:-$cusco_canonical_model}
token=${CUSCO_TEST_TOKEN:-host-test-token}
start_timeout=${CUSCO_TEST_START_TIMEOUT:-300}
results=${CUSCO_RESULT_DIR:-$root/results}
marker=.cusco-test-data

case $data in
/*) ;;
*) cusco_fail "CUSCO_TEST_DATA_DIR must be an absolute path: $data" ;;
esac
mkdir -p -- "$results" 2>/dev/null && [ -w "$results" ] ||
    cusco_fail "cannot write results to $results (a container run may have left it owned by root)"

listen=$(sed -n 's/^listen:[[:space:]]*//p' "$root/config/test.yaml")
[ -n "$listen" ] || cusco_fail "config/test.yaml has no listen address"
base="http://$listen"
# A service already on this address would answer for the wrong data directory.
probe=0
curl -s -o /dev/null --max-time 2 "$base/" || probe=$?
[ "$probe" -eq 7 ] || cusco_fail "$listen is already in use; stop the other service first"

cusco_select_gpu
cusco_host_build
cusco_host_python

# Only ever delete a directory this script created.
if [ -e "$data" ] || [ -L "$data" ]; then
    [ -d "$data" ] && [ ! -L "$data" ] && [ -e "$data/$marker" ] ||
        cusco_fail "refusing to replace $data: it is not a Cusco test data directory (no $marker)"
    rm -rf -- "$data"
fi
mkdir -p -- "$data/db" "$data/spill" "$data/user-models"
touch -- "$data/$marker"
cp -- "$root/config/test.yaml" "$data/config.yaml"
printf 'models: []\n' >"$data/user.yaml"
cusco_model_cache "$data/models"
log="$data/service.log"

cd -- "$root"
CUSCO_DATA_DIR=$data CUSCO_BEARER_TOKEN=$token ./run-host.trn >"$log" 2>&1 &
server=$!

stop() {
    if kill -0 "$server" 2>/dev/null; then
        # run-host.trn forwards termination to the service and waits for it.
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

service_failed() {
    echo "cusco: $1; last service output ($log):" >&2
    tail -n 40 -- "$log" >&2 || true
    exit 1
}

echo "cusco: starting the service (log: $log)" >&2
deadline=$((SECONDS + start_timeout))
until curl -sf -o /dev/null -H "Authorization: Bearer $token" "$base/cusco/v1/status"; do
    kill -0 "$server" 2>/dev/null || service_failed "the service exited before becoming ready"
    [ "$SECONDS" -lt "$deadline" ] || service_failed "the service was not ready after ${start_timeout}s"
    sleep 1
done

echo "cusco: installing $model" >&2
installed=0
response=$(curl -sS --fail-with-body \
    -H "Authorization: Bearer $token" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"stream\":false}" \
    "$base/cusco/v1/api/pull") || installed=$?
[ "$installed" -eq 0 ] || service_failed "model install failed: $response"

export CUSCO_TEST_BASE_URL=$base CUSCO_TEST_TOKEN=$token CUSCO_TEST_MODEL_URI=$model
export CUSCO_TEST_DATA_DIR=$data CUSCO_RESULT_DIR=$results
export CUSCO_SMOKE_BASE_URL=${CUSCO_SMOKE_BASE_URL:-$base}
export CUSCO_SMOKE_TOKEN=${CUSCO_SMOKE_TOKEN:-$token}
export CUSCO_SMOKE_MODEL=${CUSCO_SMOKE_MODEL:-$model}
export CUSCO_SMOKE_OUTPUT=${CUSCO_SMOKE_OUTPUT:-$results/smoke-report.json}

if [ "$#" -eq 0 ]; then
    echo "cusco: serving $base (token $token); press Ctrl-C to stop" >&2
    wait "$server"
    exit
fi
status=0
"$@" || status=$?
exit "$status"
