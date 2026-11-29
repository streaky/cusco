# shellcheck shell=bash
# Shared host test environment, sourced by tools/host-test.sh and
# tools/host-gate.sh. Everything is built in place in the checkout: the native
# libraries and the service come from ./run-host.trn, the same build the
# development runner uses, and Python runtimes live under the ignored .trn/.

cusco_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cusco_model_store=${CUSCO_TEST_MODEL_STORE:-$cusco_root/test-models}
cusco_canonical_model=hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf

cusco_fail() {
    echo "cusco: $*" >&2
    exit 1
}

# Build the native libraries and the release service in place, then expose them
# to Cargo (which links the executor against them) and to the dynamic loader.
# Skip the build, not loader setup, when all three output paths are supplied.
cusco_host_build() {
    if [ -z "${CUSCO_SERVICE_BIN:-}" ] || [ -z "${CUSCO_NATIVE_LIB_DIR:-}" ] ||
        [ -z "${CUSCO_LLAMA_LIB_DIR:-}" ]; then
        local report key value
        echo "cusco: building in place with ./run-host.trn --build-only" >&2
        report=$(cd -- "$cusco_root" && ./run-host.trn --build-only) ||
            cusco_fail "host build failed"
        while IFS='=' read -r key value; do
            case $key in
            CUSCO_NATIVE_LIB_DIR | CUSCO_LLAMA_LIB_DIR | CUSCO_SERVICE_BIN) export "$key=$value" ;;
            '') ;;
            *) cusco_fail "unexpected build report line: $key=$value" ;;
            esac
        done <<<"$report"
        [ -n "${CUSCO_SERVICE_BIN:-}" ] && [ -n "${CUSCO_NATIVE_LIB_DIR:-}" ] &&
            [ -n "${CUSCO_LLAMA_LIB_DIR:-}" ] || cusco_fail "incomplete build report"
    fi
    local libraries=$CUSCO_NATIVE_LIB_DIR:$CUSCO_LLAMA_LIB_DIR
    case ${LD_LIBRARY_PATH:-} in
        "$libraries" | "$libraries":*) ;;
        *) export LD_LIBRARY_PATH=$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
    esac
}

# Only reuse externally supplied paths if the caller explicitly identifies
# them as CPU build outputs.
cusco_host_cpu_build() {
    if [ "${CUSCO_GGML_CUDA:-}" != OFF ]; then
        unset CUSCO_SERVICE_BIN CUSCO_NATIVE_LIB_DIR CUSCO_LLAMA_LIB_DIR
    fi
    unset CUSCO_REQUESTED_HOST_GPU CUSCO_SELECTED_GPU_PCI_IDS
    export CUSCO_GGML_CUDA=OFF CUDA_VISIBLE_DEVICES=
    cusco_host_build
}

# Judge reports independently of the result directory: an existing report can
# be unwritable even when its directory (and adjacent reports) is writable.
cusco_preflight_outputs() {
    local output parent
    for output; do
        parent=$(dirname -- "$output")
        if ! mkdir -p -- "$parent" 2>/dev/null || [ ! -w "$parent" ] || [ ! -x "$parent" ] ||
            [ -L "$output" ] ||
            { [ -e "$output" ] && { [ ! -f "$output" ] || [ ! -w "$output" ]; }; }; then
            cusco_fail "cannot write report to $output (use a writable report path or CUSCO_RESULT_DIR)"
        fi
    done
}

# Create or refresh a uv-managed virtual environment from a requirements file
# and put it first on PATH. The environment is rebuilt only when the
# requirements change.
cusco_python_env() {
    local venv=$1 requirements=$2 stamp hash
    command -v uv >/dev/null || cusco_fail "uv is required to create $venv"
    hash=$(sha256sum -- "$requirements" | cut -d' ' -f1)
    stamp=$venv/.requirements.sha256
    if [ ! -x "$venv/bin/python3" ] || [ "$(cat -- "$stamp" 2>/dev/null)" != "$hash" ]; then
        echo "cusco: preparing $venv" >&2
        rm -rf -- "$venv"
        uv venv --quiet --python 3.12 -- "$venv" || cusco_fail "cannot create $venv"
        uv pip install --quiet --python "$venv/bin/python3" -r "$requirements" ||
            cusco_fail "cannot install $requirements into $venv"
        printf '%s\n' "$hash" >"$stamp"
    fi
    export PATH=$venv/bin${PATH:+:$PATH}
}

# The Python environment for Cusco's own test tools and protocol suites.
cusco_host_python() {
    cusco_python_env "$cusco_root/.trn/host-venv" "$cusco_root/tools/host-requirements.txt"
}

# Prepare a model registry cache at $1 whose file store is the persistent
# model store. Revision refs stay in $1, so each fresh cache resolves the
# revision again without downloading the model.
cusco_model_cache() {
    local cache=$1
    mkdir -p -- "$cusco_model_store" "$cache" || cusco_fail "cannot create $cache"
    [ -e "$cache/models" ] || [ -L "$cache/models" ] ||
        ln -s -- "$(cd -- "$cusco_model_store" && pwd)" "$cache/models"
}

# Resolve nvidia-smi indices to GPU UUIDs before filtering CUDA. The
# corresponding PCI addresses are the expected native allocation inventory.
cusco_select_gpu() {
    local requested=${CUSCO_GPU_DEVICE_ID:-} inventory row index uuid pci
    local uuids= pci_ids=
    local uuid_pattern='GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}'
    local pci_pattern='[[:xdigit:]]{4,8}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]'
    local -A seen_indices=() seen_uuids=() seen_pci=()
    if [ -z "$requested" ] && [ "${1:-}" != required ]; then
        unset CUSCO_REQUESTED_HOST_GPU CUSCO_SELECTED_GPU_PCI_IDS
        return 0
    fi
    requested=${requested:-0}
    [[ "$requested" == all || "$requested" =~ ^(0|[1-9][0-9]*)$ ]] ||
        cusco_fail "CUSCO_GPU_DEVICE_ID must be an nvidia-smi index or all"
    inventory=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader,nounits) ||
        cusco_fail "cannot query the NVIDIA GPU inventory"
    while IFS= read -r row; do
        row=${row//[[:space:]]/}
        if [[ ! "$row" =~ ^(0|[1-9][0-9]*),(${uuid_pattern}),(${pci_pattern})$ ]]; then
            cusco_fail "invalid NVIDIA GPU inventory row: $row"
        fi
        index=${BASH_REMATCH[1]} uuid=${BASH_REMATCH[2]} pci=${BASH_REMATCH[4],,}
        if [[ ${seen_indices[$index]+x} || ${seen_uuids[$uuid]+x} || ${seen_pci[$pci]+x} ]]; then
            cusco_fail "duplicate NVIDIA GPU inventory row: $row"
        fi
        seen_indices[$index]=1 seen_uuids[$uuid]=1 seen_pci[$pci]=1
        if [[ "$requested" == all || "$requested" == "$index" ]]; then
            uuids=${uuids:+$uuids,}$uuid
            pci_ids=${pci_ids:+$pci_ids,}$pci
        fi
    done <<< "$inventory"
    [ -n "$uuids" ] || cusco_fail "requested NVIDIA GPU $requested is unavailable"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$uuids
    export CUSCO_REQUESTED_HOST_GPU=$requested CUSCO_SELECTED_GPU_PCI_IDS=$pci_ids
}
