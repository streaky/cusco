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
# Skipped when CUSCO_SERVICE_BIN and both library directories are already set.
cusco_host_build() {
    if [ -n "${CUSCO_SERVICE_BIN:-}" ] && [ -n "${CUSCO_NATIVE_LIB_DIR:-}" ] &&
        [ -n "${CUSCO_LLAMA_LIB_DIR:-}" ]; then
        return
    fi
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
    export LD_LIBRARY_PATH=$CUSCO_LLAMA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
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

# Restrict CUDA to the requested GPU, numbered as nvidia-smi numbers them.
cusco_select_gpu() {
    if [ -n "${CUSCO_GPU_DEVICE_ID:-}" ]; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CUSCO_GPU_DEVICE_ID
        export CUSCO_REQUESTED_HOST_GPU=$CUSCO_GPU_DEVICE_ID
    fi
}

# Hide every GPU so model-free checks run CPU-only, as on a GPU-less machine.
cusco_hide_gpus() {
    export CUDA_VISIBLE_DEVICES=
}
