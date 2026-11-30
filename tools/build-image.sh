#!/usr/bin/env bash
# Build the production image from the in-place host build.
#
#   tools/build-image.sh [tag]      (default: the Compose server image)
#
# ./run-host.trn --build-only compiles the llama.cpp libraries, the executor
# shim and the release service in the checkout. This script stages the service
# with every shared library it loads from that build or the CUDA toolkit, then
# builds the Dockerfile on the staged context. The base image supplies the
# system libraries and the NVIDIA container runtime supplies the driver, so the
# image base must match the host's glibc and libstdc++ generation; the image
# build fails if any staged binary has an unresolved dependency.
set -euo pipefail

# shellcheck source=tools/host-env.sh
. "$(dirname -- "$0")/host-env.sh"
[ "$#" -le 1 ] || cusco_fail "usage: tools/build-image.sh [tag]"
tag=${1:-}
if [ -z "$tag" ]; then
    # Resolve exactly what `docker compose up server` will use, including .env.
    # The build does not need a real service credential.
    tag=$(cd -- "$cusco_root" &&
        CUSCO_BEARER_TOKEN=${CUSCO_BEARER_TOKEN:-unused-for-build} \
            docker compose config --images server) || cusco_fail "cannot resolve the Compose server image"
fi
[[ -n $tag && $tag != *[[:space:]]* ]] || cusco_fail "expected one image tag, got: $tag"

# Always rebuild, so the image matches the current checkout rather than paths
# inherited from the caller. The image shares the development build, including
# its CUDA architectures (run-host.trn default, or CUSCO_CUDA_ARCHITECTURES).
unset CUSCO_SERVICE_BIN CUSCO_NATIVE_LIB_DIR CUSCO_LLAMA_LIB_DIR
cusco_host_build

context=$cusco_root/target/image-context
rm -rf -- "$context"
mkdir -p -- "$context/lib" "$context/licenses"
cp -- "$CUSCO_SERVICE_BIN" "$context/cusco-service"

# Inspect the loader's full dependency closure, including ggml backend DSOs
# that can be opened dynamically. Keep spaces in resolved paths intact.
shopt -s nullglob
llama_libraries=()
for library in "$CUSCO_LLAMA_LIB_DIR"/*.so "$CUSCO_LLAMA_LIB_DIR"/*.so.*; do
    [[ -f $library && ! -L $library ]] && llama_libraries+=("$library")
done
shopt -u nullglob
((${#llama_libraries[@]})) || cusco_fail "no llama.cpp libraries in $CUSCO_LLAMA_LIB_DIR"
# SONAMEs provided by the container runtime's driver mount, not the toolkit.
is_driver() {
    case $1 in
    libcuda.so|libcuda.so.*|libnvidia-ml.so.*|libnvidia-ptxjitcompiler.so.*|libnvidia-nvvm.so.*) return 0 ;;
    *) return 1 ;;
    esac
}
dependencies=$(LC_ALL=C ldd "$context/cusco-service" "${llama_libraries[@]}") ||
    cusco_fail "cannot inspect host library dependencies"
resolved='^[[:space:]]*([^[:space:]]+)[[:space:]]+=>[[:space:]]+(/.*)[[:space:]]+\(0x[[:xdigit:]]+\)$'
unresolved='^[[:space:]]*([^[:space:]]+)[[:space:]]+=>[[:space:]]+not found$'
declare -A staged_from=()
stage_library() {
    local name=$1 path=$2
    if [[ -v staged_from[$name] ]]; then
        [[ $path -ef ${staged_from[$name]} ]] || cusco_fail "conflicting resolutions for $name"
    else
        cp -L -- "$path" "$context/lib/$name"
        staged_from[$name]=$path
    fi
}
while IFS= read -r line; do
    if [[ $line =~ $resolved ]]; then
        name=${BASH_REMATCH[1]}
        path=${BASH_REMATCH[2]}
    elif [[ $line =~ $unresolved ]]; then
        name=${BASH_REMATCH[1]}
        if is_driver "$name"; then continue; fi
        cusco_fail "unresolved host library: $name"
    else
        continue
    fi
    if is_driver "$name"; then continue; fi
    case $name in
    libllama.so|libllama.so.*|libmtmd.so|libmtmd.so.*|libggml*.so|libggml*.so.*)
        [[ $path -ef "$CUSCO_LLAMA_LIB_DIR/$name" ]] ||
            cusco_fail "$name resolved outside the pinned llama.cpp build: $path"
        stage_library "$name" "$path" ;;
    libcudart.so.*|libcublas*.so.*|libnccl.so.*|libnvJitLink.so.*|libnvrtc*.so.*|\
    libcufft*.so.*|libcurand.so.*|libcusolver*.so.*|libcusparse*.so.*|\
    libcupti.so.*|libcufile*.so.*|libnvfatbin.so.*|libnvToolsExt.so.*|libnvvm.so.*)
        stage_library "$name" "$path" ;; # ship even when installed under /usr/lib
    esac
done <<<"$dependencies"
[ -e "$context/lib/libllama.so.0" ] || cusco_fail "the service does not load libllama from the build"
# Dynamic backend modules do not appear in a DT_NEEDED dependency list.
for library in "${llama_libraries[@]}"; do
    dynamic=$(LC_ALL=C readelf -dW "$library") || cusco_fail "cannot read ELF info for $library"
    soname=$(sed -n 's/^.*[(]SONAME[)].*\[\([^]]*\)\]$/\1/p' <<<"$dynamic")
    name=${soname:-${library##*/}}
    case $name in
    libggml*.so|libggml*.so.*) stage_library "$name" "$library" ;;
    esac
done

tag_name=$(tr -d '\r\n' <"$cusco_root/llama.cpp-version.txt")
cp -- "$cusco_root/target/llama-src/$tag_name/LICENSE" "$context/licenses/llama.cpp-LICENSE"
nvcc=$(sed -n 's/^CMAKE_CUDA_COMPILER:FILEPATH=//p' "$CUSCO_LLAMA_LIB_DIR/../CMakeCache.txt")
if [ -n "$nvcc" ] && [ -f "$(dirname -- "$nvcc")/../EULA.txt" ]; then
    cp -- "$(dirname -- "$nvcc")/../EULA.txt" "$context/licenses/CUDA-EULA.txt"
fi

echo "cusco: staged the service and ${#staged_from[@]} libraries in $context" >&2
docker build -f "$cusco_root/Dockerfile" -t "$tag" "$context"
echo "cusco: built $tag" >&2
