#!/usr/bin/env bash
# Build the production image from the in-place host build.
#
#   tools/build-image.sh [tag]      (default: $CUSCO_IMAGE or cusco-server:latest)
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
tag=${1:-${CUSCO_IMAGE:-cusco-server:latest}}

# Always rebuild, so the image matches the current checkout rather than paths
# inherited from the caller. The image shares the development build, including
# its CUDA architectures (run-host.trn default, or CUSCO_CUDA_ARCHITECTURES).
unset CUSCO_SERVICE_BIN CUSCO_NATIVE_LIB_DIR CUSCO_LLAMA_LIB_DIR
cusco_host_build

context=$cusco_root/target/image-context
rm -rf -- "$context"
mkdir -p -- "$context/lib" "$context/licenses"
cp -- "$CUSCO_SERVICE_BIN" "$context/cusco-service"

# Stage each library resolved outside the system library directories under its
# SONAME. libcuda resolves to the host driver and is supplied at run time.
missing=$(ldd "$CUSCO_SERVICE_BIN" "$CUSCO_LLAMA_LIB_DIR"/*.so.*.* | grep 'not found' || true)
[ -z "$missing" ] || cusco_fail "unresolved host libraries:"$'\n'"$missing"
staged=0
while read -r name _ path _; do
    case $path in
    /usr/lib/* | /usr/lib64/* | /lib/* | /lib64/*) ;;
    /*)
        [ -e "$context/lib/$name" ] || {
            cp -L -- "$path" "$context/lib/$name"
            staged=$((staged + 1))
        }
        ;;
    esac
done < <(ldd "$CUSCO_SERVICE_BIN" "$CUSCO_LLAMA_LIB_DIR"/*.so.*.* | grep ' => /')
[ -e "$context/lib/libllama.so.0" ] || cusco_fail "the service does not load libllama from the build"

tag_name=$(tr -d '\r\n' <"$cusco_root/llama.cpp-version.txt")
cp -- "$cusco_root/target/llama-src/$tag_name/LICENSE" "$context/licenses/llama.cpp-LICENSE"
nvcc=$(sed -n 's/^CMAKE_CUDA_COMPILER:FILEPATH=//p' "$CUSCO_LLAMA_LIB_DIR/../CMakeCache.txt")
if [ -n "$nvcc" ] && [ -f "$(dirname -- "$nvcc")/../EULA.txt" ]; then
    cp -- "$(dirname -- "$nvcc")/../EULA.txt" "$context/licenses/CUDA-EULA.txt"
fi

echo "cusco: staged the service and $staged libraries in $context" >&2
docker build -f "$cusco_root/Dockerfile" -t "$tag" "$context"
echo "cusco: built $tag" >&2
