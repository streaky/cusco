#!/usr/bin/env bash
# Usage: bash tools/check-shim-freshness.sh [disposable-image-tag]
# No GPU or test data required. Supplying a tag also checks the packaged binary.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
# Terrane's Cargo sandbox mounts a private /tmp. Keep local dependency
# sources outside it so only build scratch space is hidden.
mkdir -p -- "$root/target"
workspace=$(mktemp -d "$root/target/shim-freshness.XXXXXXXX")
trap 'rm -rf -- "$workspace"' EXIT
checkout=$workspace/projects/cusco
copy_source() {
    local source=$1 destination=$2
    mkdir -p -- "$destination"
    (
        cd -- "$source"
        git ls-files -co --exclude-standard -z | tar --null -T - -cf -
    ) | tar -xf - -C "$destination"
}
cp -- "$root/../../rust-toolchain.toml" "$workspace/"
# Copy current source (including uncommitted fixes), but no in-place caches.
copy_source "$root" "$checkout"
for package in http-server template; do
    copy_source "$root/../../packages/$package" "$workspace/packages/$package"
done
cd -- "$checkout"
export CUSCO_GGML_CUDA=OFF

build() {
    local report
    report=$(./run-host.trn --build-only)
    printf '%s\n' "$report" | awk '/^CUSCO_SERVICE_BIN=/ { sub(/^[^=]*=/, ""); print }'
}

marker=mock://cusco-native-freshness-witness
before=$(build)
[ -x "$before" ]
if grep -aFq -- "$marker" "$before"; then
    echo 'unexpected freshness marker in baseline service' >&2
    exit 1
fi

shim=native/shim/cusco_executor.cpp
awk -v marker="$marker" '
    { edited += gsub(/mock:\/\/deterministic/, marker); print }
    END { if (edited == 0) exit 1 }
' "$shim" >"$shim.next"
mv -- "$shim.next" "$shim"

after=$(build)
grep -aFq -- "$marker" "$after" || {
    echo 'shim-only change did not reach the service executable' >&2
    exit 1
}
if [ -n "${1:-}" ]; then
    tools/build-image.sh "$1"
    docker run --rm --entrypoint grep "$1" -aFq -- "$marker" /usr/local/bin/cusco-service
fi
printf 'shim-only change reached the %sservice executable\n' "${1:+packaged }"
