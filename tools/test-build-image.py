#!/usr/bin/env python3
"""Exercise image staging and Compose tag selection without building an image."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class BuildImageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="cusco-image-")
        self.addCleanup(temporary.cleanup)
        self.outside = Path(temporary.name)
        self.root = self.outside / "checkout with spaces"
        self.tools = self.root / "tools"
        self.tools.mkdir(parents=True)
        for name in ("build-image.sh", "host-env.sh"):
            shutil.copy2(ROOT / "tools" / name, self.tools / name)
        for name in ("compose.yaml", "Dockerfile", "llama.cpp-version.txt"):
            shutil.copy2(ROOT / name, self.root / name)
        pin = (self.root / "llama.cpp-version.txt").read_text().strip()
        source = self.root / "target" / "llama-src" / pin
        source.mkdir(parents=True)
        (source / "LICENSE").write_text("fixture license\n")

        self.native = self.root / "native build"
        self.llama = self.root / "llama build" / "bin"
        self.native.mkdir()
        self.llama.mkdir(parents=True)
        (self.llama.parent / "CMakeCache.txt").touch()
        self.compile("int llama(void) { return 1; }", "-shared", "-fPIC",
                     "-Wl,-soname,libllama.so.0", "-o", self.llama / "libllama.so.0")
        self.compile("int mtmd(void) { return 0; }", "-shared", "-fPIC",
                     "-Wl,-soname,libmtmd.so.0", "-o", self.llama / "libmtmd.so.0")
        self.compile("int driver(void) { return 2; }", "-shared", "-fPIC",
                     "-Wl,-soname,libcuda.so.1", "-o", self.native / "libcuda.so.1")
        self.compile("int llama(void); int mtmd(void); int driver(void); int main(void) { return llama() + mtmd() + driver(); }",
                     self.llama / "libllama.so.0", self.llama / "libmtmd.so.0", self.native / "libcuda.so.1",
                     "-o", self.root / "fixture service")
        self.script(self.root / "run-host.trn", r'''[ "$#" -eq 1 ]
[ "$1" = --build-only ]
printf '%s\n' "${CUSCO_GGML_CUDA-unset}" "${CUSCO_RESIDENT_KV_BRANCHES-unset}" > "$HOST_BUILD_ENV"
base=$PWD
printf '%s\n' "CUSCO_SERVICE_BIN=$base/fixture service" \
    "CUSCO_NATIVE_LIB_DIR=$base/native build" "CUSCO_LLAMA_LIB_DIR=$base/llama build/bin"
''')

        self.bin = self.outside / "bin"
        self.bin.mkdir()
        self.context = self.root / "target" / "image-context"
        self.env = {
            "HOME": str(Path.home()),
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "BUILD_ARGS": str(self.outside / "build-args"),
            "HOST_BUILD_ENV": str(self.outside / "host-build-env"),
            "REAL_DOCKER": shutil.which("docker") or "",
        }
        self.script(self.bin / "docker", r'''case "$1" in
    build) printf '%s\0' "$@" > "$BUILD_ARGS" ;;
    compose) [ "$2" = config ]; exec "${REAL_DOCKER:?Docker Compose is required}" "$@" ;;
    *) exit 1 ;;
esac
''')

    def compile(self, source, *args):
        path = self.root / "fixture.c"
        path.write_text(source)
        subprocess.run(["cc", path, *args], check=True, capture_output=True, timeout=5)

    @staticmethod
    def script(path, body):
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o755)

    def build(self, expected_tag, *args):
        result = subprocess.run(
            ["bash", self.tools / "build-image.sh", *args], cwd=self.outside,
            env=self.env, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        build_args = Path(self.env["BUILD_ARGS"]).read_bytes().split(b"\0")
        self.assertEqual(build_args, [
            b"build", b"-f", os.fsencode(self.root / "Dockerfile"), b"-t",
            expected_tag.encode(), os.fsencode(self.context), b"",
        ])
        self.assertEqual(Path(self.env["HOST_BUILD_ENV"]).read_text().splitlines(), [
            self.env.get("CUSCO_GGML_CUDA", "unset"),
            self.env.get("CUSCO_RESIDENT_KV_BRANCHES", "unset"),
        ])

    def test_explicit_build_overrides_are_forwarded(self):
        self.env.update(CUSCO_GGML_CUDA="OFF", CUSCO_RESIDENT_KV_BRANCHES="0")
        tag = "local/cusco-server:overrides-fixture"
        self.build(tag, tag)

    def test_stages_system_toolkit_but_not_non_system_driver_from_spaced_checkout(self):
        self.env["REAL_LDD"] = shutil.which("ldd") or ""
        self.env["FIXTURE_DRIVER"] = str(self.native / "libcuda.so.1")
        self.env["SYSTEM_ELF_PATH"] = str(self.outside / "system-elf-path")
        # Keep the real loader output for the checkout's ELF files. Add toolkit
        # SONAMEs pointing at an existing system ELF so no CUDA install or
        # writes under /usr/lib are needed to exercise the staging decision.
        self.script(self.bin / "ldd", r'''dependencies=$("$REAL_LDD" "$@")
[[ $dependencies == *"libcuda.so.1 => $FIXTURE_DRIVER ("* ]] ||
    { printf 'fixture driver did not resolve:\n%s\n' "$dependencies" >&2; exit 1; }
libc=$(sed -nE 's|^\s*libc\.so\.6\s+=>\s+((/usr)?/lib[^[:space:]]*/libc\.so\.6)\s+.*|\1|p' <<<"$dependencies" | head -n1)
[ -f "$libc" ]
printf '%s\n' "$libc" > "$SYSTEM_ELF_PATH"
printf '%s\n' "$dependencies"
printf '\t%s => %s (0x0)\n' libcudart.so.12 "$libc" libnccl.so.2 "$libc"
''')
        self.build("cusco-server:fixture", "cusco-server:fixture")
        staged = self.context / "lib"
        self.assertEqual({p.name for p in staged.iterdir()}, {
            "libllama.so.0", "libmtmd.so.0", "libcudart.so.12", "libnccl.so.2",
        })
        system_elf = Path(Path(self.env["SYSTEM_ELF_PATH"]).read_text().strip())
        for name, source in (("libllama.so.0", self.llama / "libllama.so.0"),
                             ("libcudart.so.12", system_elf), ("libnccl.so.2", system_elf)):
            self.assertEqual((staged / name).read_bytes(), source.read_bytes())

    def test_default_build_tag_uses_compose_dotenv(self):
        tag = "local/cusco-server:dotenv-fixture"
        (self.root / ".env").write_text(f"CUSCO_IMAGE={tag}\n")
        self.build(tag)


if __name__ == "__main__":
    unittest.main()
