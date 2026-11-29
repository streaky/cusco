#!/usr/bin/env python3
"""Host GPU selection contracts without a driver or physical GPUs."""
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIRST = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
SECOND = "GPU-11111111-2222-3333-4444-555555555555"
INVENTORY = f"2, {SECOND}, 00000000:42:00.0\n0, {FIRST}, 00000000:AF:00.0"


class GpuSelectionTests(unittest.TestCase):
    def select(self, requested=None, inventory=INVENTORY, query_status=0):
        env = os.environ.copy()
        env.pop("CUSCO_GPU_DEVICE_ID", None)
        env.update(INVENTORY=inventory, QUERY_STATUS=str(query_status), CUDA_VISIBLE_DEVICES="ambient")
        if requested is not None:
            env["CUSCO_GPU_DEVICE_ID"] = requested
        return subprocess.run(
            ["bash", "-euc", r'''
source tools/host-env.sh
nvidia-smi() { printf '%s\n' "$INVENTORY"; return "$QUERY_STATUS"; }
cusco_select_gpu required
printf '%s\n' "$CUSCO_REQUESTED_HOST_GPU" "$CUDA_VISIBLE_DEVICES" "$CUSCO_SELECTED_GPU_PCI_IDS"
'''],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_default_uses_nvidia_smi_index_not_row_order_or_ambient_visibility(self):
        result = self.select()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["0", FIRST, "00000000:af:00.0"])

    def test_all_is_an_explicit_opt_in(self):
        result = self.select("all")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "all", f"{SECOND},{FIRST}", "00000000:42:00.0,00000000:af:00.0",
        ])

    def test_invalid_or_unavailable_selection_fails(self):
        for requested, inventory, status in [
            ("1", INVENTORY, 0), ("0,2", INVENTORY, 0), (None, "", 0),
            (None, INVENTORY, 1), (None, INVENTORY + "\n" + INVENTORY, 0),
            (None, "0, GPU-bad, 00000000:AF:00.0", 0),
        ]:
            with self.subTest(requested=requested, inventory=inventory, status=status):
                result = self.select(requested, inventory, status)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
