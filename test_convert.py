import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import convert


class PlanTest(unittest.TestCase):
    def plan(self, *args):
        result = subprocess.run(
            [sys.executable, str(convert.ROOT / "convert.py"),
             "rwkv7-g1n-1.5b-20261212-ctx65536.pth", "--plan", *args],
            env={**os.environ, "RWKV_QUANTIZER": ""}, capture_output=True,
            text=True, check=True)
        return json.loads(result.stdout)

    def test_defaults(self):
        plan = self.plan()
        self.assertEqual(list(plan), ["FP16", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"])
        self.assertIn("65536", plan["FP16"])
        for q in convert.QUANTS:
            cmd = plan[q]
            self.assertIn("b13408", cmd[0])
            self.assertEqual(cmd[-1], q)
            self.assertEqual(cmd[1:-3], ["--token-embedding-type", "q6_k"]
                             if q in ("Q4_K_M", "Q5_K_M") else [])

    def test_override(self):
        tool = Path("old build") / convert.EXE
        plan = self.plan("--quantizer", str(tool), "--threads", "8", "--imatrix", "matrix.dat")
        for q in convert.QUANTS:
            self.assertEqual(plan[q][:3], [str(tool.resolve()), "--imatrix", "matrix.dat"])
            self.assertEqual(plan[q][-2:], [q, "8"])

    def test_context_conflict(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.plan("--context-length", "8192")

