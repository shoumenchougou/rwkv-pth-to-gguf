import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import convert


class PlanTest(unittest.TestCase):
    def invoke(self, *args, check=True):
        return subprocess.run(
            [sys.executable, str(convert.ROOT / "convert.py"),
             "rwkv7-g1n-1.5b-20261212-ctx65536.pth", "--plan", *args],
            capture_output=True, text=True, check=check)

    def test_defaults(self):
        plan = json.loads(self.invoke().stdout)
        self.assertEqual(list(plan), ["FP16", "Q8_0", "Q4_K_M", "Q5_K_M", "Q6_K"])
        for q, cmd in plan.items():
            self.assertEqual(Path(cmd[2]), convert.SCRIPT)
            self.assertEqual(Path(cmd[3]).suffix, ".pth")
            self.assertEqual(cmd[cmd.index("--bits") + 1], "16" if q == "FP16" else q[1])
            self.assertEqual(cmd[cmd.index("--context") + 1], "65536")
            if q in ("FP16", "Q8_0"):
                self.assertNotIn("--preset", cmd)
            else:
                self.assertEqual(cmd[cmd.index("--preset") + 1], "extended")
            for name, asset in [("--vocab", convert.VOCAB), ("--chat-template", convert.TEMPLATE)]:
                self.assertEqual(Path(cmd[cmd.index(name) + 1]), asset)
                self.assertTrue(asset.is_file())
            stem = Path(cmd[3]).stem if q == "FP16" else "rwkv7-g1n-1.5b"
            self.assertEqual(Path(cmd[-1]).name, f"{stem}-{q}.gguf")

    def test_direct_formats_are_independent(self):
        for bit, label in (("8", "Q8_0"), ("16", "FP16")):
            plan = json.loads(self.invoke("--bits", bit).stdout)
            self.assertEqual(list(plan), [label])
            self.assertEqual(Path(plan[label][3]).suffix, ".pth")
        plan = json.loads(self.invoke("--bits", "4", "8", "16").stdout)
        self.assertEqual(list(plan), ["Q4_K_M", "Q8_0", "FP16"])

    def test_one_bit_width(self):
        plan = json.loads(self.invoke("--bits", "4", "--tile", "1024", "--chunk", "2048").stdout)
        self.assertEqual(list(plan), ["Q4_K_M"])
        cmd = plan["Q4_K_M"]
        self.assertEqual(cmd[cmd.index("--tile") + 1], "1024")
        self.assertEqual(cmd[cmd.index("--chunk") + 1], "2048")

    def test_bad_options(self):
        for args in [("--bits", "4", "4"), ("--bits", "7"), ("--tile", "0"),
                     ("--context-length", "8192"), ("--chunk", "-1")]:
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args, check=False).returncode, 2)

    def test_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rwkv7-g1n-2.9b-20261212-ctx65536.pth"
            src.touch()
            folder = Path(tmp) / "rwkv7-g1n-2.9b-quant-gguf"
            folder.mkdir()
            result = subprocess.run([sys.executable, str(convert.ROOT / "convert.py"),
                                     str(src), "--output", tmp], capture_output=True, text=True)
            self.assertIn("output exists", result.stderr)
            self.assertEqual(list(folder.iterdir()), [])

    def test_windows_bridge_passes_paths_as_arguments(self):
        args = type("Args", (), dict(source=Path("a b.pth"), output=Path("out"), bits=[4, 6],
                                    tile=1024, chunk=2048, context_length=65536, readme=Path("card.md"),
                                    wsl_python=None))
        with patch.dict(convert.os.environ, RWKV_WSL_PYTHON="/venv/bin/python"), \
             patch("subprocess.check_output", side_effect=lambda cmd, **kw: cmd[-1]), \
             patch("subprocess.run") as run:
            convert.wsl(args)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:3], ["wsl.exe", "-e", "/venv/bin/python"])
        self.assertIn(str(args.source.resolve()), cmd)
        self.assertEqual(cmd[cmd.index("--bits") + 1:cmd.index("--tile")], ["4", "6"])
        self.assertEqual(cmd[-1], str(args.readme.resolve()))

    def test_windows_native_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rwkv7-g1n-1.5b-ctx65536.pth"
            src.touch()
            args = ["convert.py", str(src), "--output", tmp, "--bits", "4"]
            with patch.object(sys, "platform", "win32"), patch.object(sys, "argv", args), \
                 patch.dict(convert.os.environ, RWKV_GGUF_USE_WSL="0"), \
                 patch.object(convert, "wsl") as bridge, patch("subprocess.run") as run, \
                 patch.object(convert, "validate", return_value=({}, {})):
                convert.main()
                bridge.assert_not_called()
                self.assertEqual(run.call_args.args[0][:3], [sys.executable, "-u", str(convert.SCRIPT)])

    def test_wsl_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rwkv7-g1n-1.5b-ctx65536.pth"
            src.touch()
            for flag, env in [(["--wsl"], "0"), ([], "1")]:
                args = ["convert.py", str(src), "--output", tmp, *flag]
                with patch.object(sys, "platform", "win32"), patch.object(sys, "argv", args), \
                     patch.dict(convert.os.environ, RWKV_GGUF_USE_WSL=env), \
                     patch("shutil.which", return_value="wsl.exe"), patch.object(convert, "wsl") as bridge:
                    convert.main()
                    bridge.assert_called_once()

    def test_wsl_flag_rejected_inside_linux(self):
        with patch.object(sys, "platform", "linux"), \
             patch.object(sys, "argv", ["convert.py", "rwkv7-g1n-1.5b-ctx65536.pth", "--wsl"]), \
             patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            convert.main()
        self.assertEqual(error.exception.code, 2)

    def test_explicit_wsl_python_selects_bridge_and_overrides_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rwkv7-g1n-1.5b-ctx65536.pth"
            src.touch()
            python = "/opt/my env/bin/python"
            args = ["convert.py", str(src), "--output", tmp, "--wsl-python", python]
            with patch.object(sys, "platform", "win32"), patch.object(sys, "argv", args), \
                 patch.dict(convert.os.environ, RWKV_WSL_PYTHON="/other/bin/python"), \
                 patch("shutil.which", return_value="wsl.exe"), \
                 patch("subprocess.check_output", side_effect=lambda cmd, **kw: cmd[-1]), \
                 patch("subprocess.run") as run:
                convert.main()
                self.assertEqual(run.call_args.args[0][:3], ["wsl.exe", "-e", python])

    def test_relative_wsl_python_rejected(self):
        self.assertEqual(self.invoke("--wsl-python", "relative/bin/python", check=False).returncode, 2)


if __name__ == "__main__":
    unittest.main()
