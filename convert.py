# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "gguf==0.19.0",
#     "numpy==2.5.2; sys_platform == 'win32'",
#     "numpy>=2.0,<3; sys_platform == 'linux'",
#     "torch==2.9.1+cu128; sys_platform == 'win32'",
#     "triton-windows==3.7.1.post27; sys_platform == 'win32'",
#     "torch==2.12.0+cu130; sys_platform == 'linux'",
#     "triton==3.7.0; sys_platform == 'linux'",
# ]
#
# [tool.uv.sources]
# torch = [
#     { index = "cu128", marker = "sys_platform == 'win32'" },
#     { index = "cu130", marker = "sys_platform == 'linux'" },
# ]
#
# [[tool.uv.index]]
# name = "cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [[tool.uv.index]]
# name = "cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
# ///
"""Quantize an RWKV-7 G1 checkpoint on an NVIDIA GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "scripts/quantize_rwkv7.py"
VOCAB = ROOT / "assets/rwkv_vocab_v20230424.txt"
TEMPLATE = ROOT / "assets/fla-common/chat_template.jinja"
QUANTS = {16: "FP16", 8: "Q8_0", 4: "Q4_K_M", 5: "Q5_K_M", 6: "Q6_K"}
PROJECTIONS = ("time_mix_key", "time_mix_value", "time_mix_receptance",
               "time_mix_output", "channel_mix_key", "channel_mix_value")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(path, ctx, bits, reference=None):
    from gguf import GGUFReader, LlamaFileType
    g = GGUFReader(str(path))
    expected = {
        "general.architecture": "rwkv7",
        "general.file_type": int(getattr(LlamaFileType, "MOSTLY_" + ("F16" if bits == 16 else QUANTS[bits]))),
        "rwkv7.context_length": ctx,
        "tokenizer.chat_template": TEMPLATE.read_text(encoding="utf-8"),
        "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 0,
    }
    for name, value in expected.items():
        if not g.get_field(name) or g.get_field(name).contents() != value:
            raise ValueError(f"{path}: incorrect {name}")
    layers = g.get_field("rwkv7.block_count").contents()
    tensors = {t.name: t for t in g.tensors}
    if len(tensors) != 6 + 28 * layers or len(tensors) != len(g.tensors):
        raise ValueError(f"{path}: missing or duplicate tensors")
    body = {16: "F16", 8: "Q8_0"}.get(bits, f"Q{bits}_K")
    embedding = body if bits in (8, 16) else "Q6_K"
    kinds = {f"blk.{i}.{role}.weight": body
             for i in range(layers) for role in PROJECTIONS}
    kinds.update({"token_embd.weight": embedding, "output.weight": body})
    for name, kind in kinds.items():
        if name not in tensors or tensors[name].tensor_type.name != kind:
            raise ValueError(f"{path}: expected {kind} for {name}")
    shapes = {k: tuple(map(int, t.shape)) for k, t in tensors.items()}
    if reference is not None and shapes != reference:
        raise ValueError(f"{path}: tensor names or shapes changed")
    end = g.data_offset
    for t in sorted(g.tensors, key=lambda t: t.data_offset):
        if t.data_offset < end or t.data_offset % g.alignment or not t.n_bytes:
            raise ValueError(f"{path}: invalid tensor span: {t.name}")
        end = t.data_offset + t.n_bytes
    if end != path.stat().st_size:
        raise ValueError(f"{path}: invalid file length")
    return shapes, {"file": path.name, "bytes": int(end), "tensors": len(tensors),
                    "body_and_head": body, "embedding": embedding, "sha256": sha256(path)}


def command(src, target, ctx, bits, args):
    calibration = [] if bits in (8, 16) else ["--preset", "extended"]
    return [sys.executable, "-u", str(SCRIPT), str(src), "--bits", str(bits),
            *calibration, "--context", str(ctx), "--vocab", str(VOCAB),
            "--chat-template", str(TEMPLATE), "--chunk", str(args.chunk),
            "--tile", str(args.tile), "-o", str(target)]


def wsl(args):
    def query(*argv):
        return subprocess.check_output(["wsl.exe", "-e", *argv], encoding="utf-8").strip()

    def linux(path):
        return query("wslpath", "-a", "-u", str(path.resolve()))

    python = args.wsl_python or os.environ.get("RWKV_WSL_PYTHON") or query("printenv", "HOME") + "/.venvs/rwkv-gguf/bin/python"
    cmd = ["wsl.exe", "-e", python, "-u", linux(Path(__file__)), linux(args.source),
           "--output", linux(args.output), "--bits", *map(str, args.bits),
           "--tile", str(args.tile), "--chunk", str(args.chunk)]
    if args.context_length:
        cmd += ["--context-length", str(args.context_length)]
    if args.readme:
        cmd += ["--readme", linux(args.readme)]
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path("dist"))
    p.add_argument("--bits", nargs="+", type=int, choices=QUANTS, default=list(QUANTS))
    p.add_argument("--context-length", type=int)
    p.add_argument("--tile", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--readme", type=Path, help="Model card to copy into the GGUF folder")
    p.add_argument("--wsl", action="store_true",
                   default=sys.platform == "win32" and os.environ.get("RWKV_GGUF_USE_WSL") == "1",
                   help="Run in WSL2 instead of native Windows")
    p.add_argument("--wsl-python", metavar="PATH",
                   help="Use this absolute Linux Python path in WSL2 (implies --wsl)")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    if a.wsl_python is not None:
        if not a.wsl_python.startswith("/"):
            p.error("--wsl-python requires an absolute Linux path")
        a.wsl = True
    if a.wsl and sys.platform != "win32":
        p.error("--wsl is for Windows hosts only; run directly inside Linux or WSL2")
    src = a.source.resolve()
    m = re.fullmatch(r"(rwkv7-[\w.]+-\d+(?:\.\d+)?b)(?:-.*)?", src.stem, re.I)
    if not m or src.suffix.lower() != ".pth":
        p.error("expected rwkv7-<series>-<size>b-...pth")
    tag = re.search(r"-ctx(\d+)(?:-|$)", src.stem, re.I)
    ctx = a.context_length if a.context_length is not None else int(tag[1]) if tag else 0
    if min(ctx, a.chunk, a.tile) <= 0 or len(set(a.bits)) != len(a.bits):
        p.error("use positive context, chunk and tile sizes and unique bit widths")
    if tag and int(tag[1]) != ctx:
        p.error("context length conflicts with filename")
    prefix = m[1]
    out = a.output.resolve() / (prefix + "-quant-gguf")
    manifest = out.with_name(out.name + ".manifest.json")
    names = {b: f"{src.stem if b == 16 else prefix}-{QUANTS[b]}.gguf" for b in a.bits}
    if a.plan:
        if a.wsl:
            print("WSL2 requested. Preview uses host paths; no WSL process started.", file=sys.stderr)
        print(json.dumps({QUANTS[b]: command(src, out / name, ctx, b, a)
                          for b, name in names.items()}, indent=2, ensure_ascii=False))
        return
    for path in (src, SCRIPT, a.readme, TEMPLATE, VOCAB):
        if path and not path.is_file():
            p.error(f"missing file: {path}")
    if out.exists() or manifest.exists():
        p.error(f"output exists, choose another --output: {out}")
    if a.wsl:
        if not shutil.which("wsl.exe"):
            p.error("wsl.exe not found. Omit --wsl and unset RWKV_GGUF_USE_WSL for native Windows.")
        return wsl(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    reference = None
    # Keep incomplete runs out of the upload script's *-quant-gguf discovery.
    with tempfile.TemporaryDirectory(prefix=".rwkv-", dir=out.parent) as tmp:
        stage = Path(tmp)
        for b, name in names.items():
            target = stage / name
            subprocess.run(command(src, target, ctx, b, a), check=True)
            reference, info = validate(target, ctx, b, reference)
            records.append(info)
        if a.readme:
            shutil.copyfile(a.readme, stage / "README.md")
        report = {"source": src.name, "source_sha256": sha256(src), "context": ctx,
                  "quantizer": SCRIPT.name, "quantizer_sha256": sha256(SCRIPT),
                  "template_sha256": sha256(TEMPLATE),
                  "preset": "extended" if any(b in (4, 5, 6) for b in a.bits) else None,
                  "files": records}
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        stage.rename(out)
    print(f"Verified {len(records)} files in {out}")


if __name__ == "__main__":
    main()
