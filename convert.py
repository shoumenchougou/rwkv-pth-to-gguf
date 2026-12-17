"""Convert one RWKV-7 World checkpoint to FP16 and four llama.cpp quantizations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TOOLS = "llama-b13408-bin-win-cpu-x64"
EXE = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
TEMPLATE = ROOT / "assets/fla-common/chat_template.jinja"


def default_tool():
    candidates = [ROOT / "tools" / TOOLS / EXE, ROOT.parent / TOOLS / EXE]
    return next((p for p in candidates if p.is_file()), candidates[0])


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quant_command(tool, fp16, target, qtype, threads, imatrix):
    cmd = [str(tool)]
    if imatrix:
        cmd.extend(["--imatrix", str(imatrix)])
    if qtype in ["Q4_K_M", "Q5_K_M"]:
        cmd.extend(["--token-embedding-type", "q6_k"])
    cmd.extend([str(fp16), str(target), qtype])
    if threads:
        cmd.append(str(threads))
    return cmd


def validate(path, ctx, qtype, reference):
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    for key, value in {"general.architecture": "rwkv7", "rwkv7.context_length": ctx,
                       "tokenizer.chat_template": TEMPLATE.read_text(encoding="utf-8")}.items():
        if reader.get_field(key).contents() != value:
            raise ValueError(f"{path}: incorrect {key}")
    tensors = {t.name: t for t in reader.tensors}
    # b13408 pads ranks to 4 with trailing unit axes in GGML order.
    shapes = {name: tuple(map(int, t.shape)) + (1,) * (4 - len(t.shape))
              for name, t in tensors.items()}
    if reference is not None and shapes != reference:
        raise ValueError(f"{path}: tensor names or shapes changed")
    if max(t.data_offset + t.n_bytes for t in tensors.values()) > path.stat().st_size:
        raise ValueError(f"{path}: truncated payload")
    emb = tensors["token_embd.weight"].tensor_type.name
    expected = {"FP16": "F16", "Q8_0": "Q8_0"}.get(qtype, "Q6_K")
    if emb != expected:
        raise ValueError(f"{path}: expected {expected} embedding, got {emb}")
    return shapes, {"file": path.name, "bytes": path.stat().st_size, "embedding": emb,
                    "tensors": len(tensors), "sha256": sha256(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path("dist"))
    p.add_argument("--quantizer", type=Path, default=os.getenv("RWKV_QUANTIZER") or default_tool())
    p.add_argument("--context-length", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--imatrix", type=Path)
    p.add_argument("--readme", type=Path, help="Model card to copy into the GGUF folder")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    src = a.source.resolve()
    m = re.fullmatch(r"(rwkv7-[\w.]+-\d+(?:\.\d+)?b)(?:-.*)?", src.stem, re.I)
    if not m or src.suffix.lower() != ".pth":
        p.error("expected rwkv7-<series>-<size>b-...pth")
    tag = re.search(r"-ctx(\d+)(?:-|$)", src.stem, re.I)
    ctx = a.context_length if a.context_length is not None else int(tag[1]) if tag else 0
    if ctx <= 0 or (a.threads is not None and a.threads <= 0):
        p.error("provide positive --context-length (or -ctxNNN in filename) and threads")
    if tag and int(tag[1]) != ctx:
        p.error("context length conflicts with filename")
    prefix = m[1]
    out = a.output.resolve() / (prefix + "-quant-gguf")
    fp16 = out / (src.stem + "-FP16.gguf")
    tool = a.quantizer.resolve()
    commands = {"FP16": [sys.executable, str(ROOT / "scripts/convert_rwkv_pth_to_gguf.py"),
                         "--use-temp-file", "--outtype", "f16", "--outfile", str(fp16),
                         "--context-length", str(ctx), str(src), str(ROOT / "assets/rwkv_vocab_v20230424.txt")]}
    files = {"FP16": fp16}
    for q in QUANTS:
        files[q] = out / f"{prefix}{'-imatrix' if a.imatrix else ''}-{q}.gguf"
        commands[q] = quant_command(tool, fp16, files[q], q, a.threads, a.imatrix)
    if a.plan:
        print(json.dumps(commands, indent=2, ensure_ascii=False))
        return
    for path in (src, tool, a.imatrix, a.readme, TEMPLATE, ROOT / "assets/rwkv_vocab_v20230424.txt"):
        if path and not path.is_file():
            p.error(f"missing file: {path}")
    if out.exists():
        p.error(f"output exists, choose another --output: {out}")
    out.mkdir(parents=True)
    records = []
    reference = None
    for q, cmd in commands.items():
        subprocess.run(cmd, check=True)
        reference, info = validate(files[q], ctx, q, reference)
        records.append(info)
    if a.readme:
        shutil.copyfile(a.readme, out / "README.md")
    report = {"source": src.name, "source_sha256": sha256(src), "context": ctx,
              "quantizer": tool.parent.name + "/" + tool.name, "quantizer_sha256": sha256(tool),
              "imatrix_sha256": sha256(a.imatrix) if a.imatrix else None, "files": records}
    (out / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified {len(records)} files in {out}")


if __name__ == "__main__":
    main()
