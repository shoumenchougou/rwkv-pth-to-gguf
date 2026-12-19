# RWKV-7 PTH to GGUF

[![English](https://img.shields.io/badge/English-0969DA?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-57606A?style=flat-square)](README.zh-CN.md)

Convert an RWKV-7 G1 text model from `.pth` to Q4, Q5, and Q6 GGUF files. The repository includes the [World vocabulary](assets/rwkv_vocab_v20230424.txt) and [chat template](assets/fla-common/chat_template.jinja).

## Quick start

You need an NVIDIA GPU, a compatible driver, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Windows users can run the converter natively without WSL.

[Download and extract the repository](https://github.com/shoumenchougou/rwkv-pth-to-gguf/archive/refs/heads/main.zip), then place the [G1n 1.5B example checkpoint](https://huggingface.co/BlinkDL/rwkv7-g1/blob/e2703625592aac50693ba6fa95d07f03f6ae067d/rwkv7-g1n-1.5b-20261212-ctx65536.pth) next to `convert.py`. Open a terminal in that directory and run:

```shell
uv run convert.py rwkv7-g1n-1.5b-20261212-ctx65536.pth
```

On the first run, uv sets up Python 3.12 and installs the dependencies. The PyTorch download on Windows is about 2.7 GiB. Subsequent runs reuse the cache.

When you see `Verified 3 files`, your models are ready in `dist/rwkv7-g1n-1.5b-quant-gguf/`. The `.manifest.json` file next to that directory lists each file's size and SHA-256 hash.

To convert another model, replace the example filename with the path to your PTH file. Keep the `rwkv7-<series>-<size>b-…` naming pattern. For **Q4 only**, append `--bits 4`. If the output directory already exists, choose a different location with `--output`.

| To | Append |
| --- | --- |
| Select one or more quantization levels | `--bits 4 6` |
| Write to a different directory to avoid overwriting files | `--output ./out` |
| Set the context length if the filename has no `ctx` tag | `--context-length 65536` |
| Reduce VRAM usage | `--tile 1024 --chunk 2048` |
| Preview the plan without quantizing | `--plan` |

<details>
<summary>Already have a Python environment? See platform dependencies and WSL instructions</summary>

If you already have the dependencies installed, replace `uv run` with `python`. Both platforms use gguf 0.19.0. Install the Triton package for your platform.

| Platform | PyTorch | Triton | Requirements |
| --- | --- | --- | --- |
| Windows x64 | 2.9.1+cu128 | triton-windows 3.7.1.post27 | [requirements-windows.txt](requirements-windows.txt) |
| Linux / WSL2 | 2.12.0+cu130 | triton 3.7.0 | [requirements.txt](requirements.txt) |

In a WSL2 terminal, run the quick start command directly. To use an existing WSL2 environment from Windows, run `python convert.py` with `--wsl-python` followed by the absolute path to the Linux Python interpreter.

For more options, run `python convert.py --help`.

</details>

## Accuracy: PPL and Uncheatable 2610

We tested G1n 1.5B 20261212 on an RTX 4090. Lower is better for both metrics. The PPL test used 15 documents. The Uncheatable 2610 test used 75 documents, five from each of 15 categories.

| Model | llama.cpp PPL | Uncheatable 2610 compression ratio |
| --- | ---: | ---: |
| FP16 | 7.4408 | 8.0669% |
| Previous Q4 · llama.cpp b8419 | 8.1174 | 8.4504% |
| New Q4 · Native Windows | 7.7553 | 8.2457% |
| New Q4 · WSL2 | 7.7741 | 8.2427% |

[Benchmark methods and dependencies](benchmarks/README.md) · [Raw scores and file hashes](benchmarks/g1n-1.5b-q4.json)

## Quantization and sources

The RWKV team provided the [quantization script](scripts/quantize_rwkv7.py). Each quantization level starts from the original PTH checkpoint and uses 33 built-in text samples for calibration. All three levels use Q6_K for token embeddings. The six projection matrices in each block and the output head use Q4_K, Q5_K, or Q6_K to match the selected level.

The vocabulary comes from [MollySophia/rwkv-mobile](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/assets/rwkv_vocab_v20230424.txt). The converter uses the same chat template as the FLA version of RWKV G1n and reads and writes GGUF files with [llama.cpp's gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py).

<details>
<summary>Why did the previous converter use Q6_K token embeddings for Q4 and Q5?</summary>

The previous workflow used the [rwkv-mobile converter](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/converter/convert_rwkv_pth_to_gguf.py) to produce FP16 files, then quantized them with llama.cpp [b8419](https://github.com/ggml-org/llama.cpp/releases/tag/b8419) or [b13408](https://github.com/ggml-org/llama.cpp/releases/tag/b13408). For Q4 and Q5, it passed `--token-embedding-type q6_k` to reduce input embedding error at a small cost in file size. This flag only affects token embeddings. The new converter uses Q6_K embeddings by default.

The comparison below used G1n 1.5B 20261212, b13408, eight threads, and no importance matrix (imatrix). We measured relative L2 error against FP16 token embeddings.

| Level | Default embeddings | With override | Extra size | Relative L2 error (default → override) |
|---|---|---|---:|---:|
| Q4_K_M | Q4_K, 72 MiB | Q6_K, 105 MiB | 33 MiB | 7.51% → 1.91% |
| Q5_K_M | Q5_K, 88 MiB | Q6_K, 105 MiB | 17 MiB | 3.80% → 1.91% |

</details>
