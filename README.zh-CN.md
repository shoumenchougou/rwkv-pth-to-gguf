# RWKV-7 PTH 转 GGUF

[![English](https://img.shields.io/badge/English-57606A?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA?style=flat-square)](README.zh-CN.md)

把 RWKV-7 G1 文本模型的 `.pth` 转为 Q4、Q5、Q6 三档 GGUF。仓库已包含 [World 词表](assets/rwkv_vocab_v20230424.txt) 和[聊天模板](assets/fla-common/chat_template.jinja)。

## 快速开始

需要 NVIDIA 显卡、兼容的驱动和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。Windows 可以直接运行，无需 WSL。

[下载并解压仓库](https://github.com/shoumenchougou/rwkv-pth-to-gguf/archive/refs/heads/main.zip)，把 [示例模型 G1n 1.5B](https://huggingface.co/BlinkDL/rwkv7-g1/blob/e2703625592aac50693ba6fa95d07f03f6ae067d/rwkv7-g1n-1.5b-20261212-ctx65536.pth) 放到 `convert.py` 旁边。在该目录打开终端，运行：

```shell
uv run convert.py rwkv7-g1n-1.5b-20261212-ctx65536.pth
```

首次运行时，uv 会自动准备 Python 3.12 和依赖。Windows 版 PyTorch 下载量约 2.7 GiB，后续运行会复用缓存。

看到 `Verified 3 files` 后，打开 `dist/rwkv7-g1n-1.5b-quant-gguf/` 取用模型。同级的 `.manifest.json` 记录文件大小和 SHA-256。

换模型时，把文件名换成自己的 PTH 路径，保留 `rwkv7-系列-规模b-…` 的命名格式。**只要 Q4**，在命令末尾加 `--bits 4`。如果同名目录已存在，用 `--output` 换一个输出位置。

| 想做什么 | 追加参数 |
| --- | --- |
| 选一个或多个档位 | `--bits 4 6` |
| 更换输出目录，避免覆盖已有文件 | `--output ./out` |
| 文件名没有 `ctx` 时指定上下文长度 | `--context-length 65536` |
| 减少显存占用 | `--tile 1024 --chunk 2048` |
| 只查看计划，不开始量化 | `--plan` |

<details>
<summary>已有 Python 环境？查看平台依赖和 WSL 用法</summary>

如果已经装好对应依赖，把 `uv run` 换成 `python` 即可。两种环境都使用 gguf 0.19.0，分别安装对应的 Triton 包。

| 平台 | PyTorch | Triton | 依赖文件 |
| --- | --- | --- | --- |
| Windows x64 | 2.9.1+cu128 | triton-windows 3.7.1.post27 | [requirements-windows.txt](requirements-windows.txt) |
| Linux / WSL2 | 2.12.0+cu130 | triton 3.7.0 | [requirements.txt](requirements.txt) |

在 WSL2 终端内直接运行上面的命令即可。从 Windows 调用已有的 WSL2 环境时，用 `python convert.py` 并通过 `--wsl-python` 指定 Linux 解释器的绝对路径。

更多选项见 `python convert.py --help`。

</details>

## 精度测试：PPL 与 Uncheatable 2610

在 RTX 4090 上测试 G1n 1.5B 20261212。两列数值越低越好。PPL 使用 15 篇文本，Uncheatable 2610 从 15 个类别各抽 5 篇，共 75 篇。

| 模型 | llama.cpp PPL | Uncheatable 2610 压缩率 |
| --- | ---: | ---: |
| FP16 | 7.4408 | 8.0669% |
| 旧 Q4 · llama.cpp b8419 | 8.1174 | 8.4504% |
| 新 Q4 · Windows 原生 | 7.7553 | 8.2457% |
| 新 Q4 · WSL2 | 7.7741 | 8.2427% |

[测试方法与依赖](benchmarks/README.zh-CN.md) · [原始分数与文件哈希](benchmarks/g1n-1.5b-q4.json)

## 量化与来源

[量化脚本](scripts/quantize_rwkv7.py) 来自 RWKV 团队。每档都从原始 PTH 开始，使用 33 段内置文本校准。三档的词嵌入均为 Q6_K，主干六个投影和输出头分别使用 Q4_K、Q5_K、Q6_K。

词表来自 [MollySophia/rwkv-mobile](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/assets/rwkv_vocab_v20230424.txt)，聊天模板与 RWKV G1n 的 FLA 版共用。GGUF 读写使用 [llama.cpp 的 gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)。

<details>
<summary>旧版为什么给 Q4、Q5 指定 Q6_K 词嵌入？</summary>

旧版使用 [rwkv-mobile 的转换器](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/converter/convert_rwkv_pth_to_gguf.py) 生成 FP16，再调用 llama.cpp [b8419](https://github.com/ggml-org/llama.cpp/releases/tag/b8419) 或 [b13408](https://github.com/ggml-org/llama.cpp/releases/tag/b13408) 量化。Q4、Q5 会额外传入 `--token-embedding-type q6_k`，用少量空间降低输入词嵌入的误差。这个参数只影响词嵌入。新版已内置这一选择。

G1n 1.5B 20261212、b13408、8 线程、无 imatrix 的对照结果如下。误差为词嵌入相对 FP16 的 L2 误差。

| 档位 | 默认嵌入 | 指定后 | 额外体积 | 嵌入相对 L2 误差（默认 → 指定） |
|---|---|---|---:|---:|
| Q4_K_M | Q4_K，72 MiB | Q6_K，105 MiB | 33 MiB | 7.51% → 1.91% |
| Q5_K_M | Q5_K，88 MiB | Q6_K，105 MiB | 17 MiB | 3.80% → 1.91% |

</details>
