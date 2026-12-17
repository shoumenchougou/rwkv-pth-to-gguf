# RWKV-7 PTH 转 GGUF

从 RWKV-7 G1 的原始 `.pth` 直接生成 Q4、Q5、Q6 三档 GGUF。每一档都从同一个检查点开始，内嵌 World 词表和与 FLA 共用的聊天模板。

本工具全程本地运行，不登录、不上传。适用于使用本仓库词表及聊天格式的文本模型，不适用于 RWKV-VL 或自定义词表。

## 快速开始

**Windows 可以直接量化，无需安装 WSL。** 默认用当前 Python 执行。两条路线都需要 NVIDIA 显卡和支持对应 CUDA 版本的驱动。以下是 RTX 4090、Python 3.12 的实测组合。只选一条路线，在仓库根目录操作。

| 运行环境 | PyTorch | Triton 安装包 | 依赖清单 |
| --- | --- | --- | --- |
| Windows x64 原生 | 2.9.1+cu128 | triton-windows 3.7.1.post27 | [requirements-windows.txt](requirements-windows.txt) |
| Linux / WSL2 | 2.12.0+cu130 | triton 3.7.0 | [requirements.txt](requirements.txt) |

两个包在代码里都用 `import triton`，请分开安装。两个环境都用 gguf 0.19.0。下面先安装对应的 CUDA 版 PyTorch，再安装各自的依赖。

### Windows 原生 · PowerShell

用 [uv](https://github.com/astral-sh/uv) 建立独立环境。已经有 Python 3.12 时，也可将第一行换成 `py -3.12 -m venv .venv`。

```powershell
uv venv --python 3.12 --seed .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-windows.txt
& $py -c "import torch, triton, gguf; print(torch.cuda.is_available())"
```

最后一行应输出 `True`。将路径改成自己的 PTH，先看计划，确认后执行最后一行。重新打开 PowerShell 后，需要重新设置 `$py`。

```powershell
$pth = 'D:\models\rwkv7-g1n-2.9b-20261212-ctx65536.pth'
& $py convert.py $pth --plan
& $py convert.py $pth --output .\dist
```

### Linux / WSL2 · Bash

在 Linux 终端内创建虚拟环境。使用 WSL2 时，Windows 的 `D:\models` 在 Linux 中通常是 `/mnt/d/models`。

```bash
python3.12 -m venv ~/.venvs/rwkv-gguf
source ~/.venvs/rwkv-gguf/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch, triton, gguf; print(torch.cuda.is_available())"

pth=/data/rwkv7-g1n-2.9b-20261212-ctx65536.pth
python convert.py "$pth" --plan
python convert.py "$pth" --output ./dist
```

### 可选：从 PowerShell 调用 WSL2

已有 WSL2 环境时，可以继续用 Windows 路径，显式加 `--wsl`。先在 WSL2 内完成上面的依赖安装；Windows 侧只需要能启动入口的 Python。直接在 Linux 或 WSL2 内执行时省略此参数。

```powershell
python convert.py 'D:\models\rwkv7-g1n-2.9b-20261212-ctx65536.pth' --wsl --bits 4 --output .\dist-wsl
```

默认 Linux 解释器是 `~/.venvs/rwkv-gguf/bin/python`。可用 `RWKV_WSL_PYTHON` 指定其他 Linux 绝对路径。如果外层脚本无法传递 `--wsl`，可在本次 PowerShell 会话设置 `$env:RWKV_GGUF_USE_WSL = '1'`，结束后用 `Remove-Item Env:RWKV_GGUF_USE_WSL` 恢复原生执行。单独设置解释器路径不会切换后端。

### 常用选项

- `--plan` 打印量化命令，不读模型，不需要 GPU。默认 `--bits 4 5 6`，只需 Q4 时加 `--bits 4`。
- 文件名中的 `ctx65536` 决定上下文长度。文件名不含上下文时，传入 `--context-length`。
- `--readme 路径` 把指定的模型卡复制为 `README.md`。输出目录或同名清单已存在时停止，请换一个输出根目录。
- 显存紧张时可以试 `--tile 1024 --chunk 2048`。WSL 拒绝私有内存映射时，程序会在临时目录复制一份 PTH 再映射，需要额外预留一份源文件的磁盘空间。

## 产物

以 2.9B 为例，文件放在 `dist/rwkv7-g1n-2.9b-quant-gguf/`。沿用历史发布文件名，实际张量类型如下：

| 文件后缀 | 主干六个投影和输出头 | 词嵌入 |
| --- | --- | --- |
| Q4_K_M.gguf | Q4_K | Q6_K |
| Q5_K_M.gguf | Q5_K | Q6_K |
| Q6_K.gguf | Q6_K | Q6_K |

程序校验模板、上下文、张量类型和边界，并对照各档形状。源文件、量化器、模板和成品的 SHA-256 写入输出目录旁的 `*.manifest.json`。运行 `python -m unittest` 可检查命令规划和输出保护。

## 精度测试：PPL 与 Uncheatable 2610

在同一台 RTX 4090 上，用 **RWKV-7 G1n 1.5B 20261212** 对比 FP16、旧 Q4 和两种环境生成的新 Q4。两列均为越低越好。新 Q4 在这组样本上比旧 Q4 更接近 FP16，Windows 与 WSL2 版分数接近。

| 模型 | llama.cpp PPL | Uncheatable 2610 压缩率 |
| --- | ---: | ---: |
| FP16 | 7.4408 | 8.0669% |
| 旧 Q4 · llama.cpp b8419 | 8.1174 | 8.4504% |
| 新 Q4 · Windows 原生 | 7.7553 | 8.2457% |
| 新 Q4 · WSL2 | 7.7741 | 8.2427% |

旧 Q4 由 llama.cpp b8419 从 FP16 量化，词嵌入指定 Q6_K。两份新 Q4 使用相同 PTH、`extended` 校准文本（24,576 个位置）和 20 步优化。两份文件各 990,056,928 字节，哈希不同。PyTorch 和 CUDA 版本也不同，单凭本次对照无法把差异归因于操作系统。[查看模型哈希和原始分数](benchmarks/g1n-1.5b-q4.json)。

两项测试都用 [Uncheatable Eval 2026-10 固定版本](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10/tree/87a300906c15c2433c5285035042dabdcbec0725) 的 test 分割，按原始顺序在各类别内取样，两组文本互不重叠。只测了上述规模和档位，未跑全量 7,500 篇。下列评测工具都属于可选依赖，量化时无需安装。

### PPL：用 llama.cpp 运行 GGUF

困惑度（PPL）衡量模型预测后续 token 的难度。使用 [llama-perplexity b8419 CUDA 版](https://github.com/ggml-org/llama.cpp/releases/tag/b8419)，只需可执行程序、GGUF 和评测文本。取 15 个类别各自的第 6 篇 `content`，按类别名排序，用两个换行符连接，保存为 UTF-8 的 `eval.txt`。每份模型使用同一文本，共 53 个 512-token 分块。

```powershell
.\llama-perplexity.exe -m .\rwkv7-g1n-1.5b-Q4_K_M.gguf -f .\eval.txt -c 512 -b 512 -ub 512 -ngl 99 -t 6
```

替换 `-m` 指向各个模型，记录日志中的 `Final estimate: PPL`。保持文本、分词器、上下文和分块设置一致。

### Uncheatable 2610：按类别比较压缩率

取每类前 5 篇，共 75 篇、136,217 个 World token。逐篇重置状态，前置 BOS 0，不套聊天模板。使用 Python 读取 Parquet（PyArrow），用 gguf 读取权重，反量化到 FP16 后用 PyTorch 和 Triton 前向，调用 [Evaluator.calculate_log_sum](https://github.com/Jellyfish042/uncheatable_eval/blob/b18f91c6bc65f67e95a9f8519ae4a556d3269330/evaluator.py) 计算 BF16 交叉熵。该项使用自定义 GGUF 适配，不能直接把 GGUF 路径传给上游评测器复现。

每类压缩率（%）为 `交叉熵总和（自然对数） / 原文 UTF-8 总字节数 × 12.5 / ln(2)`，再对 15 类等权平均。该百分比描述模型对文本的预测表现，与 GGUF 文件压缩了多少是两个指标。

## 量化与来源

[quantize_rwkv7.py](scripts/quantize_rwkv7.py) 来自 RWKV 团队提供的同名脚本，原件 SHA-256 为 `75dceaf8d981dc3fe6afeef5c33ff985aa95a33a8bb974bc3c3dbddc1aef6a45`。默认使用内置的 33 段独立文本、24,576 个校准位置，按层收集激活统计，联合优化词嵌入与 ln0、输出头与 ln_out。原版量化计算保持不变，本仓库补充本地资产默认值和低内存映射处理。

| 组件 | 来源 |
|---|---|
| [World 词表](assets/rwkv_vocab_v20230424.txt) | 与[该提交的词表](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/assets/rwkv_vocab_v20230424.txt) 字节一致，Git blob `b8c3f7260d2cac8b83bfbe7bc43f462fef8c4012`。原始 ID 从 1 开始，由转换器补 ID 0 和填充项。 |
| [聊天模板](assets/fla-common/chat_template.jinja) | 本地 RWKV G1n 发布工具链，与 FLA 共用，沿用 G1m 发布包的模板。换模型系列时需确认提示词格式。 |
| [批量入口](convert.py) | 本仓库维护，负责档位、命名、WSL 路径和产物校验。 |
| GGUF 读写 | [llama.cpp 的 gguf-py](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py)，使用 PyPI gguf 0.19.0。 |

## 历史方案

早期流程使用 [MollySophia/rwkv-mobile 的 PTH 转换器](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/converter/convert_rwkv_pth_to_gguf.py) 生成 FP16，再调用 llama.cpp 的 [b8419](https://github.com/ggml-org/llama.cpp/releases/tag/b8419) 和后来的 [b13408](https://github.com/ggml-org/llama.cpp/releases/tag/b13408) 生成 Q4_K_M、Q5_K_M、Q6_K 和 Q8_0。当前入口只生成上表三档，已发布的 FP16 和 Q8_0 保留原文件。

### 为什么旧版给 Q4、Q5 单独指定 Q6_K 词嵌入

```python
if qtype in ["Q4_K_M", "Q5_K_M"]:
    cmd.extend(["--token-embedding-type", "q6_k"])
```

`token_embd.weight` 把每个输入 token ID 映射成模型第一层接收的向量。我们愿意用少量额外空间降低这些向量的量化误差，同时保留主体权重的低比特配置。注意这是发布策略，不是 RWKV-7 的硬性格式要求。

参数只指定输入嵌入，不指定输出头，也不会把整个模型改成 Q6_K。

警告：Q6_K 默认已达到这个精度；对 Q8_0 强制 Q6_K 反而会降低嵌入精度。

用同一份 G1n 1.5B 20261212 FP16、b13408、8 线程、无 imatrix，分别保留和去掉这个参数。逐张量比较，678 个张量中只有词嵌入发生变化：

| 档位 | 默认嵌入 | 指定后 | 额外体积 | 嵌入相对 L2 误差（默认 → 指定） |
|---|---|---|---:|---:|
| Q4_K_M | Q4_K，72 MiB | Q6_K，105 MiB | 33 MiB | 7.51% → 1.91% |
| Q5_K_M | Q5_K，88 MiB | Q6_K，105 MiB | 17 MiB | 3.80% → 1.91% |

误差为 `||反量化嵌入 - FP16 嵌入||₂ / ||FP16 嵌入||₂`，覆盖 65536 × 2048 个元素。这些数字只衡量嵌入误差，不是新旧模型的端到端测评结果。

第三方代码、模型及词表的权利归各自作者所有。来源标注不替代许可；对外再分发前请核实上游授权。
