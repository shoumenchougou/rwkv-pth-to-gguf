# RWKV-7 PTH 转 GGUF

从 RWKV-7 G1 的原始 `.pth` 直接生成 Q4、Q5、Q6 三档 GGUF。每一档都从同一个检查点开始，内嵌 World 词表和与 FLA 共用的聊天模板。

本工具全程本地运行，不登录、不上传。适用于使用本仓库词表及聊天格式的文本模型，不适用于 RWKV-VL 或自定义词表。

## 快速开始

需要 Linux 或 WSL2、NVIDIA GPU、支持 CUDA 的 PyTorch 和 Triton。以下是本次验证所用的 Python 3.12 和 CUDA 13.0 组合。在仓库根目录运行：

```bash
python3 -m venv ~/.venvs/rwkv-gguf
source ~/.venvs/rwkv-gguf/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"

pth=/data/rwkv7-g1n-1.5b-20261212-ctx65536.pth
python convert.py "$pth" --plan
python convert.py "$pth" --output ./dist
```

Windows 用户在 WSL 里准备好上面的环境后，也可以直接在 PowerShell 运行。入口会将 Windows 路径转成 WSL 路径，默认调用 WSL 用户目录下的 `.venvs/rwkv-gguf/bin/python`，可用 `RWKV_WSL_PYTHON` 指定其他 Linux 解释器的绝对路径。

```powershell
python convert.py 'D:\models\rwkv7-g1n-2.9b-20261212-ctx65536.pth' --output .\dist --bits 4
```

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
