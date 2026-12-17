# RWKV-7 GGUF 转换工具

将 RWKV-7 World 词表的 PyTorch 检查点转换成 FP16 GGUF，再从同一份 FP16 分别量化为 Q4_K_M、Q5_K_M、Q6_K、Q8_0。全程本地运行，不登录、不上传。适用于使用本仓库词表及聊天格式的文本模型，不适用于 RWKV-VL 或自定义词表。

## 快速开始

在仓库根目录运行。建议使用 Python 3.12，量化阶段只需 CPU。下面以 Windows x64、PowerShell、uv 为例：

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
$pkg = 'llama-b13408-bin-win-cpu-x64'
New-Item -ItemType Directory -Force tools | Out-Null
Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/b13408/$pkg.zip" -OutFile "tools/$pkg.zip"
if ((Get-FileHash "tools/$pkg.zip").Hash -ne 'e5b58f6bf608aba20322489b706bd32138be3e5a5dcdc582690d4431828f1687') { throw 'SHA-256 mismatch' }
Expand-Archive "tools/$pkg.zip" "tools/$pkg"
$pth = 'D:\models\rwkv7-g1n-1.5b-20261212-ctx65536.pth'
.\.venv\Scripts\python.exe convert.py $pth --threads 8 --plan
.\.venv\Scripts\python.exe convert.py $pth --threads 8
```

把 `$pth` 改为实际文件。默认先找 `tools/llama-b13408-bin-win-cpu-x64/llama-quantize.exe`，再找仓库旁的同名目录。Linux、macOS 或其他构建请用 `--quantizer /path/to/llama-quantize`。显式参数优先于环境变量 `RWKV_QUANTIZER` 和默认路径。保留程序旁的动态库。

- 文件名格式：`rwkv7-系列-规模b-日期-ctx长度.pth`。没有 ctx 时必须传 `--context-length`；它只写入元数据，不扩展训练上下文。
- 默认输出到 `dist/rwkv7-g1n-1.5b-quant-gguf/`。FP16 保留完整检查点名称，四个量化文件按系列和规模命名。用 `--output` 指定父目录。已存在的目标目录不会覆盖，失败后请检查残留文件并换目录重试。
- `--readme 模型卡路径` 会把指定文件复制为成品的 README.md。`--imatrix 文件路径` 可选，须与模型匹配。未传 `--threads` 时由 llama.cpp 决定线程数。
- 每份输出检查架构、上下文、聊天模板、张量名称和形状、数据边界、词嵌入类型。成功后写入 `manifest.json`，记录源模型、量化程序、产物的 SHA-256。请为临时文件和五份输出预留磁盘空间。

回退示例（需另备 [b8419](https://github.com/ggml-org/llama.cpp/releases/tag/b8419)）：

```powershell
.\.venv\Scripts\python.exe convert.py $pth --quantizer "..\llama-b8419-bin-win-cuda-13.1-x64\llama-quantize.exe" --output dist-b8419
```

## 为什么 Q4、Q5 单独指定 Q6_K 词嵌入

```python
if qtype in ["Q4_K_M", "Q5_K_M"]:
    cmd.extend(["--token-embedding-type", "q6_k"])
```

`token_embd.weight` 把每个输入 token ID 映射成模型第一层接收的向量。我们愿意用少量额外空间降低这些向量的量化误差，同时保留主体权重的低比特配置。这是发布策略，不是 RWKV-7 的硬性格式要求。参数只指定输入嵌入，不指定输出头，也不会把整个模型改成 Q6_K。Q6_K 默认已达到这个精度；对 Q8_0 强制 Q6_K 反而会降低嵌入精度。

用同一份 G1n 1.5B 20261212 FP16、b13408、8 线程、无 imatrix，分别保留和去掉这个参数。逐张量比较，678 个张量中只有词嵌入发生变化：

| 档位 | 默认嵌入 | 指定后 | 额外体积 | 嵌入相对 L2 误差（默认 → 指定） |
|---|---|---|---:|---:|
| Q4_K_M | Q4_K，72 MiB | Q6_K，105 MiB | 33 MiB | 7.51% → 1.91% |
| Q5_K_M | Q5_K，88 MiB | Q6_K，105 MiB | 17 MiB | 3.80% → 1.91% |

误差为 `||反量化嵌入 - FP16 嵌入||₂ / ||FP16 嵌入||₂`，覆盖 65536 × 2048 个元素。这不是困惑度或下游任务准确率，不能据此声称回答质量提高了相同比例。要复测，可在 `--plan` 的 Q4/Q5 命令中删除该参数和它的值，另选输出文件名，使用 `gguf.dequantize` 还原该张量后比较。

## 来源与改动

| 组件 | 来源及本地修改 |
|---|---|
| [PTH 转换器](scripts/convert_rwkv_pth_to_gguf.py) | [MollySophia/rwkv-mobile，f088e97](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/converter/convert_rwkv_pth_to_gguf.py)。原工作流基线与此版本 Git blob 一致。沿用其 RWKV-7 权重映射和第一层 v 占位逻辑；本地版使用 mmap、外部聊天模板、移除旧双换行 EOT，独立版支持传入上下文长度。 |
| [World 词表](assets/rwkv_vocab_v20230424.txt) | 与[该提交的词表](https://github.com/MollySophia/rwkv-mobile/blob/f088e97b8cf7893311361f397781c7ec08b9fa79/assets/rwkv_vocab_v20230424.txt) 字节一致，Git blob `b8c3f7260d2cac8b83bfbe7bc43f462fef8c4012`。原始 ID 从 1 开始，由转换器补 ID 0 和填充项。 |
| [聊天模板](assets/fla-common/chat_template.jinja) | 本地 RWKV G1n 发布工具链，与 FLA 共用，沿用 G1m 发布包的模板。换模型系列时需确认提示词格式。 |
| [批量入口](convert.py) | 从本地 `rwkv-gguf-quant.py` 和 G1n `release.py` 整理，保留四档量化及词嵌入策略。独立版不依赖 NAS、发布账户或固定盘符。 |
| GGUF 读写、实际量化 | [gguf-py](https://github.com/ggml-org/llama.cpp/tree/b13408/gguf-py)（使用 PyPI gguf 0.19.0）及 [llama.cpp b13408](https://github.com/ggml-org/llama.cpp/releases/tag/b13408)，[量化源码](https://github.com/ggml-org/llama.cpp/blob/7dcd1aff83d2f34f4187b7c38f5e3c84554e5ee4/src/llama-quant.cpp)。二进制程序、模型权重不随仓库分发。 |

本地验证：G1d 0.1B 从 PTH 跑通五份产物；G1n 1.5B 上 b8419 和 b13408 四档各 678 个张量的有效数据逐字节一致。新版补齐四维描述，文件哈希因此不同。该结论限于上述样本和参数。

第三方代码、模型及词表的权利归各自作者所有。来源标注不替代许可；对外再分发前请核实上游授权。
