# G1n 1.5B 五档 GGUF 评测方法

[![English](https://img.shields.io/badge/English-57606A?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA?style=flat-square)](README.zh-CN.md)

在 Windows 原生环境和 RTX 4090 上，用同一份 G1n 1.5B 20261212 PTH 生成五档 GGUF。FP16 和 Q8_0 直接导出，无需校准。Q6_K、Q5_K_M、Q4_K_M 均使用 `extended` 校准文本（24,576 个位置）和 20 步优化。[五档成绩](../README.zh-CN.md) · [原始分数与文件哈希](g1n-1.5b.json)

两项测试都用 [Uncheatable Eval 2026-10 固定版本](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10/tree/87a300906c15c2433c5285035042dabdcbec0725) 的 test 分割，按原始顺序在各类别内取样，两组文本互不重叠。本次只测了 1.5B，未跑全量 7,500 篇。下列评测工具都属于可选依赖，量化时无需安装。

## PPL：用 llama.cpp 运行 GGUF

困惑度（PPL）衡量模型预测后续 token 的难度。使用 [llama-perplexity b8419 CUDA 版](https://github.com/ggml-org/llama.cpp/releases/tag/b8419)，只需可执行程序、GGUF 和评测文本。取 15 个类别各自的第 6 篇 `content`，按类别名排序，用两个换行符连接，保存为 UTF-8 的 `eval.txt`。每份模型使用同一文本，共 53 个 512-token 分块。

```powershell
.\llama-perplexity.exe -m .\rwkv7-g1n-1.5b-Q4_K_M.gguf -f .\eval.txt -c 512 -b 512 -ub 512 -ngl 99 -t 6
```

替换 `-m` 指向各个模型，记录日志中的 `Final estimate: PPL`。保持文本、分词器、上下文和分块设置一致。

## Uncheatable 2610：按类别比较压缩率

取每类前 5 篇，共 75 篇、136,217 个 World token。逐篇重置状态，前置 BOS 0，不套聊天模板。使用 Python 读取 Parquet（PyArrow），用 gguf 读取权重，反量化到 FP16 后用 PyTorch 和 Triton 前向，调用 [Evaluator.calculate_log_sum](https://github.com/Jellyfish042/uncheatable_eval/blob/b18f91c6bc65f67e95a9f8519ae4a556d3269330/evaluator.py) 计算 BF16 交叉熵。[上游评测器](https://github.com/Jellyfish042/uncheatable_eval) 没有直接加载 GGUF 的入口。本仓库提供测试方法和分数，未包含这一步的适配代码。

每类压缩率（%）为 `交叉熵总和（自然对数） / 原文 UTF-8 总字节数 × 12.5 / ln(2)`，再对 15 类等权平均。该百分比描述模型对文本的预测表现，与 GGUF 文件压缩了多少是两个指标。

## 历史对照：Q4

以 G1n 1.5B 20261212 为例，旧 Q4 由 llama.cpp b8419 从 FP16 量化，词嵌入指定 Q6_K。两份新 Q4 使用相同 PTH、`extended` 校准文本（24,576 个位置）和 20 步优化。两份文件各 990,056,928 字节，哈希不同。PyTorch 和 CUDA 版本也不同，单凭本次对照无法把差异归因于操作系统。[查看模型哈希和原始分数](g1n-1.5b-q4.json)。

| 模型 | llama.cpp PPL | Uncheatable 2610 压缩率 |
| --- | ---: | ---: |
| FP16 | 7.4408 | 8.0669% |
| 旧 Q4 · llama.cpp b8419 | 8.1174 | 8.4504% |
| 新 Q4 · Windows 原生 | 7.7553 | 8.2457% |
| 新 Q4 · WSL2 | 7.7741 | 8.2427% |
