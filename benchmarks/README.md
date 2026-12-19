# Benchmarking all five G1n 1.5B GGUF formats

[![English](https://img.shields.io/badge/English-0969DA?style=flat-square)](README.md) [![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-57606A?style=flat-square)](README.zh-CN.md)

We exported all five GGUF formats from the same G1n 1.5B 20261212 PTH checkpoint on native Windows with an RTX 4090. FP16 and Q8_0 skip calibration. Q6_K, Q5_K_M, and Q4_K_M used the `extended` calibration text (24,576 token positions) and 20 optimization steps. [Results for all five formats](../README.md) · [Raw scores and file hashes](g1n-1.5b.json)

Both benchmarks used the test split of a [pinned revision of Uncheatable Eval 2026-10](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10/tree/87a300906c15c2433c5285035042dabdcbec0725). We sampled documents in their original order within each category, with no overlap between the two tests. These results cover only the 1.5B model. We did not run the full set of 7,500 documents. The benchmark tools below are optional and are not required for quantization.

## PPL: run GGUF files with llama.cpp

Perplexity (PPL) measures how difficult it is for a model to predict the next token. This test requires only the [llama-perplexity b8419 CUDA executable](https://github.com/ggml-org/llama.cpp/releases/tag/b8419), a GGUF file, and the evaluation text.

Take the `content` field of the sixth document in each of the 15 categories. Sort the documents by category name, join them with two newline characters, and save the result as `eval.txt` in UTF-8. Every model used the same text, which yielded 53 chunks of 512 tokens each.

```powershell
.\llama-perplexity.exe -m .\rwkv7-g1n-1.5b-Q4_K_M.gguf -f .\eval.txt -c 512 -b 512 -ub 512 -ngl 99 -t 6
```

Change `-m` to point to each model and record `Final estimate: PPL` from the log. Keep the text, tokenizer, context length, and chunk settings identical across runs.

## Uncheatable 2610: compare compression ratios by category

Take the first five documents from each category, for a total of 75 documents and 136,217 World tokens. Reset the model state for each document, prepend BOS token 0, and omit the chat template.

This test uses PyArrow to read Parquet files in Python and gguf to load the weights. Dequantize the weights to FP16, run the forward pass with PyTorch and Triton, and use [Evaluator.calculate_log_sum](https://github.com/Jellyfish042/uncheatable_eval/blob/b18f91c6bc65f67e95a9f8519ae4a556d3269330/evaluator.py) to compute cross-entropy in BF16. The [upstream evaluator](https://github.com/Jellyfish042/uncheatable_eval) cannot load GGUF files directly. This repository provides the methodology and scores but does not include the adapter code for this step.

For each category, calculate the compression ratio (%) as `total cross-entropy (natural logs) / total UTF-8 bytes of the original text × 12.5 / ln(2)`. Take the unweighted mean across the 15 categories. This percentage measures how well the model predicts text, independently of the reduction in GGUF file size.

## Earlier Q4 comparison

For G1n 1.5B 20261212, the previous workflow used llama.cpp b8419 to quantize FP16 to Q4 with Q6_K token embeddings. Both new Q4 runs used the same PTH checkpoint, the same `extended` calibration text (24,576 token positions), and 20 optimization steps. The two files are each 990,056,928 bytes but have different hashes. The PyTorch and CUDA versions also differed, so this comparison cannot isolate the effect of the operating system. [View model hashes and raw scores](g1n-1.5b-q4.json).

| Model | llama.cpp PPL | Uncheatable 2610 compression ratio |
| --- | ---: | ---: |
| FP16 | 7.4408 | 8.0669% |
| Previous Q4 · llama.cpp b8419 | 8.1174 | 8.4504% |
| New Q4 · Native Windows | 7.7553 | 8.2457% |
| New Q4 · WSL2 | 7.7741 | 8.2427% |
