# Models and weight files

The engines read `.asmbin` files written by `scripts/export_weights.py`. Every dimension comes from the file header. Both engines also read stock Qwen3 and Qwen3.5 GGUF files directly ([GGUF](#gguf)), Llama 3.x, Qwen2 / Qwen2.5 and Mistral v0.3 GGUF files ([Llama 3.x and Qwen2.5](#llama-3x-and-qwen25-gguf), [Mistral v0.3](#mistral-v03-gguf); on x86 the default build), and SmolLM2 and Granite 3.x GGUF files ([SmolLM2 and Granite](#smollm2-and-granite-3x-gguf)). Qwen3.6 and Qwen3-Next mixtures of experts: [Qwen3.6](#qwen36-35b-a3b-mixture-of-experts-gguf-arm-and-x86-engines), [Qwen3-Next](#qwen3-next-mixture-of-experts-gguf-arm-and-x86-engines). Both also read Granite 4.0-H, the Mamba-2 hybrid ([Granite 4.0-H](#granite-40-h-mamba-2-hybrid-gguf)), and Granite 4.1 and 4.2 ([Granite 4.1 and 4.2](#granite-41-and-42-gguf); on x86 the default build), and NVIDIA's Nemotron 3 Nano 4B and 30B-A3B, Mamba-2 hybrids, the 30B with experts ([Nemotron 3 Nano](#nemotron-3-nano-mamba-2-hybrid-gguf); on x86 the default build).

## Which models run where

| Family | CPU | NVIDIA GPU images |
|---|---|---|
| Qwen3 | ARM64, x86-64 | 4B ready-made, other sizes with `tie build` |
| Qwen3.5 | ARM64, x86-64 | 4B ready-made, other sizes with `tie build`; 27B, and Qwen3.8-27B, in fast mode on the A10G, L4 and L40S, in exact mode on the L40S only.  Qwen3.8-27B: ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)); for the L40S from v0.8.9 on also an image without an operating system on AWS ([more](ATTESTED-GPU.md)) |
| Qwen3-30B-A3B, Qwen3.5-35B-A3B | ARM64, x86-64 | container with `tie build`; exact mode on the A10G, L4 and L40S, and Qwen3.5-35B-A3B's on an RTX PRO 4500 ([more](GPU-OPS.md#experts-in-4-bits-on-blackwell)) |
| Qwen3.6-35B-A3B | ARM64, x86-64 | container with `tie build`, Unsloth's UD-Q4_K_M, on the A10G, the L4, the L40S and an RTX PRO 4500, in exact and fast mode ([more](GPU-OPS.md#mixture-of-experts-ops-14-16), [on the last](GPU-OPS.md#experts-in-4-bits-on-blackwell)) |
| Qwen4-35B-A3B | ARM64, x86-64, from source | ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)), or with `tie build --ple`, Unsloth's UD-IQ4_XS; exact mode on the A10G, L4, L40S and an RTX PRO 4500 ([more](GPU-OPS.md#qwen4-on-blackwell)); from v0.9.0 on also an image without an operating system on AWS ([more](ATTESTED-GPU.md)) |
| Qwen3.8-Flash-Next | ARM64, x86-64: 256 GB of memory ([more](QWEN4.md#qwen38-flash-next)) | |
| Qwen3-Embedding, Qwen3-Reranker | ARM64, x86-64 | with `tie build` |
| Llama 3.x, Qwen2.5, Granite 3.x, 4.1 and 4.2, SmolLM2-1.7B, Mistral v0.3, Phi-4-mini | ARM64, x86-64 | with `tie build` |
| Nemotron 3 Nano 4B | ARM64, x86-64 | container with `scripts/gpu/container.sh`; exact mode on the A10G, L4, L40S and RTX PRO 4500 ([more](GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)) |
| Nemotron 3.5 Lightning 30B-A3B | ARM64, x86-64 | ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)), or with `scripts/gpu/container.sh`; on the A10G, L4, L40S and RTX PRO 4500, ggml-org's Q4_0 file, in exact and fast mode ([more](GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)) |
| Gemma 4 12B, 31B and 26B-A4B | ARM64, x86-64 | 26B-A4B, and from v0.8.9 on the 31B: ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)); container with `tie build`; exact mode on the A10G, L4 and L40S, the 31B's on the L40S; the 26B-A4B on an RTX PRO 4500 too, in both modes, and the 12B there in exact mode ([more](GPU-OPS.md#gemma-4-12b-31b-26b-a4b)); of the 26B-A4B from v0.8.9 on also an image without an operating system on AWS ([more](ATTESTED-GPU.md)) |
| Muse Glimmer 1.5 30B | ARM64, x86-64 | on the A10G, L4 and L40S, Meta's Q4_K file, in exact and fast mode: from v0.8.9 on a ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)), or with `tie build` ([more](GPU-OPS.md#muse-glimmer)); from v0.9.0 on also an image without an operating system on AWS ([more](ATTESTED-GPU.md)) |
| gpt-oss-20b | ARM64, x86-64 | on the A10G, the L4 and the L40S, ggml-org's MXFP4 file, in exact and fast mode: ready-made container, which downloads the model ([more](../gpu/README.md#images-that-download-their-model)), or with `tie build` ([more](GPU-OPS.md#gpt-oss-on-sm86)); on an RTX PRO 4500 too, in the container ([more](GPU-OPS.md#gpt-oss-prompts-on-blackwell)); from v0.8.9 on also an image without an operating system on AWS ([more](ATTESTED-GPU.md)) |
| Qwen3-Next, Gemma 4 E2B and E4B, Inkling 2 Mini, Nemotron 3 Nano 30B-A3B, Nemotron 3.5 Lightning 30B-A3B, Granite 4.0-H, SmolLM2-135M and 360M | ARM64, x86-64 | |
| Phi-4, Qwen3-4B-Instruct-2507, Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B | ARM64, x86-64 | |
| DeepSeek V4.1 Flash | ARM64, x86-64, exact mode; 298 GB of memory ([more](#deepseek-v41-gguf)) | |
| Kev decision models | ARM64, x86-64 | |

"Engine only" means the GPU engine runs the family from the command line ([docs/GPU-OPS.md](GPU-OPS.md)), and serving it from a GPU image is not checked yet.  What was checked, file by file: [gpu/README.md](../gpu/README.md#what-the-images-serve).

Apple GPUs: [METAL.md](METAL.md).

## What has been run

| Model | Weight formats | Status |
|---|---|---|
| Qwen3-0.6B | `.asmbin` v2 (default), v1 | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| Qwen3-1.7B | `.asmbin` v2 (default), v1 | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3-4B | `.asmbin` v2 (default), v1 | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3, 4-bit weights | `.asmbin` v4 with Q4_K or Q4_0 layer matrices (`--quant q4_k`, `--quant q4_0`) | real weights run on Graviton2-5 and an Apple M5; not on x86 hardware |
| Qwen3.5-2B | `.asmbin` v3 | real weights run on Graviton2-5, an Apple M5 and an EPYC; test suites on synthetic models only |
| Qwen3-8B, 14B, 32B | GGUF, `.asmbin` v2 / v1 with an untied LM head (both engines) | Qwen's Q8_0 GGUF files on Graviton4 (all three) and Sapphire Rapids (8B, 14B): perplexity within 0.5% of llama.cpp's; the `.asmbin` form on generated files only |
| Qwen3.5-4B | `.asmbin` v3 | runs as the base of Kev-4B on Graviton3 (0.840 accuracy on Kev's test suite, against Kev's 0.838); as a chat model it runs from its GGUF file ([Qwen3.5](#qwen35)) |
| Qwen3.8-27B, Ornith-1.5-9B | GGUF (both engines) | real weights run on Google's Axion (c4a) and an EPYC (c2d): Unsloth's `Qwen3.8-27B-UD-Q4_K_M.gguf` (16,564,259,744 B) and Ornith's `Ornith-1.5-9B-Q4_K_M.gguf` (5,780,090,816 B), one question each from the command line, with `--think` and without: right answers, and in exact mode the same bytes on both machines; peak RSS 25.5 GiB and 6.4 GiB at 4,096 positions |
| Llama 3.2-1B Instruct | GGUF (both engines) | stock Q8_0 file: prompt ids and logits match a numpy reference, coherent answers; on Graviton4 and on EPYC Genoa and Sapphire Rapids, also through the server |
| Qwen2.5 (and Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen, same architecture) | GGUF (both engines) | stock Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-1.5B-Instruct and DeepSeek-R1-Distill-Qwen-1.5B Q8_0 files, as above |
| Mistral-7B-Instruct v0.3 | GGUF (both engines) | real weights on Graviton4, EPYC Genoa and Sapphire Rapids: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer; on x86 the 8-bit file decodes at about llama.cpp's speed and reads prompts more slowly |
| SmolLM2 | GGUF (both engines) | SmolLM2-1.7B-Instruct Q8_0 on Graviton4, EPYC Genoa and Sapphire Rapids ([x86](#x86-on-the-real-files)): answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer but for one case |
| Granite 3.0 | GGUF (both engines) | bartowski's granite-3.0-2b-instruct Q4_K_M on Graviton3 and an AMD EPYC: chat, calls of functions, and the no-OS image for ARM64 gives the server's answers; the logits weren't compared with another engine's |
| Granite 3.1 | GGUF (both engines) | granite-3.1-2b- and 8b-instruct Q8_0 on Graviton4 and x86 ([x86](#x86-on-the-real-files)): answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer |
| Phi-4-mini-instruct | GGUF (both engines) | Phi-4-mini-instruct Q8_0 on Graviton4, EPYC Genoa and Sapphire Rapids: answers and logits match the numpy reference, also through the server; prompt ids match llama.cpp's tokenizer; on x86 decode about level and prompts slower |
| Gemma 4 12B, 31B, E2B, E4B and 26B-A4B, text | GGUF (both engines) | 12B Q8_0 on an Apple M5 Max: prompt ids, chat ids and 8 of 8 greedy answers equal llama.cpp's, also after a 3,539-token prompt; 31B Q8_0 on Graviton4: 7 of 8; Q4_K_M runs its Q4_K matrices and LM head as Q4_K (6 of 8); E2B and E4B Q8_0 (per-layer embeddings, shared KV layers) on the M5 Max: 6 of 8 each; 26B-A4B Q8_0 (experts) on Graviton4 and Sapphire Rapids: 6 and 8 of 8; x86 (AVX2, AVX-512, AMX) and ARM64 the same bytes in exact mode for all six files |
| Muse Glimmer 1.5 30B, text | GGUF (both engines) | Meta's Q4_K file on Neoverse V2 (ARM64) and an AMD EPYC (x86, AVX2): prompt ids equal the template's own; 5 of 9 greedy answers of 64 tokens equal llama.cpp's (llama.cpp with and without flash attention: 3 of 9), as close to it as those two are to each other; ARM64 and x86 the same answers in exact mode; needs about 16 GB of memory; speed not measured |
| Inkling 2 Mini, text | GGUF (both engines) | Unsloth's UD-Q4_K_M file on Neoverse V2 (ARM64) and an AMD EPYC (x86, AVX2): the same logits and answers on both in exact mode; 5 of 10 greedy answers of up to 64 tokens equal llama.cpp's (llama.cpp with and without flash attention: 3 of 10), as close to it as those two are to each other; needs about 17 GB of memory |
| DeepSeek V4.1 Flash, text | GGUF (both engines) | Unsloth's Q8_0 set (nine files, 514 GB) on Graviton4 and Xeon 6: ARM64, x86 and the Python reference give the same bytes in exact mode; right answers in four languages and calls of functions through the server; perplexity like llama.cpp's on a small sample; needs 298 GB of memory and a fast disk ([more](#deepseek-v41-gguf)) |
| gpt-oss-20b, text | GGUF (both engines) | ggml-org's MXFP4 file on an Apple M5, Graviton4 and Sapphire Rapids: chat ids equal llama.cpp's, 5 of 8 greedy answers equal (llama.cpp with and without flash attention differs from itself as much); MXFP4 experts run as they are; ARM64 and x86 the same bytes in exact mode; prompts 1.5–3.2× and writing 1.1–1.6× llama.cpp's speed on Graviton2, Sapphire Rapids and Zen 4 ([benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus)); reasoning shown as Qwen3's thinking; gpt-oss-120b takes the same path, not run |
| Nemotron 3 Nano 4B | GGUF (both engines) | NVIDIA's Q4_K_M file on an Apple M5 Max, Graviton4 and Sapphire Rapids: chat ids equal llama.cpp's, 8 of 10 greedy answers equal, about as close to a float64 reference as llama.cpp; ARM64 and x86 the same bytes in exact mode; prompts 3.0–4.0× and writing 1.07–1.6× llama.cpp's speed; the 30B-A3B (experts): Unsloth's Q4_K_M file, as close to llama.cpp on Graviton3 as llama.cpp's own KV-cache settings are to each other, prompts 2.3–4.1× and writing 1.04–1.4× llama.cpp's speed on Graviton2, Sapphire Rapids and Zen 4 ([benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus)) |
| Granite 4.0-H micro, 1b, 350m; Granite 4.1 and 4.2 | GGUF (both engines) | IBM's files on an Apple M5: chat ids equal llama.cpp's, 9 of 10 (micro) and 6 / 7 of 10 (4.1 / 4.2 3B) greedy answers equal; 4.0-H (Mamba-2 hybrid) ARM64 and x86 the same bytes in exact mode on Graviton3/4, Sapphire Rapids and Zen 4 (Q8_0 files; for files with Q6_K attention matrices releases 0.8.0 to 0.8.3 differ, [EXACT.md](EXACT.md)), faster than llama.cpp but at one thread on Zen 4; 4.1 and 4.2 on x86 only on generated files ([below](#granite-40-h-mamba-2-hybrid-gguf)) |
| Llama 3.1-8B, Qwen2.5-7B | GGUF (both engines) | bartowski's Q8_0 files on Graviton4 and Sapphire Rapids: correct answers; Qwen2.5-7B within 0.3% of llama.cpp's perplexity; Llama 3.1-8B 1% lower, with logits further from llama.cpp's than the Qwen files' (cause not found). Qwen2.5-14B not run |

Both engines also load a stock GGUF file as it is (`-m model.gguf`): Qwen3 and Qwen3.5 files with Q8_0 weights, Qwen3 and Qwen3.5 Q4_K_M files (Q4_K tensors run as they are), and files of other K types or float weights (Q6_K, Q5_K, Q3_K, Q2_K, F32, F16, BF16: turned into 8-bit Q8_0 rows at load, where llama.cpp runs them as they are; Q5_K, Q6_K and BF16 were run on real files). The x86 engine runs a tensor group whose type changes from layer to layer (Q4_K_M, Q4_K_S) as Q8_0. Both engines also run Llama 3.x and Qwen2 / Qwen2.5 ([below](#llama-3x-and-qwen25-gguf)), SmolLM2 and Granite 3.x ([below](#smollm2-and-granite-3x-gguf)), Phi-4-mini ([below](#phi-4-mini-gguf)) and gpt-oss ([below](#gpt-oss-gguf)) GGUF files.

This section is about the CPU engines. What runs on NVIDIA and AMD GPUs: [GPU-OPS.md](GPU-OPS.md). On Apple GPUs: [METAL.md](METAL.md).

## Qwen3

Qwen3 dense text models. All share the vocabulary (151,936), head_dim 128, RMSNorm eps 1e-6, RoPE theta 1e6 and SiLU. Up to 4B the embedding is the LM head; 8B and larger store their own (`lm_head.weight`, GGUF `output.weight`), which an `.asmbin` carries after the final norm, its offset at header offset 112 (upstream's layout).

| Model | Shape (dim / hidden / layers / heads / KV heads) | `.asmbin` v2 (default) | v1 (`--scale-dtype fp32`) | Status |
|---|---|---:|---:|---|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1024 / 3072 / 28 / 16 / 8 | 643,469,504 B | 680,718,528 B | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2048 / 6144 / 28 / 16 / 8 | 1,838,448,832 B | 1,945,977,024 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 2560 / 9728 / 36 / 32 / 8 | 4,284,422,336 B | 4,535,814,336 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 4096 / 12288 / 36 / 32 / 8 | - | - | untied LM head; Qwen's Q8_0 GGUF file run on Graviton4 and Sapphire Rapids: perplexity within 0.5% of llama.cpp's ([VERIFICATION.md](VERIFICATION.md#qwen3-8b-to-32b-llama-31-8b-qwen25-7b-real-files)) |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 5120 / 17408 / 40 / 40 / 8 | - | - | the same |
| [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 5120 / 25600 / 64 / 64 / 8 | - | - | the same, Graviton4 only |

What "verified" covers is listed in [VERIFICATION.md](VERIFICATION.md).

### Check files

Any model file (`.asmbin` or GGUF) can have a check file beside it, written
by `build/tie-crc write FILE` (`make tie-crc`; `scripts/tiecrc.py write FILE`
without Go): `FILE.crc`, one CRC32C per 64 KiB. The server and the
bare-metal image (`MODEL.CRC`) compare the model with it before the engine
loads it and refuse a damaged file ([VERIFICATION.md](VERIFICATION.md#the-model-check)).
The model file itself is not changed. `tie build`, `raw-image.sh`
and the Dockerfile write one for every image.

## Qwen3 with 4-bit weights (Q4_0, Q4_K)

A Qwen3 model can be exported with 4-bit layer matrices, and optionally a 4-bit embedding / LM head: 0.5625 bytes per weight instead of 1.0625. Both engines read these files. The format, the exporter options and the x86 kernels are another contributor's work (upstream pull request [#64](https://github.com/alesha-pro/llm.asm/pull/64)), kept byte for byte.

| | Weights | Per row of K weights | Needs |
|---|---|---|---|
| Q4_0 | `w = (code - 8) * d`, one fp16 `d` per 32 weights | K/2 code bytes, then K/32 fp16 scales | K a multiple of 64 |
| Q4_K | `w = d * sc * q - dmin * m`, per 256 weights fp16 `d`, `dmin`, and a 6-bit `sc`, `m` per 32 weights | K/2 code bytes, then K/256 headers of 16 bytes | K a multiple of 256 |

- The norm vectors stay FP32. Activations are quantized to int8 per 32 values as for Q8_0.
- Q4_K is the same model of the weights as llama.cpp's Q4_K, not its byte layout.
- The embedding / LM head is Q8_0 by default, Q4_0 with `--embed-quant q4_0` (also in a Q4_K file).
- Qwen3-0.6B, 1.7B and 4B fit both formats. Files with Q4 layers and a Q8_0 embedding: 423,268,544 B (0.6B), 1,133,805,760 B (1.7B), 2,467,764,416 B (4B), the same for Q4_0 and Q4_K.
- Q4_K is the 4-bit format to use: on Qwen3-1.7B its perplexity is close to Q8_0, and Q4_0 is far from it ([Quality](#quality)). Q4_0 is at most 7% faster at its best thread count on the Gravitons.
- The Q4 `.asmbin` formats (Q4_0 and Q4_K) are for Qwen3. For a Qwen3.5 checkpoint the exporter's `--quant q4_0` (with `--q8-keep`) writes Q4_0 slots into its version 3 file (flags2 EXT_QUANT, [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md), "Q4_0 slots"), the format of upstream's exporter; Qwen3.5 with Q4_K weights runs from a GGUF file ([Q4_K in Qwen3.5 files](#q4_k-in-qwen35-files)).

| Option | Meaning |
|---|---|
| `--quant q8_0\|q4_0\|q4_k` | type of the seven per-layer projections (default `q8_0`: a v1 / v2 file) |
| `--embed-quant q8_0\|q4_0` | type of the tied embedding / LM head (default `q8_0`) |
| `--q8-keep qkv,o,gate_up,down` | projection groups to keep Q8_0 |
| `--imatrix file.npz` | importance matrix from `scripts/make_imatrix.py`; files for Qwen3-0.6B and 1.7B are in `scripts/imatrix/` |
| `--q4-search rmse\|none` | Q4_0 block scale: error-minimising search (default) or max / -8 |

```bash
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q4_k.asmbin \
    --quant q4_k --imatrix scripts/imatrix/qwen3-1.7b.npz
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q4_0.asmbin --quant q4_0
```

Bytes read per token (layers + LM head), computed from the shapes:

| | Q8_0 | Q4 layers | Q4 layers and `--embed-quant q4_0` |
|---|---:|---:|---:|
| Qwen3-0.6B | 633 MB | 413 MB | 335 MB |
| Qwen3-1.7B | 1828 MB | 1123 MB | 968 MB |

### Quality

`scripts/eval_quant.py` (python3 + numpy) runs text files through an engine with `--dump-all-logits` and compares perplexity, KL divergence and top-1 agreement with a NumPy FP32 forward pass of the original checkpoint.

Qwen3-1.7B, the three texts in `scripts/eval_texts/` (code, expository prose, a passage of Austen; 707 tokens, 704 next-token predictions), measured on Graviton3:

| Weights | Perplexity | KL divergence from the reference | Top-1 agreement with the reference |
|---|---:|---:|---:|
| FP32 reference (BF16 checkpoint) | 10.442 | 0 | 100% |
| Q8_0 | 10.485 | 0.0099 | 96.73% |
| Q4_K (`--imatrix scripts/imatrix/qwen3-1.7b.npz`) | 10.855 | 0.2332 | 85.80% |
| Q4_0 | 14.998 | 0.4816 | 81.53% |

Perplexity per text (reference / Q8_0 / Q4_K / Q4_0): code 2.614 / 2.636 / 2.994 / 2.740; expository 23.079 / 23.213 / 23.750 / 25.234; Austen 14.161 / 14.159 / 13.874 / 31.822. The sample is small: one model size, three texts. Qwen3-0.6B and 4B were not evaluated, and neither were llama.cpp's GGUF files.

```bash
python3 scripts/eval_quant.py --bf16-dir models/qwen3-1.7b-bf16 --bin build/a64/asm-llm \
    --models models/qwen3-1.7b-q8_0.asmbin models/qwen3-1.7b-q4_0.asmbin models/qwen3-1.7b-q4_k.asmbin \
    --texts scripts/eval_texts/*.txt --json eval-1.7b.json
```

Row layouts, arithmetic and kernels: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Q4 weights".

## Qwen3.5

| Model | Shape | `.asmbin` v3 | Status |
|---|---|---:|---|
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | dim 2048, hidden 6144, 24 layers: 6 x (3 Gated DeltaNet + 1 gated attention), vocabulary 248,320 | 2,015,746,176 B | real weights run on Graviton2-5 and an Apple M5 (ARM engine) and on an EPYC (x86 build): golden token ids of the Hugging Face reference reproduced, same output on all machines. Test suites: synthetic models only |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | dim 2560, hidden 9216, 32 layers: 8 x (3 Gated DeltaNet + 1 gated attention); DeltaNet 16 key heads and 32 value heads of 128; attention 16 heads / 4 KV heads of 256; vocabulary 248,320 | - | runs as the base of Kev-4B on Graviton3 (below). The chat model: Unsloth's `Qwen3.5-4B-Q4_K_M.gguf` (2,740,937,888 B) answered chat requests through the bare-metal image of each architecture under QEMU, and the release boots the x86-64 one on AWS, Azure and Google Cloud, where it answered (the `qwen3.5-4b-q4_k_m` row, [DISTRIBUTION.md](DISTRIBUTION.md#model-matrix)); no quality or speed run yet |

The Qwen3.5-2B export has sha256 `9cc4697b605aa5dcea5bb2a9cf1be22eee13eccfc12f87c00d897589e8b44e94`.

Qwen3.5 is a different architecture from Qwen3:

- Most layers are Gated DeltaNet: linear attention with a short causal convolution and a recurrent state per head.
- Every fourth layer is full attention with a sigmoid output gate and RoPE on a quarter of each head.
- The special tokens have other ids.

The format, the exporter support and the x86 implementation are an upstream pull request by tcsenpai, included here; upstream builds that x86 code only for its bare-metal OS. This repository adds:

- the same x86 code as a Linux binary, as the reference: `make inference MODEL_ARCH=qwen35` -> `build/asm-llm-qwen35`. It reads the Qwen3.5 layout only; the default `build/asm-llm` contains none of the Qwen3.5 code;
- the Qwen3.5 layout in the ARM engine: one binary for v1, v2 and both version 3 layouts. Exact mode is byte-identical with `build/asm-llm-qwen35`. Fast mode uses the same five int8 kernels, the interleaved copy and the run-time kernel selection for every Q8_0 matrix of the new layers, and all kernels give the same bytes, with the NUMA copy on and off;
- the exporter's v3 writer with shards, streaming and refusals; load-time checks for v3 files in both Linux engines; worker mode and the HTTP front end for v3 models (the engine reports the model's template token ids);
- tests on synthetic Qwen3.5-shaped models, and a numpy reference of the model that reads the `.asmbin` file.

Fewer key heads than value heads (Qwen3.5-4B and 9B): Gated DeltaNet value head `h` reads key head `h / (value heads / key heads)`, as in the Hugging Face model, which repeats q and k before normalizing them. Both engines normalize each key head once per token and share it. The limits: 1 to 64 value heads (upstream's limit, for the Qwen3.8-27B layout of 48 value and 16 key heads), a whole number of value heads per key head, head dimension 128, convolution kernel 4. The `.asmbin` v3 header already carries both head counts, so the format is unchanged. llama.cpp's GGUF files store the value heads in another order (tiled: value head `h` reads key head `h % key heads`); both engines read such a file in that order.

Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Qwen3.5 (`.asmbin` v3)".

## Qwen3.6-35B-A3B (mixture of experts, GGUF; ARM and x86 engines)

| Model | Shape | File | Status |
|---|---|---|---|
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | the Qwen3.5 hybrid with dim 2048, 40 layers: 10 x (3 Gated DeltaNet + 1 gated attention); DeltaNet 16 key heads and 32 value heads of 128; attention 16 heads / 2 KV heads of 256; a mixture-of-experts FFN per layer: 256 experts of width 512, 8 per token, and a shared expert of width 512; untied LM head; vocabulary 248,320 | Unsloth's `Qwen3.6-35B-A3B-Q8_0.gguf` (36,903,140,320 B) and `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22,134,528,992 B) | real weights run on an Apple M5 Max (Linux VM, ARM engine): correct short answers; Q8_0 the same bytes at 4, 7 and 16 threads in exact and fast mode, peak RSS 34.4 GiB; Q4_K_M the same bytes at 3 and 8 threads, peak RSS 24.4 GiB. Test suites: synthetic files (`make test-moe-a64`) |

The file is read as llama.cpp writes it (`general.architecture qwen35moe`): the experts' gate, up and down tensors stacked per layer, an F32 router, an F32 gate for the shared expert. In exact mode the router's logits are F32 dots, top-k takes the larger logit and then the lower expert id, and the experts' outputs are added in ascending expert id, so the output is the same at every thread count; it is not llama.cpp's bit for bit (llama.cpp's sort is unstable on ties and sums in rank order). Prompts are read in chunks, by expert, with the bytes of one token at a time. Q8_0 needs 34.4 GiB of memory, Q4_K_M 24.4 GiB (its Q5_K / Q6_K expert rows become Q8_0 at load). The x86 engine reads the same files (`make inference MODEL_ARCH=qwen35`) with the same exact-mode bytes as ARM; in fast mode on AVX-512 VNNI CPUs its Q4_K rows match ARM fast too. On a Graviton3 r7g.4xlarge at 16 threads: Q8_0 183.2 prompt / 46.8 written tokens per second, Q4_K_M 146.4 / 50.5 (exact).  Those runs are from before the experts were kept in groups of rows; newer ones, for Qwen3.5-35B-A3B too, are in the [benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus). Not yet: `.asmbin`, thinking on by default as the Qwen3.6 template has it (the CLI renders the built-in Qwen template, thinking off unless `--think`). Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Mixture of experts".

The server image `server-qwen3.6-35b-a3b-ud-q4_k_m` downloads two files at its first start, 24.1 GB: the model above, and ggml-org's `mtp-Qwen3.6-35B-A3B-Q8_0.gguf` (1,990,649,920 B) with the model's [guessing layer](USAGE.md#the-models-own-guessing-layer).  It guesses where that pays, and the answers are the same.

## Qwen3-Next (mixture of experts, GGUF; ARM and x86 engines)

| Model | Shape | File | Status |
|---|---|---|---|
| [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | dim 2048, 48 layers: 12 x (3 Gated DeltaNet + 1 gated attention); DeltaNet 16 key heads and 32 value heads of 128; attention 16 heads / 2 KV heads of 256, RoPE on 64 dims, base 1e7; a mixture-of-experts FFN per layer: 512 experts of width 512, 10 per token, and a shared expert of width 512; untied LM head; the Qwen3 vocabulary (151,936) | Unsloth's `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf` (48,506,100,512 B) | real weights run on Graviton3 (r7g.4xlarge, ARM engine) and on Sapphire Rapids (r7i.4xlarge) and AMD Zen 4 (m7a.4xlarge, x86 engine): 7 of 8 greedy answers equal llama.cpp's, the same token ids, exact mode the same bytes on all three machines at 1 to 16 threads; peak RSS 48.7 GiB (ARM), 48.9 GiB (x86). Qwen's own Q4_K_M file (the older `ssm_in` layout, 48,410,988,384 B) on Graviton3: 3 of 4 answers equal llama.cpp's, the same bytes at 5 and 16 threads. Test suites: synthetic files (`make test-moe-a64`) |
| [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) | the same shape, RoPE base 5e6 | LM Studio's `Qwen3-Coder-Next-Q4_K_M.gguf`, 48.5 GB | runs on x86-64 (Intel Xeon, exact mode, needs about 60 GB of memory), the no-OS image gives the server's answers; ARM64 not run. Qwen's own GGUF files are split in four (merge them with llama.cpp's `llama-gguf-split --merge`); Unsloth's Q4_K_M file has MXFP4 tensors, which the loaders refuse |

Qwen3-Next is the architecture Qwen3.5 and Qwen3.6 grew out of, and its layers compute what Qwen3.6-35B-A3B's do: the same Gated DeltaNet (convolution, L2-normed q and k, gated delta rule, gated RMSNorm), the same gated attention (q and its sigmoid gate in one projection, q / k norms, RoPE on a quarter of each head), the same router (softmax, top-k, the selected weights renormalised) and the same shared expert with its sigmoid gate. What differs is in the file, so the support is in the loaders; the forward pass and its kernels are Qwen3.6's:

| | Qwen3.6 (`qwen35moe`) | Qwen3-Next (`qwen3next`) |
|---|---|---|
| keys | `qwen35moe.*` | `qwen3next.*`, the same names (the loaders read them as the qwen35moe keys); Unsloth's Instruct file has no `full_attention_interval`: 4, as llama.cpp takes it |
| experts | 256, 8 per token | 512, 10 per token (both engines now take up to 512) |
| DeltaNet value heads in the file | llama.cpp's tiled order (head j reads key head j % 16) | the Hugging Face order (head j reads key head j / 2), as in an `.asmbin` |
| beta, alpha | `ssm_beta`, `ssm_alpha` | one tensor, `ssm_ba`: per key head the beta rows of its two value heads, then their alpha rows; the loaders make the two float32 matrices, the file's values |
| q, k, v, z | `attn_qkv`, `attn_gate` | the same in current conversions; older ones (Qwen's own GGUF files) have `ssm_in`, per key head q, k, v, z: the loaders take its rows in W_proj's order (moved, not recomputed) |
| shared expert's gate | F32 | F16 (Qwen's files) or BF16 (Unsloth's): float32 at load, the file's values |
| vocabulary, template | Qwen3.5's (248,320), thinking template | Qwen3's (151,936) and its pre-tokenizer (combining marks are not letters); a ChatML template with no think block. A template that opens one (Qwen3-Next-80B-A3B-Thinking) is refused |
| MTP head | not in the files | not in the published files |

The chat prompt is `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`, with `--think` or without; the engine tells a front end so (READY's last word 2: no think block), and the server renders it that way.

Verified against llama.cpp b12855 (`9a278b0`) on the same file and instance ([VERIFICATION.md](VERIFICATION.md#qwen3-next-real-files)):

- Token ids: 12 raw texts (code, whitespace, digits, combining marks, CJK, emoji, Cyrillic, HTML) through a small model built with the file's tokenizer (`gen_gguf.py --tokenizer-from`) and the 8 chat prompts on the real file: the same ids as `llama-tokenize`.
- Greedy answers, 48 tokens, 8 chat prompts, exact mode: 7 of 8 the same text; the eighth (a Japanese question) parts after 12 characters (`東京**です` against `東京**（とうきょう）です`) at a near-tie.
- wikitext-2, 4 chunks of 512 (1,020 scored tokens, `scripts/quality/quality.py`): the same top token as llama.cpp at 97.8% of positions, mean KL 0.0062 (fast build) and 0.0033 (exact build, 2 chunks), perplexity 3.758 against llama.cpp's 3.756; llama.cpp's own `--kl-divergence` on the fast build's logits agrees with the script (KL 0.00311, same top 98.0%).
- Exact mode: an 86-token prompt and 16 written tokens give one sha256 of the logits and text (`b2f5369ceed078a1`, first 64 bits) on Graviton3 (dual and exact builds, 1, 5, 7 and 16 threads), AMD Zen 4 (1, 7, 16) and Sapphire Rapids (5, 16); again on the final commits, with fast mode's pool jobs, on Graviton3 (both builds, 5 and 16 threads) and AMD Zen 4 (r7a.4xlarge, 5 and 16).

Speed (16 threads, a 492-token prompt, then 64 tokens written after it; median of 2 interleaved rounds, tok/s, TIE / llama.cpp `llama-bench` with the same prompt length and depth):

| Machine | Mode | Prompt | Writing |
|---|---|---:|---:|
| Graviton3 r7g.4xlarge | `--fast` | 105.2 / 92.3 (1.14x) | 43.8 / 34.4 (1.27x) |
| Graviton3 r7g.4xlarge | `--exact` | 99.9 / 92.3 (1.08x) | 43.7 / 34.4 (1.27x) |
| Sapphire Rapids r7i.4xlarge | `--fast-prompt` | 169.6 / 131.6 (1.29x) | 29.1 / 22.2 (1.31x) |
| Sapphire Rapids r7i.4xlarge | `--fast-native` | 169.3 / 131.6 (1.29x) | 29.2 / 22.2 (1.32x) |
| Sapphire Rapids r7i.4xlarge | `--exact` | 164.8 / 131.6 (1.25x) | 29.2 / 22.2 (1.32x) |
| AMD Zen 4 r7a.4xlarge | `--fast-prompt` | 193.3 / 155.9 (1.24x) | 22.3 / 18.9 (1.18x) |

On x86 the fast modes now read this model's prompts faster than llama.cpp too. Fast mode's Q4_K expert rows in a prompt chunk now run as pool jobs, as exact mode's do: each expert's rows once over all its tokens, the inputs in 8-bit blocks of 256 as llama.cpp's q8_K ([BENCHMARKS.md](BENCHMARKS.md#qwen3-next-80b-a3b-december-2026)); before, they went expert by expert, and `--fast-prompt` read 111.0 tok/s on Sapphire Rapids (0.84x llama.cpp) and 111.9 on AMD Zen 4 (0.72x). The 64 GiB m7a.4xlarge ran TIE (peak 48.9 GiB) but not llama.cpp's benchmark, whose mapped file and repacked weights together need more.

Qwen3.8-Flash-Next (`qwen4_exp`) is not Qwen3-Next's architecture but [Qwen4's](#qwen4-35b-a3b-qwen4exp-gguf-arm-and-x86-engines).

## Qwen3-30B-A3B (mixture of experts, GGUF; ARM and x86 engines)

| Model | Shape | File | Status |
|---|---|---|---|
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | dim 2048, 48 layers of Qwen3 attention (32 heads / 4 KV heads of 128, q / k norms, RoPE on the whole head, base 1e6) with a mixture-of-experts FFN in every layer: 128 experts of width 768, 8 per token, no shared expert; untied LM head; the Qwen3 vocabulary (151,936) | Qwen's `Qwen3-30B-A3B-Q4_K_M.gguf` (Qwen/Qwen3-30B-A3B-GGUF at e4d4baf, 18,556,685,824 B, sha256 `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`) | real weights run on Graviton3 (r7g.4xlarge, ARM engine) and Sapphire Rapids (r7i.4xlarge, x86 Qwen3.5 build): "The capital of France is Paris."; exact mode the same bytes on both machines at 1, 7 and 16 threads. Test suites: synthetic files (`make test-moe-a64`) |

`general.architecture qwen3moe` (llama.cpp's name for it; upstream's GPU engine serves it too) is Qwen3's attention with Qwen3.6's router: softmax over the experts, the top 8, their weights renormalised. The loaders read it as a Qwen3.6 file with no DeltaNet layer, no output gate, RoPE on the whole head and no shared expert, so the forward pass, the experts' kernels and the prompt chunks by expert are Qwen3.6's ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Qwen3-30B-A3B"). In exact mode the router's logits are F32 dots, top-k takes the larger logit and then the lower expert id, and the experts' outputs are added in ascending expert id from zero, then added to the residual: the same bytes on every chip and thread count. The x86 engine is the Qwen3.5 build (`make inference MODEL_ARCH=qwen35`). The chat template is Qwen3's: thinking off unless `--think`, as for the dense Qwen3 files.

Against llama.cpp's latest release (v1.2.0, CPU build with `GGML_NATIVE`, built on the same instance), wikitext-2, 4 chunks of 512 (1,020 scored tokens, `scripts/quality/quality.py`; exact mode on 2 chunks):

| Machine | fast: same top token, mean KL(llama.cpp ‖ TIE) | exact (2 chunks) | perplexity llama.cpp / fast / exact (2 chunks: llama.cpp's) |
|---|---|---|---|
| Graviton3 r7g.4xlarge (`--fast`) | 96.4%, 0.0095 | 97.1%, 0.0077 | 8.052 / 8.125 / 8.809 (8.828) |
| Sapphire Rapids r7i.4xlarge (`--fast-prompt`) | 95.7%, 0.0103 | 96.3%, 0.0079 | 7.974 / 8.101 / 8.809 (8.776) |

llama.cpp's own `--kl-divergence` on the fast build's logits of the first 2 chunks agrees with the script (0.0073 / 0.0075). Exact mode's perplexity is the same number on both machines (the same bytes).

Newer speeds, on Graviton2, Graviton4, Sapphire Rapids and Zen 4, are in the [benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus).  Before the experts were kept in groups of rows (16 threads; a 496-token prompt read, then 64 tokens written after a one-sentence prompt; median of 3 interleaved rounds, tok/s, TIE / llama.cpp `llama-bench -p 496 -n 64`):

| Machine | Mode | Prompt | Writing |
|---|---|---:|---:|
| Graviton3 r7g.4xlarge | `--fast` | 124.5 | 64.9 |
| Graviton3 r7g.4xlarge | `--exact` | 101.1 | 64.9 |
| Sapphire Rapids r7i.4xlarge | `--fast-prompt` | 176.2 / 118.1 (1.49x) | 38.3 / 33.1 (1.16x) |
| Sapphire Rapids r7i.4xlarge | `--fast-native` | 175.3 / 118.1 (1.48x) | 38.3 / 33.1 (1.16x) |
| Sapphire Rapids r7i.4xlarge | `--exact` | 170.7 / 118.1 (1.45x) | 38.0 / 33.1 (1.15x) |

Not yet: the experts' Q6_K down rows, where a Q4_K_M file has them, become Q8_0 rows at load, as for Qwen3.6 (more bytes read per token than the file's 6.56 bits; Q4_K rows stay Q4_K); `--batch` / `--slots` (refused for a mixture of experts); Qwen3-235B-A22B and the 2507 Thinking files (the same architecture; not run).

## Qwen4-35B-A3B (qwen4exp, GGUF; ARM and x86 engines)

| Model | Shape | File | Status |
|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) | Qwen3.6-35B-A3B's layers (dim 2048, 40 layers, 30 Gated DeltaNet + 10 gated attention, 256 experts / 8 per token and a shared expert) with 4 hyper-connection streams, a sparse-attention indexer in the attention layers, n-gram embeddings (PLE) at layer 1, an MTP block, which the CPU engines run where it pays, and an A10G, an L4 and an L40S with `TIE_DRAFT=1` ([QWEN4.md](QWEN4.md#drafting)); vocabulary 248,320 | Unsloth's `Qwen4-35B-A3B-GGUF` UD-Q4_K_M (rev `3260a77d`): shard 1 the model (23,664,328,800 B), shard 2 the PLE table (11,520,258,240 B), given with `--ple` | UD-Q4_K_M with its table: Graviton4 (r8g.2xlarge) and Sapphire Rapids (r7i.2xlarge), 8 threads: the same exact-mode bytes on both, as close to upstream's float reference as llama.cpp ([QWEN4.md](QWEN4.md#checked)). Test suites: synthetic files (`aarch64/tests/gen_qwen4_gguf.py`, against upstream's NumPy reference; the x86 engine against the ARM exact build) |

What the architecture adds, how the engines run it, the exact-mode steps and what the other engines need: [QWEN4.md](QWEN4.md). The family is one module in each engine, `aarch64/qwen4.inc` and `shared/qwen4.inc`.

The official file, Unsloth's UD-Q4_K_M with its table, on 8-vCPU, 64 GB machines (Dec 22, 2026; 8 threads, a 489-token prompt, then 64 tokens written; median of 3 rounds in turn with llama.cpp `3f4c934`, CPU, `GGML_NATIVE`, `llama-server` on the same prompt ids; tok/s, TIE / llama.cpp):

| Machine | Mode | Prompt | Writing |
|---|---|---:|---:|
| Graviton4 r8g.2xlarge | default (`--fast`) | 103.4 / 56.8 (1.82x) | 31.6 / 24.1 (1.31x) |
| Graviton4 r8g.2xlarge | `--exact` | 95.2 / 56.8 (1.68x) | 29.1 / 24.1 (1.21x) |
| Sapphire Rapids r7i.2xlarge (x86) | default (`--fast-prompt`) | 94.7 / 70.2 (1.35x) | 13.7 / 12.3 (1.11x) |
| Sapphire Rapids r7i.2xlarge (x86) | `--exact` | 95.0 / 70.2 (1.35x) | 13.0 / 12.3 (1.06x) |

The UD-IQ4_XS file at 16 threads, on Graviton2, Graviton4, Sapphire Rapids and Zen 4: [benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus).

wikitext-2, 4 chunks of 512 (1,020 scored tokens): perplexity 5.391 on both machines against llama.cpp's 5.383 (Graviton4) and 5.365 (Sapphire Rapids); the same top token as llama.cpp at 94.2% of positions, mean KL 0.024. Past 2,050 tokens a prompt is read one token at a time: 3,186 tokens in exact mode took 63 s on Graviton4 and 119 s on Sapphire Rapids (8 threads). Exact mode, the float reference and the greedy answers: [QWEN4.md](QWEN4.md#checked).

Metal runs it in fast mode ([METAL.md](METAL.md#qwen4-the-qwen4-program)). NVIDIA GPUs run Unsloth's UD-IQ4_XS, with a context of up to 32,768 tokens on the A10G, the L4, the L40S and the RTX PRO 4500 and of 2,048 on the others, in fast mode and on these four in exact mode too ([QWEN4.md](QWEN4.md#on-an-nvidia-gpu)). Not yet: thinking on and tool calls; the MTP block on anything but an A10G, an L4 or an L40S; `--slots` / `--batch`; prompt chunks past 2,050 tokens; `.asmbin`.

## Granite 4.0-H (Mamba-2 hybrid, GGUF)

| Model | Shape | File | Status |
|---|---|---|---|
| [granite-4.0-h-micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro) (3B) | dim 2048, 40 layers: 36 Mamba-2 and 4 attention (32 heads / 8 KV heads of 64, no position encoding); Mamba-2 64 heads of 64, state 128, one group; a dense SwiGLU FFN of 8192 in every layer; Granite's four scales; tied; vocabulary 100,352 | IBM's `granite-4.0-h-micro-Q8_0.gguf` (3,397,676,704 B) and `-Q4_K_M.gguf` | runs on the ARM engine; checked against llama.cpp and a float64 reference (below) |
| [granite-4.0-h-1b](https://huggingface.co/ibm-granite/granite-4.0-h-1b), [granite-4.0-h-350m](https://huggingface.co/ibm-granite/granite-4.0-h-350m) | the same layer pattern, smaller | IBM's `-Q8_0.gguf` files | run on the ARM engine (benchmarks); 350m checked against llama.cpp and the reference |
| granite-4.0-h-tiny, granite-4.0-h-small | Mamba-2 hybrid with a mixture of experts | - | refused (`error: unsupported granitehybrid file`) |

A Mamba-2 layer keeps a recurrent state per sequence (micro: 75.5 MB) in place of a KV cache; only the 4 attention layers have one. Prompts are read in chunks: the projections as batched matmuls, the convolution and the state update token after token, with the bytes of one token at a time. Exact mode gives the same bytes at every thread count; it is not llama.cpp's bit for bit (the state update's order and its exp / softplus differ). The chat prompt is the file's template with its default system message ("You are a helpful assistant. Please ensure responses are professional, accurate, and safe."), no tools; `tokenizer.ggml.pre` `dbrx` is Llama 3's expression without its whole-token rule.

Checked on an Apple M5 (Linux VM): on 10 chat prompts the prompt ids equal llama.cpp's (`llama-tokenize` on the file's template rendered with jinja2) 10 of 10; KL to llama.cpp's logits over every prompt position 3.9e-3 (micro), 1.0e-2 (350m), about what llama.cpp's own 16-bit and 32-bit KV caches give between them on 350m; greedy answers equal on 9 / 10 (micro) and 6 / 10 (350m), each difference at a near tie. Against `scripts/arch_ref.py` (float64) TIE is as close as llama.cpp or closer on every prompt compared. On a Graviton4 (m8g.4xlarge, 16 threads, `--fast`) micro Q8_0 reads a 513-token prompt at 329 tok/s and writes at 64.9 tok/s; TIE is faster on every model, thread count and mode measured ([benchmarks](BENCHMARKS.md#graviton4-granite-40-h-mamba-2-hybrid)). Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Mamba-2 layers". The x86-64 engine (default build, AVX2 and FMA) reads the same files with the same exact-mode bytes: on the four files above the same logits and text at 1 to 16 threads on m7i (AVX-512, AMX), m7a (AVX-512), c8g / c7g and the M5 ([VERIFICATION.md](VERIFICATION.md#granite-40-h-mamba-2-x86-64-against-arm64)); x86 speed: [benchmarks](BENCHMARKS.md#x86-granite-40-h-mamba-2-hybrid). Implementation notes for x86: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "The x86-64 engine" under "Mamba-2 layers". Not yet: batched decode and slots with these models (one sequence; on x86 the worker's speculative steps are refused). Through the server, one request at a time: the server image of micro Q8_0 (`server-granite-4.0-h-micro-q8_0`) built as linux/arm64 and run under Docker on an Apple Mac answered chat requests, its exact-mode answer the bytes the CLI wrote.

## Granite 4.1 and 4.2 (GGUF)

[Granite 4.1](https://huggingface.co/ibm-granite/granite-4.1-3b) (3B, 8B, 30B) and [Granite 4.2](https://huggingface.co/ibm-granite/granite-4.2-8b) (3B, 8B, 30B) are plain transformers, `general.architecture granite` as Granite 3.x: no Mamba-2 layers, no experts. They run as Granite 3.x does ([SmolLM2 and Granite 3.x](#smollm2-and-granite-3x-gguf)); what differs is read from the file:

| | Granite 4.1 | Granite 4.2 |
|---|---|---|
| Pre-tokenizer | `dbrx`: Llama 3's expression without its whole-token rule | `granite-docling`: GPT-2's expression (numbers in runs, no digit split) |
| Chat template | Granite 4.0's turns, a newline after `<\|end_of_text\|>`, no default system message | ChatML with an empty system turn, the reply opened by `<think>` and a newline, as the file's template has it; with `--no-think` by `<think></think>` |
| LM head | tied | untied (`output.weight`) |
| End of turn | `<\|end_of_text\|>` | `<\|im_end\|>` |

Checked on an Apple M5 (Linux VM), `granite-4.1-3b-Q4_K_M.gguf` and `granite-4.2-3b-Q4_K_M.gguf` (IBM's files): prompt ids equal llama.cpp's on 10 of 10 chat prompts for each; greedy 16-token answers equal on 6 / 10 (4.1) and 7 / 10 (4.2); KL to llama.cpp's logits over every prompt position 2.9e-2 and 8.9e-3, most of it at the template's own tokens, where neither engine's distribution is peaked. The x86-64 engine has the same pre-tokenizers and templates (checked on generated files; the real 4.1 / 4.2 files have not run on it). Server images of both 3B Q4_K_M files (`server-granite-4.1-3b-q4_k_m`, `server-granite-4.2-3b-q4_k_m`), built as linux/arm64 and run under Docker on an Apple Mac, answered chat requests, their exact-mode answers the bytes the CLI wrote.

## Nemotron 3 Nano (Mamba-2 hybrid, GGUF)

| Model | Shape | File | Status |
|---|---|---|---|
| [NVIDIA-Nemotron-3-Nano-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | dim 3136, 42 layers, each one block: 21 Mamba-2 (96 heads of 80, state 128, 8 groups), 4 attention (40 heads / 8 KV heads of 128, no position encoding), 17 FFN (12544, relu(x)², no gate); untied; vocabulary 131,072, `pixtral` pre-tokenizer, a BOS | NVIDIA's `NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf` (2,837,072,864 B; the matrices whose rows are 3136 long are Q5_0) | runs on both engines; checked against llama.cpp and a float64 reference (below) |
| [NVIDIA-Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) | the same blocks with 128 experts of 1856 (6 per token, sigmoid routing) and a shared expert of 3712 in place of the FFN; dim 2688, 52 layers (23 Mamba-2, 6 attention, 23 mixtures) | Unsloth's `Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` (24,574,373,664 B) | runs on both engines; checked against llama.cpp, the same bytes on both (below) |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | the 3 Nano 30B-A3B's blocks and widths, 32 heads on 2 KV heads in its attention layers; no BOS in front of the prompt (`add_bos_token` false) | ggml-org's Q4_0 file (18.9 GB; the experts Q4_0, every other matrix Q8_0) | runs on both engines, the same bytes on both ([VERIFICATION.md](VERIFICATION.md#nemotron-35-lightning-30b-a3b-q4_0-real-file)) |

Each Nemotron-H layer is one block with an RMSNorm in front and the residual add after; the engine runs an FFN block together with the Mamba-2 or attention block before it, as one of its own layers (the 4B: 25), the Mamba-2 part as Granite 4.0-H's. The Mamba-2 state is 21 layers x 96 heads x 80 x 128 x 4 B = 82.6 MB per sequence; the KV cache is in 4 layers only. `Q5_0` becomes the engine's 8-bit rows with no arithmetic (q - 16 fits), so the engine computes with the file's weights. The chat prompt is the file's template for one user message (ChatML, an empty system turn, the reply opened by `<think>` and a newline: the model reasons first, unless `--no-think` or the server's `"think": false` opens it by `<think></think>`), after the BOS `<s>` where the file asks for one; so does a `--raw` prompt, as llama.cpp's. `tokenizer.ggml.pre` `pixtral` (llama.cpp's TEKKEN) is o200k's expression without its contractions and with one digit at a time.

Checked on an Apple M5 Max (Linux arm64 container), exact mode: on 10 chat prompts the prompt ids equal llama.cpp's 10 of 10; greedy 32-token answers equal on 8 of 10 (each other one parts at a near tie); KL to llama.cpp's logits over every prompt position 1.2e-3 on average. Against `scripts/arch_ref.py` (float64) TIE is about as close as llama.cpp (KL 7.1e-6 to 4.9e-4 on 3 prompts, llama.cpp 4.7e-6 to 1.2e-3). ARM64 and x86-64 give the same bytes in exact mode at 1, 4 and 16 threads, prompt in chunks or one token at a time ([VERIFICATION.md](VERIFICATION.md#nemotron-3-nano-4b-mamba-2-hybrid-real-file-x86-64-against-arm64)). On a Graviton4 (m8g.4xlarge, 16 threads, exact mode) it reads a 505-token prompt at 265 tok/s and writes at 66.5 tok/s ([benchmarks](BENCHMARKS.md#nemotron-3-nano-4b-mamba-2-hybrid)). Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Nemotron-H layers". Not yet: batched decode and slots with this model (one sequence, as Granite 4.0-H). Through the server, one request at a time: the 4B's server image (`server-nemotron-3-nano-4b-q4_k_m`, [DISTRIBUTION.md](DISTRIBUTION.md#model-matrix)) built as linux/arm64 and run under Docker on an Apple Mac answered chat requests, its exact-mode answer the bytes the CLI wrote.

Nemotron 3.5 Lightning's Q4_0 experts are the weights `d * (c - 8)`. Both engines keep them in 4 bits, 16.5 GB as in the file, only in another order (groups of 16 rows), so they compute with the file's weights and give the same bytes; the GPU engine keeps them in 4 bits too. With a context of 2,560 tokens the engine takes about 19 GB. The ARMv8.0 build (`A64_PORTABLE=1`) turns the experts into 8-bit rows, about 31.2 GB. In fast mode it reads and writes faster than llama.cpp on Graviton2 and Graviton4, Sapphire Rapids, Ice Lake and Zen 4 ([benchmarks](BENCHMARKS.md#nemotron-35-lightning-30b-a3b-q4_0)). The first token follows the file's `tokenizer.ggml.add_bos_token`, for a chat and for `--raw`: Nemotron 3's files start with `<s>`, 3.5's don't. The server refuses `tools` for this family. The draft (MTP) files aren't read.

Nemotron 3 Nano 30B-A3B runs on both engines. The ARM engine keeps the experts as Q8_0 rows (33.5 GB of memory at most, with a 2,048-token prompt); the x86 engine keeps the file's Q5_0 experts in 5 bits, as llama.cpp does, and reads them with the integer block sums of those Q8_0 rows, so the same bytes (25.1 GB).  Both keep them in groups of 16 rows. Checked on a Graviton3 (r7g.4xlarge, 16 threads, exact mode): on 10 chat prompts the prompt ids equal llama.cpp's 10 of 10; greedy 32-token answers equal on 8 of 10; KL to llama.cpp's logits over every prompt position 4.3e-2 on average, top-1 agreement 0.90. That is llama.cpp's own spread on this model: its 16-bit and 32-bit KV caches differ by KL 3.3e-2 (top-1 0.92), and TIE is closer to the 32-bit one (2.5e-2, top-1 0.94); a token whose router scores lie close picks other experts at a small change. Exact mode gives the same bytes at 1, 4 and 16 threads, prompt in chunks or one token at a time ([VERIFICATION.md](VERIFICATION.md#nemotron-3-nano-30b-a3b-experts-real-file-arm64)). In fast mode it reads and writes faster than llama.cpp on Graviton2 and Graviton4, Sapphire Rapids and Zen 4 ([benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus)). On an r7i.4xlarge (Sapphire Rapids, 16 threads, exact mode) the x86 engine gives the same three hashes at 1, 4 and 16 threads, in chunks and one token at a time ([VERIFICATION.md](VERIFICATION.md#nemotron-3-nano-30b-a3b-experts-real-file-x86-64-against-arm64)). Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Experts (`nemotron_h_moe`)".

## Embeddings and reranking: Qwen3-Embedding, Qwen3-Reranker

Both are stock Qwen3 checkpoints (Apache-2.0, Qwen team) that the exporter and both engines read like Qwen3-0.6B; only the server routes differ.

| Model | Checkpoint | How the server uses it | `.asmbin` Q8_0 |
|---|---|---|---:|
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | a bare `Qwen3Model` (tensors without the `model.` prefix, no `lm_head`; the exporter reads them under the usual names) | `POST /v1/embeddings`: each input, then `<|endoftext|>`, through a POINT request; the final-norm hidden vector of that token (1024 values), L2-normalised; `dimensions` keeps the first N values and normalises again (Matryoshka, 32 to 1024 as the model card allows) | about 640 MB |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | `Qwen3ForCausalLM`, tied | `POST /v1/rerank`: the model card's prompt through a SCORE request, the query part once as the shared prefix, each document a group with the candidates `yes` and `no`; score P(yes) / (P(yes) + P(no)) at the answer position | about 640 MB |

`asm-llm --embed FILE` (both engines, CLI) appends `<|endoftext|>` to the prompt, runs it with no generation and writes the L2-normalised vector as `dim` float32 values; use it with `--raw`. Qwen recommends `Instruct: {task}\nQuery: {query}` for queries and the plain text for documents; the server and the CLI take the text as given.

Verified (docs/VERIFICATION.md, "Embeddings and reranking"):

- Qwen3-Embedding-0.6B on 60 texts (English, 13 other languages, code, instruction-prefixed queries, one- and two-character inputs, emoji, odd whitespace) against Hugging Face transformers in float32 with last-token pooling, on Graviton4, Graviton3, c7i and c7a: cosine 0.9985 at least, mean 0.9993, for the `.asmbin` Q8_0 export and for Qwen's own `Qwen3-Embedding-0.6B-Q8_0.gguf` and `-f16.gguf` (the f16 file gives the same vectors as the export). llama.cpp b12855 `llama-embedding` on Qwen's Q8_0 file: 0.9986 at least, mean 0.9993. One input at a time equals the batch, 1 thread equals all threads, the CLI equals the server, `dimensions` 256 matches the cut-and-normalised reference, and the token counts match the tokenizer's. Speed: [BENCHMARKS.md](BENCHMARKS.md#embeddings-and-reranking-qwen3-embedding-06b-and-qwen3-reranker-06b).

- Qwen3-Reranker-0.6B, `.asmbin` Q8_0, 32 query/document pairs (8 queries, English, Chinese, German, code, a long document) against Hugging Face transformers in float32 with the card's prompt: largest difference in score 0.048 (mean 0.0054) on Graviton3/4, 0.046 (mean 0.0052) on x86-64; every query ranks its documents in the same order as the reference. llama.cpp b12855 on its own Q8_0 conversion of the same checkpoint: 0.031 to 0.074 (mean 0.004 to 0.006), the same orders. The token ids the server writes (`<|im_start|>` 151644, `<|im_end|>` 151645, `<think>` 151667, `</think>` 151668, `yes` 9693, `no` 2152) match the checkpoint's tokenizer. One document at a time gives the same scores as the batch, and 8 and 16 threads the same bytes.
- Bare metal: both routes are in the bare-metal images (ARM64 and x86-64), with the same bytes as `server/` on the same model ([BAREMETAL.md](BAREMETAL.md#embeddings-and-reranking)); compared request by request on the real exports under QEMU ([DISTRIBUTION.md](DISTRIBUTION.md), the two rows).
- Not run: the reranker from a GGUF file on the engines (llama.cpp's conversion was not served: 404), Qwen3-Embedding-4B/8B and Qwen3-Reranker-4B/8B (8B has an untied head).

## Kev decision models

[Kev](https://github.com/jaredpalmer/kev) (Jared Palmer, Apache-2.0) is a family of decision models: a LoRA adapter and a trained pointer head over a frozen Qwen3.5 base. A request is a state and typed questions (yes/no, one of several options, a level on a scale); the model runs once over the state and once over each question, and the head turns hidden states into a probability per option. Nothing is generated and the LM head is not used.

| Model | Base | Shape | `.asmbin` v3 + head file | Status |
|---|---|---|---:|---|
| [Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b) (Kev 1.0) | [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | dim 1024, hidden 3584, 24 layers: 6 x (3 Gated DeltaNet + 1 gated attention); DeltaNet 16 heads of 128, attention 8 heads / 2 KV heads of 256, rotary 64; vocabulary 248,320 | 813,844,608 B + 2,099,456 B | real weights run on the x86-64 engine natively and on the ARM64 engine under qemu on the development host: on the 764 questions of Kev's `transfer-v4` development suite the same top option as Kev's recorded float32 logits in 753, probabilities within 0.042, accuracy 0.652 against Kev's 0.648 on the 656 unmodified items; exact ARM64 and x86-64 the same bytes on the questions compared, and the same reference answers on Graviton4 and Sapphire Rapids ([EXACT.md](EXACT.md#reference-answers)) |
| Kev-4B | [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) (revision 1001bb4d, as on Kev's card) | the Qwen3.5-4B shape above | 4,494,217,152 B + 5,245,184 B | real weights on Graviton3 (c7g.4xlarge, ARM engine, 12 threads): on the 764 questions of Kev's `transfer-v4` test suite, accuracy 0.840 on the 656 clean items against Kev's published 0.838; the same top option as a float32 reference on all 19 items sampled (every 41st), logits within 0.20. Median 2.6 s per request. With prompts read in chunks (the same answers): median 452 ms on Graviton4 (c8g.4xlarge), 444 ms on Graviton5 (c9g.4xlarge) and 533 ms on Graviton3 (c7g.4xlarge), all threads ([benchmarks](BENCHMARKS.md#qwen35-prompts-in-chunks)). On the x86 engine, scored the same way: accuracy 0.838 on c7a and 0.837 on c7i, median 4.7 s and 5.2 s per request |
| Kev-9B | Qwen3.5-9B-Base | - | - | not examined |
| Kev-27B | Qwen3.8-27B, full weights, untied LM head | - | - | not supported |

How it runs here:

- **Export.** `scripts/export_weights.py --model-dir BASE --kev CHECKPOINT --out M.asmbin` merges the adapter into the base weights, `W + (B @ A) * alpha / r` in float32 before quantizing, and writes an ordinary Qwen3.5 `.asmbin` v3 plus `M.asmbin.kev`, the head (two 256 x 1024 matrices with biases, the temperature, the ids of the five delimiter tokens, hashes of the checkpoint; layout in [scripts/kev/KEVHEAD.md](../scripts/kev/KEVHEAD.md)). The `.asmbin` format is unchanged and the file runs as a plain Qwen3.5 model too. Qwen3.5-0.8B-Base needed no kernel or format change: its shape is inside the limits below. The export of Kev-0.8B has sha256 `6f348552c50c5a609f9f52f3da8e9aa6339ca9843e3f44917b8298a1cebcca09`.
- **`head.pt` is never unpickled.** It is a PyTorch pickle. `scripts/kev/kevfiles.py` walks the zip archive and interprets the pickle opcodes itself with an allow list: containers, strings, numbers, booleans, and three names (`collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch.FloatStorage`) that are handled as markers and never imported. Any other name or opcode is refused (`make test-kev-export` feeds it pickles that call `os.system` and the like).
- **Engine.** A worker request, POINT, returns the final-norm hidden vector at marked tokens of a prefix and of groups that each continue from the end of the prefix: the SCORE request's structure without the LM head ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Worker mode"). ARM64 exact and fast builds and the x86-64 engine; the exact ARM64 build and the x86-64 engine send the same bytes.
- **Server.** `POST /v1/systemone` in the request and response shape of Kev's own server; packing, head arithmetic, temperature and answer formulas in Go: [server/README.md](../server/README.md#kev-decision-models-v1systemone), which also lists the differences from Kev's server, the limits and what was measured.

Limits, in short: Kev-0.8B is validated by its author to 8,192 tokens; one request to this server holds state and questions up to the context (`TIE_CTX_LEN`, at most the export's 4,096 by default). Kev-0.8B is the weakest Kev: its author reports accuracy 0.648 / 0.697 (development / test) on sources it was not trained on. The numbers here are those of Q8_0 weights with quantized activations, not Kev's float32 numbers; the difference is measured in the server's README.

License and attribution: Kev's code, adapters and heads are Apache-2.0, "Copyright 2026 Jared Palmer"; Qwen3.5-0.8B-Base is Apache-2.0 as stated on its model page. This repository contains no Kev code and no weights; its Kev support is written from Kev's published format (`kev/model.py`, `kev/api.py`, `kev/checkpoint.py` at commit 556167b). An exported model file is a modified form of both works; distributing one (for example in an image) requires the Apache-2.0 text, both copyright notices and a statement of the changes (LoRA merged, Q8_0, `.asmbin`). The Qwen repository's own LICENSE / NOTICE files were not read here (only the model card's `license: apache-2.0`); read them before shipping weights.

## GGUF

The ARM64 engine (Linux binary and bare-metal image) loads a GGUF file as it is published, with `-m model.gguf`; no export step, no intermediate file. The x86-64 engine (Linux) reads the same files with the same checks and error lines; where a file's types change from layer to layer it runs the changing groups as Q8_0 ([On the x86-64 engine](#on-the-x86-64-engine)).

| | |
|---|---|
| Container | GGUF version 3: header, key / value table, tensor table. Another version is refused as any file that is no model (`error: failed to load .asmbin model`) |
| Architecture | `general.architecture` = `qwen3` or `qwen35` (and `llama`, `qwen2`, `granite`: [below](#llama-3x-and-qwen25-gguf); `phi3`: [Phi-4-mini](#phi-4-mini-gguf)); dimensions from `<architecture>.block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `head_count_kv`, `key_length`, `layer_norm_rms_epsilon`, `rope.freq_base`, `context_length`; a Qwen3.5 file also needs the keys listed [below](#qwen35-files). A key under the other architecture's prefix is refused |
| LM head | the embedding, or `output.weight` where the file has one (Qwen3-8B and larger; Q4_K refused, other types become Q8_0; Qwen3.5-9B and larger, any type) |
| Guessing layer (MTP block) | the layers after the last one that `nextn_predict_layers` counts, in a `qwen35`, `qwen35moe`, `qwen4exp` or `nemotron_h_moe` file.  One such layer guesses tokens ahead ([USAGE.md](USAGE.md#the-models-own-guessing-layer), [which files have it](#files-with-a-guessing-layer)); with `--guess off` or `--guess-layer off`, and in a file with several, they aren't read |
| Tensors | matrices of type Q8_0, Q4_K, Q6_K, Q5_K, Q3_K, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, MXFP4, NVFP4, Q1_0, Q2_0, F32, F16 or BF16; F32 norm vectors. The types may change from tensor to tensor and from layer to layer, as in a Q4_K_M file. Q8_0 and Q4_K run as they are, every other type becomes Q8_0 at load ([tensor types](#tensor-types)). Any other type (TQ1_0, TQ2_0, ...), and rows that aren't whole blocks of their type (256 weights for a K or IQ type but IQ4_NL), is refused with one line naming the tensor and the type (`error: GGUF tensor blk.1.ffn_up.weight has type Q4_K, which is not supported`) |
| Tokenizer | built at load from `tokenizer.ggml.tokens`, `token_type` and `merges` (`tokenizer.ggml.model` must be `gpt2`): the same tables an export has. Qwen3: the nine tokens of the chat template must be at the ids the engine has built in. Qwen3.5: their ids are taken from the vocabulary (the first token with each text) |
| Chat template | TIE writes the prompt itself, and the server finds the form by running the file's template ([USAGE.md](USAGE.md#chat-templates)). The engine alone goes by the text (its hash), by a line before it that `tie build` writes, or by `--chat-form`, and refuses what it doesn't know. Known by their text: for `qwen3`, Qwen3 as Qwen publishes it, the two variants in Unsloth's Qwen3 files (4761 bytes in the Qwen3-1.7B file, 4905 bytes in the Qwen3-0.6B files) and the one in ggml-org's Qwen3-0.6B-GGUF files (4168 bytes) and the one in Qwen's Qwen3-Embedding-0.6B-GGUF files (4116 bytes: tool responses found with `startswith` / `endswith` in the reversed loop, nothing the built-in template renders) and the one in LM Studio's and bartowski's files (4614 bytes); Qwen3 2507's, which writes no think block (Qwen's and Unsloth's); for `qwen35`, the template in Unsloth's Qwen3.5-2B file, the two of Unsloth's Qwen3.5 and Qwen3.6 files, Qwen's own of Qwen3.6-27B, ggml-org's and the one in LM Studio's Qwen3.5 files (7756 bytes); Ornith 1.5's, whose earlier answers keep their think block; and Qwen3.8-27B's, Unsloth's and Qwen's, which do that too and with thinking on start the system turn with the reasoning effort (`reasoning_effort` in a request: `xhigh`, the default, `medium` or `low`). A template known for one architecture is refused in a file of the other |
| Context | up to `context_length` (at most 2^20), chosen with `-c` (default 2048) |
| YaRN | a `qwen3` file with `qwen3.rope.scaling.type` = `yarn` (Unsloth's Qwen3-*-128K files: `factor` 4, `original_context_length` 32768, `context_length` 131072) runs with llama.cpp's YaRN: `beta_fast` 32, `beta_slow` 1, the frequencies past the ramp divided by `factor`, cos and sin times 1 + 0.1 ln `factor` ([DESIGN.md](../aarch64/DESIGN.md#yarn)). `none` is the same as no key; any other type, a `factor` not above 1 or no `original_context_length` is refused with one line. Both engines, the same bytes |
| Exact mode | allowed: Q8_0 and Q4_K values are moved, not recomputed; every conversion is integer arithmetic and single IEEE float32 operations in a fixed order (no fused multiply-add), the same on any machine |

### Models in several files

Name the first file, and leave the others beside it under their own names:

```
asm-llm -m DeepSeek-V4.1-Flash-1214-Q8_0-00001-of-00009.gguf -p "..."
```

Both CPU engines and a Mac's GPU engine read such a model as it was downloaded, up to 256 files as llama.cpp's `gguf-split` writes them.  The answers are the ones the joined file gives, byte for byte.

- **The n-gram table** of a Qwen4 or DeepSeek V4.1 model may be one of the files; then no `--ple` is needed.  With `--ple` the named file is taken, and the table's own may be missing.
- **What doesn't fit is refused** with one line that names the file: one that is missing, cut short, from another place in the row, or that counts files or tensors otherwise than the first.  A file with the right numbers from another quantization of the same model isn't noticed when its tensors have the same names and shapes.
- **The server** takes the first file as `TIE_MODEL_PATH` and compares every file with its own [check file](#check-files).  To [download](../server/README.md#model-file-downloaded-at-start) them, give `TIE_MODEL_URL`, `TIE_MODEL_SHA256` and `TIE_MODEL_SIZE` one value for each file, in order, with blanks between them.
- **The model's SHA-256** is one over all files.  [Attestation](ATTESTATION.md) and [receipts](RECEIPTS.md) name it, and `tie verify --model` and `tie replay --model` compute it from the first file's name.  In a shell, in the folder of the files:
  ```
  (echo tie-model-files/1; sha256sum NAME-*-of-00009.gguf | cut -d' ' -f1) | sha256sum
  ```
  It is the SHA-256 of a text: that first line, then a line with the SHA-256 of each file in order, `-` for one that isn't there.  A Qwen4 model of two files whose second is named with `-ple` keeps the first file's own, and the table is named beside it.
- **Or join them:** `llama-gguf-split --merge` makes one file, with the n-gram table inside.  The engines find it there without `--ple`, and refuse such a file with one: a table beside the model's own could be another.
- The images without an operating system and the engines for NVIDIA and AMD cards take one file.

`make test-parts` cuts small models into files in many ways and compares them with the whole, and gives the engine damaged and mixed-up sets; `make test-parts-metal` is the same for a Mac's GPU.

What a stock file holds, recorded from `Qwen3-0.6B-Q8_0.gguf` (Qwen/Qwen3-0.6B-GGUF, 639,446,688 bytes): 28 metadata keys (`general.architecture`, `type`, `name`, `finetune`, `basename`, `size_label`, `quantization_version`, `file_type`; the ten `qwen3.*` keys above and `attention.value_length`; `tokenizer.ggml.model`, `pre` = `qwen2`, `tokens` (151,936), `token_type`, `merges` (151,387), `eos_token_id`, `padding_token_id`, `bos_token_id`, `add_bos_token`; `tokenizer.chat_template`, 4100 bytes), 310 tensors: 197 Q8_0, 113 F32; tensor data from byte 5,951,136.

Checked with that file under emulation (`make test-gguf-real-a64`):

- The engine prints the same text and token ids and writes the same logits for the GGUF as for the `.asmbin` that `scripts/gguf_to_asmbin.py` (the Python reference of the conversion) makes from it, in exact mode and in fast mode with `il16sdot`.
- The header and the whole tokenizer section built from the GGUF are byte-identical with those of the project's own export of Qwen3-0.6B, so prompts get the same token ids.
- The weights are not the same numbers as the project's export: the two files were quantized separately (0.8% of the embedding's int8 values differ by one; in the layer matrices a third of the values and half of the block scales differ). The two prompts tried gave the same generated ids and text from both files, with different logits. Byte-identical output between a stock GGUF and an export is not to be expected in general.

### Qwen3.5 files

A Qwen3.5 file (`general.architecture` = `qwen35`) is loaded into the layout of the `.asmbin` v3 ([scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md)); the forward pass is the one an exported Qwen3.5 file runs.

| In the file | In the engine |
|---|---|
| `qwen35.full_attention_interval` n | layer l is full attention when l + 1 is a multiple of n, else Gated DeltaNet |
| `qwen35.ssm.time_step_rank`, `ssm.group_count`, `ssm.state_size`, `ssm.inner_size`, `ssm.conv_kernel` | key heads, value heads, key head dim, value heads x value head dim, conv taps; the shapes the kernels have are checked as for an `.asmbin` |
| `qwen35.rope.dimension_count` | rotary dims per head |
| norm vectors (`attn_norm`, `post_attention_norm`, `attn_q_norm`, `attn_k_norm`, `output_norm`), `ssm_norm`, `ssm_dt.bias` | as they are: the file's norm weights already hold 1 + w |
| `ssm_a` | as it is: the file holds -exp(A_log) |
| `ssm_conv1d.weight`, F32 [channel][tap] | transposed to [tap][channel] |
| `ssm_alpha.weight`, `ssm_beta.weight` (Q8_0 in a Q8_0 file) | float32, scale x value: exact. The engine keeps these two small matrices in float32 |
| `attn_qkv.weight`, `attn_gate.weight` | one matrix, qkv rows then gate rows |
| `attn_q.weight` of a full-attention layer: per head, head_dim rows of q, then head_dim rows of the output gate | the q rows of all heads, attn_k, attn_v, then the gate rows of all heads, as one matrix |
| `ssm_out.weight`, `attn_output.weight`, `ffn_gate` with `ffn_up`, `ffn_down`, `token_embd.weight` | as for Qwen3 |
| token ids of the chat template, sampling limit | the first token with each text; ids from the last entry that is not UNUSED on are never picked (248077 for Qwen3.5-2B) |

Recorded from `Qwen3.5-2B-Q8_0.gguf` (Unsloth's quantization, 2,012,012,800 bytes): 46 metadata keys, 320 tensors (187 Q8_0, 133 F32), no vision tensors; `tokenizer.ggml.pre` = `qwen35`; 248,320 tokens (243 UNUSED entries from 248077 on), 247,587 merges; chat template 7816 bytes (without `enable_thinking` it renders the empty think block, as the engine does without `--think`); tensor data from byte 10,961,920.

Checked with that file:

- `scripts/gguf_to_asmbin.py` makes an `.asmbin` v3 of it: 2,015,746,176 bytes, and every header field (section offsets, token ids, sampling limit, layer type mask) equals the value [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md) lists for the project's export of the Hugging Face checkpoint. On that file the x86 engine (`build/asm-llm-qwen35`, native) passes the six golden checks of `scripts/verify_qwen35_real.sh -S` against the Hugging Face float32 reference: prompt token ids, generated ids ("Hello there!"), top five of the first position, the sixteen forced ids, same output at 1 and 2 threads.
- Under emulation the ARM engine prints the same text and token ids and writes the same logits for the GGUF as for that `.asmbin`: exact mode on six prompts (two of `make test-gguf-real-a64`; the golden prompt; one with `--think`, 24 tokens; one of code; one with `--raw` at one thread), fast mode with `il16sdot` on two. The compared logits files are 7.9 to 24.8 MB each.
- The built-in chat template gives the text the file's template renders (jinja2) for a user turn with `enable_thinking` true, false and absent, on a small model with the file's vocabulary.
- Memory: the peak resident size of the emulator process was 2,000,012 to 2,000,444 kB with the GGUF (the file is 1,964,856 kB) and 1,991,020 to 1,994,044 kB with the `.asmbin`, exact build, 2 threads, context 2048. The GGUF's tokenizer tables are built in memory (the merge table alone is 8 MB) where an `.asmbin`'s merge table is mapped from the file.

Not compared: the project's own export of the Hugging Face checkpoint (not at hand: the weights of the two differ in any case, a stock file's `ssm_alpha` / `ssm_beta` are Q8_0 where the export has float32). On Graviton3 the file goes through the comparison with llama.cpp: perplexity within 0.1% of llama.cpp's ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)). Not run: Qwen3.5 sizes other than 2B and 4B as GGUF, the bare-metal image with this file.

### Files with a guessing layer

Which GGUF files have the model's own guessing layer (MTP block), by their headers on December 30, 2026.  What it does: [USAGE.md](USAGE.md#the-models-own-guessing-layer); Qwen4's on NVIDIA cards: [QWEN4.md](QWEN4.md#drafting).

| Model | In the model's file | In a file of its own (`mtp-*.gguf`) | Not there |
|---|---|---|---|
| Qwen3.8-27B | Unsloth's, but for UD-IQ1 and UD-IQ2; LM Studio's | ggml-org's | |
| Qwen3.6-35B-A3B | Unsloth's `Qwen3.6-35B-A3B-MTP-GGUF`; bartowski's | ggml-org's | Unsloth's `Qwen3.6-35B-A3B-GGUF`, LM Studio's |
| Qwen3.6-27B | Unsloth's `Qwen3.6-27B-MTP-GGUF` | ggml-org's | Unsloth's `Qwen3.6-27B-GGUF` |
| Qwen3.5-35B-A3B | Unsloth's Q8_0 and UD-Q4_K_M | | Unsloth's Q4_K_M |
| Qwen3.5-27B | bartowski's | | Unsloth's |
| Qwen3.5-4B | | ggml-org's | Unsloth's |
| Qwen3.5-9B | | | Unsloth's, LM Studio's |
| Ornith 1.5 9B and 35B-A3B | ornith-ai's | | |
| Qwen4-35B-A3B | Unsloth's | ggml-org's | |
| Gemma 4 E2B, E4B, 12B, 26B-A4B, 31B | | ggml-org's, Unsloth's | |
| Nemotron 3.5 Lightning 30B-A3B | bartowski's | ggml-org's | ggml-org's model file |
| Nemotron 3 Nano 30B-A3B, 4B | | | Unsloth's 30B-A3B, NVIDIA's 4B |

A `qwen35`, `qwen35moe` or `nemotron_h_moe` model takes the layer from a file of its own with [`--mtp`](USAGE.md#the-models-own-guessing-layer), whoever made the model's file: the files of Qwen3.5, 3.6, 3.8 and Nemotron 3.5 in the third column.  So does a `gemma4` model: its files hold a small model (`gemma4-assistant`), and BF16, F16, Q8_0 and Q4_0 ones all run, kept in 8 bits.  Qwen4's file of the third column isn't read yet.

### Tensor types

What the loader does with each matrix type:

| GGUF type | In the engine | Changed? |
|---|---|---|
| Q8_0 | Q8_0 rows | no: the int8 values and fp16 scales are moved |
| Q4_0, Q5_0 | Q8_0 rows; the experts of a `nemotron_h_moe` file on x86-64: Q5_0 rows | no: the codes less 8 or 16 as int8, the blocks' own fp16 scales |
| Q4_K | the engine's Q4_K rows, in Qwen3 and Qwen3.5 files | no: the same 4-bit codes, 6-bit scales and minimums, `d` and `dmin`, in another byte order |
| Q4_K where the engine has no Q4_K form: the embedding of a Qwen3.5 file, or of a file with an untied `output.weight` (Qwen3 8B and up, llama family); `ffn_gate` or `ffn_up` of a Qwen3.5 layer whose partner has another type | Q8_0 rows | yes: as Q5_K. A Qwen3 file whose Q4_K embedding is also its LM head, or with one of the two Q4_K and the other not, is refused |
| Q6_K, Q3_K | Q8_0 rows | yes: requantized in integers |
| MXFP4 (outside gpt-oss's experts), Q2_0, Q1_0 | Q8_0 rows | no: the codes' values as int8, the blocks' own scales as fp16. An MXFP4 scale below the smallest fp16 (2^-24) gives zeros |
| Q5_K, Q4_1, Q5_1, Q2_K, the IQ types, NVFP4 (outside Inkling 2's experts; a file with weight scales of its own, `NAME.scale`, is refused) | Q8_0 rows | yes: decoded to float32, then quantized |
| F32, F16, BF16 | Q8_0 rows | yes: quantized, by the exporter's rule. An F32 matrix gets the bytes `scripts/export_weights.py` writes for the same weights |

With one exception ([compact rows](#compact-rows)) the engine has kernels for Q8_0 and Q4_K only, so a file of another type costs Q8_0's memory and speed whatever its size on disk: 272 bytes per 256 weights, where Q5_K has 176, Q6_K 210, Q3_K 110, Q2_K 84, Q4_0 and IQ4_NL 144, IQ4_XS 136, IQ3_S 110, IQ3_XXS 98, IQ2_S 82, IQ2_XS 74, IQ2_XXS 66, IQ1_M 56, IQ1_S 50, F16 512. A 2-bit file so takes about four times its own size in memory.

#### Compact rows

With `--fast-native` on an x86-64 CPU with AVX-512 VNNI, the engine for Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4 keeps a matrix of Q4_K, Q5_K, Q6_K, IQ4_XS or IQ4_NL in the bits that the file has, and one of Q3_K or IQ3_S in Q6_K's 6.6: the embedding and the LM head too, but not the experts and the shared expert of a mixture. That's what limits writing on a CPU: each token reads every weight once, and Unsloth's Qwen3.8-27B-UD-Q4_K_M, 16.6 GB with 5.3 GB of IQ4_XS and 4.9 GB of Q5_K, became 26 GB of 8-bit rows.

- The layout is in `shared/compact_rows.inc`, one file that both assemblers read: groups of 16 rows in 64-byte lines, 256 weights at a time, the scales in front. `shared/gguf_cr.inc` moves the file's bits there and rounds nothing; `shared/matmul_cr.inc` multiplies, 16 rows with one token, or 16 tokens of a prompt in one pass.
- A matrix whose rows aren't a multiple of 16, or whose width isn't one of 256, stays as it was. `ffn_gate` and `ffn_up` may have two types.
- The weights are the file's own, where exact mode rounds them to 8 bits a second time. The results are the same at every thread count, but not exact mode's and not ARM64's.
- `make test-compact-rows` (`aarch64/tests/compact_rows_test.py`) compares them with exact mode on generated files.

Integer route (Q6_K, Q3_K): a weight is `d * v` with an integer `v` and an fp16 `d` per 256 weights. Q6_K: `v = scale * (q - 32)`, `scale` an int8 per 16 weights, `q` 6 bits. Q3_K: `v = (scale - 32) * q`, `scale` 6 bits per 16 weights, `q` in -4..3. Per 32 weights, with `m` the largest `|v|`: `q8 = sign(v) * floor((2 * |v| * 127 + m) / (2 * m))` and the block's scale is `d * m / 127` computed in float32 and rounded to fp16; a block of zeros stays zeros. Most weights move by a fraction of a step.

Float route (Q5_K, Q4_1, Q5_1, Q2_K, the IQ types, NVFP4, and Q4_K where it is converted): a weight is `(d * sc) * q - (dmin * m)`, each product and the subtraction one float32 operation, as llama.cpp dequantizes; IQ4_NL is `d * k[q]` and IQ4_XS `(d * (sc - 32)) * k[q]`, `k` ggml's 16 values; Q4_1 and Q5_1 are `q * d + m`; NVFP4 is `s * k[q]`, `s` half of the 8-bit scale of 16 weights; IQ3_S is `(d * (2 sc + 1)) * (2 k + 1)` or minus that, `k` from ggml's 512 rows of four; the smaller IQ types are `(d * (2 s + 1) / 8) * v`, `v` from ggml's rows of eight (IQ2: 8, 25 or 43, or minus that; IQ1: 8, 0 or -8, and all eight 1 more or 1 less) or of four (IQ3_XXS: 8, 24, 40, 56, 72, 88, 104 or 124, or minus that), and none of these products is rounded. Then, as for F32, F16 and BF16 weights, per 32 weights: scale = fp16(max |w| / 127), `q8 = round(w * (1 / scale))` to nearest even with the rounded scale, kept in -127..127; a scale that rounds to zero gives zeros. The error is at most half a step of the block.

`ssm_alpha` and `ssm_beta` of a Qwen3.5 file, which the engine keeps in float32, are taken from any of these types as the file's values (not through Q8_0).

`scripts/gguf_to_asmbin.py` is the reference of all of it, and `make test-gguf-quant` compares its decoded weights with the `gguf` Python package's dequantizers: bit for bit for every type.

Q8_0, Q4_K, Q5_K, Q6_K and BF16 were run on real files ([Real files](#real-files)), and Q3_K, IQ4_NL, IQ4_XS and IQ3_S in one of them, `Qwen3.8-27B-UD-Q4_K_M.gguf`. Q2_K, Q4_0, F16 and F32 matrices were run on generated files only (random codes and scales, dim 256): a real Q2_K, Q4_0 or F16 file has not been loaded.

### Q4_K in Qwen3.5 files

The Q4_K matrices of a Qwen3.5 file run as Q4_K, with the kernels the Qwen3 layers use (exact and fast build, every Q4 kernel of the selection): `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv`, `attn_gate`, `ssm_out`, `ffn_gate` with `ffn_up`, `ffn_down`.

The engine computes a layer's q, k, v and gate rows (full attention), or its qkv and gate rows (Gated DeltaNet), as one matrix product. In a GGUF file these rows come from several tensors, which need not have one type:

| Layer | Rows, in order | In a stock Q4_K_M file |
|---|---|---|
| Gated DeltaNet | `attn_qkv`, `attn_gate` | `attn_qkv` is Q5_K (Q8_0 in the engine), `attn_gate` Q4_K: two matrices |
| full attention | q rows of `attn_q`, `attn_k`, `attn_v`, gate rows of `attn_q` | all Q4_K: one matrix; where `attn_v` is Q6_K: q with k, v, and the gate rows, three matrices |

Rows that follow each other with one type in the engine are one matrix; the layer multiplies each matrix into its part of the projection buffer. A row's result does not depend on which matrix it is in, so a file whose rows all have one type gives the bytes it gave as one matrix.

There is no `.asmbin` for such a file: the version 3 layout of Qwen3.5 holds Q8_0 matrices and Q4_0 slots only ([scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md), "Q4 in this layout"), and `scripts/gguf_to_asmbin.py` refuses the file. So Qwen3.5 with Q4_K weights runs as Q4_K from the GGUF file, on both engines, with the same bytes in exact mode ([On the x86-64 engine](#on-the-x86-64-engine)). The check is `scripts/gguf_ref.py`, which runs the Qwen3.5 forward pass in numpy on the weights the loader makes. GGUF's Q4_0 type is not read, in a Qwen3.5 file as in a Qwen3 one: the engine's Q4_0 rows have another block layout and no loader conversion exists.

Recorded from `Qwen3.5-2B-Q4_K_M.gguf` (Unsloth's quantization, 1,280,835,840 bytes): 46 metadata keys, 320 tensors, the chat template of the Q8_0 file. `token_embd` Q6_K; `attn_qkv` and `ssm_out` Q5_K and `attn_gate` Q4_K in the 18 Gated DeltaNet layers; `attn_q`, `attn_k` and `attn_output` Q4_K in the six full-attention layers, `attn_v` Q6_K in layers 3, 7, 11 and 23 and Q4_K in 15 and 19; `ffn_gate` and `ffn_up` Q4_K in all layers; `ffn_down` Q6_K in layers 0, 1, 2, 5, 8, 11, 14, 17, 20 to 23 and Q4_K in the others; `ssm_alpha` and `ssm_beta` Q8_0.

Checked with that file under emulation (fast build, `r2pf512` and `q4r1`, 2 threads):

- "What is the capital of France?" is answered "The capital of France is **Paris**." and the answer goes on about the city (24 tokens asked for). "Say hi in 5 words." gives "Hello there!" and the end token: the three ids of the Hugging Face float32 reference in `scripts/qwen35/golden_2b.json`. "Write a Python function that adds two numbers." starts a fenced `def add_numbers(a: int, b: int) -> int:` with a docstring (32 tokens asked for).
- The exact build gives the fast build's first eight tokens on the first prompt.
- `scripts/gguf_ref.py --act-quant`, 12 token positions ("The capital of France is Paris. The capital of Italy is"): the engine's logits differ from the numpy reference on the loader's weights by at most 0.97% of the spread of a position's logits, the most likely token is the same at all 12, KL 0.0005. The bound used for the Qwen3-1.7B Q4_K_M file is 2%; that file gave 1.4%.
- Memory: the peak resident size of the emulator process is 1,553,088 to 1,553,880 kB over the four runs, against 1,250,816 kB of file and about 2,000,000 kB for the Q8_0 file of the same model. The 24% above the file's size are the tensors that still become Q8_0: the Q6_K embedding (508 million weights, 210 to 272 bytes per 256), the Q5_K `attn_qkv` and `ssm_out` (176 to 272) and the Q6_K `ffn_down` and `attn_v`.

Generated files (`make test-gguf-a64`): four Qwen3.5-shaped files with Q4_K matrices against the same reference, exact build, fast build and fast build with the interleaved kernels; prompts of one to three tokens agree to 1e-5 of the logit spread or better, all five prompts within 5%. One of them, with W_proj split two and three ways, also runs on the bare-metal image with the Linux binary's bytes.

On Graviton3, against llama.cpp on the same file: perplexity within 0.1% ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)). Not done: its speed on hardware, the bare-metal image with it, kernels for the Q5_K and Q6_K tensors that keep the memory above the file's size.

### Q4_K_M files

Types per layer: the engine runs q, k and v as one matrix and gate and up as one. In a file where attn_v has another type than attn_q and attn_k in some layer, that layer's v projection is a matrix of its own with its own kernel. This is decided by the type in the engine, not in the file: tensors that all become Q8_0 (Q5_K with Q6_K, as in a Q5_K_M file) are one matrix. attn_q and attn_k of a layer must have one type in the engine (both Q4_K, or neither), and so must ffn_gate and ffn_up; a Q4_K embedding is refused unless the file has its own `output.weight` (Qwen's Q4_K_M files of Qwen3-14B and 32B: the embedding becomes Q8_0 rows). Each with one line.

Such a file has no `.asmbin` form for the ARM64 engine, so `scripts/gguf_to_asmbin.py` refuses it, and the check is `scripts/gguf_ref.py`: a numpy forward pass on the weights the loader makes, compared with the engine's logits. The x86 engine runs such a file with Q4_K rows in the layers where a group is all Q4_K, and Q8_0 where it is not ([On the x86-64 engine](#on-the-x86-64-engine)).

Memory: Q6_K tensors grow from 210 to 272 bytes per 256 weights when they become Q8_0.

Recorded from `Qwen3-1.7B-Q4_K_M.gguf` (Unsloth's quantization, 1,107,409,472 bytes): 32 metadata keys, 310 tensors. `token_embd.weight` Q6_K; attn_q, attn_k, attn_output, ffn_gate, ffn_up Q4_K in all 28 layers; attn_v and ffn_down Q6_K in layers 0, 1, 2, 5, 8, 11, 14, 17, 20, 23 to 27 and Q4_K in the others; norm vectors F32. Its chat template (4761 bytes) differs from Qwen's (4100 bytes) in two places, neither in what the engine's built-in template renders: the search for the last user message before tool responses is written as a forward loop with slice comparisons in place of a reversed loop with `in`, and the reasoning text is split with the `first` / `last` filters in place of `[0]` / `[-1]`.

Checked with that file under emulation (fast build, `r2pf512` and `q4r1`, 2 threads):

- "What is the capital of France?" is answered "The capital of France is **Paris**." (9 tokens, then the end token).
- `scripts/gguf_ref.py`, 12 token positions: the engine's logits differ from the numpy reference on the loader's weights by at most 1.3% of the spread of a position's logits, the most likely token is the same at all 12, KL 0.0009.
- The same reference on the file's own Q6_K values against the requantized ones: at most 1.9% of the spread, same most likely token at all 12, KL 0.0004. That is what the Q6_K to Q8_0 step costs on this sample.

On Graviton3 its perplexity is within 0.4% of llama.cpp's on the same file ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)).

On hardware (c7g.xlarge, bare-metal image, [BAREMETAL.md](BAREMETAL.md#models-on-the-image)): the stock `Qwen3-0.6B-Q8_0.gguf` and `Qwen3-1.7B-Q4_K_M.gguf` each boot as the image's model file, and the served completion equals the Linux binary's answer on the same file; 103.8 and 40.6 tokens/s; the Q4_K_M file is 1197 MiB in memory against 1056 MiB on disk, because its Q6_K tensors become 8-bit.

Not done: real Q3_K, Q2_K and F16 files (see [tensor types](#tensor-types)), kernels for 5-, 6-, 3- or 2-bit weights, the legacy and IQ formats, the image with GGUF on other instance types, the native suites with GGUF files, GGUF versions 1 and 2, big-endian files. `tokenizer.ggml.pre` is not read: the pre-tokenizer's expression follows `general.architecture` ([Tokenizer](#tokenizer)).

### Real files

Stock files of the types the loader converts or mixes, each loaded as published (Unsloth's quantizations; under emulation, fast build with `r2pf512` and `q4r1`, 2 threads). Every file answers three prompts ("What is the capital of France?", "Say hi in 5 words.", "Write a Python function that adds two numbers.") with the expected kind of text, the exact build gives the fast build's first eight tokens on the first prompt, and `scripts/gguf_ref.py --act-quant` compares the engine's logits at 12 positions with the numpy forward pass on the weights the loader makes. The bound is the one used for the Qwen3-1.7B Q4_K_M file: 2% of the spread of a position's logits, and the same most likely token wherever the reference's lead is clear.

| File | Bytes | Tensor types in the file | Peak resident size of the emulator, kB | Largest logit difference; same top token; KL |
|---|---:|---|---:|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | 396,705,472 | embedding Q6_K; `attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up` Q4_K; `attn_v` and `ffn_down` Q6_K in layers 0, 1, 2, 5, 8, 11, 14, 17, 20, 23 to 27, Q4_K in the others | 461,128 to 466,524 | 1.7%; 12 of 12; 0.0009 |
| `Qwen3-0.6B-Q4_K_S.gguf` | 383,270,592 | embedding Q6_K; Q4_K, but `attn_v` Q5_K in layers 0 to 3 and `ffn_down` Q5_K in layers 0 to 2 | 439,028 to 444,716 | 1.8%; 12 of 12; 0.0011 |
| `Qwen3-0.6B-Q5_K_M.gguf` | 444,415,680 | embedding Q6_K; Q5_K, but `attn_v` and `ffn_down` Q6_K in the fourteen layers of the Q4_K_M file | 647,312 to 652,940 | 1.7%; 12 of 12; 0.0012 |
| `Qwen3-0.6B-Q6_K.gguf` | 495,107,776 | every matrix Q6_K | 647,372 to 652,844 | 1.6%; 12 of 12; 0.0013 |
| `Qwen3-0.6B-BF16.gguf` | 1,198,182,848 | every matrix BF16 | 647,508 to 652,900 | 1.9%; 12 of 12; 0.0009 |
| `Qwen3.5-2B-Q4_K_M.gguf` | 1,280,835,840 | [above](#q4_k-in-qwen35-files) | 1,553,088 to 1,553,880 | 0.97%; 12 of 12; 0.0005 |

- Memory: a file whose matrices all become Q8_0 (Q5_K_M, Q6_K, BF16) takes what the Q8_0 file of the model takes (639,446,688 bytes on disk), whatever its own size: more than the file for Q5_K_M and Q6_K, about half of it for BF16. The Q4_K_M and Q4_K_S files take 19% and 17% more than their size, for the Q6_K and Q5_K tensors among the Q4_K ones; the figures include the emulator itself, the tokenizer tables and the KV cache of a short prompt.
- All five Qwen3-0.6B files carry a chat template of their own (4905 bytes). It is the template of Unsloth's Qwen3-1.7B file with two changes: an assistant message may come without content (a tool call), where the older text fails; and an assistant turn's reasoning text that is only white space is left out where the older text printed an empty think block, which matters only for an assistant message that follows the last user message and is not itself the last. Rendered with jinja2, the three known Qwen3 templates give the same text in 78 renderings (13 conversations of user, system and assistant turns, with and without the generation prompt, thinking on, off and unset); the engine and the server render neither tool calls nor earlier reasoning text.
- The fourth known Qwen3 template is the one in ggml-org's Qwen3-0.6B-GGUF files (4168 bytes), from the pull request that added the ARMv8.0 build. It is Qwen's with message content that is not a string read as empty, and with the tool responses before the last user message found by `startswith` / `endswith` in a reversed loop. The text was taken from the `chat_template` field the Hugging Face API reports for the repository (its length and FNV-1a hash are the ones the pull request gave); the files themselves were not loaded here. Rendered with jinja2 it gives the text of the other three in the same 78 renderings.
- On Graviton3, against llama.cpp on the same files: perplexity within 0.5% for each ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)).
- The differences from the reference are at the level this model shows without any conversion: the stock `Qwen3-0.6B-Q8_0.gguf`, whose values are moved as they are, differs by 2.0% at the worst of the same 12 positions (same most likely token at 11, and at all 10 with a clear lead; KL 0.0016). So the bound is nearly reached on a 0.6B model whatever the file's types; it measures the engine's arithmetic against numpy's (rounding of matmul inputs that falls the other way, summation order), not the loader.
- What the conversion to Q8_0 moves, on the same 12 positions (`--also-file`: the reference on the Q8_0 rows against the reference on the file's own values, matmul inputs rounded alike): Q5_K_M 9.1% of the spread, same most likely token at 12, KL 0.019; Q6_K 7.0%, 11 of 12, KL 0.004; BF16 8.8%, 11 of 12, KL 0.006. A small sample of one model: it says that the conversion is not free on Qwen3-0.6B (for the Qwen3-1.7B Q4_K_M file's Q6_K tensors the same measure gave 1.9% and KL 0.0004, with matmul inputs not rounded), not how the types rank.

### On the x86-64 engine

`-m model.gguf` works on the x86 engine as on the ARM64 engine: the default build takes Qwen3 files (and Llama 3.x and Qwen2 files, [below](#llama-3x-and-qwen25-on-the-x86-64-engine)), the Qwen3.5 build (`make inference MODEL_ARCH=qwen35`) Qwen3.5 files, and each refuses a file for the other build with the line it gives for the `.asmbin` of it. `shared/gguf.asm` builds, in memory, the `.asmbin` of the model that `scripts/gguf_to_asmbin.py --widen` writes for the file, byte for byte, and the engine runs that image as it runs a mapped `.asmbin`: the same checks, the same kernels, the same output as for the `.asmbin`. A Qwen3.5 file with Q4_K matrices has no `.asmbin`: its image holds those matrices as Q4_K rows, and the loader notes each matrix's type, and W_proj's pieces, in a table of its own beside the image.

The keys, the tensor names, the known chat templates, the tokenizer tables, the conversions of each type and every error line are those of the ARM64 loader. Both forward passes run q|k|v and gate|up as one matmul each, so a group (q|k|v, o, gate|up, down) has one weight type in a layer, and both loaders decide it the same way:

| File | Both engines |
|---|---|
| Q8_0, or one type in all matrices, or Q4_K in all matrices of a group | the file's weights |
| a group that is Q4_K in some layers only, or `attn_v` of another type than `attn_q` and `attn_k` (Q4_K_M, Q4_K_S) | Q4_K in the layers where all the group's tensors are Q4_K; in the others that group is Q8_0, its Q4_K tensors through float32 as Q5_K does ([tensor types](#tensor-types)). In the `.asmbin` of it (`gguf_to_asmbin.py --widen`) the group keeps a Q8_0-sized slot in every layer, and a word at the end of each layer says which groups are Q4_K there (header flag 128); both engines read that file |

| File | ARM64 engine | x86-64 engine |
|---|---|---|
| Qwen3.5 with Q4_K matrices | Q4_K where the file has Q4_K, W_proj rows of one type as one matrix (pieces) | the same |

The files the two engines accept and refuse are the same: `attn_q` with `attn_k` and `ffn_gate` with `ffn_up` must agree in each layer, a Q4_K embedding is refused unless the file has its own `output.weight` (then both engines make it Q8_0: Mistral's Q4_K_M file, Qwen's Qwen3-14B and 32B Q4_K_M files). In exact mode the two engines give the same bytes for every Qwen3, Qwen3.5, Llama and Qwen2 file, GGUF or `.asmbin`.

Load: the file is read tensor by tensor, each converted into the image, which is built in anonymous memory; at most 16 MiB of the file are mapped at a time, so the peak resident size is about the image's, the size of the `.asmbin`, not the image's and the file's. The tokenizer tables are built with 8 MB of hash table and a pointer per token, given back after the load. The decoders are scalar code but for the Q8_0 quantizer (SSE2); measured on a shared 2-vCPU x86-64 host, one run each of `-p Hi -n 1 -t 1` (load and one short prompt), user + system CPU seconds and peak resident size:

| File | CPU s | Peak RSS, kB |
|---|---:|---:|
| `qwen3-0.6b-q8_0.asmbin` (export, mapped) | 0.3 | 632,600 |
| `Qwen3-0.6B-Q8_0.gguf` | 1.5 | 648,764 |
| `Qwen3-0.6B-Q4_K_M.gguf` | 3.8 | 533,368 |
| `Qwen3-0.6B-Q4_K_S.gguf` | 3.5 | 532,612 |
| `Qwen3-0.6B-Q5_K_M.gguf` | 4.7 | 648,056 |
| `Qwen3-0.6B-Q6_K.gguf` | 6.2 | 648,060 |
| `Qwen3-0.6B-BF16.gguf` | 2.2 | 645,120 |
| `Qwen3.5-2B-Q8_0.gguf` (Qwen3.5 build) | 4.3 | 1,994,148 |
| `Qwen3.5-2B-Q4_K_M.gguf` (Qwen3.5 build, when its Q4_K matrices became Q8_0) | 16.2 | 2,003,672 |

The Q4_K_M and Q4_K_S files take 526,028,992 bytes in memory on x86 (attn_q, attn_k, attn_output, ffn_gate, ffn_up Q4_K; attn_v and ffn_down Q8_0 in every layer), Qwen3.5-2B-Q4_K_M took 2,015,746,176 bytes, as its Q8_0 file, while its Q4_K matrices became Q8_0. With them as Q4_K the peak resident size of `-p Hi -n 1 -t 1` is 1,557,384 kB on a c7i.4xlarge (7.3 s wall), against 1,563,600 kB for the ARM64 engine on a c7g.4xlarge.

Checked (`make test-gguf-x86`, `make test-gguf-real-x86`, x86-64 host, 2 vCPUs):

- The generated files of `make test-gguf-a64`: the five plain ones at 1 and 3 threads with three prompts, the eight converted at load, the two Qwen3 files whose types change by layer with one prompt, the three other known templates: the same stdout, stderr and logits of every prompt position (`--dump-all-logits`) as for the `.asmbin` that `gguf_to_asmbin.py --widen` makes. The four Qwen3.5 files with Q4_K matrices: `scripts/gguf_ref.py` as on ARM64 (five prompts, all within 5% of the spread, three within 1e-5), and with `GGUF_A64=1` the stdout and logits of every position of the ARM64 exact build, byte for byte, two prompts at 1 and 3 threads. The 24 bad files are refused with the ARM64 engine's line and exit status 2, and a file for the other build as its `.asmbin` is. With `GGUF_IMAGE=1` (gdb) the image in memory is also compared with that `.asmbin`, byte for byte.
- Real files, the image byte for byte and the output (two prompts, 2 threads, logits of every position): `Qwen3-0.6B-Q8_0`, `Q4_K_M`, `Q4_K_S`, `Q5_K_M`, `Q6_K`, `BF16` (the files of [Real files](#real-files)) on the default build, `Qwen3.5-2B-Q8_0` on the Qwen3.5 build. `Qwen3.5-2B-Q4_K_M` (no `.asmbin`) on the Qwen3.5 build: `scripts/gguf_ref.py` within 2% of the spread, and on a c7i.4xlarge the logits of every position of a 300-word prompt and 16 generated tokens at 1, 8 and 16 threads equal, byte for byte, the ARM64 exact build's on a c7g.4xlarge; "What is the capital of France?" is answered "The capital of France is **Paris**.". With `Qwen3-0.6B-Q8_0.gguf` the header and tokenizer section built from the file equal those of the project's export (`GGUF_ASMBIN`), and both prompts give the export's prompt ids, generated ids and text (other logits: the weights were quantized separately).

Not done: the x86 bare-metal kernel (`02-baremetal-os`) does not read GGUF; per-layer weight types in the x86 forward pass (which would give Q4_K_M files the ARM64 engine's weights); the native ARM64 engine against the x86 engine on a Q4_K_M file.

## Llama 3.x and Qwen2.5 (GGUF)

GGUF files only (there is no `.asmbin` form), on the ARM64 engine and the x86 engine's default build. Same tensor types as a Qwen3 GGUF file; how the engines read them: [aarch64/DESIGN.md](../aarch64/DESIGN.md#llama-3x-and-qwen2-aarch64archs), [on the x86-64 engine](#llama-3x-and-qwen25-on-the-x86-64-engine).

| | Llama 3.x (`general.architecture` = `llama`) | Qwen2 / Qwen2.5 (`qwen2`) |
|---|---|---|
| Attention | no QK-norm; GQA; RoPE on adjacent pairs (llama.cpp's row order), inverse frequencies divided by `rope_freqs.weight` when the file has it (Llama 3.1+ frequency scaling) | no QK-norm; q, k, v biases; RoPE as Qwen3 |
| LM head | tied, or `output.weight` | tied, or `output.weight` (Qwen2.5-0.5B's GGUF stores one, a copy of the embedding) |
| Pre-tokenizer (`tokenizer.ggml.pre`) | `llama-bpe`: Qwen3's expression with numbers in runs of up to three, and `ignore_merges` | `qwen2` (Qwen2.5, Qwen2.5-Coder) or `deepseek-r1-qwen` (DeepSeek-R1-Distill-Qwen): Qwen3's expression |
| Chat template | Llama 3.1+ (system header with "Cutting Knowledge Date" and the template's default date, July 26, 2024), Llama 3.0 | Qwen2.5's ChatML with its default system message; ChatML without one; DeepSeek-R1, with or without `<think>\n` after the assistant tag |
| End of turn | `<\|eot_id\|>`, `<\|end_of_text\|>` | `<\|im_end\|>`, `<\|endoftext\|>`; DeepSeek-R1: `<｜end▁of▁sentence｜>` |

The template is recognized by the tokens the file's `tokenizer.chat_template` writes, not by its hash, and the special tokens are found by their text in the vocabulary; a file whose template is none of these, or whose pre-tokenizer is another, is refused with one line. Refused too: `rope.scaling.type` other than `none`. The CLI (`-p`, `--chat`), worker mode with chat segments and the Go server serve them; the server learns the template from the worker's READY frame and writes it itself ([server/README.md](../server/README.md#prompt-construction)).

Checked under emulation (`qemu-aarch64 -cpu max`, x86-64 host) against `scripts/arch_ref.py`, a numpy reference written apart from the engine (its own tokenizer from the file's vocabulary and merges, the file's own template rendered with jinja2, a float64 forward pass from the dequantized tensors in the Hugging Face layout with the llama3 RoPE rule computed from its parameters; for the Llama file that rule and `rope_freqs.weight` agree to 9e-11), matmul inputs rounded to Q8_0 as the engine's kernels do (`--act-quant`):

| File | Prompt | Prompt ids | Logits at the last position (exact build) | Greedy answer |
|---|---|---|---|---|
| `Llama-3.2-1B-Instruct-Q8_0.gguf` (1,321,082,528 B) | chat, "What is the capital of France?" (42 tokens) | same as the reference's | largest difference 1.0% of the spread, top 5 the same, KL 2.1e-5 | "The capital of France is Paris." (stops at `<\|eot_id\|>`) |
| same | raw ids `<\|begin_of_text\|>The capital of France is` | given | 1.0% of the spread, top 5 the same, KL 4.5e-4 | " Paris" |
| `qwen2.5-0.5b-instruct-q8_0.gguf` (675,710,816 B) | chat, same question (36 tokens) | same as the reference's | 1.5% of the spread, top 5 the same, KL 2.7e-4 | "The capital of France is Paris." (stops at `<\|im_end\|>`) |

`aarch64/tests/arch_test.py` (what `make test-arch-a64` runs; here with `-t 2 --gen-n 24`): the Llama file with the exact build and all six raw texts of the test (numbers, punctuation, whitespace runs, contractions, Latin with diacritics, Cyrillic, Chinese, code): every prompt id the reference's, chat ids, logits and answer as in the table. The Qwen2.5 file with `--quick` (two raw texts) on the exact and the fast build: all pass; fast build KL 1.1e-3, largest difference 1.3% of the spread, same top token.

The tokenizer on its own, without the engine: with Llama 3's merges alone, 588 of its 126,648 NORMAL tokens that are one pre-tokenizer piece cannot be reached (Vietnamese, Turkish, Cyrillic word pieces), which is why `ignore_merges` matters; on the 345 distinct pieces of `scripts/eval_texts` it changes nothing.

Real Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct Q8_0 files (bartowski's) ran on Graviton4 and Sapphire Rapids against llama.cpp b12855's perplexity: Qwen2.5-7B within 0.3%, mean KL 0.0013; Llama-3.1-8B about 1% lower than llama.cpp, mean KL 0.011, the cause not found ([VERIFICATION.md](VERIFICATION.md#qwen3-8b-to-32b-llama-31-8b-qwen25-7b-real-files)); speed in [BENCHMARKS.md](BENCHMARKS.md#graviton4-and-sapphire-rapids-qwen3-8b-to-32b-llama-31-8b-qwen25-7b). Not run: Llama 3.0 / 3.2-3B / 3.3 files, Qwen2.5-14B and files with K-type tensors. The Qwen2.5-Coder and DeepSeek-R1-Distill-Qwen files (their tokenizer and template rules come from llama.cpp's source and the published templates) ran on hardware: [on the x86-64 engine](#llama-3x-and-qwen25-on-the-x86-64-engine).

### Llama 3.x and Qwen2.5 on the x86-64 engine

The default build reads these files with the ARM64 loader's keys, checks, templates, pre-tokenizers and error lines (`shared/gguf.asm`, `shared/arch.asm`); the Qwen3.5 build refuses them with one line (`error: this is a Llama 3 or Qwen2 GGUF file; use the default build (make inference)`).

- Image: `gguf.asm` builds the Qwen3 `.asmbin` of the model, with zeros where the QK-norm vectors go and the end-of-turn ids of the file's template in the header. Past the end of that image come what the format has no place for: the q, k, v biases (F32, per layer in the order of the fused projection's output), `rope_freqs.weight`, `output.weight` as Q8_0 rows (an untied LM head; Q4_K refused, other types converted as any matrix is), and for `llama-bpe` the whole-token hash of `ignore_merges` (2 MB). Their addresses and the attention flags go to `arch.asm` once the image is built. `model_init` clears that state before every load, so an `.asmbin` and a Qwen3 or Qwen3.5 file run none of this code.
- Forward pass: where Qwen3 does QK-norm and RoPE, in the one-token step and in the pool job of batched passes over (row, KV head) (and so in worker slots), a file of these families calls `arch_qk_group` for the heads of a KV head (`arch_qk` loops over them): the biases of its query heads and of its k and v heads, then RoPE on those q and k heads, on adjacent pairs for llama (`rope_pairs`), on NeoX halves for qwen2. `arch_rope_freqs` divides the inverse frequencies by `rope_freqs`. The LM head is `output.weight` when the file has one.
- Tokenizer and template: as on ARM64 (`g_tok_num3` in `pretok.asm`, `tok_whole` and `tok_tpl_chat` in `tokenizer.asm`); `--chat` closes an assistant turn with the template's end sequence, and a worker chat segment starts a conversation on `WF_RESET`, at position 0, or in a slot.
- A projection group that is Q4_K in every layer runs as Q4_K, as in a Qwen3 file (no such file run).

Checked natively, default build, against `scripts/arch_ref.py` as above. On a 2-vCPU x86-64 host, `make test-arch-x86 ARCH_TEST_FLAGS="-t 2"`:

| File | Raw-text ids (six texts) | Chat prompt ids | Logits at the last position | Greedy answer |
|---|---|---|---|---|
| `Llama-3.2-1B-Instruct-Q8_0.gguf` | the reference's | the template's (42) | same top token, KL 2.1e-5, largest difference 1.0% of the spread | "The capital of France is Paris.", stops at `<\|eot_id\|>` after 7 tokens |
| `qwen2.5-0.5b-instruct-q8_0.gguf` | the reference's | the template's (36) | same top token, KL 2.7e-4, largest difference 1.5% of the spread | "The capital of France is Paris.", stops at `<\|im_end\|>` after 7 tokens |

On c7a.4xlarge (EPYC Genoa) and c7i.4xlarge (Sapphire Rapids), 16 vCPUs, `make test-arch-x86 ARCH_TEST_FLAGS="--gen-n 400"` passes on four files: Llama-3.2-1B-Instruct (KL 2.1e-5, "Paris" after 7 tokens), Qwen2.5-0.5B-Instruct (KL 2.7e-4), Qwen2.5-Coder-1.5B-Instruct (KL 7.4e-6) and DeepSeek-R1-Distill-Qwen-1.5B (KL 9.0e-4; it thinks for all 400 tokens). Decode of the R1 distill on the c7a at 16 threads: about 41.8 tok/s.

On the Llama and Qwen2.5 files the x86 engine and the exact ARM64 build (under `qemu-aarch64`) give the same bytes: the logits of the chat prompt, its ids, an 8-token answer, and the worker's READY frame.

Worker mode on both files: a chat segment gives the CLI's prompt ids and answer, three turns without a reset give the `--chat` REPL's answers and positions, and requests on `--slots 2` give the CLI's answer. READY carries the template block of the ARM64 engine (the kind, then up to six special-token ids), so the Go server serves these files with the x86 engine too: `make test-server-arch-x86` passes on the Llama and Qwen2.5 files.

## Mistral v0.3 (GGUF)

`Mistral-7B-Instruct-v0.3` is a `llama` file (32 layers, dim 4096, 32 heads, 8 KV heads, head dim 128, FFN 14336, RoPE base 1e6, no `rope_freqs`, untied `output.weight`) with a SentencePiece tokenizer: `tokenizer.ggml.model` = `llama`, 32,768 tokens with scores and types, 771 control tokens (`<s>`, `</s>`, `[INST]`, `[/INST]`, `[TOOL_CALLS]`, ...), 256 byte tokens `<0xNN>`, `add_bos_token` true. Both engines (on x86 the default build, [below](#mistral-v03-on-the-x86-64-engine)). How the ARM64 engine reads it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#sentencepiece-and-mistral-v03).

| | |
|---|---|
| Tokenizer | llama.cpp's SPM: special tokens split off, a space (U+2581) in front of each piece of text and in place of every space, the highest-scored pair of neighbours joined first (equal scores: the leftmost), bytes of what is no token as `<0xNN>`; `--raw` starts with BOS |
| Chat template | `<s>[INST] text [/INST]`, the answer, `</s>`; `[INST]` `" text "` `[/INST]` tokenize as llama.cpp does: `[INST]`, `▁▁text▁`, `[/INST]` |
| End of turn | `</s>` |
| Output | U+2581 as a space, a byte token as its byte; the leading space of a chat reply dropped (CLI and server) |

Limits that apply to the 7B Q8_0 file (7.7 GB): every row length is within the 32,768 of `MODEL_MAX_K` (FFN 14,336); 32 layers of at most 255; the vocabulary fits the SentencePiece tables (up to 2^18 tokens). The context goes up to the file's 32,768 with `-c` (default 2048); the KV cache, K and V together, is `2 * 32 * max_seq * 1024 * 4` bytes: 512 MiB at 2,048, 1 GiB at 4,096, 8 GiB at 32,768 (half that with `--kv f16`, the default with `--fast` and `--fast-prompt`). Resident memory is about the file size plus the KV cache. A prompt holds at most 8,192 tokens; one tokenizer call reads at most 32 KiB of text.

Checked under emulation (`make test-spm-a64`, `aarch64/tests/spm_test.py`), exact and fast build, on small llama files (dim 64) with a made-up SentencePiece vocabulary and with the real file's vocabulary, scores, token types, template and BOS settings (from the first 25 MB of `Mistral-7B-Instruct-v0.3-Q8_0.gguf`), against `scripts/arch_ref.py`'s own SentencePiece tokenizer (a heap as llama.cpp's, written apart from the engine): raw prompt ids for 12 hand-written texts (empty, leading / trailing / repeated spaces, newlines, tabs and CRLF, digits, CJK, emoji that need byte tokens, control-token texts, Cyrillic and accents), 24 random texts and a 6,000-byte one; chat prompt ids against the file's template rendered with jinja2; the READY frame (kind 7, `<s>` `[INST]` `[/INST]` `</s>`); logits against the numpy forward pass (KL 1.4e-4 with the real vocabulary); the bytes of a fixed answer (words, two spaces, a newline byte, CJK, the four byte tokens of an emoji, a control token, then `</s>`); five refusals. All pass.

On the real file (`bartowski/Mistral-7B-Instruct-v0.3-GGUF`, Q8_0), Graviton4:

- `make test-arch-a64` (r8g.4xlarge, 16 threads): prompt ids and chat ids match `scripts/arch_ref.py`; logits have the same top token, KL 6.5e-6; the greedy answer is "The capital of France is Paris." and stops at the end-of-turn token.
- Prompt ids match llama.cpp b12855's `llama-tokenize` on 29 raw texts (spaces, tabs, CRLF, CJK, emoji with byte fallback, control-token text) and 6 chat renders. The empty text gives BOS alone here; `llama-tokenize` prints nothing for it.
- `test-server-arch-a64`: the server, one slot and two slots with streaming, gives the same answer as the CLI.
- Speed (c8g.4xlarge, median of 3):

| threads |  | TIE, tok/s |
|---:|---|---:|
| 8 | prompt, 596 / 512 tokens | 88.9 |
| 8 | prompt, 2324 / 2048 tokens | 68.7 |
| 16 | prompt, 596 / 512 tokens | 155.3 |
| 16 | prompt, 2324 / 2048 tokens | 121.4 |
| 8 | decode, empty context | 21.2 |
| 8 | decode, 512 context | 19.5 |
| 8 | decode, 2048 context | 16.7 |
| 16 | decode, empty context | 33.7 |
| 16 | decode, 512 context | 31.2 |
| 16 | decode, 2048 context | 27.3 |

Resident memory 7.5 GB for the model. Not run on Graviton2/3/5.

The Q4_K_M file of the same revision (4,372,812,000 bytes) holds `attn_q`, `attn_k`, `attn_output`, `ffn_gate`, `ffn_up` and `token_embd` as Q4_K in every layer, `attn_v` and `ffn_down` as Q6_K in 16 of the 32 layers and Q4_K in the others, and `output.weight` as Q6_K. The Q4_K matrices run as Q4_K; the Q6_K ones become Q8_0, and so does the Q4_K embedding (no Q4_K embedding kernel; with an untied `output.weight` the embedding is only looked up). Resident memory 4.8 GB for the model. On Graviton4:

- `make test-arch-a64` (r8g.4xlarge, 16 threads), against `scripts/arch_ref.py` on the weights the loader makes: prompt and chat ids match; logits have the same top token, KL 2.4e-6 (exact build) and 5.3e-6 (fast build); the greedy answer is "The capital of France is Paris." and stops at the end-of-turn token.
- Prompt ids match llama.cpp b12855's `llama-tokenize` on the same 29 raw texts and 6 chat renders (the empty text as above).
- `test-server-arch-a64`: passes on this file.
- Perplexity against llama.cpp b12855 on the same files (`scripts/quality/`, wikitext-2 test, 8,192 tokens in chunks of 512, c8g.4xlarge): Q4_K_M 7.6229 against 7.6490 (0.9966), top token the same as llama.cpp's at 97.9% of positions, mean KL 0.0015; Q8_0 7.5906 against 7.5912 (0.9999), 99.2%, 0.0003.
- Speed (c8g.4xlarge, median of 3):

| threads |  | TIE, tok/s |
|---:|---|---:|
| 8 | prompt, 596 / 512 tokens | 27.6 |
| 8 | prompt, 2324 / 2048 tokens | 25.1 |
| 16 | prompt, 596 / 512 tokens | 45.0 |
| 16 | prompt, 2324 / 2048 tokens | 40.4 |
| 8 | decode, empty context | 29.0 |
| 8 | decode, 512 context | 25.6 |
| 8 | decode, 2048 context | 21.6 |
| 16 | decode, empty context | 46.0 |
| 16 | decode, 512 context | 41.2 |
| 16 | decode, 2048 context | 35.3 |

### Mistral v0.3 on the x86-64 engine

The x86 default build reads both files the same way: `shared/gguf.asm` (`gg_spm_post`) builds the SentencePiece tables from the file's tokens, scores and types, `shared/tokenizer.asm` (`tok_spm`) splits text with the same heap order, and the chat template is kind 7, as above. In the Q4_K_M file the Q6_K tensors become Q8_0, and on x86 so does every other tensor of a projection group that holds one ([tensor types](#on-the-x86-64-engine)); the Q4_K embedding becomes Q8_0 too.

On c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids, 8 cores, 16 vCPU) and c7a.4xlarge (EPYC 9R14, Zen 4, 16 vCPU), both files, fork main 1b70913 with this change:

- `make test-spm-x86 SPM_VOCAB=<the Q8_0 file>`: pass.
- `make test-arch-x86` (16 threads): prompt and chat ids match `scripts/arch_ref.py`; logits have the same top token, KL 7.4e-6 (Q8_0) and 9.5e-6 (Q4_K_M) on both machines; the greedy answer is "The capital of France is Paris." and stops at the end-of-turn token. On the c7i, `--fast-prompt` gives the same answer.
- Prompt ids match llama.cpp b12855's `llama-tokenize` on 30 raw texts and 6 chat renders.
- `test-server-arch-x86`: the server, one slot and two slots with streaming, gives the same answer as the CLI.
- Resident memory 7.7 GB (Q8_0) and 4.9 GB (Q4_K_M; 5.6 GB before [Q4_K rows per layer](BENCHMARKS.md#x86-q4_k_m-files-q4_k-rows-per-layer)) for the model.

Speed against llama.cpp b12855: [BENCHMARKS.md](BENCHMARKS.md#x86-mistral-v03). Q8_0: decode 0.94 to 1.10 of llama.cpp's speed; prompts 0.93 to 0.95 on the c7a and 0.39 to 0.43 on the c7i, where llama.cpp reads prompts with AMX (0.92 to 1.13 with `--fast-prompt`). Q4_K_M: decode 1.24 to 1.25 on the c7i and 0.92 to 0.93 on the c7a ([Q4_K rows per layer](BENCHMARKS.md#x86-q4_k_m-files-q4_k-rows-per-layer); 1.03 to 1.15 and 0.76 to 0.84 before); prompts at 16 threads 0.72 to 0.74 on the c7a and 0.40 to 0.44 on the c7i (0.64 to 0.67 with `--fast-prompt`).

Not run on x86: other CPUs, contexts past 2,400 tokens.

## SmolLM2 and Granite 3.x (GGUF)

Both engines, GGUF only; how the ARM64 engine reads them: [aarch64/DESIGN.md](../aarch64/DESIGN.md#smollm2-and-granite-3x). The x86 engine reads them the same way (`shared/gguf.asm`, `shared/arch.asm`, `shared/pretok.asm`); `make test-arch-tok-x86` checks it against the same reference with the real vocabularies and synthetic weights (233 checks). It has also run the real weight files on c7i and c7a ([below](#x86-on-the-real-files)).

| | SmolLM2 (`llama`) | Granite 3.x (`granite`) |
|---|---|---|
| Attention | as Llama 3.x; as many KV heads as heads; RoPE base 130000 | as Llama 3.x, scores times `granite.attention.scale` instead of 1 / sqrt(head dim) |
| Scales | none | the embedding times `granite.embedding_scale`, each attention and MLP output times `granite.residual_scale` before it is added, logits divided by `granite.logit_scale`; all four keys required |
| LM head | tied | tied |
| Pre-tokenizer | `smollm`: every digit alone, then GPT-2's expression | `refact`: the same |
| Chat template | ChatML with SmolLM's default system message | Granite 3.1: its default system message (no tools, no documents), a space after each `<\|end_of_text\|>`; Granite 3.0: no default system message, a newline there |
| End of turn | `<\|im_end\|>`, `<\|endoftext\|>` | `<\|end_of_text\|>` |

A byte value the vocabulary has no token for (SmolLM2: 21 of them, Granite: 14, mostly bytes UTF-8 never uses) is dropped, as llama.cpp drops it.

Checked under emulation, without the real weights (the sandbox had the first 25 MB of `SmolLM2-1.7B-Instruct-Q8_0.gguf` and `granite-3.1-2b-instruct-Q8_0.gguf`: every key, the vocabulary, the merges, the tensor table). `make test-arch-tok-a64` builds a small random model with each file's vocabulary, merges, template and (Granite) scales and runs `arch_test.py --synth` on it, exact and fast build: the raw-text ids of 109 texts (the six of `test-arch-a64`, ten for the digit split and missing bytes, the 93 hand-written cases of `pretok_test.py`) equal `scripts/arch_ref.py`'s, which equal Hugging Face `tokenizers`' (Digits, ByteLevel, BPE on the same vocabulary); the chat prompt equals the file's own template rendered with jinja2; READY carries kind 8 / 9 and the right ids; logits within 0.8% of the reference's spread (Granite: 0.1%); two slots give the bytes of single runs. `test-gguf-a64` does the same on smaller made-up files (one with a vocabulary of 4099, no multiple of 4) and checks nine refusals; there the Granite scales are chosen so that a wrong attention scale, epsilon, embedding scale or RoPE order moves the logits past the test's bound, and each of those faults was put into the engine once to see the test fail.

On the real files (Q8_0, bartowski's conversions: `SmolLM2-1.7B-Instruct`, `granite-3.1-2b-instruct`, `granite-3.1-8b-instruct`), Graviton4:

- `make test-arch-a64` (r8g.4xlarge, 16 threads), exact and fast build: READY, raw ids and chat ids match `scripts/arch_ref.py`, whose ids equal Hugging Face's on 16 texts; logits have the same top token, KL 6.3e-6 to 4.2e-5; the greedy answer to "What is the capital of France?" starts "The capital of France is Paris." and stops at the end-of-turn token.
- Prompt ids against llama.cpp b12855's `llama-tokenize`: 98 raw texts and 7 chat renders. Granite 2B and 8B: all match. SmolLM2: 104 of 105; a user message that starts with spaces gets `\n` and the spaces as two tokens where llama.cpp, which tokenizes the whole rendered prompt, merges them into one (`<|im_start|>user\n  spaced out  `).
- `test-server-arch-a64`: the server, one slot and two slots with streaming, gives the same answer as the CLI for all three.
- Speed: [benchmarks](BENCHMARKS.md#graviton4-smollm2-and-granite-3x).

Ratios are TIE / llama.cpp. At 16 threads TIE decodes SmolLM2-1.7B at 115 tok/s, Granite 2B at 82 and Granite 8B at 27.6 (empty context); prompts of about 2048 tokens run at 284, 254 and 100 tok/s. Resident memory with `-c 4096`: 1.8 GB, 2.6 GB and 8.5 GB.

### x86 on the real files

The same three files on c7i.4xlarge (Intel Sapphire Rapids, 8 cores, 16 vCPU) and c7a.4xlarge (AMD Zen 4, 16 vCPU), x86 default build, fork main 7a76248:

- `make test-arch-x86 ARCH_TEST_FLAGS="--quick --gen-n 16"` (two tokenizer texts, the chat prompt, logits and a greedy answer against `scripts/arch_ref.py`), c7a for the 1.7B and 2B, r7i.4xlarge for the 8B: all pass. Same top token; KL 1.0e-5 (SmolLM2), 2.7e-5 (Granite 2B), 6.3e-6 (Granite 8B). Greedy answers: "The capital of France is Paris."
- Prompt ids against llama.cpp b12855's `llama-tokenize`, c7i: Granite 2B and 8B 106 of 106; SmolLM2 105 of 106, the same leading-spaces case as on Graviton4.
- `make test-server-arch-x86` (one slot, two slots, streaming) with each file on c7i: pass.
- Resident memory with `-c 4096`: 1.8 GB, 2.7 GB and 8.6 GB.

Speed against llama.cpp b12855 on the same file: tok/s, TIE / llama.cpp, mean of 2 runs; llama.cpp `llama-bench`, the faster of flash attention off and on. On c7i, llama.cpp reads prompts with AMX; the server images turn on `--fast-prompt` there by themselves, and on c7a too.

| machine | model | threads | prompt, 512 | prompt, 2048 | decode, empty | decode, 2048 |
|---|---|---:|---:|---:|---:|---:|
| c7a.4xlarge | SmolLM2-1.7B-Instruct | 8 | 246 / 267 | 190 / 238 | 38.5 / 39.7 | 28.2 / 28.3 |
| c7a.4xlarge | SmolLM2-1.7B-Instruct | 16 | 451 / 504 | 335 / 443 | 38.1 / 40.5 | 28.1 / 29.1 |
| c7a.4xlarge | granite-3.1-2b-instruct | 8 | 170 / 173 | 143 / 155 | 27.0 / 26.5 | 23.0 / 20.9 |
| c7a.4xlarge | granite-3.1-2b-instruct | 16 | 313 / 319 | 264 / 287 | 26.1 / 27.2 | 18.8 / 22.2 |
| c7a.4xlarge | granite-3.1-8b-instruct | 8 | 53.7 / 56.8 | 49.7 / 53.3 | 8.7 / 8.6 | 7.9 / 7.7 |
| c7a.4xlarge | granite-3.1-8b-instruct | 16 | 104 / 110 | 96.1 / 102 | 8.8 / 8.8 | 7.8 / 8.0 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct | 8 | 248 / 580 | 177 / 458 | 44.2 / 46.5 | 31.8 / 31.6 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct | 16 | 254 / 679 | 204 / 544 | 42.5 / 49.3 | 31.6 / 34.2 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct, `--fast-prompt` | 8 | 452 / 580 | 265 / 458 | 46.3 / 46.5 | 31.5 / 31.6 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct, `--fast-prompt` | 16 | 464 / 679 | 316 / 544 | 44.2 / 49.3 | 31.3 / 34.2 |
| c7i.4xlarge | granite-3.1-2b-instruct | 8 | 168 / 360 | 143 / 279 | 31.0 / 30.4 | 25.4 / 23.2 |
| c7i.4xlarge | granite-3.1-2b-instruct | 16 | 167 / 405 | 150 / 329 | 29.4 / 32.1 | 24.4 / 25.2 |
| c7i.4xlarge | granite-3.1-2b-instruct, `--fast-prompt` | 8 | 341 / 360 | 257 / 279 | 31.0 / 30.4 | 25.3 / 23.2 |
| c7i.4xlarge | granite-3.1-2b-instruct, `--fast-prompt` | 16 | 329 / 405 | 254 / 329 | 29.4 / 32.1 | 24.0 / 25.2 |
| c7i.4xlarge | granite-3.1-8b-instruct | 8 | 51.1 / 132 | 47.5 / 116 | 10.8 / 9.8 | 9.3 / 8.5 |
| c7i.4xlarge | granite-3.1-8b-instruct | 16 | 58.8 / 148 | 54.5 / 132 | 10.6 / 10.2 | 8.8 / 8.9 |
| c7i.4xlarge | granite-3.1-8b-instruct, `--fast-prompt` | 8 | 150 / 132 | 124 / 116 | 10.8 / 9.8 | 9.3 / 8.5 |
| c7i.4xlarge | granite-3.1-8b-instruct, `--fast-prompt` | 16 | 139 / 148 | 118 / 132 | 10.7 / 10.2 | 8.9 / 8.9 |

As ratios: on c7a, prompts 0.76 to 0.99 (SmolLM2 at 2048 tokens the lowest), decode 0.85 to 1.10. On c7i, prompts 0.37 to 0.51 by default and 0.58 to 1.13 with `--fast-prompt` (Granite 8B at 8 threads ahead of llama.cpp), decode 0.86 to 1.11.

Not run: Graviton2/3/5, SmolLM2 135M / 360M files, Granite 3.2 and 3.3 files, Granite files with K-type tensors.

## Phi-4-mini (GGUF)

`general.architecture` = `phi3` with the gpt-4o pre-tokenizer: Phi-4-mini-instruct (3.8B: dim 3072, 32 layers, 24 query and 8 KV heads of 128, feed-forward 8192, 200,064 tokens, tied embedding). Both engines (the x86 engine's default build), GGUF only, the tensor types of a Qwen3 GGUF file. Phi-3 / Phi-3.5 files (SentencePiece vocabulary) are refused. How the ARM64 engine reads it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#phi-4-mini-phi3). The x86 engine reads it the same way (`shared/gguf.asm` `gg_phi3`): it splits `attn_qkv` and `ffn_up` into the q / k / v and gate / up rows of a llama file and lays them out as one.

| | Phi-4-mini (`phi3`) |
|---|---|
| Projections | `attn_qkv` (q, k, v rows) and `ffn_up` (gate, up rows) are the engine's fused matrices as they are; no biases, no QK-norm |
| RoPE | NeoX on the first `rope.dimension_count` dims (96 of 128); frequencies divided by `rope_factors_short.weight`, or in long texts by `rope_factors_long.weight` (below); cos and sin times `rope.scaling.attn_factor` (1.190) |
| Context | the file's (131,072), or what fits in memory, as with other models.  The factors go by the text, not by the context: up to `rope.scaling.original_context_length` tokens (4096) the short ones, longer texts the long ones from the first token on, as Microsoft's own code does (llama.cpp goes by the context). What that costs: a text that grows past 4096 tokens in the middle of an answer is read again once, with the long ones, so the answer stops there for as long as reading a prompt of 4096 tokens takes (with the Q4_K_M file 12 seconds on 16 threads of a busy Zen 4 server, 1.6 on an L4) and then goes on at its usual speed.  A prompt that is kept from a chat's last turn goes on only in a text with the same factors, so the turn that takes a chat past 4096 tokens reads all of it, once; the turns after it go on from there as always.  The same on CPUs, on NVIDIA's cards from the 30 series on and on a Mac; the kernels for AMD's cards and the V100 have no rows for Q5_K, which a Q4_K_M file of this model has in `attn_qkv`, and refuse such a file by that tensor's name (AMD's have no exact mode for this model with other types either) |
| LM head | tied (or `output.weight`) |
| Pre-tokenizer | `gpt-4o` (o200k): words split where lower case turns upper, contractions attached, numbers in threes |
| Chat template | `<\|role\|>` content `<\|end\|>`, no newlines, no default system message; end of turn `<\|end\|>`, `<\|endoftext\|>` |

Refused with one line: `rope.scaling.type` other than `none`, a `rope.dimension_count` that is not a multiple of 16 or exceeds the head, `rope_freqs.weight`, separate `attn_q` / `attn_k` / `attn_v` instead of `attn_qkv`, another pre-tokenizer or template. `attention.sliding_window` is ignored (llama.cpp ignores it for phi3).

The tokenizer follows the reference tokenizer's expression with true upper / lower-case classes. llama.cpp matches the same expression with std::regex; on the real file its ids equalled the engine's on every text tried, including twelve with cased non-ASCII words ("ÉCOLE", "écoLE", Greek, "İstanbul"). Marks after letters were not tried against llama.cpp.

Checked under emulation with generated files only (`make test-phi3-a64`, [TESTING.md](TESTING.md)): fused tensors, partial RoPE with the short and long factors and the attention factor, Q4_K / Q6_K fused matrices with an untied head, against `scripts/arch_ref.py` (logits of a 24-token prompt and six greedy tokens, also through two worker slots), the chat prompt against the file's template, twelve refusals. With Phi-4-mini's real vocabulary, merges and template (from the file's metadata): the ids of hand-written texts, random texts and `scripts/eval_texts` equal the reference tokenizer's, which equals Hugging Face `tokenizers` given the same vocabulary, merges and expression; the READY frame names `<|user|>` 200021, `<|end|>` 200020, `<|assistant|>` 200019, `<|system|>` 200022. Not run under emulation: the real weights.

On the real file (`bartowski/microsoft_Phi-4-mini-instruct-GGUF`, Q8_0, revision 7ff82c2, sha256 a12f242c…), Graviton4:

- `make test-arch-a64` (r8g.4xlarge, 16 threads): READY, raw and chat ids against `scripts/arch_ref.py` and Hugging Face `tokenizers`; logits have the same top token, KL 9.7e-5 (exact) and 6.9e-5 (fast); the greedy answer begins "The capital of France is Paris." and stops at the end-of-turn token after 67 tokens. `make test-phi3-a64 PHI3_VOCAB=<the file>`: 62 checks pass.
- Prompt ids match llama.cpp b12855's `llama-tokenize` on 99 raw texts, 12 texts with cased non-ASCII words and 8 chat renders.
- `test-server-arch-a64`: the server, one slot and two slots with streaming, gives the same answer as the CLI.
- Resident size 3.8 GiB at `-c 4096`.
- Speed (c8g.4xlarge, median of 3):

| threads |  | TIE, tok/s |
|---:|---|---:|
| 8 | prompt, 551 / 512 tokens | 162.6 |
| 8 | prompt, 2151 / 2048 tokens | 98.9 |
| 8 | decode, empty | 35.6 |
| 8 | decode, 2048 in the cache | 24.7 |
| 16 | prompt, 551 / 512 tokens | 279.2 |
| 16 | prompt, 2151 / 2048 tokens | 177.5 |
| 16 | decode, empty | 60.7 |
| 16 | decode, 2048 in the cache | 39.8 |

On the x86 engine (default build), the same file on c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids) and c7a.4xlarge (EPYC 9R14, Zen 4), 16 vCPU each:

- `make test-arch-x86` (16 threads): READY, raw and chat ids against `scripts/arch_ref.py` and Hugging Face `tokenizers`; logits have the same top token, KL 9.65e-5 on both machines; the greedy answer begins "The capital of France is Paris." and stops at the end-of-turn token after 67 tokens. `make test-phi3-x86 PHI3_VOCAB=<the file>`: 32 checks pass.
- Prompt ids match llama.cpp b12855's `llama-tokenize` on 99 raw texts, 12 texts with cased non-ASCII words and 8 chat renders.
- `test-server-arch-x86`: the server, one slot and two slots with streaming, gives the same answer as the CLI.
- Resident size 3.9 GiB at `-c 4096`.
- Speed against llama.cpp b12855: [BENCHMARKS.md](BENCHMARKS.md#x86-phi-4-mini). Decode with an empty context is 0.96 to 1.02 of llama.cpp's speed, with 2048 tokens in the cache 0.95 to 1.07 ([x86, decode at 16 threads](BENCHMARKS.md#x86-decode-at-16-threads)); prompts are slower, 0.88 to 0.93 on the c7a and 0.35 to 0.38 on the c7i, where llama.cpp reads prompts with AMX (0.71 to 0.95 with `--fast-prompt`).

On the development host (AVX2), `make test-phi3-x86` passes and the x86 engine's e2e recordings are unchanged.

Not run: Graviton2/3/5, other x86 CPUs, Phi-4-mini files of other types.  With the Q4_K_M file, texts of 6,600 to 8,400 tokens ran on an x86-64 and an ARM64 server: the top token was llama.cpp's (b13837) at all four lengths on both.  In exact mode on an L4 (December 30, 2026), prompts of 3,000 to 5,000 tokens, an answer that grew past 4,096 and a chat that did had the CPU engine's tokens and, for each, the bytes of its logits; other cards and fast mode weren't tried with such texts.

## Gemma 4 (GGUF)

`general.architecture` = `gemma4`: Google's Gemma 4 text models: the dense 12B (dim 3840, 48 layers, 16 query heads, feed-forward 15360) and 31B (dim 5376, 60 layers, 32 query heads, feed-forward 21504); E2B (dim 1536, 35 layers, 8 query heads) and E4B (dim 2560, 42 layers, 8 query heads) with per-layer embeddings and shared KV layers; 26B-A4B (dim 2816, 30 layers, 16 query heads) with 128 experts beside the dense feed-forward. 262,144 tokens, tied embedding. Both engines (the x86 engine's default build), GGUF only, text only: the vision and audio towers are separate files and are not read. Apache 2.0 ([licenses/README.md](../licenses/README.md)). How the engines read it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#gemma-4-gemma4).

| | Gemma 4 (`gemma4`) |
|---|---|
| Layers | five sliding-window layers (window 1024, head 256, 8 KV heads on the 12B, 16 on the 31B, RoPE base 10,000) to one global layer (head 512, 1 or 4 KV heads, RoPE base 1,000,000 on the first quarter of the head, no `attn_v`: v is the k projection) |
| Norms | RMSNorm of q and k per head (weighted) and of v (no weight); after attention and after the feed-forward too; `layer_output_scale` per layer |
| Feed-forward | GELU (tanh form) gate times up; E2B's and E4B's width per layer (`feed_forward_length` an array: E2B's shared layers are twice as wide) |
| Per-layer embeddings (E2B, E4B) | ple = 256 values per layer and token: rmsnorm(`per_layer_model_proj` x, eps times dim) times `per_layer_proj_norm` / sqrt 2, plus the token's row of `per_layer_token_embd` (layers x ple, Q8_0) times sqrt(ple) / sqrt 2; at the end of each layer x += rmsnorm(`per_layer_proj` (gelu(`inp_gate` x) times its ple values), `post_norm`), before `layer_output_scale` |
| Shared KV layers (E2B, E4B) | the last `shared_kv_layers` layers (20 of 35, 18 of 42) compute q only and read the KV of the last sliding or global layer before them; a prompt's rows but the last stop at the first of them, as llama.cpp prunes them |
| Experts (26B-A4B) | the dense feed-forward (the shared expert, `post_ffw_norm_1`) plus 8 of 128 experts (`ffn_gate_up_exps` fused gate \| up, width 704, `ffn_down_exps` times its per-expert `scale`, `post_ffw_norm_2`), the sum through `post_ffw_norm`. Router: softmax over rmsnorm(x) / sqrt(dim) times `ffn_gate_inp.scale` dotted with the F32 router rows, top 8, weights renormalised |
| Attention | scale 1 |
| Embedding | times sqrt(dim); tied LM head; logits `30 tanh(z / 30)` |
| Tokenizer | `gemma4`: BPE by merge rank over characters, spaces as U+2581, runs of newlines as tokens, byte fallback |
| Chat template | `<bos><\|turn>user\n...<turn\|>\n<\|turn>model\n<\|channel>thought\n<channel\|>` (thinking off); E2B's and E4B's templates write no empty thought channel, and the engine follows the file's (`<\|turn>model\n` only).  Thinking on (`--think`, the server's `think`): a system message that starts with `<\|think\|>`, and nothing after `<\|turn>model\n`; end of turn `<turn\|>`, `<eos>` |
| Weights | Q8_0 as it is; a matrix (q \| k \| v, output, gate \| up, down) whose tensors are all Q4_K as Q4_K, and so the embedding (the LM head); every other matrix as Q8_0 rows (Q4_K, Q5_K, Q6_K and BF16 converted at load). `--fast-native` also keeps a Q6_K ffn_down's rows and, where q and k are Q4_K and v Q6_K, q \| k as Q4_K and v as Q6_K, for generating, and a Q6_K embedding (the LM head) as Q6_K rows only, as on the other families (the 4-bit 12B file's is Q4_K) |

The experts stay Q4_K where the file has Q4_K and become Q8_0 rows otherwise (Q5_K, Q6_K and BF16 converted at load, as the other matrices); the per-layer embedding table and projections are Q8_0 rows. unsloth's 4-bit 26B-A4B files have `ffn_down_exps` in Q5_1, which both engines now read (through float32 to Q8_0 rows); not yet run on those files. Refused with one line: per-layer embeddings of a width not in whole blocks of 32, more than 256 experts or 16 per token or an expert width not in blocks of 32, shared KV layers not preceded by one sliding and one global layer, missing keys, layer shapes other than the two head widths with one KV head count per layer type. One sequence: no `--slots` or `--batch` for these files (the server runs one request at a time). Thinking mode is not offered: the template's thinking switch stays off.

Checked under emulation with generated files (`make test-gemma-a64`, [TESTING.md](TESTING.md)): token ids, chat ids, logits against a NumPy forward pass of llama.cpp's graph (dense, per-layer embeddings with shared KV layers, experts; Q8_0 and K-quant variants of each), the same bytes on the x86 engine, the ARM64 exact and run-time builds (also with `--kernel il8mmla`), at 1 and 3 threads and with prompts read in chunks or one token at a time, refusals.

On the real `ggml-org/gemma-4-12B-it-GGUF` Q8_0 file (12,669,641,920 B), ARM64 engine on an Apple M5 Max (Linux arm64 container, 12 threads), against llama.cpp at commit aa16847 on the same machine (CPU, flash attention off; llama.cpp's logits at every position taken through its C API, the engine's along the same tokens with `--dump-all-logits`):

- Raw-text token ids equal llama.cpp's on 12 texts (whitespace runs, newlines, tabs, code, accents, CJK, Cyrillic, Arabic, emoji, URLs, U+00A0 / U+200B / U+2028) and chat ids on 8 prompts.
- 8 chat prompts, 64 greedy tokens each: the text equals llama.cpp's on all 8, exact and fast mode; mean KL per prompt 6e-4 to 1.2e-2. llama.cpp with flash attention on and off differs from itself by about as much (KL 3.5e-3 on the two prompts compared); with flash attention on, one of the 8 answers flips at a near-tie on the fifth token, where llama.cpp without it agrees with the engine.
- A 3,539-token chat prompt (past the window three times): 48 greedy tokens equal llama.cpp's, KL 1.8e-4 after the prompt.

The unsloth `gemma-4-12b-it-Q4_K_M.gguf` file (7,121,861,440 B): its matrices whose tensors are all Q4_K run as Q4_K (attn_output and gate | up in every layer, q | k | v in 28 of 48, ffn_down in 24), and so does the Q4_K embedding (the LM head); in exact mode the Q6_K ones (attn_v, ffn_down in the other layers) become Q8_0 rows for prompts, with q and k beside such a v; generating reads the file's rows of ffn_down and of the sliding-window layers' v ([EXACT.md](EXACT.md)). Token and chat ids equal llama.cpp's (40 of 40 checks). 8 chat prompts, 64 greedy tokens, exact mode: the text equals llama.cpp's on 6 of 8, mean KL per prompt 8.6e-3 to 9.3e-2 (with the embedding as Q8_0 rows, as before: 5 of 8, 8e-3 to 1.9e-1). What is left is the Q6_K matrices as 8-bit rows and llama.cpp's rounding of a Q4_K matmul's inputs per 256 values (the engine rounds per 32, so that exact mode gives the same bytes on both engines): with every K-quant turned into Q8_0 on both sides (llama.cpp's file by `llama-quantize --allow-requantize`, the engine's by its loader with Q4_K rows off) the logits agree to KL 1.7e-3 and 1.0e-2 on two prompts.

The ggml-org `gemma-4-31B-it-Q8_0.gguf` file (f39d380, 32,635,676,896 B), ARM64 exact build on Graviton4 (m8g.4xlarge, 16 threads) against llama.cpp on the same instance (flash attention off): raw-text ids equal on 12 texts and chat ids on 8 prompts; 8 chat prompts, up to 64 greedy tokens: the text equals llama.cpp's on 7 of 8, mean KL per prompt 5.0e-4 to 3.1e-3; the eighth parts at token 27 of 48 where the two top tokens are close (top-1 agreement 70 of 71 positions).

Speed against llama.cpp on the same machines ([BENCHMARKS.md](BENCHMARKS.md#gemma-4-12b-and-31b)), fast mode against llama.cpp's faster of flash attention off and on. Writing, at the same depth or with the engine at the disadvantage of its prompt: Sapphire Rapids 1.10x and 1.30x (12B, 8- and 4-bit) and 1.10x (31B), Zen 4 1.03x and 1.08x, M5 Max 1.16x (8-bit). Reading a prompt: Zen 4 1.37x and 1.07x, M5 Max 1.03x (8-bit), Sapphire Rapids 1.03x (8-bit) and 1.06x (31B), and for the 4-bit 12B file level at the same prompt length at 16 threads (1.01x; 0.92x against llama.cpp's shorter 512-token prompt) and 1.31x at 8. llama.cpp's AMX scheme for Q4_K (one tile multiply per 32 raw codes, scaled afterwards) gives the same integers as the engine's `q4kfa` but no fewer tile multiplies, so the engine keeps its own ([BENCHMARKS.md](BENCHMARKS.md#where-llamacpp-wins-or-ties-and-other-caveats)). On GitHub's 4-vCPU runners: Neoverse-N2 prompt 1.17x, writing level at an empty context (0.996x) and 1.07x after the prompt; Intel Xeon 8573C (exact mode only) prompt 1.04x, writing 1.07x; the AVX2-only AMD EPYC 7763, with the AVX2 fast mode the server turns on there (`--fast-native`), prompt 1.20x and writing 1.03x at the same depth; exact mode 0.73x and 0.93x ([BENCHMARKS.md](BENCHMARKS.md#gemma-4-12b-and-31b)).

E2B, E4B and 26B-A4B, ggml-org's Q8_0 files (sizes and hashes in [VERIFICATION.md](VERIFICATION.md#gemma-4-real-files)), against llama.cpp built on the same machine (flash attention off; logits along llama.cpp's own greedy answer):

- E2B and E4B, ARM64 exact build on the Apple M5 Max (12 threads), llama.cpp 0a59041: raw-text ids equal on 12 texts and chat ids on 8 prompts (their template writes no empty thought channel, and neither does the engine); 64 greedy tokens: equal on 6 of 8 for each, mean KL per prompt 1.5e-3 to 8.1e-3 (E2B) and 1.1e-3 to 1.3e-2 (E4B); the other answers part at tokens 4 and 38 (E2B), 4 and 9 (E4B).
- 26B-A4B, llama.cpp b12855, 16 threads: ids equal (12 and 8); greedy answers equal on 6 of 8 on Graviton4 (ARM64 exact build) and 8 of 8 on Sapphire Rapids (x86); mean KL per prompt 3.2e-2 to 2.7e-1 and 7.5e-2 to 2.1e-1, top-1 agreement 0.89 to 0.97. That is the size of llama.cpp's difference from itself: with flash attention on against off, along the same answers on Sapphire Rapids, mean KL per prompt 1.3e-2 to 4.4e-1 and top-1 agreement 0.90 to 0.99 (E4B the same way: 1.5e-3 to 1.6e-2, the size of the engine's difference from it). A token whose router scores lie close picks other experts at a small change, and the layers after it carry that on.
- Exact mode gives one md5 per file on the x86 engine and both ARM64 builds, at 2 to 16 threads, chunks or one token at a time (GitHub runners, Graviton4, Sapphire Rapids; [VERIFICATION.md](VERIFICATION.md#gemma-4-real-files)).

Speed against llama.cpp b12855 on the same machines, 16 threads ([BENCHMARKS.md](BENCHMARKS.md#gemma-4-e2b-e4b-and-26b-a4b)), fast mode against llama.cpp's faster of flash attention off and on. Reading a prompt: Sapphire Rapids 1.28x, 1.29x and 1.43x (exact mode 1.20x, 1.23x, 1.36x). Writing: Sapphire Rapids 1.35x, 1.25x, 1.23x.  The 26B-A4B's 4-bit file, on Graviton2 and Zen 4 too: [benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus).

Through the server, the real 12B Q8_0 file on the M5 Max gives the CLI's answer. Server images of E2B and E4B Q8_0 (`server-gemma-4-e2b-it-q8_0`, `server-gemma-4-e4b-it-q8_0`), built as linux/arm64 and run under Docker on an Apple Mac, answered chat requests, their exact-mode answers the bytes the CLI wrote. Not run: the server on x86 with real weights, the server with 26B-A4B, contexts past 4,096 tokens, `/v1/decide` with real weights, the bare-metal images, 4-bit 31B files, 4-bit E2B, E4B and 26B-A4B files (unsloth's 26B-A4B ones are refused), AMD Zen and GitHub-runner speed for the three new files; Zen 4, Graviton4 and the 31B on Sapphire Rapids were measured on the build before its last two prompt changes (prompt chunks' Q4_K matrices through `q4kf` on x86, rows prepared on the pool), which change only prompt reading.

## Muse Glimmer (GGUF)

`general.architecture` = `muse-glimmer`: Meta's Muse Glimmer 1.5 30B (dim 6656, 52 layers, 32 query heads and 2 KV heads of 128, feed-forward 19968, 202,048 tokens, untied LM head). Both engines (the x86 engine's default build), GGUF only, text only: the vision tower and the draft model are separate files and are not read. The weights are under Apache 2.0, and Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) says what the model may not be used for. How the engines read it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#muse-glimmer-muse-glimmer).

| | Muse Glimmer (`muse-glimmer`) |
|---|---|
| Layers | three sliding-window layers (window 2048) to one full layer |
| Position | RoPE on the sliding-window layers (neighbouring values as pairs, base 500,000); none on the full ones |
| Embedding | the token's row through an RMSNorm without weights |
| Norms | RMSNorm of q and k per head (weighted), none of v; after attention and after the feed-forward too, with an epsilon of their own (1e-8) |
| Attention | scale 1/sqrt(128); the heads' outputs times sigmoid(`attn_gate` h) before `attn_output` |
| Feed-forward | SiLU gate times up |
| Logits | times `logit_scale`, then `20 tanh(z / 20)` |
| Pre-tokenizer | `inkling2`: gpt-4o's word split (o200k), as gpt-oss |
| Chat template | one system message (model identity, knowledge cutoff, today's date, the caller's system message, `Reasoning strength: 512`, the recipients), then `<\|start\|>user<\|message\|>`text`<\|eot\|>`, `<\|start\|>assistant`; a reply ends at `<\|eot\|>` or `<\|end_of_text\|>` |
| Special tokens in a message | `<\|`, `<image>` and `<video>` are broken up with a space, as the file's template does: nothing in a user's text becomes a turn or a system message |
| Reasoning | a reply is messages to `self` (the reasoning), `commentary` and `user`. The last two are the answer. `--think` (the server's `think`) also writes the reasoning between `<think>` and `</think>`. The server's `reasoning_effort` takes `low`, `medium`, `high` and `xhigh` (8, 32, 256, 512); without it, 512, the template's default. The reasoning counts towards `max_tokens` |
| Weights | a matrix (q \| k \| v \| gate, output, gate \| up, down, the LM head) whose tensors are all Q4_K as Q4_K, and so the embedding; every other one as Q8_0 rows. `--fast-native` also keeps a Q6_K ffn_down's and LM head's rows for generating |

Refused with one line: a file without `logit_scale` or the sliding-window keys, experts, per-layer embeddings, shared KV layers, another template. One sequence: no `--slots` or `--batch` for these files (the server runs one request at a time). Tool calls are not offered.

Checked with generated files (`make test-muse-a64`, `make test-muse-x86`, [TESTING.md](TESTING.md)): token and chat ids, also with the real file's vocabulary and template and with special tokens written into the messages; logits against a NumPy forward pass of llama.cpp's graph, past the window; the same bytes from the x86 engine and the ARM64 exact and run-time builds, prompts read in chunks or one token at a time; refusals.

On the real `meta-models/Muse-Glimmer-1.5-30B-GGUF` file (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, revision 916bf4e, 15,686,273,440 B, sha256 ded20b3b…), every matrix Q4_K, on Google Cloud (16 cores: Neoverse V2, and an AMD EPYC with AVX2):

- Exact mode: the five reference requests ([EXACT.md](EXACT.md)) give the same tokens and log probabilities on ARM64 and x86, the longest with a prompt of 1,599 tokens. A prompt of 2,890 tokens, past the window, gives the same 24 tokens on both.
- Against llama.cpp at commit 1d113fe on the same ARM64 machine (flash attention off; its logits at every position through its C API, the engine's along the same tokens with `--dump-all-logits`), 9 chat prompts, 64 greedy tokens each: the text equals llama.cpp's on 5 of 9, the 2,890-token prompt's among them; llama.cpp with flash attention on equals its own without on 3 of 9. On the eight short prompts mean KL is 7.6e-3 to 8.2e-3 per prompt, top-1 agreement 1,757 of 1,815 positions; llama.cpp on against off: 9.8e-3 to 1.3e-2. On the long one 1.05e-1 (2,675 of 2,954 positions) against 9.6e-2 (2,691).
- Whole answers end by themselves: "What is the capital of France?" took 407 tokens, nearly all of them reasoning, for "The capital of France is Paris." At the default strength of 512 a haiku was still being thought about after 1,200 tokens, so set `reasoning_effort` or leave room in `max_tokens`.
- The engine used 15.8 GB at a context of a few hundred tokens.

On an NVIDIA A10G, L4 and L40S the GPU engine gives exact mode's bytes for this file; what was compared, and the speed: [GPU-OPS.md](GPU-OPS.md#muse-glimmer).

Not run: speed on a CPU machine of its own, files with other K-quants (Unsloth's), AVX-512 and AMX with the real weights, tool calls, images.

## Inkling 2 (GGUF)

`general.architecture` = `inkling2_loop`: Thinking Machines' Inkling 2 Mini (dim 2304, 24 layers of which 12 run three times, 24 query heads and 8 KV heads of 128, 128 experts of width 1152 with 8 per token, 200,058 tokens, untied LM head). Both engines (the x86 engine's default build), GGUF only, text only: images are not read. The model card says Apache 2.0, and Thinking Machines' [use policy](https://thinkingmachines.ai/model-acceptable-use-policy/) applies to whoever downloads or uses the weights. No TIE release has these weights in it: download the file yourself (Unsloth's are at `unsloth/Inkling-2-Mini-GGUF`). `tie build` can make an image from your copy. How the engines read it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#inkling-2-inkling2_loop); the arithmetic: [EXACT.md](EXACT.md).

| | Inkling 2 (`inkling2_loop`) |
|---|---|
| Layers | layers 6 to 17 run three times, so a token goes through 48; five sliding-window layers (window 1024) to one full layer |
| Residuals | every six layers the state is put away, and what a layer reads is a mix of the states so far, by softmax; in the later passes of the loop also of the pass before |
| Position | no RoPE: each head adds a bias by distance to its scores, made from 16 factors, for distances up to 1,024 |
| Attention | q, k and the position factors clipped to a length per head, v normalized, a learned sink per head, convolutions over four positions on k, v and the output; heads' outputs times a sigmoid gate; a full layer's scores grow with the logarithm of the position past 8,192 |
| Feed-forward | experts, a sigmoid router with a bias per expert; gate and up through a soft cap |
| Logits | `30 tanh(z / 30)` |
| Context | 1,048,576 tokens in the file; memory for the KV cache is for 48 layers |
| Pre-tokenizer | `inkling2`: gpt-4o's word split (o200k), as gpt-oss and Muse Glimmer |
| Chat template | each message as `<\|message_user\|><\|content_text\|>`text`<\|end_message\|>`, with `<\|message_system\|>` and `<\|message_model\|>` for the other roles; a system message `Thinking effort level: 0.9` before the first message that isn't one; a reply ends at `<\|content_model_end_sampling\|>` |
| Special tokens in a message | a user's text is always tokenized as text: nothing in it becomes a turn or a system message |
| Reasoning | a reply is messages of thoughts and of text; the text is the answer. `--think` (the server's `think`) also writes the thoughts between `<think>` and `</think>`. The server's `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max` (0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99); without it, and always in the no-OS images, 0.9, the template's default. At `none` the model can still think briefly. The thoughts count towards `max_tokens` |
| Weights | the experts' gate and up rows as NVFP4 or Q4_K, their down rows as NVFP4, as the file has them; everything else as Q8_0 rows |

Refused with one line: a file without the loop, attention-residual or window keys, a loop of varying length, RoPE, sizes past the buffers (512 experts, 32 per token, 128 layer runs), a vocabulary where `<|message_model|>` doesn't follow `<|message_user|>`, another template. One sequence: no `--slots` or `--batch` for these files (the server runs one request at a time). Tool calls are not offered. NVIDIA GPUs refuse it, because its kernels there are under test: with `TIE_EXACT=t` an L4, an A10G and an L40S gave the CPU engine's logits, byte for byte, after chat prompts of 1,536 and 3,000 tokens ([GPU-OPS.md](GPU-OPS.md#inkling-2-on-sm86)). The other GPU engines don't read it.

Checked with generated files (`make test-inkling-a64`, `make test-inkling-x86`, [TESTING.md](TESTING.md)): token and chat ids; logits against a NumPy forward pass of llama.cpp's graph, past the window; the same bytes from the x86 engine and the ARM64 exact and run-time builds, prompts read in chunks or one token at a time; refusals. The exact reference (`tests/exact`, [EXACT.md](EXACT.md)) gives the same bytes for six small models.

On the real `unsloth/Inkling-2-Mini-GGUF` file (`Inkling-2-Mini-UD-Q4_K_M.gguf`, 16,610,544,608 B, sha256 78fcedcf…), on Google Cloud (16 cores: Neoverse V2, and an AMD EPYC 7B13 with AVX2):

- Exact mode: the logits at every position of a 78-token chat, and the answers to six chat requests through the server, are the same on ARM64 and x86.
- Against llama.cpp at commit d5805a3 on the same ARM64 machine (flash attention off, F32 cache), 10 chat prompts, up to 64 greedy tokens each: the tokens equal llama.cpp's on 5 of 10; llama.cpp with flash attention on equals its own without on 3 of 10. Over a text of 1,900 tokens, logits at every position: mean KL 5.9e-3 and top-1 agreement 989 of 1,024 inside the window, 6.0e-3 and 856 of 876 past it; llama.cpp on against off: 6.5e-3 (987) and 7.7e-3 (849).
- "What is the capital of France?" took 57 tokens at the default effort. A haiku was still being thought about after 400, so leave room in `max_tokens` or set `reasoning_effort`.
- Tokens per second in exact mode, prompt of 128 tokens and generating, llama.cpp (commit d5805a3, `llama-bench`) in brackets: Neoverse V2, 8 threads 43.9 and 19.4 (34.2 and 17.2), 16 threads 72.2 and 27.9 (65.9 and 23.5); EPYC 7B13, 8 threads, with other work on the machine, 40.7 and 12.8 (23.3 and 10.4).
- The engine used 16.5 GiB at a context of a few hundred tokens.

Not run: AVX-512 and AMX with the real weights, prompts past 8,192 tokens, files with other K-quants, an image with the real weights, tool calls, images.

## DeepSeek V4.1 (GGUF)

`general.architecture` = `deepseek41`: DeepSeek V4.1 Flash (dim 5120, 40 layers, 64 heads of 512, 384 experts of width 2304 with 6 per token and a shared one, 129,280 tokens). Both engines (the x86 engine's default build), GGUF only, text only: no images, and the drafter's layers are not read. MIT licence. How the engines compute it: [EXACT.md](EXACT.md#deepseek-v41).

| | DeepSeek V4.1 (`deepseek41`) |
|---|---|
| Residuals | four streams. Before each block, 24 numbers made from all four say what the block reads of each and how they mix after it |
| Attention | one key / value row for all heads, in small floats. A head reads a window of the last 128 tokens and up to 512 older rows |
| Older rows | four layers make them, one for every two tokens or for each token. An index chooses among them |
| n-gram rows | two layers add rows from a table, chosen by the last two to four tokens. The table is a file of its own: `--ple FILE`, or one of the model's [several files](#models-in-several-files). It stays on the disk, and rows are read as they are needed |
| Table types | every type that a matrix may have, if a row is whole blocks of it, and 8-bit floats (GGUF type 43) |
| Position | RoPE on the last 64 values of a head; YaRN in the layers that read older rows |
| Feed-forward | experts, chosen by `sqrt(softplus)` of the router and a bias; gate and up limited to 10 |
| Weights | the experts as MXFP4 rows, as the file has them; everything else as Q8_0 rows |
| Pre-tokenizer | `joyai-llm` |
| Prompts | in chunks of up to 128 tokens, or one token at a time with `--no-batch`: the same bytes |

One sequence: no `--slots` or `--batch`, no speculative steps, no `--kv f16` or `--kv q8`. `--split` ([below](#one-model-on-several-machines)) splits it by rows, the experts too (on x86-64: with AVX-512 VNNI).

**Chat:** the release's own format, text only. Thinking is on unless a request turns it off (`think`, `enable_thinking`, or `reasoning_effort` `none`). `reasoning_effort` writes a number into the prompt: 50 for `minimal` and `low`, 75 for `medium`, `high` and `xhigh`, 100 for `max`; without it 75. The command line and the images without an operating system always write 75. Earlier answers go in without their reasoning, unless the request has functions. [Tools](TOOLS.md) in the release's own form.

**Fast mode** (`--fast`, `--fast-prompt`, `--fast-native`) uses the kernels of exact mode, because this model's matrices are Q8_0 and MXFP4 rows, and gave the same bytes in every run on both engines. Its best times were within 2% of exact mode's (one layer with the real widths, 16 threads, EPYC Zen 4 and Neoverse V2).

Checked: `make test-exact-models` (ten small models, both engines, prompts, generated tokens, embeddings and scores), prompts of every length up to 60 tokens and some up to 640 in chunks and one token at a time, 1 to 31 threads, two to four processes with `--split`, the word split of 351 texts against Hugging Face's tokenizers with the release's `tokenizer.json`, the chat prompts of 4,000 random conversations without tools and 700 with them against the release's template run by jinja2, calls written in the release's form and taken apart again, 1,683 files with one fault each, where both loaders give the same line, files changed at random with guard pages behind the memory (`make fuzz-files`), and files with a weight that isn't a finite number, in every kind of tensor: they end the answer or are refused (`make test-deepseek-finite`).

The x86-64 runs were on AMD EPYC (Zen 4) and on Intel Xeon 6 with AMX, with the kernels that the engine chooses there (AVX-512 VNNI for the experts, AMX for prompts on Intel) and with `--kernel avx2`: the same bytes.

**With the real weights** (December 29, 2026): `Q8_0` of [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) at `d84dcdef`, nine files, each checked against its SHA-256, on an r8gd.12xlarge (Graviton4) and an r8id.12xlarge (Xeon 6 with AMX), 48 vCPUs and 384 GiB of memory each.

- **Memory:** 298 GB (278 GiB). From its own disk the Intel machine took 6 minutes to start, and under 4 with a read-ahead of 16 MB (`blockdev --setra 32768`). With that the ARM machine, whose two disks were read as one, took about a minute and a half.
- **The same bytes in exact mode:** every logit of a prompt of 420 tokens on both machines; 25 tokens against the Python reference on both; a prompt in chunks and one token at a time; fast mode; the nine files as downloaded and joined into one.
- **Answers:** 16 questions through the server were right and the same text on both machines: English, German, Chinese, Russian and code, with thinking and without, two calls at once and their results, a forced call, a schema.
- **Beside llama.cpp** b13810 on the ARM machine, 1,020 scored tokens of wikitext-2: perplexity 2.113 and 2.100 (each ± 0.13), the same most likely token in 97.5% of the places, mean KL 0.013. This is a small sample. [Speed](BENCHMARKS.md#deepseek-v41-flash-december-29-2026).

- **On two x86-64 machines** (December 31, 2026): an r8id.12xlarge and an r8id.8xlarge with `tie serve --split`, in exact mode. The 16 questions gave one machine's text and calls, and so did two behind 4,956 and 5,215 tokens. One machine of each kind gave the same again.
- **On two machines** (December 30, 2026): three engines, two on an r8gd.8xlarge and one on an r8gd.4xlarge, joined by [the server](#one-model-on-several-machines) over TLS 1.3 in exact mode. The same 16 questions gave the same text and the same calls as one machine. When one server was stopped, the others' engines ended with a line in the log and waited for it again. [Speed](BENCHMARKS.md#deepseek-v41-flash-december-29-2026).

**Not compared: DeepSeek's own program with the real weights.** It needs NVIDIA GPUs with more than 510 GB of memory together. `make test-deepseek-reference` holds our formulas against its code on small random models. That the real files are read right rests on the answers above and on llama.cpp: one text of 1,020 tokens, on ARM64. llama.cpp isn't DeepSeek's code either, so a mistake that both make wouldn't show.

Not run: images without an operating system, GPUs.

## One model on several machines

**This is for a model that doesn't fit one machine. One that fits is slower on several.** A model can run on 2 to 8 machines. Each loads its own rows of the large matrices and computes them, and all get the whole result. The bytes are those of one machine. This is for dense models of the Qwen3 and Llama kind, Qwen's mixtures of experts (Qwen3-30B-A3B, Qwen3-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B), Gemma 4 26B-A4B and 31B, gpt-oss and DeepSeek V4.1, on CPUs. All machines need the same kind of processor (x86-64 or ARM64; for a mixture of experts on x86-64 also all with AVX-512 VNNI, or all without) and the whole model file. It needs programs that were built with the module for it: a release has them for Linux as `tie-splitting-linux-amd64.tar.gz` and `tie-splitting-linux-arm64.tar.gz`, with `tie`, the server and the engine. Unpack the same one on every machine and leave its files together. `tie build --splitting` makes an image with the module, `make SPLITTING=1` the programs. Nothing else that we publish has it.

- **Not split yet:** the dense Qwen3.5 to Qwen3.8, Gemma 4 E2B and E4B, Muse Glimmer, Inkling 2, Granite 4's hybrids and Nemotron. `tie serve` says so before the machines meet.
- **Several requests run at once** where they do on one machine.
- **Prompts are kept** as on one machine. All machines keep the same ones, as many as the one with the least memory has room for.

### From two empty machines

For two machines; with more, count on: `1/3`, `2/3`, `3/3`.

**1. Two Linux machines** with the same kind of processor, near each other: in one zone, or on one switch. Each needs free memory for its share of the model file and for the context, and a disk for the whole file. TCP port 7070 has to be open between them, and to nobody else. On AWS that is a rule of their security group that lets in port 7070 from the group itself.

**2. The programs, on both.** Every release from v0.9.4 on has them in one file:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # newest release
F=tie-splitting-linux-$(uname -m | sed 's/x86_64/amd64/; s/aarch64/arm64/').tar.gz
curl -fL -O https://github.com/jpr5/llm.asm/releases/download/$V/$F
tar xzf $F && cd tie-splitting-*/
```

It is signed like `tie` itself ([how to check that](START.md#get-tie)). Leave its files together: `tie` starts the server and the engine that lie beside it. From a checkout, `make SPLITTING=1 inference server tie` on x86-64 or `make SPLITTING=1 inference-a64 server tie` on ARM64 puts them into `build/split/`.

**3. The same model file, on both:**

```bash
curl -fL -o model.gguf https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
```

**4. The same command, on both.** Only the number differs. `--at` is machine 1's address, as machine 2 reaches it:

```bash
./tie serve model.gguf --split 1/2 --at 10.0.0.1     # on machine 1, which has the address 10.0.0.1
./tie serve model.gguf --split 2/2 --at 10.0.0.1     # on machine 2
```

Machine 1 shows a code, and machine 2 asks for it. Either may start first. Then both say how far they are:

```
machine 1 of 2, model.gguf
waiting for machine 2
machine 2 is there, from 10.0.0.2:50200: all are there, loading the model
ready: http://127.0.0.1:8080/v1/chat/completions
```

**5. Ask machine 1,** on machine 1 itself:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

- **For requests from other computers:** `--listen 0.0.0.0:8080` on machine 1, with a token in `TIE_API_KEY`. All settings of [the server](../server/README.md) work here.
- **Without a terminal,** in a service for example, there is no code. Give every machine the same file: `head -c 32 /dev/urandom > key`, then `--key key` in both commands.
- **If machine 2 stays at "waiting for machine 1",** port 7070 is closed, or `--at` is an address that it can't reach.
- **If memory has no room for a context of 8,192 tokens,** the line `ready:` says how long it is. All machines take the one that the machine with the least memory has room for.
- **On one machine,** `tie serve model.gguf` says so when the model doesn't fit, and how many machines like this one it takes if it can be split.
- **To end it,** press Ctrl-C on each. If one machine goes, the others wait until it is back.

### The server's settings

`tie serve` sets these for you. In a container, or with a server that you start yourself, set them on every machine, with the same model and otherwise the same settings. `TIE_SPLITTING=0` refuses them all:

| Setting | |
|---|---|
| `TIE_SPLIT` | this machine's number, and how many there are: `1/2` and `2/2` |
| `TIE_SPLIT_AT` | machine 1's address, the same on every machine, with a port if it isn't 7070. It tells the others each other's addresses |
| `TIE_SPLIT_SECRET_FILE` | a file of 32 to 4,096 random bytes, the same on every machine: `head -c 32 /dev/urandom > FILE`. A sentence is refused: it could be guessed |
| `TIE_SPLIT_LISTEN` | where this machine waits for the others. Without it: `TIE_SPLIT_AT`'s port, on all interfaces |

```
TIE_SPLIT=1/2 TIE_SPLIT_AT=10.0.0.1 TIE_SPLIT_SECRET_FILE=/etc/tie/split TIE_MODEL_PATH=... server     # on 10.0.0.1
TIE_SPLIT=2/2 TIE_SPLIT_AT=10.0.0.1 TIE_SPLIT_SECRET_FILE=/etc/tie/split TIE_MODEL_PATH=... server     # on the other one
```

- **Ask machine 1.** The others answer `/healthz` and `/readyz` alone.
- **Everything between the machines is encrypted,** with TLS 1.3. Both ends show a key that is derived from the secret, and take no other. Whoever has the secret can join and read along, so treat it like the token.
- **The machines compare first:** the model's SHA-256, which each computes at the start, [steering](STEERING.md), the engine's own SHA-256 and its arguments, the context that was asked for and the mode. If one differs, machine 1 refuses it before an engine starts, and both logs say what it was. The context is 8,192 tokens unless `TIE_CTX_LEN` says otherwise.
- **When a machine, an engine or a connection ends,** the request ends with an error, `/readyz` says 503, and all machines start over by themselves.
- **No proof:** such a server gives no evidence and signs no receipts, as they would name one machine where several compute. `TIE_ATTEST=1` stops the start.
- No draft model and no second worker.
- **Threads:** from 4 CPUs on, the engine leaves one free, because the server passes on what the engines say to each other.  `TIE_THREADS` sets another number.

### With the engine alone

`--split P/N:FD,FD,..` is what the server gives its engine. Whoever starts the engines opens a connection between each two of them and hands it over as a file descriptor. `P` is this machine's number from 1, `N` the machines, then comes one descriptor for each other machine in order.

| Option | |
|---|---|
| `--split-model HEX` | the model's SHA-256, 64 digits (of a model in several files: [the one over all](#models-in-several-files)). The machines compare it, and refuse each other if it isn't the same everywhere. Without it they compare the model's shape only |
| `--split-wait N` | an engine ends when nothing moves on a connection for `N` seconds (120; 0: never). For the start it's an hour, as others may still load |
| `--split-unencrypted` | allow connections to other addresses than 127.0.0.1, ::1 and UNIX sockets |
| `--split-secret FILE` | needed with it: 32 to 4,096 random bytes that every machine has. Each proves to each that it has them (HMAC-SHA-256), without sending them |

- **What goes wrong ends with a line, not with an answer:** a connection that closes, a machine that hangs, engines out of step, machines that were given different prompts or [steering](STEERING.md), and numbers that changed on their way. Every exchange carries a checksum (CRC-32C). Another context, mode, model or secret is refused before the engine loads the model. When an engine ends after another machine gave it numbers that aren't finite or are far too large, its line names that machine.
- **The engine encrypts nothing.** The secret shows who is there when the engines start, and protects nothing after that: the checksum finds accidents, and somebody in the line can read along and make one that fits. Use the server, or put the connections into a tunnel such as WireGuard.

### What to expect

- **A machine that computes wrong numbers itself** isn't noticed, unless they aren't finite or are far too large.
- **Real files:** the Q4_K_M files of Qwen3.6-35B-A3B, Qwen4-35B-A3B and Gemma 4 26B-A4B gave the bytes of one engine from two on one machine, on x86-64 and on ARM64, in exact mode. Qwen3.6-35B-A3B and Qwen4-35B-A3B also ran on two machines of each kind: the texts of one, in exact and in fast mode (December 31, 2026).
- **The delay of the line decides the speed,** as every token takes many exchanges. Guess-ahead is off, because each machine's clock would decide otherwise; `--guess N` works.

Measured on December 30, 2026 with `tie serve`, two machines of a kind in one zone of us-west-2 against one of them, 8 vCPUs and 16 GB each, fast mode, one request at a time, 1,318 tokens read. The answers of the first three rows are the bytes of one machine; the last model doesn't fit one:

| Machines | Model (Q4_K_M) | reading, tokens/s | writing, tokens/s | network, MB a token |
|---|---|---:|---:|---:|
| c8g.2xlarge (180 µs there and back) | Qwen3-4B | 136 → 93 | 41 → 17 | 4.5 |
| c8g.2xlarge | Qwen3-14B | 42 → 38 | 12.7 → 7.8 | 8.4 |
| c7i.2xlarge (336 µs there and back) | Qwen3-4B | 213 → 114 | 18.8 → 14.5 | 4.5 |
| c7i.2xlarge | Qwen3-32B | 23 on two | 2.9 on two | 18.7 |

The same with mixtures of experts, December 31, 2026, 8 vCPUs and 64 GB each, Unsloth's UD-Q4_K_M files:

| Machines | Model | reading, tokens/s | writing, tokens/s | network, MB a token |
|---|---|---:|---:|---:|
| r8g.2xlarge | Qwen3.6-35B-A3B | 156 → 108 | 40.3 → 20.7 | 4.4 |
| r8g.2xlarge | Qwen4-35B-A3B | 135 → 73 | 33.4 → 15.4 | 7.2 |
| r7i.2xlarge | Qwen3.6-35B-A3B | 132 → 82 | 16.4 → 17.3 | 4.5 |
| r7i.2xlarge | Qwen4-35B-A3B | 101 → 56 | 13.5 → 12.6 | 7.1 |

The engine had a thread on every CPU there.  With one CPU left to the server, as it is now, against that, on two c8g.2xlarge in one zone (262 µs there and back), Qwen3-4B Q4_K_M, the same day (tokens/s, `taskset` for fewer CPUs; with 8 and 4 CPUs two runs each, the texts the same in all):

| CPUs | reading 1,318 tokens | writing | four requests at once, seconds |
|---:|---:|---:|---:|
| 8 | 112 → 111 | 20.1 → 29.8 | 10.9 → 7.4 |
| 4 | 82 → 71 | 16.5 → 21.1 | 14.4 → 11.6 |

With 2 CPUs a free one makes reading a third slower and writing 5 to 10% faster, so the engine takes both.

Measured on the same day with the engine alone and Qwen3-0.6B Q8_0 on two c7i.large in one zone, one thread each, 200 tokens read and 32 written (113 exchanges a pass). The answers were the same bytes every time.

| Line | reading, tokens/s | writing, tokens/s |
|---|---:|---:|
| one machine alone | 302 | 24.9 |
| two, plain | 309 to 313 | 23.6 to 23.8 |
| two, WireGuard | 159 | 17.9 to 18.8 |
| two, 1 ms more delay | 221 | 9.4 |
| two, 10 ms more delay | 63 | 1.6 |
| two, 5% of the packets lost | 38 | 4.7 |

`make test-split`, `make test-split-server`.

## gpt-oss (GGUF)

`general.architecture` = `gpt-oss`: OpenAI's gpt-oss-20b (dim 2880, 24 layers, 64 query heads and 8 KV heads of 64, 32 experts of width 2880 with 4 per token, 201,088 tokens, untied LM head) and gpt-oss-120b (36 layers, 128 experts; the same code path, not run). Both engines (the x86 engine's default build), GGUF only, text only. Apache 2.0 with OpenAI's usage policy ([licenses/README.md](../licenses/README.md)). How the engines read it: [aarch64/DESIGN.md](../aarch64/DESIGN.md#gpt-oss-gpt-oss).

| | gpt-oss (`gpt-oss`) |
|---|---|
| Layers | sliding-window (128 positions) and full attention in turn, the first layer sliding |
| Attention | q, k, v and output biases; a learned sink per head in the softmax; scale 1/8 |
| RoPE | NeoX, base 150,000, YaRN (factor 32 from 4,096 positions, betas 32 / 1, cos and sin times 1 + 0.1 ln 32) |
| Feed-forward | a router with a bias, the top 4 of 32 experts, their weights the softmax of their 4 logits; per expert `swiglu_oai` (gate clamped at 7, up to ±7, gate · sigmoid(1.702 gate) · (up + 1)) with biases on gate, up and down |
| Weights | the experts' MXFP4 rows as they are (one kernel for every mode, exact arithmetic); attention matrices Q8_0; embedding and LM head as Q8_0 rows |
| Pre-tokenizer | `gpt-4o` (o200k), as Phi-4-mini |
| Chat template | harmony: the file's system message (model identity, knowledge cutoff, today's date, `Reasoning: medium`, the channels), `<\|start\|>user<\|message\|>`text`<\|end\|>`, `<\|start\|>assistant`; a reply ends at `<\|return\|>` or `<\|call\|>` |
| Reasoning | the final channel is the answer; `--think` (the server's `think`) also writes the analysis channel between `<think>` and `</think>`, as a Qwen3 reply with thinking; the server takes `reasoning_effort` |

Refused with one line: MXFP4 tensors other than the expert stacks, expert counts or widths past the buffers (256 experts, 16 per token, width 4096), value heads unlike key heads, a missing window or YaRN key, another template. One sequence: no `--slots` or `--batch` (the server runs one request at a time), the KV cache f32 or f16. Tool calls are not offered: a reply that calls a tool ends at `<|call|>`.

Checked under emulation with generated files (`make test-gptoss-a64`, `make test-gptoss-x86`, [TESTING.md](TESTING.md)): token and chat ids, logits at 24 and 700 positions against a NumPy forward pass of llama.cpp's graph, MXFP4 edge cases (subnormal scales, zero blocks, widths with no whole group of four blocks), the same bytes from the x86 engine (AVX-512 VNNI and AVX2 kernels) and the ARM64 exact and run-time builds at 1 and 3 threads, prompts read in chunks or one token at a time, refusals.

On the real `ggml-org/gpt-oss-20b-GGUF` file (`gpt-oss-20b-MXFP4.gguf`, revision 41e8a94, 12,109,566,624 B, sha256 27cd6c43…), against llama.cpp b12855 (llama.cpp's logits at every position through its C API, the engine's along the same tokens with `--dump-all-logits`; the date in the system message fixed with `TIE_DATE`):

- Chat ids equal llama.cpp's on 8 prompts (the file's template rendered by jinja2, tokenized by llama.cpp), raw-text ids on 3 of 4 texts; the fourth holds the text `<|start|>`, which `--raw` reads as text and `llama-tokenize` as the special token.
- 8 chat prompts, 64 greedy tokens: the text equals llama.cpp's on 5 of 8; top-1 agreement 592 of 629 positions, KL mean 3.2e-2, median 6.0e-3 (against llama.cpp without flash attention; 3.4e-2 against its default). llama.cpp with flash attention on and off differs from itself by as much: KL mean 4.3e-2, median 5.4e-3, top-1 70 of 74 on one prompt.
- Exact mode, a 726-token chat prompt and 16 generated tokens: the logits of every step and the tokens are the same bytes on Graviton4 (m8g.4xlarge, exact and run-time builds) and Sapphire Rapids (m7i.4xlarge, AVX-512 VNNI and `--kernel avx2`), at 4 and 16 threads, on GitHub's Neoverse-N2 and AMD EPYC 9V74 runners at 2 and 4 threads, and on an Apple M5 Max (both ARM64 builds, and the x86 engine under Rosetta 2), the prompt read in chunks or one token at a time.
- Speed against llama.cpp at 16 threads ([benchmarks](BENCHMARKS.md#mixtures-of-experts-on-cpus)), prompts and writing: Graviton2 1.5x to 1.7x and 1.3x to 1.6x, Sapphire Rapids 2.7x to 3.2x and 1.2x, Zen 4 2.2x to 2.4x and 1.1x to 1.2x.  The fast modes run the same MXFP4 kernels as exact mode, whose speed is within 6% of theirs.

Through the server: the `gpt-oss-20b-mxfp4` server image, built as linux/arm64 and run under Docker on an Apple Mac with a 16 GB limit, downloaded and checked the file and answered a chat request with `reasoning_effort` low (11.4 GB in use at most). Not run: gpt-oss-120b, speed on AMD and other x86 CPUs, Graviton2/3/5, the server on x86 with real weights, contexts past 20,000 tokens on a CPU, tool calls.

## Format versions

| Version | Written with | Models | Layout |
|---|---|---|---|
| v1 | `--scale-dtype fp32` | Qwen3 | fp32 block scales |
| v2 | `--scale-dtype fp16` (the default) | Qwen3 | fp16 block scales |
| v4 | `--quant q4_0` or `q4_k`, `--embed-quant q4_0` | Qwen3 | upstream's layout for Q4: the 128-byte v2 header with Q4 flags, 0 at offset 112, the projection mask (u32) at offset 120, 124..127 reserved, a uniform layer stride |
| v3, Q4 layout | the same with `--q4-version 3`; what this tree wrote for Q4 before version 4 | Qwen3 | as v4, with the projection mask at offset 112. Read for a transition only |
| v3, Qwen3.5 layout | a Qwen3.5 checkpoint | Qwen3.5 | a 256-byte header and a per-layer descriptor table, see [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md) |

Header offset 112 (u64) in v1, v2, v4 and the Qwen3.5 layout of v3 is the file offset of an untied output head (Q8_0 `[vocab, dim]`, the embedding's row layout, after the final norm, 64-byte aligned; the tied flag clear); 0 with the tied flag means the head is the embedding. Upstream's layout and load checks: the tied flag with an offset, neither, an offset inside the header or not aligned, a head that does not fit the file, and a Q4_0 embedding with an untied head are refused with upstream's lines. The exporter writes an untied head for a checkpoint with `tie_word_embeddings` false (version 4 when it has Q4 layers; `--q4-version 3` and `--embed-quant q4_0` are refused then). In the Qwen3.5 layout the head comes right after the embedding, as upstream's exporter writes it.

Version 4 is upstream's number for Q4 files: its pull request #64 (open) moves Q4 from version 3 to version 4 with the mask at 120, and keeps version 3 for Qwen3.5. The exporter here writes version 4, byte-identical with the files of that pull request's exporter at cecd4bf (`make test-export`). Version 3 Q4 files, which this tree wrote before, still load in both engines here for a transition, and will stop loading; upstream's engine refuses them. Such a file becomes a version 4 file by its header alone: version 4, 0 at 112, the mask at 120. Should the pull request change its layout before it is merged, the exporter follows it.

Version 3 names two layouts: two contributors chose the number independently, and files of both exist. The layer stride in the header (u64 at offset 88) tells them apart: 0 is the Qwen3.5 layout, any other value the Q4 layout. Files of either exporter load unchanged. The Qwen3.5 layout here is upstream's: header and layer-table offsets equal those of upstream's Qwen3.5 pull requests (#5, exporter and format document; #6, x86 kernel, head a790c9b), and `make test-export` requires the exporter's bytes.

| File | `build/asm-llm` (default x86) | `build/asm-llm-qwen35` | ARM binary |
|---|---|---|---|
| v1, v2 | runs | refused | runs |
| v4 | runs | refused as a bad header | runs |
| v1, v2, v4 with an untied head at offset 112 | runs | refused | runs |
| v1, v2, v4, tied flag and a value at offset 112 | refused | refused | refused |
| v3, Q4 layout | runs | refused, one line that names the default build | runs |
| v3, Qwen3.5 layout | refused, one line that names the qwen35 build | runs | runs |
| layer stride 0 with a Q4 flag | refused | refused | refused |
| layer stride with a 256-byte header | refused | refused | refused |

Every refusal is one `error:` line and exit status 2. The messages and the header fields of each layout: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "The two version 3 layouts".

The header stores section offsets, the layer stride and the file size as 64-bit values, so files over 4 GiB need no format change. The Qwen3-4B v2 file is 10.5 MB under 2^32 bytes, its v1 file 240 MB over.

## Export

Qwen3-0.6B, from a single-file checkpoint:

```bash
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
```

Qwen3-1.7B and Qwen3-4B, from sharded checkpoints. The directory holds `config.json`, `tokenizer.json` and `model-0000N-of-0000M.safetensors`; `model.safetensors.index.json` is used when present:

```bash
hf download Qwen/Qwen3-1.7B --include "*.json" "*.safetensors" --local-dir models/qwen3-1.7b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q8_0.asmbin
python3 scripts/export_weights.py --model-dir models/qwen3-4b-bf16 --out models/qwen3-4b-q8_0.asmbin
./build/a64/asm-llm -m models/qwen3-4b-q8_0.asmbin -p "Hello" -n 64
```

Qwen3.5-2B: `scripts/verify_qwen35_real.sh`, given the checkpoint directory with `-d`, exports the model and checks it. Commands: [TESTING.md](TESTING.md#real-weights).

The prebuilt images carry exported weights: `qwen3-0.6b`, `qwen3-1.7b` (1.8 GB of weights) or `qwen3-4b` (4.3 GB) in the tag. See [docker/README.md](../docker/README.md).

## Exporter

`scripts/export_weights.py` is upstream's exporter, extended:

- It reads sharded checkpoints (`model-0000N-of-0000M.safetensors`, with or without the index file).
- It refuses a file whose tensors share bytes or don't have the bytes of their shape, and a safetensors header or index of more than 32 MiB.
- It quantizes a block of rows at a time: peak RSS 148 MB on a full-size random-weight 4B checkpoint. Qwen's real tokenizer adds some tens of MB.
- It needs the output's size in free disk.
- It writes the untied LM head of Qwen3-8B and larger after the final norm (upstream's layout); `make qwen3-8b-check`, part of `make export-check`, holds Qwen3-8B's shapes and file size to upstream's contract.
- Its output for Qwen3-0.6B is byte-identical to upstream's exporter (`make test-export`).
- It writes `.asmbin` v3 for Qwen3.5, with the same shard and streaming support.
- It writes Q4_0 and Q4_K files for Qwen3 with the quantizers of upstream pull request #64; every option gives the same bytes as that exporter (`make test-export`).
- It refuses Q4 on row lengths that do not fit (multiples of 64 for Q4_0, 256 for Q4_K), Q4 with fp32 scales, an importance matrix of another model, and on a Qwen3.5 checkpoint every Q4 option but `--quant q4_0` and `--q8-keep`.
- `--kev DIR` (Qwen3.5 only) merges the LoRA of a Kev checkpoint and writes its head next to the model: [Kev decision models](#kev-decision-models). A plain LoRA only; DoRA, rsLoRA, per-module ranks, biases, trained token rows, an adapter matrix without a base tensor or of another shape, and a head with trained delimiter rows are refused before anything is written. On a fabricated checkpoint the output is byte-identical to an export of the same checkpoint with the adapter merged into its tensors beforehand (`make test-kev-export`).
- For a Qwen3.5 base model whose `tokenizer.json` lacks `<think>` and `</think>` (Qwen3.5-0.8B-Base), the ids come from `tokenizer_config.json`.

## Limits checked at load

Both engines check a model when it loads. A file the engine cannot run, one shorter than its header says or one whose tokenizer tables do not fit the file gives one `error:` line and exit status 2. The checks, their order and their text are upstream's (`model_check` in `shared/transformer.asm`, `scripts/test_model_check.py`), with the Q4 and Qwen3.5 checks of this repository added, and are the same on both engines.

A GGUF file goes through the GGUF loader's own checks ([GGUF](#gguf)), and on the x86 engine the image built from it then through these, as an `.asmbin` does. The x86 loader also refuses a vocabulary of 2^20 tokens or more (`error: GGUF tokenizer: more tokens than the tokenizer tables hold`; its token hash has 2^21 slots).

Qwen3 files (v1, v2):

- tied embeddings and the QK-norm flag present;
- `dim` and `hidden_dim` multiples of 32; head_dim a multiple of 32;
- `n_heads` a multiple of `n_kv_heads`;
- no matrix row longer than 32,768 values (`dim`, `hidden_dim`, `n_heads * head_dim`): Qwen3-32B's 25,600 and Qwen2.5-7B's 18,944 fit;
- at most 255 layers;
- a vocabulary that holds the Qwen3 special tokens;
- every tensor inside the file;
- the tokenizer section inside the file: its header, its four tables, token offsets that do not descend and end inside the token bytes (Qwen3.5 files too).

Qwen3 files with Q4 weights (v3, Q4 layout), in addition:

- fp16 scales; q, k, v all Q4 or none, gate and up likewise;
- row lengths of Q4_0 matrices multiples of 64, of Q4_K matrices multiples of 256.

Qwen3.5 files (v3, Qwen3.5 layout):

- the Gated DeltaNet kernels handle a head dim of 128, at most 64 value heads, a whole number of value heads per key head and a conv kernel of 4;
- an untied output head at header offset 112 (Q8_0 `[vocab, dim]`, written right after the embedding by the exporter), as upstream's v3 has it;
- rotary dims a multiple of 16;
- token ids and the sampling limit inside the vocabulary;
- every tensor of the layer table inside the file.

The messages are listed in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Model shapes and the larger Qwen3 models".

## Tokenizer

Upstream's tokenizer has no regex pre-tokenizer, for Qwen3 and Qwen3.5 alike, and prompts where it matters, such as code, indentation, digits and contractions, tokenize differently from Hugging Face. Both engines here have it (`aarch64/pretok.s`, `shared/pretok.asm`): text is cut into the pieces of the reference's regular expression before BPE, and merges do not cross a piece. It is on by default in every build of both engines (Linux binaries, worker mode and server, the ARM64 bare-metal image); `--no-pretok` turns it off and gives upstream's token ids (bare-metal image: `engine=--no-pretok`). The x86 bare-metal kernel of `02-baremetal-os` does not have it. ARM64 exact mode and the x86 engine give the same bytes with it and without it.

The two model families have different expressions, and the engine uses the one of the model's architecture:

| Architecture | Expression | Selected by |
|---|---|---|
| Qwen3 | `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)\|[^\r\n\p{L}\p{N}]?\p{L}+\|\p{N}\| ?[^\s\p{L}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` | ARM64: an `.asmbin` v1, v2, v4 or v3 with the Q4 layout, or a GGUF file with `general.architecture` = `qwen3`. x86: the default build |
| Qwen3.5 | the same with `[\p{L}\p{M}]+` for `\p{L}+` and `[^\s\p{L}\p{M}\p{N}]+` for `[^\s\p{L}\p{N}]+`: combining marks count as letters | ARM64: an `.asmbin` v3 with the Qwen3.5 layout, or a GGUF file with `general.architecture` = `qwen35`. x86: `build/asm-llm-qwen35`, the only x86 build that reads such a file |

The Qwen3.5 expression is the `pre_tokenizer` of `tokenizer.json` and the `pretokenize_regex` of `tokenizer_config.json` in Qwen/Qwen3.5-0.8B-Base (read from the files). The choice follows the architecture and not the file format, so a GGUF file and the `.asmbin` of the same model get the same token ids. It matters for text with combining marks after or between letters: Devanagari, Bengali, Tamil and Thai vowel signs and tone marks, Arabic and Hebrew points, decomposed accents, emoji variation selectors and keycaps. Qwen3's expression cuts at every mark, Qwen3.5's keeps the word whole. Other text is cut the same way by both.

Checked against Hugging Face `tokenizers` (`make test-pretok-a64`, `make test-pretok-x86`, [TESTING.md](TESTING.md#gguf-targets)):

- Generated models, one per architecture, whose vocabulary makes every piece of 38 short cases a single token, so the ids show each cut: 108 chunks each (93 hand-written cases, 15 chunks of `scripts/eval_texts`), no difference from the reference, for the x86 engines (default build on the Qwen3 file, `build/asm-llm-qwen35` on the Qwen3.5 file) and for the ARM64 exact and fast builds; the Qwen3.5 file as GGUF and as the `.asmbin` made of it. 31 of the 93 cases would get other ids from the other architecture's expression.
- Qwen3.5's real tokenizer: a small model with the vocabulary and merges of Unsloth's `Qwen3.5-2B-Q8_0.gguf` against the `tokenizer.json` of Qwen/Qwen3.5-0.8B-Base used as it is (its 248,044 tokens have the same ids in the GGUF file). 119 chunks, 1505 tokens, no difference, for the x86 Qwen3.5 build (on the `.asmbin`) and the ARM64 exact and fast builds (on the GGUF file; the exact build also on the `.asmbin`). 11 of the cases are not in NFC; those are compared with the same tokenizer without its normalizer, and their normalized forms with the whole tokenizer. With this vocabulary 9 cases (Devanagari, Thai, Tamil and Bengali, Arabic with points) get other ids from Qwen3's expression; decomposed Latin accents and emoji sequences are cut differently but end in the same tokens, because the vocabulary has no merge across those cuts.
- Qwen3's real vocabulary (a small model with the vocabulary of the stock `Qwen3-0.6B-Q8_0.gguf`; the reference is built from it with Qwen3's expression, no Qwen3 `tokenizer.json` was at hand): 108 chunks, 1443 tokens, no difference, x86 default build and ARM64 exact and fast builds; here 5 cases would differ under Qwen3.5's expression.

Prompts of more bytes than the token buffer: BPE starts with one token per byte, and the prompt buffer has room for the larger of 8192 tokens (`MAX_PROMPT_TOKENS`) and the context. A piece of text with more bytes than the room left for its tokens (without the pre-tokenizer the whole prompt is one piece; with it, one long word) is merged by the same loop in a work buffer with room for a whole request (1 MiB, and with a context above 65,536 tokens 16 bytes for each), and its tokens are copied if they fit, so the ids are those of BPE with room for every byte.  From 64 bytes on, a piece takes its merges from a tree of the pairs that are left, in the same order, so the time grows with its length and not with its square. The same holds for the chat template of a Llama 3.x or Qwen2 GGUF file (both engines). A prompt whose tokens do not fit is refused with `error: prompt too long` and exit status 3, also as the `-p` turn of `--chat`. Earlier builds, like upstream's engine, cut such a piece at the room without a word: without the pre-tokenizer, all text past byte 8192 (8176 with the chat template). The worker refuses a text segment whose tokens do not fit in the slots left and a chat segment with more bytes than them (error 8, prompt too long); one request is at most 1 MiB, which bounds its work, and a SentencePiece text of that length has room too (its scratch memory, 67 bytes for each byte of text, is used as far as a text needs it); a chat segment whose text does not fit in what a GGUF file's template leaves it gets the same error. Checked by `make test-long-prompt-x86` and `test-long-prompt-a64` ([TESTING.md](TESTING.md#gguf-targets)). Merging a piece takes time quadratic in its length: about 10 seconds for a 128 KiB prompt without the pre-tokenizer on one x86 core. Apart from this, a prompt of more tokens than the context (`-c`, default 2048) is still cut to the context before it is read, with no message (`run_tokens`, both engines; the e2e cases `*-prompt-exceeds-ctx` record it): raise `-c` for long prompts. `--chat` is the exception: a turn of more tokens than the context is refused with the same message and the conversation kept (its `-p` turn: exit status 3), and so is a line of more than 65,535 bytes or with a NUL byte (`error: chat line too long`); lines are read whole however the reads split them (both engines, checked by the same two targets).

Not covered, for both architectures: NFC normalization of the text (the reference normalizes first, so a decomposed accent that has a composed form reaches its pre-tokenizer composed; the engines take the text as it is) and special tokens written inside the text, which the reference takes out before this step.

## Memory

The loader reads the weights into memory once, in the layout the selected kernel uses, so the resident size is about the file size for every kernel, plus the KV cache as the context fills, plus a few MB. With prompts read in chunks (Qwen3, Q8_0, Q4_0 or Q4_K weights, the default) the 31 extra chunk sequences each have an arena of activation buffers, without a KV cache: at most one 2 MiB huge page each for Qwen3-0.6B at `-c 2048` (`make test-rss-a64` and `make test-q4-rss-a64` check the bound). Slots 1 to 15 of them also get a KV cache each, as large as the model's own; it stays unmapped until a worker's `--slots` uses it, and each busy slot then adds its KV cache as its context fills. The file is not mapped (except the tokenizer's merge table).

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---:|---:|---:|
| KV cache per position | 224 KiB | 224 KiB | 288 KiB |
| KV cache at the engine's default, `-c 2048` | 448 MiB | 448 MiB | 576 MiB |
| KV cache at the server's default, `TIE_CTX_LEN=8192` | 1.75 GiB | 1.75 GiB | 2.25 GiB |
| Estimate, full context of 2048 | 1.1 GB | 2.3 GB | 4.9 GB |
| Measured on Graviton with the file mapped, short prompt, kernel without a copy | 0.63 GB (631 MB) | 1.8 GB | 4.2 GB |
| The same, kernel that copied the weights | 0.85 GB (849 MB) | 2.2 GB | 4.7 GB |

The server's 8,192 tokens take 2.25 GiB a slot with Qwen3-8B, 2 GiB with Llama 3.1 8B and Mistral 7B, 1.5 GiB with Qwen3-30B-A3B, 768 MiB with gpt-oss-20b, 512 MiB with Qwen3.5-4B, and 320 MiB with Qwen3.5-35B-A3B, 3.6-35B-A3B and Qwen4-35B-A3B, once a request fills them.  Where less memory is free, the engine takes a shorter context ([USAGE.md](USAGE.md#context-length)).

The KV figures are for 32-bit floats (exact mode); `--kv f16`, the default with `--fast` and `--fast-prompt`, halves them, and `--kv q8` takes 17/64 of them. Peak RSS after a 6,100-token prompt at `-c 8192` on c7i.4xlarge, `--kv f32` / `--kv f16`: Qwen3-0.6B Q8_0 2.08 / 1.40 GB, Qwen3-1.7B Q8_0 3.25 / 2.57 GB, Mistral-7B Q4_K_M 6.69 / 5.83 GB, Qwen3-8B Q8_0 10.44 / 9.56 GB (c7a within 0.01 GB).

Qwen3-8B, 14B and 32B as Q8_0 GGUF files (8.71, 15.70 and 34.82 GB): the KV cache takes 288, 320 and 512 KiB per position, 2 GiB for 32B at a context of 4096. Measured peak RSS of a one-token run on Graviton4: 8.73, 15.72 and 34.84 GB; on Sapphire Rapids 9.39 GB (8B) and 16.55 GB (14B). Llama-3.1-8B: 8.57 GB (ARM), 9.12 GB (x86); Qwen2.5-7B: 8.12 GB and 8.70 GB ([BENCHMARKS.md](BENCHMARKS.md#graviton4-and-sapphire-rapids-qwen3-8b-to-32b-llama-31-8b-qwen25-7b)). 32B ran on a 128 GiB r8g.4xlarge; a 64 GB machine should hold it with a few GB of KV cache, not tried.

The two measured rows are from before the loader, when the file was mapped and some kernels worked on a copy that kept the embedding resident twice. With the loader every kernel should be at the first of the two; that has been measured under qemu-user on a 74 MB fixture only (peak RSS of an 8-token run: 72.4 MB before and 73.2 MB now for a kernel without a copy, 112.3 MB before and 78.2 MB now for `il16sdot`), not on hardware.

Q4 files: resident memory follows the file size as for Q8_0; the interleaved Q4_K layout of the `q4il` kernel is 2.8% larger than the file's matrices. Peak RSS of an 8-token run on the Gravitons, before the loader: Qwen3-1.7B 2127 MB as Q8_0, 1455 MB as Q4_0, 1476 MB as Q4_K; all sizes in [BENCHMARKS.md](BENCHMARKS.md#graviton-qwen3-with-q4-weights).

The bare-metal image holds the weights once, in the kernels' layouts, with
no copy of the file beside them: the file size plus the KV cache and
activations ([BAREMETAL.md](BAREMETAL.md#boot-timings-and-memory); measured
under QEMU only).

Qwen3.5-2B, peak RSS with a short prompt on Graviton2, before the loader: 2.0 GB with `r1legacy`, 2.6 GB with a kernel that copied the weights.

Container memory settings: [docker/README.md](../docker/README.md#memory).
