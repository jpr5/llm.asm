# Qwen4 (GGUF `qwen4exp`)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0). Text only. On the CPU the family is one module in each engine: `aarch64/qwen4.inc` (ARM64) and `shared/qwen4.inc` (x86-64, the Qwen3.5 build: `make inference MODEL_ARCH=qwen35`), operation for operation, so exact mode gives the same bytes on both. The GPU op layer has its program (`gpu/bm/runtime/ops/families/qwen4.asm`, ops 20-26), which Metal runs in fast and exact mode, the indexer's selection included ([METAL.md](METAL.md#qwen4-the-qwen4-program); exact: the CPU engine's bytes on a full-size file); NVIDIA's A10G, L4 and L40S run it in fast and exact mode, in a context of up to 32,768 tokens ([On an NVIDIA GPU](#on-an-nvidia-gpu)).

## Files

A Qwen4 model is two files:

| File | What | Example |
|---|---|---|
| the model | every tensor but the n-gram table; `general.architecture qwen4exp` | Unsloth's `Qwen4-35B-A3B-GGUF` `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, revision `3260a77d`, 23,664,328,800 B, sha256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| the PLE table | `per_layer_token_embd.weight`, [128, 160,003,584] | the second file of the same split, `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`, IQ4_NL, 11,520,258,240 B, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (the same table as every Unsloth quant up to UD-Q4_K_XL; `engram/` there has it as Q8_0, Q5_1 and BF16 too) |

```
asm-llm -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf -p "..."
```

With both files in one folder, `-m` and the first one are enough ([models in several files](MODELS.md#models-in-several-files)).

Unsloth's UD-Q4_K_M mixes types by layer: the experts' gate and up are IQ4_XS in layers 0-7, Q4_K in 8-31 and Q5_K from 32 on, their down Q5_K or Q6_K; almost everything else is Q8_0, the embedding Q5_K. The CPU engines read all of them ([tensor types](MODELS.md#tensor-types)); Q4_K layers stay Q4_K, the rest becomes Q8_0 rows, so the weights take 28.7 GiB of memory. These two files run on both engines ([Checked](#checked)). Metal has no rows for IQ4_XS matrices and needs a file without them; NVIDIA GPUs read IQ4_XS experts, but not this file's Q5_K ones ([On an NVIDIA GPU](#on-an-nvidia-gpu)).

`--ple` is llama.cpp's flag for the same thing. The engine maps the table read-only and reads 16 rows of 128 values per token (rows of any type that the engine reads and that 128 is a multiple of: IQ4_NL, Q8_0, Q4_0, Q5_0, Q5_1, BF16 and so on; the header and every head's rows are checked against the file). A file that has the table itself, as many of the community's do, needs no `--ple`. A model without its table stops the engine with one line saying so, and so does a table in both files.

While it loads the model, the engine has the kernel read the whole table into the page cache, when at least twice the table's size of memory is free (`ple_warm`).  A start with the table not yet in memory therefore takes as long as the disk needs for 11.5 GB more.  On a machine with less memory its rows come from the disk as the tokens need them: a chunk's are asked for together, and with them those of the next chunk, which arrive while the engine computes (`ple_ahead`).  UD-Q4_K_M in fast mode with 31 GB of memory allowed, the table on the machine's own NVMe disk, 16 threads, prompts that the engine hadn't seen, tokens a second, December 31, 2026:

| Prompt | Granite Rapids (m8id.4xlarge), before | now | table in memory | Graviton4 (m8gd.4xlarge), before | now | table in memory |
|---|---|---|---|---|---|---|
| 324 tokens | 187 | 236 | 241 | 269 | 270 | 274 |
| 1,185 | 192 | 244 | 250 | 269 | 270 | 270 |
| 4,727 | 184 | 237 | 241 | 243 | 244 | 247 |

(On ARM64 the threads read the rows of a chunk's tokens side by side before, too.)  What a disk gives stays the limit: those 4,727 tokens read 73,000 pages, for which a network disk with 3,000 reads a second needs 24 s.

A model's file is asked for ahead, too, while its weights are converted (`shared/load_ahead.inc`, `aarch64/load_ahead.inc`), once its first pieces show that it comes from a disk.

Through the server the table is `-ple` / `TIE_PLE_PATH` ([server/README.md](../server/README.md)). It is checked at start, downloaded and measured as the model is. The container row `qwen4-35b-a3b-ud-q4_k_m` pins both files ([DISTRIBUTION.md](DISTRIBUTION.md#rows-past-a-hosted-runner)).

## The model

`general.architecture qwen4exp`: dim 2048, 40 layers (and one MTP block, `blk.40`, `nextn_predict_layers` 1, which only [drafting](#drafting) runs), vocabulary 248,320 (Qwen3.5's tokenizer, `tokenizer.ggml.pre qwen4` = Qwen3.5's expression).

- **Hyper-connections.** The residual is 4 streams of 2048 (`hyper_connection.count` 4). Before each token mixer and each MoE, and before the LM head, a mixer: `xn_s = rmsnorm(res_s, norm_s)`; `[lo | inj] = W_down_inject xn / 4` (8192 -> 256 + 4; the head's has no inject rows); `gate = W_up silu(lo)` (256 -> 8192); `x = mean_s(xn_s sigmoid(gate_s))`; after the block `res_s += 2 sigmoid(inj_s) out`. There are no other norms (no `attn_norm`, `post_attention_norm`, `output_norm`).
- **Gated DeltaNet** in 30 layers (3 of every 4), Qwen3.6's with two differences: `attn_qkv_gate` ([qkv | z] in one tensor), `ssm_beta_alpha` (32 beta rows, then 32 alpha rows), and the output gate `sigmoid(z)` in place of `silu(z)`.
- **Gated attention** in every 4th layer, Qwen3.6's (16 heads / 2 KV heads of 256, q and its gate interleaved per head in `attn_q`, q / k norms, RoPE on 64 dims, base 1e7), with a **sparse-attention indexer**: `k_proj` (BF16, 2048 -> 128) per cell; per block of 4 cells (`compress_ratios` 4) a pooled key `rope(rmsnorm(mean of the 4), k_norm)` at the block's first position; once more than `top_k / 4` = 512 blocks are complete (2051 tokens), the query `rope(rmsnorm(q_proj x))` (4 heads of 128) scores each block `sum_h relu(q_h . k)`, and attention reads the 512 best blocks (larger score, then the earlier block) and the incomplete tail, in position order. Below 2051 tokens it reads every cell, as dense attention.
- **PLE (n-gram embeddings)** at layer 1, before its mixer: per token the window `t, t-1, t-2` (an EOS, `ple.eos_token_id` 248044, or the sequence start ends it: EOS from there on); for n-gram sizes 2 and 3, `m = (t m_0) ^ (t_1 m_1) [^ (t_2 m_2)]` (64-bit products, `ple.layer_multipliers`), 8 heads per size: row `m mod vocab_h + offset_h` of the table (`ple.head_vocab_sizes`, `ple.head_offsets`); the 16 rows are `e` (2048). `key = W_key e` (8192), `value = W_value e` (2048); per stream `s = rmsnorm(key_s) . rmsnorm(res_s) / sqrt(2048)`, `gate_s = sigmoid(sgn(s) sqrt(max(|s|, 1e-6)))`, `g_s = gate_s value`; `c = silu(conv(rmsnorm(g, norm_conv)))`, a depthwise causal convolution over 8192 channels, kernel 4, dilation 3 (positions `p - 9, p - 6, p - 3, p`); `res += g + c`.
- **Experts**: Qwen3.6's (256 of width 512, 8 per token, softmax router, renormalised; a shared expert of 512 with its sigmoid gate).
- **Chat**: the file's template with thinking off: `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think></think>` (`arch_tpls` 18), end of turn `<|im_end|>`. Thinking on is not offered yet. The engine knows the template by its text's FNV-1a hash: that of Unsloth's files, and a second text that writes the same turns.

A file may store the joined matrices each by itself, as Qwen3.8-Flash-Next's do: `attn_qkv` and `attn_gate`, `ssm_beta` and `ssm_alpha`, `hc_*_down` and `hc_*_inject`.  The loaders take a joined tensor for two, so both forms go the same way, and the same numbers give the same bytes (`aarch64/tests/same_model_test.py`).  In exact mode down and inject are one matrix: Q4_K if both are, else both as Q8_0 rows.

The math follows llama.cpp `src/models/qwen4exp.cpp` (commit 3f4c934) and upstream's NumPy reference (`qwen4_ref.py`, in upstream's GPU tree).

## How the ARM engine runs it

`aarch64/qwen4.inc` holds the family: its own one-token forward pass (`qwen4_forward`), the prompt-chunk steps around the mixers (`q4_tb`, `q4_phase`), the PLE table (`ple_open`, `ple_row` in `ple.inc`), the indexer (`q4_idx_key`, `q4_idx_sel`, `q4_gather_att`; in a prompt's chunk `q4_tb_keys`, `q4_pick`, `ga_attend_lists`). It reuses Qwen3.6's DeltaNet layer, attention kernels and MoE (`deltanet_layer`, `ga_attend`, `moe_ffn`, `tfb_moe`) and the batched prompt-chunk path (`transformer_forward_batch`, whose norm phases it replaces). What it adds elsewhere, all behind `g_q4_on`:

- `gguf.s`: `qwen4exp` read as `qwen35moe` with its own keys (`g_q4k`, checked by `gg_q4_check`), its tensors into `q4_lt` (`gg_plan_q4`, `gg_plan_q4g`), `attn_qkv_gate` and `ssm_beta_alpha`, no norms, the MTP block as the row behind the layers (`gg_mtp_is`; `--guess-layer off`: left out), the template;
- `transformer.s`: `transformer_forward` -> `qwen4_forward`; `tfb_prefill` -> `qwen4_prefill`; `Q4_TB` at the four norm phases of `transformer_forward_batch`; phase `PH_Q4`; the DeltaNet output gate `sigmoid(z)` (one token and chunks); one sequence (`tfb_setup` refuses batched decode);
- `main.s`: `--ple FILE`; `arch.s`: template 18.

Weights: Q8_0 and Q4_K as the file has them; Q6_K (attn_qkv_gate, `hc_ffn_down_inject`, `ffn_down_exps`, the shared expert's down, `attn_v`, `output`) become Q8_0 rows in exact mode as for Qwen3.6; BF16 (the indexer) and the Q4_K embedding (a lookup table: the head is untied) become Q8_0 rows; `ssm_beta_alpha` float32 rows; `ple_conv1d` F16 as float32.

Prompts: chunks through `transformer_forward_batch`. Past position 2050 each token of a chunk attends its own cells: the queries are one batched matrix (`q4_tb_keys`), the tokens score the blocks that are complete at their own positions and pick theirs side by side (`q4_pick`), and `ga_block_range` goes over each token's list, whose rows it copies together 32 at a time. Up to eight query heads of one key head share a row, so the bytes are those of one token at a time.

### Exact mode

The new steps, in the contract's terms (every one the same on ARM and x86 by construction: the existing primitives, or one rounding per step in a fixed order):

- the mixer: `rmsnorm_avx2` per stream; the two matrices through the engine's matmuls (8-bit inputs); `* (1/hc)` (`scale_f32_avx2`, 1/hc a float division); `w_s = 2 * (float)(1 / (1 + exp_f64(-v)))`; `silu_mul_avx2` (times 1.0); `sigmoid_mul_avx2`; the mean as `((x_0 + x_1) + x_2) + x_3` (`vec_add_avx2`) then `* (1/hc)`;
- the combine: per element `res + (w * out)`, the product rounded, then the sum;
- PLE: a table row is `(float)d * kvalue` per value (IQ4_NL; `d * q` for Q8_0); `dot_f32_avx2`; `* (1/sqrtf(2048))`; `sqrtf`; the gate as the mixer's sigmoid; `conv4_step_avx2` on the history of `pos mod 3`; `silu_mul_avx2`; `(g + c)`, then `res + that`;
- the indexer: the pooled key as `((r_0 + r_1) + r_2) + r_3`, `* 0.25`, `rmsnorm_avx2`, `rope_apply_avx2`; scores `dot_f32_avx2` per head, `relu`, summed over the heads in order from 0.0; the top blocks by (score descending, block ascending); attention over the gathered cells is `ga_attend`'s.

Exact mode gives the same bytes at every thread count, prompts in chunks or one token at a time (checked below).

## How the x86 engine runs it

`shared/qwen4.inc` is the ARM module's code on the x86 engine's primitives (the same names, the same arithmetic): `qwen4_forward`, the PLE table (`ple_open`, `ple_row` in `ple.inc`), the indexer (`q4_idx_key`, `q4_idx_sel`, `q4_gather_att`), the mixers (`q4_mix_one`). It reuses the Qwen3.5 build's DeltaNet layer, `q35_mm` (the layer's projections by their weight types), `ga_attend` and `moe_ffn`. In a prompt chunk the mixers' steps between two matrices (norms, gates, the streams' update) run once for all of the chunk's tokens, across the pool (`q4_pj`). The indexer's gathered cells stand for the paged KV cache meanwhile: their K and V rows copied, by all threads (`q4_gather_rows`, on ARM too), to a buffer laid out as the cache is, its own block table, head stride and V offset in `g_ctx` for the one `ga_attend`. What it adds elsewhere, all behind `g_q4_on`:

- `gguf.asm`: `qwen4exp` read as `qwen35moe` with its own keys (`g_q4k`, `gg_q4_check`), the image's Qwen3.5 layer table with zeros in the norms' places, `attn_qkv_gate` and `ssm_beta_alpha` each as the two matrices that Qwen3.5 has (`gg_unfuse`); the family's own tensors after the LM head (`gg_walk_q4`, addresses into `q4_lt`, `g_q4g`); the MTP block as the row behind the layers (`gg_mtp_is`; `--guess-layer off`: left out); the template by its hash;
- `transformer.asm`: `transformer_forward` -> `qwen4_forward`; `transformer_prefill`: chunks of up to 128 tokens through `q35b_chunk`, one of them ending at position 2050, where the selection starts; the DeltaNet output gate `sigmoid(z)`; `q35b_mm_run` and `q35b_size` for the family's matrices;
- `tokenizer.asm`: the system turn (reasoning effort off) and `<think></think>` after `assistant\n`; `main.asm`: `--ple FILE`.

Prompt chunks are the Qwen3.5 build's: each token of a chunk runs `qwen4_forward` as a coroutine on its own buffers, and every matrix of the family parks (`q4_mm`, kind `Q4MM_KIND` + its weight type) until the chunk's tokens are all there, then runs once over them (the batched kernels, each row the one-token kernel's in exact mode); what a token keeps across those matrices (its streams, normed streams, gates, `w`, PLE rows) is in its slot's rows.

Past position 2050 each token of a chunk selects its own cells: the queries are one batched matrix, then the tokens' scores and selections run side by side (`q4_idx_pick`). Their attention reads the selected rows where they lie in the cache (`shared/att_heads.inc`): an item is one key head, up to 512 of a token's cells and all the queries that share the key head, and the same rows for the chunk's next token come from the thread's own cache. Files with an odd number of queries for a key (none that we know) go one token at a time from there. Weights as on ARM: Q4_K kept, Q8_0 rows for the rest.

## Qwen3.8-Flash-Next

[Its files](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) are of the same architecture, larger: dim 2560, 48 layers, 512 experts of 640 and ten of them for a token, 48 value heads, an n-gram table of 320,001,536 rows of 160 values.  They have Qwen3.8's chat template, name no list of the layers' kinds (`attention.recurrent_layers`: the engine goes by `full_attention_interval`), and store the matrices that Qwen4-35B-A3B's have joined each by itself.  `-m` and the first file are enough:

```
asm-llm -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf -p "..."
```

UD-IQ4_XS is 94 GB, of which the table takes 29.  The experts are in six types (IQ3_XXS, IQ4_XS, IQ4_NL, IQ2_S, Q5_0 and Q2_0 in the down matrices), all of which become Q8_0 rows, so the engine needs about 125 GiB of memory beside the mapped table: a machine with 256 GB.  A start takes about two minutes on a Graviton4, for the rows are made then.

The real file on a Graviton4 (r8g.8xlarge) and a Sapphire Rapids (r7i.8xlarge), December 31, 2026: in exact mode the same bytes on both, 17 prompts of 18 to 8,192 tokens with 1,195 tokens written after them, each with the 20 likeliest and their log-probabilities.

Against the unrounded model (this file's own weights in binary32, the KL distance over its 400 likeliest tokens, 300 positions of a text): exact mode 0.0063, llama.cpp 0.0077 on the same file; the first choice is the unrounded model's at 296 and at 294 of them.

## On an NVIDIA GPU

In the GPU container ([gpu/README.md](../gpu/README.md#the-gpu-container)), in fast mode, and on an A10G, an L4 or an L40S in exact mode too, where its logits were the CPU engine's bytes ([GPU-OPS.md](GPU-OPS.md#qwen4-in-exact-mode)).  On an RTX PRO 4500 Blackwell it runs in both modes and gave its recorded answers ([more](GPU-OPS.md#qwen4-on-blackwell)); other Blackwell cards refuse it.  Exact mode refuses to start on other GPUs, which it hasn't run on.  The file to use is Unsloth's UD-IQ4_XS, both shards at revision `3260a77d`:

| File | Bytes | sha256 |
|---|---|---|
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, the model | 20,516,282,464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, the PLE table | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

The table stays in the host's memory, 16 rows read per token.  The rest takes 19.5 GiB on the card.

Other files of that repository, from their headers:

| File | On the GPU |
|---|---|
| UD-Q4_K_S (22.7 GB) | does not start: the engine has no kernel for its IQ4_NL embedding |
| UD-Q4_K_M (23.7 GB) | runs in both modes on an L40S and an RTX PRO 4500 Blackwell (below) |

`tie build --gpu` reads the header and refuses a file that it has no kernels for, naming the tensor.

UD-Q4_K_M has experts in three types of gates and ups (IQ4_XS, Q4_K, Q5_K) and two of downs (Q5_K, Q6_K), and nearly every other matrix in Q8_0.  Both cards, December 31, 2026, drivers 595, medians, beside llama.cpp v1.2.0 with its faster `-ub`:

| | Reads 512 tokens | 2,048 | 8,000 | Writes |
|---|---|---|---|---|
| L40S | 7,401 tokens/s | 8,738 | 8,494 | 145.6 tokens/s |
| RTX PRO 4500 | 4,835 | 6,093 | 5,950 | 138.0 |
| llama.cpp on the RTX PRO 4500 | 5,460 | 6,327 | 6,376 | 139.7 |

Fast mode against exact mode, prompts of 100 to 2,020 tokens in one chunk and the rest up to 2,148 behind each: a KL divergence of 0.003 to 0.04 on the L40S (made-up tokens; another first choice at 3 places of 32) and of 0.0001 to 0.07 on the RTX PRO 4500 (a text; the same first choice at all 32).

Run on an A10G (AWS g5.2xlarge, 32 GB of memory, driver 610.43.02, December 23, 2026) with `docker run --gpus all`, both files mounted:

- Eight conversations, greedy: all answered sensibly, four of them word for word as the exact CPU engine on the same files.  The other four say the same in other words, from the first words on in three.
- 40 `/v1/decide` questions about five texts: the same choice as the exact CPU engine in all 40, no probability more than 0.025 away.
- Two fresh starts gave the same bytes, answers and probabilities.
- 1,400 to 1,490 tokens/s on a 512-token prompt, 106 tokens/s writing.  The engine is ready in 5 s when the file is in the page cache, in 46 s when it is read from local disk.
- The context was 2,048 tokens then: an answer ends when it is full.

*Longer contexts:* on an L40S the engine takes 32,768 tokens by itself in both modes, the most it runs this model with.  On an RTX PRO 4500 Blackwell it does the same.  On a card of 24 GB it takes what fits: on an A10G 28,672 in fast mode and 14,848 in exact mode, on an L4 27,648 and 14,336.  `TIE_CTX_LEN` can ask for up to 32,768 there, as far as the card's free memory holds them.  In the test program 32,768 took 21,423 MiB of such a card's memory in fast mode and 22,159 MiB in exact mode.  Speeds: [GPU-OPS.md](GPU-OPS.md#qwen4-in-exact-mode).

How close fast mode is, over 4,096 tokens of wikitext-2 in sequences of 512 (scored: positions 256 to 510, 2,040 in all; TIE's prompt 256 tokens, then a token at a time).  KL and agreement are against a float32 run of the same file (upstream's NumPy reference, every weight dequantized, nothing else rounded):

| Engine | Perplexity | KL, mean | median | 99th percentile | over 0.5 | Same first choice |
|---|---|---|---|---|---|---|
| float32 | 7.219 | | | | | |
| TIE on the A10G, fast mode | 7.200 | 0.026 | 0.007 | 0.29 | 8 | 94.2% |
| llama.cpp (3f4c934) on the A10G, CUDA | 7.207 | 0.024 | 0.008 | 0.24 | 4 | 94.7% |
| TIE on the CPU, exact mode | 7.207 | 0.029 | 0.008 | 0.32 | 10 | 94.6% |
| llama.cpp on the CPU | 7.225 | 0.044 | 0.014 | 0.42 | 17 | 91.6% |

- TIE and llama.cpp on the GPU are equally close within this sample's error: the difference in mean KL is 0.002, its 95% interval -0.001 to 0.006.  TIE's fast mode on this CPU (AVX-512 VNNI) gave exact mode's numbers.
- After prompt chunks of 16 tokens (248 positions): mean KL 0.025, 99th percentile 0.25.
- At single positions every engine can be far off: the largest KL is 2.1 for TIE on the GPU, 1.6 for llama.cpp there, 3.1 for TIE on the CPU, 3.5 for llama.cpp on the CPU.  The model picks 8 of 256 experts per layer and token, and the 8th and 9th are often nearly tied (router logits less than 0.01 apart in 21% of the choices).  The GPU's roundings, put into the float32 run, change the set in 30% of them.
- At one such position, a chat's first word, float32 gives a word 0.94, the CPU 0.93 and the GPU 0.28 (KL 0.99).  Random noise of 0.1% on each matrix product changes as many expert sets there and moves the KL by up to 0.5, 0.2% by up to 2.6.  With the experts float32 chose, the GPU's roundings leave a KL of 0.0002.

Fast mode against exact mode, a token at a time, on two harder texts (an L4, December 24, 2026).  llama.cpp v1.2.0 ran the same tokens on an ARM CPU, once with its usual kernels and once without its repacked weights:

| | A piece of [EXACT.md](EXACT.md), 2,040 tokens: KL, mean | median | Same first choice | Eight answers of the model with their questions, 1,788 tokens: KL, mean | median | Same first choice |
|---|---|---|---|---|---|---|
| exact mode to TIE's fast mode | 0.215 | 0.048 | 82.9% | 0.090 | 0.001 | 93.0% |
| exact mode to llama.cpp | 0.243 | 0.068 | 81.2% | 0.109 | 0.003 | 92.4% |
| llama.cpp to its other kernels | 0.171 | 0.053 | 83.7% | | | |

So this model turns small roundings into larger differences than others do, in every engine, and more so on a text it finds hard: the first one, tables run together, costs it 4.1 nats a token.  In chats its fast mode may choose other words from the first one on.  Use exact mode where the answer has to be the same.

## Drafting

Qwen4's files have a small extra layer that guesses the token after the next one (`blk.40`, `nextn_predict_layers` 1; the MTP block, for multi-token prediction).  With it an engine can run several tokens in one pass.  A right guess saves a step.  A wrong one costs some time and nothing else.

**The CPU engines** use it by default, where it pays, for the request that they are writing: up to three guesses in a pass, beside those copied from the text.  `--guess-layer off` leaves it out ([USAGE.md](USAGE.md#the-models-own-guessing-layer)).  What follows, up to "[On the CPU engines](#on-the-cpu-engines)", is about NVIDIA cards, but for the block itself.

**The GPU container does it by itself**; `TIE_DRAFT=0` turns it off (words such as `off` and `no` do too; a value that is neither yes nor no stops the start).  In `tieops` `TIE_DRAFT=1` turns it on.  It has run on an A10G, an L4, an L40S and an RTX PRO 4500.  A file without the block, or with one whose types have no kernel, runs as before, and a line says so.  Files of Qwen3.5, 3.6 and 3.8 with such a layer ([which](MODELS.md#files-with-a-guessing-layer)) do the same ([below](#qwen35-36-and-38-with-drafts)).  The kernels for the A10G, L4, L40S and Blackwell cards have it; on Blackwell not in confidential mode.  AMD and Metal don't.

**The answers don't change.**  The engine still takes one token and gives the scores for the next.  With drafting it computes the scores after the guess in the same pass.  When the server's next token is the one guessed, they are the answer.  When it isn't, they are thrown away, and the token runs as always.  So it makes no difference to a token or its probability whether the server takes the best token or draws one, and a receipt doesn't mention drafts.

### The block

It reads the four streams after the last layer at position `p` (`H`, 4 x 2048, before the head's mixer) and the token `t` at `p + 1`, and gives scores for the token at `p + 2`:

    e   = rmsnorm(embedding(t), enorm)
    h_s = rmsnorm(H_s, hnorm_s)                 each of the four streams s
    r_s = eh_proj [e | h_s]                     4096 -> 2048, the same matrix for each
    r   = layer(r)                              attention over its own cache, then experts, as layers 0 to 39 have them
    scores = output(mix(r))                     its own mixer (nextn.hc_head_*), the model's output matrix

The indexer's selection and the n-gram table have no part in it.  Unsloth's UD-IQ4_XS file has the block, 566 MiB, its matrices as Q5_K.  It was on the card before too, unused.

This follows vLLM 0.31.0 (`models/qwen4_exp`, Apache-2.0) but for one thing.  vLLM normalises the four streams together.  With each stream normalised by itself the block guessed a little better: on eight recorded answers, 1,364 tokens, it was right on 33 that the other form missed, and wrong on 15 that the other form had.

How often it is right, on those answers (greedy, computed on a CPU): 80%.  On code, sums and data in JSON nine times in ten or more, on a story six in ten.

### A step

1. The block reads the last token's streams and the new token, and guesses the one after it.
2. Under test (`TIE_DRAFT_ROWS=4`) it runs again for two more guesses, on the streams that came out of it and its own guess.
3. The model runs the new token and the guess.  The new token's scores are the step's answer.
4. The next token comes.  If it is the one guessed, its scores are there already, and the one after it is compared with the next guess.  If not, the traces of the tokens behind it are taken back, and step 1 follows.

The engine measures what a step and a pass take on this card, and how often guesses are right in this text, and takes what gives the most tokens for the time: a guess, or none.  Where guesses don't pay it tries again now and then.  In between the block isn't run at all: it goes on later from the tokens that it has read.  So how fast an answer comes depends on that, and never what it says.  Passes of four tokens are a test's: in fast mode they were slower than passes of two on an L40S, and with Qwen3.6-35B-A3B some of them ended with a read outside a buffer there.  The cause was a loop that read its flag too early ([more](GPU-OPS.md#reads-that-come-too-early)); it is mended, and two tokens stay the most, because four were slower.

What the later tokens leave behind:

| State | Taken back |
|---|---|
| keys and values, the indexer's keys | nothing to do: they are written again at that position |
| the DeltaNet layers' states, the convolutions' histories | copied aside between the tokens, copied back |
| the last tokens for the n-gram rows (in the host's memory) | kept and put back |

A prompt's chunks go through the block too, its keys and values alone, 128 positions at a time.

The pass is a decode step's launches for each token, each with buffers of its own, side by side on the card.  No kernel changes, so nothing rounds differently, in exact mode or in fast mode.  Each token waits for the one before it wherever it needs its result: in every layer, before it reads the keys or the state.

The block itself runs on exact mode's kernels in both modes.  Its result is only a guess.  It chooses among the 98,304 most common tokens while the last 64 tokens needed no others, because the whole output matrix takes most of its time.

It takes memory for the block's cache (4 KiB a position), a copy of the recurrent states, and the second token's buffers.

### Checked

`make test-gpu-draft` runs a small file of UD-IQ4_XS's types, with a block, on the emulator (no GPU).  Exact mode's logits are compared with the contract's reference, fast mode's with its own without drafts, both with right and wrong guesses.

On an L4 (AWS g6.xlarge, driver 595, December 24, 2026), Unsloth's UD-IQ4_XS and its table, context 2,048:

- With and without drafts the logits were the same bytes, all 248,320 after a prompt and after each of 47 tokens, in exact and in fast mode.  So were those of the small file, whose guesses are all wrong.
- Eight questions through the server, each once with temperature 0 and once with 0.8 and a seed: the same 16 answers with and without drafts, in both modes.
- In exact mode with drafts, the five recorded requests gave the recorded answers, and three answers of 192 tokens the CPU engine's tokens.
- It took about 110 MiB more of the card's memory.

An A10G (AWS g5.xlarge) and an L40S (g6e.xlarge) passed the same checks on the same day.  On the A10G and the L4 the logits were also the same bytes after a prompt of 1,500 tokens, in both modes.

`tieops`, 192 tokens after a short prompt, the middle of three runs, tokens/s:

| card and text | guesses right (exact) | exact | with drafts | fast | with drafts |
|---|---|---|---|---|---|
| L4: a Python function with tests | 89% | 58.7 | 72.6 | 68.4 | 86.4 |
| a story | 57% | 58.5 | 59.9 | 68.4 | 72.3 |
| A10G: the Python function | 89% | 78.3 | 99.2 | 108.5 | 124.2 |
| the story | 57% | 78.3 | 82.0 | 108.5 | 103.3 |
| L40S: the Python function | 89% | 96.1 | 147.0 | 156.6 | 211.3 |
| the story | 57% | 96.0 | 121.8 | 156.7 | 184.5 |

On December 31, 2026, the same file on an L40S again, with five kinds of text, the logits and the tokens the same bytes with and without drafts:

| L40S | exact | with drafts | fast | with drafts |
|---|---|---|---|---|
| a story | 121.0 | 149.5 | 155.1 | 187.0 |
| new code | 120.8 | 173.1 | 156.9 | 199.9 |
| JSON | 119.4 | 181.9 | 156.7 | 220.9 |
| an edit | 118.8 | 178.0 | 157.1 | 217.4 |
| tool calls | 119.6 | 177.4 | 156.4 | 214.4 |

And on an RTX PRO 4500 Blackwell (AWS g7.2xlarge, `tieops`, 192 tokens, the middle of three runs), the same file and texts, again the same logits and tokens:

| RTX PRO 4500 | exact | with drafts | fast | with drafts |
|---|---|---|---|---|
| a story | 115.4 | 130.1 | 147.2 | 170.0 |
| new code | 115.1 | 156.7 | 146.9 | 181.2 |
| JSON | 113.6 | 164.7 | 146.8 | 189.7 |
| an edit | 113.1 | 162.7 | 147.7 | 188.3 |
| tool calls | 113.9 | 161.1 | 146.3 | 184.1 |

#### Qwen3.5, 3.6 and 3.8 with drafts

The same day, the same L40S and texts (AWS g6e.xlarge, `tieops`, 192 tokens, the middle of three runs, passes of two tokens), tokens/s:

| L40S | Ornith 1.5 9B, exact | with drafts | fast | with drafts | Qwen3.6-35B-A3B, exact | with drafts | fast | with drafts | Qwen3.8-27B, fast | with drafts |
|---|---|---|---|---|---|---|---|---|---|---|
| a story | 91.8 | 115.5 | 124.4 | 144.0 | 149.9 | 195.3 | 188.7 | 228.5 | 41.7 | 51.7 |
| new code | 91.8 | 132.7 | 124.3 | 166.8 | 149.6 | 221.3 | 188.3 | 262.5 | 41.6 | 58.4 |
| JSON | 91.1 | 138.5 | 123.6 | 173.6 | 147.5 | 225.8 | 186.8 | 264.5 | 41.6 | 61.3 |
| an edit | 90.9 | 138.4 | 123.9 | 173.2 | 146.7 | 224.1 | 187.4 | 264.6 | 41.7 | 61.4 |
| tool calls | 91.2 | 134.5 | 123.6 | 167.4 | 147.8 | 220.3 | 186.6 | 256.8 | 41.6 | 60.0 |

The files are Ornith's Q4_K_M and Unsloth's UD-Q4_K_M of the two others (Qwen3.8-27B's has no exact mode on a GPU).  The logits after a prompt and after each of 40 tokens were the same bytes with and without drafts, with right guesses and wrong ones, and so were all tokens.

An RTX PRO 4500 Blackwell (AWS g7.2xlarge) the same day, the same texts.  Qwen3.8-27B here is LM Studio's Q4_K_M:

| RTX PRO 4500 | Ornith 1.5 9B, exact | with drafts | fast | with drafts | Qwen3.6-35B-A3B, exact | with drafts | fast | with drafts | Qwen3.8-27B, fast | with drafts |
|---|---|---|---|---|---|---|---|---|---|---|
| a story | 91.6 | 90.5 | 121.4 | 120.7 | 156.3 | 174.8 | 183.5 | 186.9 | 40.6 | 47.0 |
| new code | 91.6 | 104.7 | 121.9 | 147.5 | 156.0 | 198.0 | 182.9 | 209.5 | 40.8 | 52.7 |
| JSON | 90.6 | 109.0 | 120.3 | 151.0 | 153.2 | 203.3 | 183.0 | 218.7 | 40.6 | 54.7 |
| an edit | 90.4 | 107.4 | 120.3 | 151.6 | 152.2 | 202.2 | 184.4 | 220.0 | 40.7 | 55.0 |
| tool calls | 90.8 | 89.8 | 119.6 | 140.5 | 153.7 | 198.0 | 182.3 | 211.6 | 40.5 | 53.9 |

A pass of two tokens takes about 1.5 to 1.65 steps' time there, so a story, whose guesses are right about half the time, gains little or nothing.  Afterwards the engine learned to try twice at the start of a text and after each pause; the table is from before that.  In exact mode the container's engine gave the CPU engines' recorded answers with Ornith 9B and Qwen3.6-35B-A3B, 5 of 5 each, with drafts and without.

An A10G (AWS g5.xlarge), the same day and texts, Qwen3.6-35B-A3B, fast mode, without drafts and with `TIE_DRAFT=1`: a story 133.7 and 131.8 tokens/s, new code 133.3 and 146.6, JSON 132.9 and 150.4, an edit 133.5 and 151.1, tool calls 132.6 and 146.3; the logits and the tokens were the same bytes.  With Ornith 1.5 9B a pass of two tokens takes nearly as long there as two steps (JSON: 86.8 without, 85.7 with two tokens in each pass), so the engine writes on without drafts after its first try.

On the A10G Qwen4 writes a text that is hard to guess more slowly with drafts in fast mode.  llama.cpp v1.2.0 wrote 66.4 tokens/s on the L4, 97.7 on the A10G and 138.8 on the L40S with the same file, without drafts: compare that with fast mode.

### On the CPU engines

`shared/q4_mtp.inc` and `aarch64/q4_mtp.inc` have what Qwen4's block needs beyond the guessing layer of Qwen3.5 to 3.8 (`mtp.inc`): the four streams going in, and its own mixer behind.  The layer itself runs in the model's own code, as the row behind the 40 layers, on keys and values of its own.  It sees the answer and not the prompt, so reading a prompt takes no longer.

A pass runs the new token and its guesses side by side, as a prompt's tokens, and gives each one's scores.  The DeltaNet states (60 MB) stay as they are behind the new token: the engine keeps what each guess would change there (1 MB), and the next pass applies that for the right ones first.  Of the smaller parts it keeps a copy behind each guess: the convolutions' and the n-gram layer's histories, the raw keys of the indexer's unfinished block and the last tokens.  Pooled keys, keys and values are written again at their places.  So a wrong guess costs no second pass, also in long contexts, where the indexer picks what a token reads.

It takes the memory of the block's weights, of one more layer's keys and values, and less than two more running states.  `-c auto` and `tie check` count them.

Unsloth's UD-Q4_K_M with its table, one request, 16 threads, 200 tokens of a greedy answer, the median of four, tokens/s on December 31, 2026 (five kinds of text from `tests/guess/texts.py`).  The answers were the same tokens with and without guesses:

| machine and text | exact, no guesses | exact | fast, no guesses | fast |
|---|---|---|---|---|
| Graviton4 (r8g.4xlarge): a story | 53.2 | 52.0 | 52.5 | 50.3 |
| new code | 53.3 | 74.1 | 52.0 | 71.5 |
| an edit | 52.7 | 120.7 | 51.3 | 115.1 |
| JSON | 52.7 | 92.1 | 52.1 | 91.2 |
| tool calls | 52.8 | 83.1 | 52.8 | 78.6 |
| EPYC 9R45 (r8a.4xlarge): a story | 28.3 | 28.3 | 28.4 | 28.9 |
| new code | 28.3 | 43.9 | 28.4 | 43.3 |
| an edit | 28.1 | 88.7 | 28.2 | 91.9 |
| JSON | 28.2 | 55.5 | 28.3 | 56.0 |
| tool calls | 28.2 | 48.4 | 28.3 | 48.9 |

`make test-guess-x86` and `make test-guess-a64` run a small file whose block is often right and often wrong: every frame is the same with and without guesses, 1, 2, 3, 4, 15 and as many as pay, in exact and in fast mode, and nothing of a request stays in the block's memory.  An engine that keeps no copy of the n-gram histories and the indexer's keys fails there.

## Checked

Generated files (`aarch64/tests/gen_qwen4_gguf.py`: dim 256, 4 layers + an MTP block, 4 streams, PLE at layer 1 with 8 heads, indexer top_k 16 so a 36-token prompt uses the selection; `synth-q1` all Q8_0, `synth-q2-q4km` a Q4_K_M file's types, `synth-q3-udq4km` and `synth-q4-udq4kxl` those of Unsloth's UD-Q4_K_M and UD-Q4_K_XL, the table IQ4_NL or Q8_0), in an arm64 Linux container on an Apple M5 Max:

- against upstream's NumPy reference (float64, the file's values): last-position logits after a 6-token prompt KL 5.1e-6, the same top token, largest difference 0.84% of the logits' spread; after a 36-token prompt (selection on) KL 8.0e-6, same top token; the Q4_K_M-shaped file, 8 tokens, KL 5.0e-6, same top token; the UD-Q4_K_M- and UD-Q4_K_XL-shaped files, 6 and 36 tokens, KL 5.7e-6 to 1.1e-5, same top token, largest difference 0.91%. What is left is the 8-bit rounding of every matmul input.
- exact mode: one md5 of the logits and the same 8 generated tokens for the exact build and the run-time build's `--exact`, at 1, 3 and 7 threads, prompt in chunks or one token at a time, on `synth-q1` and `synth-q2-q4km`; on all four files with either table, prompts of 6 and 40 tokens at 1, 3 and 7 threads give one md5 per file, table and prompt on both ARM builds and the x86 engine.

The x86 engine on the same files, in an amd64 Linux container on the M5 Max (Rosetta 2, AVX2 kernels), against the ARM exact build: the same logits md5 and generated ids on every file and prompt (6 tokens on `synth-q1`; 40 tokens, through the selection, on `synth-q1` and `synth-q2-q4km` with the IQ4_NL table and `synth-q2-q4km` with the Q8_0 one), at 1, 3 and 7 threads, the prompt in chunks or one token at a time. Its chat prompt ids differ from ARM's there only where the generated vocabulary's merges do not make the role words single tokens (the x86 Qwen3.5 build writes `user` / `assistant` as their ids, ARM encodes the text); on the real vocabulary both give `llama-tokenize`'s ids.

The official files (UD-Q4_K_M and its table) on Graviton4 (r8g.2xlarge) and Sapphire Rapids (r7i.2xlarge), 8 vCPUs and 64 GB each, Dec 22, 2026:

- exact mode: a 36-token and a 3,186-token prompt (the second through the indexer's selection), 32 tokens written after each, give one md5 of the logits and the same tokens on both engines at 3 and 8 threads (`2a0b539afa32d8691a760c87237b633d`, `a62a3e90f0aa67186153311f25b8ccc4`). Eleven 64-token greedy answers are the same on both.
- against upstream's float reference (`qwen4_ref.py` on the real weights, 230 positions of 4 chats, exact mode): mean KL 0.049 for TIE, 0.058 for llama.cpp 3f4c934 and 0.083 for llama.cpp with `--no-repack`, over the same 400 candidates; the reference's top token at 208, 212 and 208 positions. TIE is the closer of TIE and llama.cpp at 113 of 230. The model magnifies 8-bit rounding: the median KL is 0.006 to 0.007 for all three, and a few positions carry the mean.
- so greedy answers part from llama.cpp's early: 2 of 11 are equal on either machine. llama.cpp's own answers on the two machines are equal on 3 of 11. Speed and the wikitext-2 numbers: [MODELS.md](MODELS.md#qwen4-35b-a3b-qwen4exp-gguf-arm-and-x86-engines).

## What the other engines need

For the op layer's exact rows and its other backends (Metal's fast mode has the ops: METAL.md; both CPU engines have them all), the same steps; nothing in them needs new kernel kinds beyond these:

| Op | Shapes (Qwen4-35B-A3B) | Where |
|---|---|---|
| rmsnorm per stream, 4 streams | 4 x 2048 | every mixer (81 per token) |
| matvec, Q4_K / Q6_K (Q8_0 rows in exact mode) | down_inject 260 x 8192, up 8192 x 256 (head: 256 x 8192, 8192 x 256) | every mixer |
| scalar sigmoid (f64 exp), silu, sigmoid-mul, mean of 4 | 256, 8192, 2048 | mixer |
| combine `res_s += w_s * out` | 4 x 2048 | after every block |
| table row gather + IQ4_NL dequant | 16 rows of 128 from an 11.5 GB table | PLE, once per token |
| matvec Q4_K | ple_key 8192 x 2048, ple_value 2048 x 2048 | PLE |
| dot 2048, sqrt, sigmoid; depthwise conv k4 dilation 3 | 4 streams; 8192 channels, 9-row history | PLE |
| matvec (BF16 as Q8_0) | indexer k_proj 128 x 2048 per attention layer and token; q_proj 512 x 2048 once past 2051 tokens | indexer |
| pooled key: mean of 4, rmsnorm 128, RoPE 64 of 128 | per block of 4 cells, 10 layers | indexer |
| block scores, top-512 selection, attention over a cell list | (pos + 1) / 4 blocks x 4 heads x 128 | indexer, past 2051 tokens |
| Gated DeltaNet with `sigmoid(z)` | Qwen3.6's | 30 layers |
| gated attention, MoE | Qwen3.6's | |

State per sequence beyond Qwen3.6's: the PLE conv history (3 phases x 3 rows x 8192 f32 = 288 KiB), the indexer's raw keys (a ring of 4 x 128 f32 per attention layer) and pooled keys (128 f32 per block of 4 cells per attention layer: 1.25 MiB per 1,024 tokens of context), the last 2 tokens.

Memory: with UD-Q4_K_M and an 8,192-token context (the container image's default) the engine's peak resident size is 31.6 GiB on ARM and 32.2 GiB on x86 after a 3,220-token prompt (2.7 and 3.1 GiB of that are pages of mapped files); with 2,048 tokens, 29.4 and 29.5 GiB after short chats. The table stays a read-only mapping of its file (the page cache holds what was read); a GPU keeps it in host memory and gathers 16 rows per token (llama.cpp: `-ot per_layer_token_embd=CPU`).

On a Mac the table can stay host-side (unified memory: a no-copy buffer of the mapped file), the 16-row gather and IQ4_NL dequant are a few KB per token.

Not yet: on NVIDIA, exact mode on other cards than the A10G, the L4, the L40S and the RTX PRO 4500 ([GPU-OPS.md](GPU-OPS.md#qwen4-in-exact-mode)) and contexts past 2,048 tokens on other cards than these four (sm86's fast rows for ops 20-26: [GPU-OPS.md](GPU-OPS.md#qwen4-on-sm86-ops-20-26-fast-mode); Metal runs both modes, the selection included: [METAL.md](METAL.md#qwen4-the-qwen4-program)); thinking on (`--think`) and the template's tool calls; [drafting](#drafting) with the MTP block on GPUs other than an A10G, an L4 or an L40S; `--slots` / `--batch` (one sequence); prompts past 2,050 tokens in chunks on ARM64 (they run one token at a time from there); `.asmbin`.
