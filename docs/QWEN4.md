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

Unsloth's UD-Q4_K_M mixes types by layer: the experts' gate and up are IQ4_XS in layers 0-7, Q4_K in 8-31 and Q5_K from 32 on, their down Q5_K or Q6_K; almost everything else is Q8_0, the embedding Q5_K. The CPU engines read all of them ([tensor types](MODELS.md#tensor-types)); Q4_K layers stay Q4_K, the rest becomes Q8_0 rows, so the weights take 28.7 GiB of memory. These two files run on both engines ([Checked](#checked)). Metal has no rows for IQ4_XS matrices and needs a file without them; NVIDIA GPUs read IQ4_XS experts, but not this file's Q5_K ones ([On an NVIDIA GPU](#on-an-nvidia-gpu)).

`--ple` is llama.cpp's flag for the same thing. The engine maps the table read-only and reads 16 rows of 128 values per token (IQ4_NL, Q8_0, F32, F16 or BF16 rows; the header and every head's rows are checked against the file). Without `--ple` the engine stops with one line saying so.

While it loads the model, the engine has the kernel read the whole table into the page cache, when at least twice the table's size of memory is free (`q4_ple_warm`).  A start with the table not yet in memory therefore takes as long as the disk needs for 11.5 GB more.  On a machine with less memory the table is read as the tokens need it, which slows the first prompts.

Through the server the table is `-ple` / `PLE_PATH` ([server/README.md](../server/README.md)). It is checked at start, downloaded and measured as the model is. The container row `qwen4-35b-a3b-ud-q4_k_m` pins both files ([DISTRIBUTION.md](DISTRIBUTION.md#rows-past-a-hosted-runner)).

## The model

`general.architecture qwen4exp`: dim 2048, 40 layers (and one MTP block, `blk.40`, `nextn_predict_layers` 1, which only [drafting](#drafting) on an NVIDIA GPU runs), vocabulary 248,320 (Qwen3.5's tokenizer, `tokenizer.ggml.pre qwen4` = Qwen3.5's expression).

- **Hyper-connections.** The residual is 4 streams of 2048 (`hyper_connection.count` 4). Before each token mixer and each MoE, and before the LM head, a mixer: `xn_s = rmsnorm(res_s, norm_s)`; `[lo | inj] = W_down_inject xn / 4` (8192 -> 256 + 4; the head's has no inject rows); `gate = W_up silu(lo)` (256 -> 8192); `x = mean_s(xn_s sigmoid(gate_s))`; after the block `res_s += 2 sigmoid(inj_s) out`. There are no other norms (no `attn_norm`, `post_attention_norm`, `output_norm`).
- **Gated DeltaNet** in 30 layers (3 of every 4), Qwen3.6's with two differences: `attn_qkv_gate` ([qkv | z] in one tensor), `ssm_beta_alpha` (32 beta rows, then 32 alpha rows), and the output gate `sigmoid(z)` in place of `silu(z)`.
- **Gated attention** in every 4th layer, Qwen3.6's (16 heads / 2 KV heads of 256, q and its gate interleaved per head in `attn_q`, q / k norms, RoPE on 64 dims, base 1e7), with a **sparse-attention indexer**: `k_proj` (BF16, 2048 -> 128) per cell; per block of 4 cells (`compress_ratios` 4) a pooled key `rope(rmsnorm(mean of the 4), k_norm)` at the block's first position; once more than `top_k / 4` = 512 blocks are complete (2051 tokens), the query `rope(rmsnorm(q_proj x))` (4 heads of 128) scores each block `sum_h relu(q_h . k)`, and attention reads the 512 best blocks (larger score, then the earlier block) and the incomplete tail, in position order. Below 2051 tokens it reads every cell, as dense attention.
- **PLE (n-gram embeddings)** at layer 1, before its mixer: per token the window `t, t-1, t-2` (an EOS, `ple.eos_token_id` 248044, or the sequence start ends it: EOS from there on); for n-gram sizes 2 and 3, `m = (t m_0) ^ (t_1 m_1) [^ (t_2 m_2)]` (64-bit products, `ple.layer_multipliers`), 8 heads per size: row `m mod vocab_h + offset_h` of the table (`ple.head_vocab_sizes`, `ple.head_offsets`); the 16 rows are `e` (2048). `key = W_key e` (8192), `value = W_value e` (2048); per stream `s = rmsnorm(key_s) . rmsnorm(res_s) / sqrt(2048)`, `gate_s = sigmoid(sgn(s) sqrt(max(|s|, 1e-6)))`, `g_s = gate_s value`; `c = silu(conv(rmsnorm(g, norm_conv)))`, a depthwise causal convolution over 8192 channels, kernel 4, dilation 3 (positions `p - 9, p - 6, p - 3, p`); `res += g + c`.
- **Experts**: Qwen3.6's (256 of width 512, 8 per token, softmax router, renormalised; a shared expert of 512 with its sigmoid gate).
- **Chat**: the file's template with thinking off: `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think></think>` (`arch_tpls` 18), end of turn `<|im_end|>`. Thinking on is not offered yet. The engine knows the template by its text's FNV-1a hash: that of Unsloth's files, and a second text that writes the same turns.

The math follows llama.cpp `src/models/qwen4exp.cpp` (commit 3f4c934) and upstream's NumPy reference (`qwen4_ref.py`, in upstream's GPU tree).

## How the ARM engine runs it

`aarch64/qwen4.inc` holds the family: its own one-token forward pass (`qwen4_forward`), the prompt-chunk steps around the mixers (`q4_tb`, `q4_phase`), the PLE table (`q4_ple_open`, `q4_ple_row`), the indexer (`q4_idx_key`, `q4_idx_sel`, `q4_gather_att`). It reuses Qwen3.6's DeltaNet layer, attention kernels and MoE (`deltanet_layer`, `ga_attend`, `moe_ffn`, `tfb_moe`) and the batched prompt-chunk path (`transformer_forward_batch`, whose norm phases it replaces). What it adds elsewhere, all behind `g_q4_on`:

- `gguf.s`: `qwen4exp` read as `qwen35moe` with its own keys (`g_q4k`, checked by `gg_q4_check`), its tensors into `q4_lt` (`gg_plan_q4`, `gg_plan_q4g`), `attn_qkv_gate` and `ssm_beta_alpha`, no norms, the MTP block left out, the template;
- `transformer.s`: `transformer_forward` -> `qwen4_forward`; `tfb_prefill` -> `qwen4_prefill`; `Q4_TB` at the four norm phases of `transformer_forward_batch`; phase `PH_Q4`; the DeltaNet output gate `sigmoid(z)` (one token and chunks); one sequence (`tfb_setup` refuses batched decode);
- `main.s`: `--ple FILE`; `arch.s`: template 18.

Weights: Q8_0 and Q4_K as the file has them; Q6_K (attn_qkv_gate, `hc_ffn_down_inject`, `ffn_down_exps`, the shared expert's down, `attn_v`, `output`) become Q8_0 rows in exact mode as for Qwen3.6; BF16 (the indexer) and the Q4_K embedding (a lookup table: the head is untied) become Q8_0 rows; `ssm_beta_alpha` float32 rows; `ple_conv1d` F16 as float32.

Prompts: chunks through `transformer_forward_batch` up to position 2050 (where every cell is attended), one token at a time after that (the selection).

### Exact mode

The new steps, in the contract's terms (every one the same on ARM and x86 by construction: the existing primitives, or one rounding per step in a fixed order):

- the mixer: `rmsnorm_avx2` per stream; the two matrices through the engine's matmuls (8-bit inputs); `* (1/hc)` (`scale_f32_avx2`, 1/hc a float division); `w_s = 2 * (float)(1 / (1 + exp_f64(-v)))`; `silu_mul_avx2` (times 1.0); `sigmoid_mul_avx2`; the mean as `((x_0 + x_1) + x_2) + x_3` (`vec_add_avx2`) then `* (1/hc)`;
- the combine: per element `res + (w * out)`, the product rounded, then the sum;
- PLE: a table row is `(float)d * kvalue` per value (IQ4_NL; `d * q` for Q8_0); `dot_f32_avx2`; `* (1/sqrtf(2048))`; `sqrtf`; the gate as the mixer's sigmoid; `conv4_step_avx2` on the history of `pos mod 3`; `silu_mul_avx2`; `(g + c)`, then `res + that`;
- the indexer: the pooled key as `((r_0 + r_1) + r_2) + r_3`, `* 0.25`, `rmsnorm_avx2`, `rope_apply_avx2`; scores `dot_f32_avx2` per head, `relu`, summed over the heads in order from 0.0; the top blocks by (score descending, block ascending); attention over the gathered cells is `ga_attend`'s.

Exact mode gives the same bytes at every thread count, prompts in chunks or one token at a time (checked below).

## How the x86 engine runs it

`shared/qwen4.inc` is the ARM module's code on the x86 engine's primitives (the same names, the same arithmetic): `qwen4_forward`, the PLE table (`q4_ple_open`, `q4_ple_row`), the indexer (`q4_idx_key`, `q4_idx_sel`, `q4_gather_att`), the mixers (`q4_mix_one`). It reuses the Qwen3.5 build's DeltaNet layer, `q35_mm` (the layer's projections by their weight types), `ga_attend` and `moe_ffn`. In a prompt chunk the mixers' steps between two matrices (norms, gates, the streams' update) run once for all of the chunk's tokens, across the pool (`q4_pj`). The indexer's gathered cells stand for the paged KV cache meanwhile: their K and V rows copied, by all threads (`q4_gather_rows`, on ARM too), to a buffer laid out as the cache is, its own block table, head stride and V offset in `g_ctx` for the one `ga_attend`. What it adds elsewhere, all behind `g_q4_on`:

- `gguf.asm`: `qwen4exp` read as `qwen35moe` with its own keys (`g_q4k`, `gg_q4_check`), the image's Qwen3.5 layer table with zeros in the norms' places, `attn_qkv_gate` as one `W_proj` run, `ssm_beta_alpha` as the beta and alpha float32 rows; the family's own tensors after the LM head (`gg_walk_q4`, addresses into `q4_lt`, `g_q4g`); the MTP block left out; the template by its hash;
- `transformer.asm`: `transformer_forward` -> `qwen4_forward`; `transformer_prefill`: chunks of up to 128 tokens through `q35b_chunk` below position 2050, then one token at a time; the DeltaNet output gate `sigmoid(z)`; `q35b_mm_run` and `q35b_size` for the family's matrices;
- `tokenizer.asm`: the system turn (reasoning effort off) and `<think></think>` after `assistant\n`; `main.asm`: `--ple FILE`.

Prompt chunks are the Qwen3.5 build's: each token of a chunk runs `qwen4_forward` as a coroutine on its own buffers, and every matrix of the family parks (`q4_mm`, kind `Q4MM_KIND` + its weight type) until the chunk's tokens are all there, then runs once over them (the batched kernels, each row the one-token kernel's in exact mode); what a token keeps across those matrices (its streams, normed streams, gates, `w`, PLE rows) is in its slot's rows. Weights as on ARM: Q4_K kept, Q8_0 rows for the rest.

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
| UD-Q4_K_M (23.7 GB) | does not start: Q5_K gate and up experts in layers 32 to 39, a Q8_0 output matrix |

`tie build --gpu` reads the header and refuses such a file, naming the tensor.

Run on an A10G (AWS g5.2xlarge, 32 GB of memory, driver 610.43.02, December 23, 2026) with `docker run --gpus all`, both files mounted:

- Eight conversations, greedy: all answered sensibly, four of them word for word as the exact CPU engine on the same files.  The other four say the same in other words, from the first words on in three.
- 40 `/v1/decide` questions about five texts: the same choice as the exact CPU engine in all 40, no probability more than 0.025 away.
- Two fresh starts gave the same bytes, answers and probabilities.
- 1,400 to 1,490 tokens/s on a 512-token prompt, 106 tokens/s writing.  The engine is ready in 5 s when the file is in the page cache, in 46 s when it is read from local disk.
- The context was 2,048 tokens then: an answer ends when it is full.

*Longer contexts:* on an L40S the engine takes 32,768 tokens by itself in both modes, the most it runs this model with.  On an RTX PRO 4500 Blackwell it does the same.  On a card of 24 GB it takes what fits: on an A10G 28,672 in fast mode and 14,848 in exact mode, on an L4 27,648 and 14,336.  `CTX_LEN` can ask for up to 32,768 there, as far as the card's free memory holds them.  In the test program 32,768 took 21,423 MiB of such a card's memory in fast mode and 22,159 MiB in exact mode.  Speeds: [GPU-OPS.md](GPU-OPS.md#qwen4-in-exact-mode).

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

So this model turns small roundings into larger differences than others do, in every engine, and more so on a text it finds hard: the first one, tables run together, costs it 4.1 nats a token.  Use exact mode where answers have to be the same again elsewhere.

## Drafting

Qwen4's files have a small extra layer that guesses the token after the next one (`blk.40`, `nextn_predict_layers` 1; the MTP block, for multi-token prediction).  The NVIDIA engine can use it to run two tokens in one pass.  A right guess saves a step.  A wrong one costs some time and nothing else.

**It is off** unless you ask for it, and has run on an A10G, an L4 and an L40S.  `TIE_DRAFT=1` turns it on, for `tieops` and in the GPU container (there also `true`, `yes` or `on`; a value that is neither yes nor no stops the start).  A file without the block, or with one whose types have no kernel, runs as before, and a line says so.  The A10G, L4 and L40S kernels have it.  Blackwell, AMD, Metal and the CPU engines don't.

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
2. The model runs both tokens.  The new token's scores are the step's answer.
3. The next token comes.  If it is the one guessed, its scores are there already.  If not, the second token's traces are taken back, and step 1 follows.

What the second token leaves behind:

| State | Taken back |
|---|---|
| keys and values, the indexer's keys | nothing to do: they are written again at that position |
| the DeltaNet layers' states, the convolutions' histories | copied aside between the two tokens, copied back |
| the last tokens for the n-gram rows (in the host's memory) | kept and put back |

A prompt's chunks go through the block too, its keys and values alone, 128 positions at a time.

The pass over two tokens is a decode step's launches twice, each token with buffers of its own, the two side by side on the card.  No kernel changes, so nothing rounds differently, in exact mode or in fast mode.  The second token waits for the first wherever it needs its result: in every layer, before it reads the keys or the state.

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

On the A10G a text that is hard to guess is written more slowly with drafts in fast mode.  llama.cpp v1.2.0 wrote 66.4 tokens/s on the L4, 97.7 on the A10G and 138.8 on the L40S with the same file, without drafts: compare that with fast mode.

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

Not yet: on NVIDIA, exact mode on other cards than the A10G, the L4, the L40S and the RTX PRO 4500 ([GPU-OPS.md](GPU-OPS.md#qwen4-in-exact-mode)) and contexts past 2,048 tokens on other cards than these four (sm86's fast rows for ops 20-26: [GPU-OPS.md](GPU-OPS.md#qwen4-on-sm86-ops-20-26-fast-mode); Metal runs both modes, the selection included: [METAL.md](METAL.md#qwen4-the-qwen4-program)); thinking on (`--think`) and the template's tool calls; [drafting](#drafting) with the MTP block on other cards than the L4, and anywhere but on sm86; `--slots` / `--batch` (one sequence); prompts past 2,050 tokens in chunks (they run one token at a time from there); `.asmbin`.
