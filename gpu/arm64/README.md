# The engine for NVIDIA GPUs on ARM64

`tie-nv`: TIE's op runtime on an ARM64 machine with an NVIDIA GPU, straight to
NVIDIA's kernel driver, without CUDA and without a C library.  The first machine
is a DGX Spark, whose CPU and GPU share one memory.  It reads a GGUF file of the
Qwen3 or the Qwen3.5 family (without experts) in exact mode, or in fast mode when
it's asked for, token ids in, token ids out.  On December 23 and 24, 2026 it ran on one Spark, driver 580.196.07:
the four recorded questions of Qwen3-4B and of Qwen3.5-4B, twice, every token and
its probability as recorded.

It reads mixtures of experts, too: gpt-oss (experts in MXFP4 or Q8_0, the rest in Q8_0) and
Qwen3.5's and Qwen3.6's (experts in Q4_K, Q5_K and Q6_K), and Qwen4 (its experts' gates and
ups in Q4_K or IQ4_XS), all in both modes.  An RTX PRO 4500 gave their recorded answers in exact mode,
with the x86-64 engine and the same kernels, and so did a DGX Spark with this one, on December 28 and 29, 2026.  Until a chip has its row for them in
[gpu/chips.tsv](../chips.tsv), they start only with `TIE_EXACT=t` in the environment, and in
fast mode only with `TIE_FAST=t`.  The Spark's jobs (`gpu/spark`) set both.

The same goes for three more, in both modes: Nemotron 3.5 Lightning 30B-A3B (its Q4_0 file), Nemotron 3
Nano 4B (its Q4_K_M file) and Gemma 4 26B-A4B (Unsloth's UD-Q4_K_M).  The RTX PRO 4500 ran them too, and a DGX Spark Gemma.  In fast
mode the Nemotrons' Q8_0 and Q5_0 matrices, the mixer and the experts stay on exact mode's kernels, whose products are of 8-bit
numbers already.

Qwen4 is two files.  The second one, its n-gram table, is the program's last argument
(TABLE): it stays in the file's mapping, and the CPU reads each token's 16 rows of it.  The
context is 2,048 tokens at most.  Past that its attention chooses what it reads, which isn't here yet.

    sh gpu/arm64/build.sh                   needs as, ld and python3 -> build/arm64/tie-nv
    build/arm64/tie-nv MODEL.gguf PROMPTS CONTEXT SECONDS [SCORES|- [SHADER-MODEL|- [HOW|- [PROFILE|- [TABLE]]]]]

| Part | Where it is | Shared with |
|---|---|---|
| graph program (`.opb`) | `gpu/bm/runtime/ops/families` | every engine |
| what runs it: strings, expressions, code, tensors, RoPE tables; the GGUF reader | `gpu/metal/prog.s`, `gguf.s` | Metal (`NVOPS` leaves Metal's part out, `elf.py` rewrites the syntax) |
| calls, weights, activations, set-up, runs | `prog_nv.inc` | |
| recorder: calls to rows of the pack, forms between them | `rec.s` | (a port of `gpu/bm/runtime/ops/graph.asm`) |
| encoder: launch slots, one hardware chain for a graph | `enc.s` | (a port of `encoders/qmd3.asm`) |
| pack: arguments, conditions, weight conversion | `pack.s` | (a port of `gpu/bm/kernels/sm86`'s functions) |
| pack, mixtures of experts: lists of tokens, router; gpt-oss's window, sinks and YaRN | `moe.s` | (a port of the same: `moe120_args.inc` and what it calls) |
| pack, Nemotron: the Mamba-2 mixer, its router, groups of 16 query heads, Q4_0 and Q5_0 rows | `nemo.s` | (a port of the same: `mamba_args.inc`, `nmoe_args.inc`, `gemma_args.inc`) |
| pack, Gemma 4: norms before each sum, heads of 256 and 512, Q5_1 rows | `gemma.s` | (a port of `gemma_args.inc`) |
| pack, Qwen4: its four streams, the n-gram table | `q4.s` | (a port of the same: `exact_q4_args.inc`, and of `qwen4_args.inc`) |
| pack, fast mode: arguments, conditions | `fast.s` | (a port of the same, and of `ops_pack.asm`) |
| kernels of this engine alone: a prompt's rows into packed f16, a prompt's attention | `f16p.asm`, `att.asm` | |
| pack: table, kernels, numbers of the op interface | `rows120.s`, `kernels120.inc`, `pack120.xz`, `ops.inc` | written by `gen.py` from the x86-64 engine's sources |
| the driver's client | `gpu/spark/nvrm.s` | the Spark's jobs (`gpu/spark`) |
| RoPE angles | `aarch64/math.s`, `arch.s` | the CPU engine |

Metal's own recorder (`gpu/metal/opsrt.s`) is not shared: it orders Metal's
command buffers and knows Metal's forms.  This one is the x86-64 engine's, so
that both start the same launches.

Where memory is, is the client's business: `mem_new`, `mem_put`, `mem_stage`,
`mem_sent` and `g_membar` in `nvrm.s`.  On a Spark the CPU writes where the GPU
reads.  A card with its own memory would need those functions once more, with a
staging buffer and the copy engine; they are not written.

It asks for memory in pages of 2 MiB that the GPU's L2 cache holds, and what the
CPU leaves alone once the GPU works is the GPU's own.  HOW says
otherwise (`HOW_*` in `gpu/spark/spark.inc`; without it, 35): 3 is memory for both
only, 0 pages of 64 KiB, not in that cache.  In exact mode Qwen3 takes the prompt attention that
reads the keys once (`k_x_attn_p`, `new120_rows.inc`), and Qwen3.5 a kernel for a few rows (`k_x_dot_q8f`): on
December 28, 2026 a Spark wrote the same tokens and probabilities with them, and read 4,096 tokens faster.  Why the cache does no harm: [gpu/spark](../spark/README.md#memory).
16 more, so 51, is fast mode, under test.  Its kernels are
upstream's for Blackwell, as the x86-64 engine's Blackwell build has them.  For a Spark
it takes Qwen3's kernels for Qwen3.5's Q6_K
matrices and for its Q4_K ones in a prompt, which are in memory twice then; 59 leaves that out, and then every launch is the x86-64 engine's own fast mode's.  They
may round, so the answers can differ from exact mode's, and the program says so when it
starts.  It takes Q4_K_M files; a matrix type that `fast.s` has no kernel for ends
the program.

How fast mode reads a prompt with a dense Qwen3 or Qwen3.5, since a Spark ran all of it right on December 28, 2026
([speeds](../../docs/BENCHMARKS.md#nvidia-blackwell-gpus-december-28-2026)):

- **Attention** with `att.asm`, whose groups of threads take 128
  tokens and read each key and value once for all of them.  Qwen3.5's delta rule goes 32
  tokens at a time (upstream's kernels).
- **Matrices** in Q4_K, Q5_K and Q6_K in 8 bits, in tiles of
  128 rows by 128 tokens (`gpu/bm/kernels/sm86/kq128.inc`), and gate, up and SwiGLU in one
  launch.  A chunk's rows are int8 then, with a scale for each 32 numbers.

A chunk of one row, the last of 513 or 1,025 tokens, takes the older kernels.  So does a Qwen3 file whose gate and up aren't in
Q4_K, or whose matrix after the SwiGLU isn't in Q4_K or Q6_K.

For comparisons: 512 more, so 547 or 563, is either mode as it was before that day.  115 is fast mode with the new
attention and delta rule alone.  1,024 more, so 1075, is under test: Q6_K matrices of 1,024 rows in 16 bits.  The Spark
multiplied one of those in 49 to 51 us in 16 bits and in 57 to 58 in 8.  But the rows in 16 bits take a launch of their own,
39 us, so the engine leaves these matrices in 8 bits.  Q4_K ones of 1,024 rows took as long either way.

gpt-oss's fast mode has programs of its own for a prompt's experts and Q8_0 matrices (`moe.s`,
[what they are](../../docs/GPU-OPS.md#gpt-oss-prompts-on-blackwell)), since a Spark ran them on December 28, 2026.  563 is fast mode without them.

**A mixture's prompt** goes through in chunks of up to 2,048 tokens and not of 512.  Of 512 tokens an expert of Qwen3.6's 256 gets 16 on average, and its
tiles have room for 64.  With four times as many they are fuller, and its rows are read and converted once for all of them.  In fast mode the experts in Q4_K, Q5_K and
IQ4_XS have programs of their own, as gpt-oss's have: Gemma 4 26B-A4B's (its dense Q8_0 matrices too), Qwen3.5-35B-A3B's, Qwen3.6-35B-A3B's and Qwen4's
([what they are](../../docs/GPU-OPS.md#experts-in-4-bits-on-blackwell)).  Lightning stays at 512 tokens, because no Spark has read it in longer ones.

Qwen's mixtures take newer kernels in fast mode, too: the attention of the dense files (`k_att256`), `k_fx_q80` for their Q8_0 matrices, and Qwen4's Q5_K and
Q6_K matrices in 8 bits.  Qwen4 needs them for its long chunks: with the older ones 1,682 tokens at once were slower than 512 at a time.  The delta rule stays a token at a
time: 32 at a time took 70 ms of a chunk of 1,671 tokens on a Spark, and one at a time 50.  Qwen4 also takes the experts' own programs for prompts of 16 to 127 tokens: 40 tokens
took 90 ms with them and 274 without.  Gemma 4 and gpt-oss read such prompts slower with them (62 ms against 82, and 58 against 85), and Qwen3.6 as fast.

A Spark ran all of this on December 29, 2026 (J25, J26), with every recorded token and probability in exact mode.  Fast mode's tokens were exact mode's, but for gpt-oss's
long answer from its 9th token on.

**One written token of Qwen's mixtures** (`moe.s`, ONE_TOKEN), in both modes: every Q8_0 matrix and the experts' Q4_K rows in even shares, so that each group of
threads that the GPU holds at once has as many rows; the shared expert's gate and up in one launch; a router and a gate that load everything first; and two branches of a
layer side by side ([below](#lanes)).  In fast mode the experts' Q5_K and IQ4_XS rows are read as the file has them, where exact mode has to make Q8_0 rows of them first
(`k_fx_ge_q5kg`, `k_fx_ge_iq4xs`), and Q6_K matrices of one or two blocks a row, as Qwen4's of 8,192 x 256, go to exact mode's kernel.
A Spark ran it on December 30, 2026 (J27), with every recorded token and probability in exact mode.  After 512 tokens and after a long prompt, in ms a token:

| | before | the newer kernels | and two branches | llama.cpp |
|---|---|---|---|---|
| Qwen3.6, fast mode | 14.9 / 15.0 | 14.7 / 14.7 | 14.2 / 14.2 | 13.8 / 14.2 |
| Qwen3.6, exact mode | 15.9 / 16.9 | | 14.8 / 15.7 | |
| Qwen4, fast mode | 17.8 / 17.4 | 16.8 / 16.4 | 16.3 / 15.9 | 15.6 / 15.8 |
| Qwen4, exact mode | 18.6 / 18.8 | | 17.9 / 18.1 | |

Qwen4's gain is mostly in its Q6_K matrices, 11.8 us each and 19.5 before.  The experts' rows as the file has them were no faster than Q8_0 rows made first.  In fast mode one of Qwen4's four answers
had another token than exact mode's, from the 7th on (KL divergence 0.25 at most).

What is under test, one number each to add to HOW:

| HOW | What | For |
|---|---|---|
| 4,096 | the Q8_0 rows of the experts' Q5_K, Q6_K (down) and IQ4_XS (gate, up) matrices stay beside the model (`moe.s`, "Converted rows, kept"): the first prompt that reads a matrix converts all its experts, and later chunks only read them.  As many as fit into the memory that is free after the model, 16 GiB aside, and it says how much that is: 10,880 MiB with Qwen3.6 and 21,760 with Qwen4.  Fast mode reads Q5_K and IQ4_XS as they are and keeps the Q6_K ones alone, 816 MiB with Qwen3.6 | Qwen's mixtures |
| 16,384 | chunks of 2,048 tokens | Lightning |
| 32,768 | fast mode's own programs for the experts for prompts of 16 to 127 tokens, too | gpt-oss, Gemma 4, Qwen3.5 and 3.6 |

The answers are the same in exact mode with all of them.

What a card takes without HOW is its row in [cards120.inc](../bm/runtime/ops/cards120.inc), one table for this engine and the x86-64 one (`cards.s`).
The kernels are the same for all cards.

What a Spark has run of its row: Gemma 4, Qwen3.6, Qwen4 and gpt-oss exactly so, in fast and in exact mode, the last parts by HOW and not yet by themselves.  Qwen3.5-35B-A3B
takes the same path as Qwen3.6 and hasn't run on one.

<a id="lanes"></a>**Two branches side by side.**  A launch that does next to nothing takes a Spark 1.1 us, and one token of Qwen3.6 has 945, so a millisecond of its 14 goes by while
memory rests.  The graph programs say where two parts of a layer need nothing of each other: q, k and v against alpha, beta and z, and the routed experts against the shared one
([lanes](../../docs/GPU-OPS.md#branches-side-by-side)).  The x86-64 engine starts them side by side on an RTX PRO 4500.  So does this one (`rec.s`, "Lanes"; `enc.s`, `fk_links`):
a descriptor starts two others, and the one behind both has a count of two.  Lane 2 has the second half of the int8 rows' scratch.  The other scratch forms are there once, and a graph in which both lanes
would use one of them doesn't start.  With PROFILE nothing runs side by side, because each launch's time is counted from the end of the one before it.
On a Spark it saves 0.5 ms a token.

256 more, under test: the rows of a prompt's experts are fetched ahead into the GPU's L2 cache (`moe.s`).  For Nemotron in both modes, and
for the programs above.  No Spark has run it.

PROFILE is a file that gets every launch's kernel, grid and time, by the GPU's own
clock, and each run's submission and end by the CPU's; `gpu/spark/pace.py` makes a
table of it.  Without PROFILE no launch differs from the x86-64 engine's.

When it starts, it names the chip, by the driver's architecture and implementation
number and not by the shader model, and says whether its kernels ever ran right on
that chip: [gpu/chips.tsv](../chips.tsv) is the record, one row for each run, with
the kernels that it started and their bytes.  A kernel that has changed since is not
proven there any more, and the engine says so.  A chip without a row is told and used
all the same, but not for a mixture of experts (above).

## Tests, without a GPU

`python3 gpu/arm64/tests/engine_test.py keep` compares small files' scores with and without the kept rows, on the emulator.

`make test-arm64-engine`: the program runs (natively or under qemu-aarch64)
against a model of the driver and the GPU, and the x86-64 engine's Blackwell
build against the tracing driver, with the same files and prompts.  Launch by
launch the kernel, its descriptor and every argument must be the same, addresses
buffer by buffer, and so must the converted weights.  `engine_test.py shape` does it for files with
Qwen3-4B's, Qwen3.5-4B's, gpt-oss-20b's, Qwen3.6-35B-A3B's, both Nemotrons', Gemma 4 26B-A4B's and Qwen4-35B-A3B's layers and sizes.  (The x86-64 engine starts the mixtures
and the Nemotrons on a Blackwell card only when it's asked for kernels under test, and so do these runs.)

`make test-exact-gpu-moe120`: the mixtures' kernels one by one, with the waits and stalls of their
Blackwell build and under Blackwell's distances, against the contract's reference.

A second prompt in one run finds Qwen3.5's recurrent states zero again.

`make test-arm64-engine-emu`: two small Qwen3 files from start to end, every
kernel on the SASS emulator.  All 151,936 scores after the prompt, and after each
written token where they can be compared, are the CPU engine's bytes, and so are
the tokens.  About half an hour.  Then a small Qwen3.5: all 248,320 scores
after the prompt and after each written token, and the log-probabilities.  Then three small
gpt-oss files, two of Qwen3.6's kind, one of Qwen4's, two Nemotrons and a Gemma 4 the same way.  Last, fast mode for all of them (`engine_test.py fast`): its scores are as near exact mode's as
`tests/exact/gpu/fast_prompts.py` asks of the other cards' kernels.  The emulator runs
the kernels' sm_86 form, so what Blackwell's own does shows on a Spark only.
