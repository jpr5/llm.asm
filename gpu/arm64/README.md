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
with the x86-64 engine and the same kernels.  No DGX Spark has run them yet: for this engine there are the
tests below, on small files of their kinds.  Until a chip has its row for them in
[gpu/chips.tsv](../chips.tsv), they start only with `TIE_EXACT=t` in the environment, and in
fast mode only with `TIE_FAST=t`.  The Spark's jobs (`gpu/spark`) set both.

The same goes for three more, in both modes: Nemotron 3.5 Lightning 30B-A3B (its Q4_0 file), Nemotron 3
Nano 4B (its Q4_K_M file) and Gemma 4 26B-A4B (Unsloth's UD-Q4_K_M).  The RTX PRO 4500 ran them too, and no DGX Spark.  In fast
mode their Q8_0 and Q5_0 matrices, the mixer and the experts stay on exact mode's kernels, whose products are of 8-bit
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
only, 0 pages of 64 KiB, not in that cache.  8 more, so 43, takes the kernels under test: for Qwen3 a prompt attention that
reads the keys once (`new120_rows.inc`).  An RTX PRO 4500 has run it, and no DGX Spark.  Why the cache does no harm: [gpu/spark](../spark/README.md#memory).
16 more, so 51, is fast mode, under test.  Its kernels are
upstream's for Blackwell, as the x86-64 engine's Blackwell build has them.  For a Spark
it takes smaller tiles of a prompt's matrices, and Qwen3's kernels for Qwen3.5's Q6_K
matrices and for its Q4_K ones in a prompt, which are in memory twice then; 59 leaves that out, and then every launch is the x86-64 engine's.  They
may round, so the answers can differ from exact mode's, and the program says so when it
starts.  It takes Q4_K_M files; a matrix type that `fast.s` has no kernel for ends
the program.

Two more numbers are fast mode's kernels under test, which no Blackwell card has run:

- 64 more, so 115: a prompt's attention with `att.asm`, whose groups of threads take 128
  tokens and read each key and value once for all of them, and Qwen3.5's delta rule for 32
  tokens at a time (upstream's kernels).
- 128 more, so 243: with that, a prompt's Q4_K, Q5_K and Q6_K matrices in 8 bits, tiles of
  128 rows by 128 tokens (`gpu/bm/kernels/sm86/kq128.inc`), and gate, up and SwiGLU in one
  launch.  A chunk's rows are int8 then, with a scale for each 32 numbers.

256 more is Nemotron's alone, under test in both modes: the rows of a prompt's experts are fetched ahead into the
GPU's L2 cache (`moe.s`).  No Spark has run it.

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
gpt-oss files, two of Qwen3.6's kind, one of Qwen4's, two Nemotrons and a Gemma 4 the same way.  Last, fast mode for all of them (`engine_test.py fast`), as it is and with its kernels under test: its scores are as near exact mode's as
`tests/exact/gpu/fast_prompts.py` asks of the other cards' kernels.  The emulator runs
the kernels' sm_86 form, so what Blackwell's own does shows on a Spark only.
