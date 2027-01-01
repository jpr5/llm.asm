# Building and running

The two CPU engines. NVIDIA and AMD GPUs: [gpu/README.md](../gpu/README.md). Apple GPUs: [METAL.md](METAL.md).

`aarch64/` ports `01-qwen3-inference` to pure A64 assembly: same `.asmbin` files, same CLI flags and `--chat` REPL, static zero-libc ELF. Design, kernel mapping and test details: [aarch64/DESIGN.md](../aarch64/DESIGN.md).

## Requirements

| Engine | CPU | Build tools |
|---|---|---|
| ARM64 | ARMv8.2-A with dotprod (`asimddp`) and LSE atomics (`atomics` in `/proc/cpuinfo`), e.g. AWS Graviton2 or newer, Apple Silicon under Linux | GNU `binutils` and `make` on an aarch64 host |
| ARM64, `A64_PORTABLE=1` | ARMv8.0-A with Advanced SIMD: Cortex-A53, A57, A72, A73 (Raspberry Pi 3 and 4, RK3399, the A72 and A53 cores of an RK3576). [ARMv8.0 build](#armv80-build) | the same |
| x86-64 | AVX2, FMA and F16C | `nasm`, `ld` and `make` |

Each binary checks its CPU at startup; on a CPU without the features it prints one error line and exits with status 4.

To cross build the ARM engine on x86-64: `aarch64-linux-gnu-` binutils (Debian/Ubuntu `binutils-aarch64-linux-gnu`), plus `qemu-aarch64` (qemu-user) to run the binary and the tests. The A64 sources also assemble with clang's integrated assembler (`make check-a64-clang`).

## Build

On an x86-64 host the top-level targets build the x86 engine, as upstream. On an aarch64 host the same targets build the A64 engine:

```bash
make inference                     # x86-64 host: x86 engine; aarch64 host: A64 engine. -> build/asm-llm
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64
make all                           # aarch64 host: project 01 only; 02 and 03 are x86-64 only and are skipped
```

Explicit A64 targets work on both hosts. On x86-64 they use `aarch64-linux-gnu-` binutils (`A64_PREFIX`), and the test targets run the binaries under `qemu-aarch64 -cpu max` (`A64_RUN`):

```bash
make inference-a64                 # -> build/a64/asm-llm (both modes: --exact, --fast, --fast-prompt, --fast-native)
make inference-a64-exact           # -> build/a64/exact/asm-llm
make inference-a64-fast            # -> build/a64/fast/asm-llm
qemu-aarch64 -cpu max build/a64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Hello" -n 16   # on x86-64
```

The x86 engine can be built on an aarch64 host with x86-64 binutils, as the Dockerfile does: `make inference HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld` (needs `nasm` and `binutils-x86-64-linux-gnu`).

The Qwen3.5 build of the x86 engine is `make inference MODEL_ARCH=qwen35` -> `build/asm-llm-qwen35`. The ARM binary needs no separate build for Qwen3.5.

Binary sizes:

| Binary | Size |
|---|---:|
| AArch64, fast | 94,792 B |
| AArch64, exact | 74,664 B |
| x86-64 (worker mode, CPU check, quota cap, model checks, Q4 kernels, pre-tokenizer, scoring) | 44,976 B |
| x86-64, Qwen3.5 build | 44,936 B |
| x86-64, upstream | 18,144 B |

Both AArch64 binaries read v1, v2 and both v3 layouts. The sizes are from GNU binutils 2.40 and nasm 2.16.01 (Debian bookworm, as in the `Dockerfile`); the upstream row is from an earlier measurement. Other assemblers give slightly different sizes.

## x86-64 engine

The x86-64 engine (`01-qwen3-inference/`, `shared/`) is upstream's, with these changes:

- The CPU feature check, the cgroup CPU quota in the automatic thread count and the load-time model checks began here and are upstream's now (pull requests #48, #49, #57); the text and order of their messages are upstream's. Here the quota also sets the spin budgets when `-t` is given, and the model checks cover Q4 and Qwen3.5 files ([MODELS.md](MODELS.md#limits-checked-at-load)).
- Upstream's `AVX1=1` build (Sandy Bridge, Ivy Bridge: `make inference os AVX1=1`, `make isa-check AVX1=1`) and `SSE2=1` build of its bare-metal OS (`make BUILD=build-sse2 SSE2=1 os`) work as upstream describes ([01-qwen3-inference/README.md](../01-qwen3-inference/README.md)). An `AVX1=1` engine runs Q8_0 files (v1, v2), with the pre-tokenizer; it has no Q4 kernels (a Q4 file is a bad header there) and there is no `AVX1=1` Qwen3.5 build.
- A `--worker` mode, see [Worker mode and server](#worker-mode-and-server).
- `--no-batch-prompt`, the same as `--no-batch` (both engines accept both names), see [Prompts in chunks](#prompts-in-chunks-batched-decode).
- The decode statistics line ends with `kernel=<name>` here too, one of the names of the [cpu line](#the-cpu-line).
- AVX-512 VNNI kernels for prompt chunks, batched decode and decode, chosen at startup by CPUID (AVX512F, DQ, BW, VL and AVX512_VNNI, with ZMM state enabled by the OS: Sapphire Rapids, Zen 4 and later), with the bytes of the AVX2 kernel ([Prompts in chunks](#prompts-in-chunks-batched-decode)). The decode kernel is used on Intel CPUs only: on Zen 4 decode was slower with it at 4 threads. `--kernel avx2` keeps the AVX2 kernels, `--kernel vnni` uses both VNNI kernels on any CPU that has them, and any other `--kernel` name keeps the automatic choice.
- A Qwen3.5 build (`make inference MODEL_ARCH=qwen35`) from an upstream pull request, see [MODELS.md](MODELS.md#qwen35).
- Q4_0 and Q4_K weights in the default build, from upstream pull request #64, see [MODELS.md](MODELS.md#qwen3-with-4-bit-weights-q4_0-q4_k). Each build refuses the version 3 layout of the other with one line that names the build to use.
- `--dump-all-logits <path>` writes the logits of every prompt position (used by `scripts/eval_quant.py`).
- `-m model.gguf` loads a stock Qwen3, Llama 3.x, Qwen2 / Qwen2.5 or Mistral v0.3 GGUF file (default build) or Qwen3.5 GGUF file (Qwen3.5 build) with the ARM64 engine's checks and error lines (`shared/gguf.asm`): the `.asmbin` of the model is built in memory and run as a mapped `.asmbin`. A tensor group whose type changes from layer to layer runs as Q8_0; the Q4_K matrices of a Qwen3.5 file run as Q4_K, as on the ARM64 engine ([MODELS.md](MODELS.md#on-the-x86-64-engine)).
- SmolLM2 and Granite 3.x GGUF files run on both engines ([MODELS.md](MODELS.md#smollm2-and-granite-3x-gguf)).
- The regex pre-tokenizer of the Qwen tokenizers (`shared/pretok.asm`, tables in `shared/unicode.inc`), on by default; `--no-pretok` turns it off. Upstream's tokenizer has no such step, so with the default a prompt can get other token ids than upstream's engine gives it. The bare-metal x86 kernel is unchanged.

## Exact and fast mode

| Toggle | Architecture | Values |
|---|---|---|
| `FAST_Q8` | x86-64 | `1` (default): INT8xINT8 AVX2 kernel; `0`: FP32 activations |
| `--exact`, `--fast`, `--fast-prompt`, `--fast-native` | both | run-time, the same meaning on both engines: `--exact` (default; `--exact-q6` is the same): the same bytes on every machine and thread count, generating from a GGUF file's Q6_K matrices as the file has them; `--fast`: Q4_K prompt chunks with activations rounded per 256 values (x86: CPUs with AVX-512 VNNI; ARM: i8mm), not exact; `--fast-prompt`: the same as `--fast`; `--fast-native`: `--fast-prompt`, and generating reads a GGUF file's Q6_K matrices as the file's rows (below) |
| `--kv f16`, `--kv f32`, `--kv q8` | both | run-time: the KV cache in 16-bit or 32-bit floats, or 8-bit blocks (`q8`, opt-in). Default: `f16` with `--fast`, `--fast-prompt` and `--fast-native`, `f32` with `--exact` (and with no mode flag). Qwen3.5, heads wider than 256 and the x86 AVX1, SSE2 and `FAST_Q8=0` builds keep 32 bits (Qwen3.5 with `--kv f16` or `--kv q8` exits with status 2); `q8` also needs heads of at most 128 and is refused for Gemma 4 (status 2: its layers keep their own 32- or 16-bit cache) |
| `A64_EXACT` | AArch64 | build option: unset (default): both modes in one binary; `1` or `0`: the exact or the fast kernels only (a smaller binary that refuses the other modes, exit 1). `Q8_VARIANT` picks the fast Q8 kernel (default `rt`: chosen at startup; a number builds one fixed variant) |

- Exact mode (`--exact`, the default) produces byte-identical output on ARM and x86 (`FAST_Q8=1`) for the same model, prompt and seed, at every thread count, on every kernel (AVX2, AVX-512 VNNI, AMX; `sdot`, `smmla`): one exact integer total per 32-value block and one fused multiply-add per block ([VERIFICATION.md](VERIFICATION.md#what-exact-means), [EXACT.md](EXACT.md)). While generating it reads a GGUF file's Q6_K matrices (and a q|k|v group whose attn_v is Q6_K) as the file has them, as `--fast-native` does, in exact mode's order; prompts read the Q8_0 rows the loader also keeps, so the loader holds both (more memory, faster loading). Until December 15, 2026 exact mode read those matrices as Q8_0 rows; files with Q6_K tensors give other bytes since then. `--exact-q6`, the name this mode had while it was optional, is kept as the same option. Every build with an exact mode does this with the same bytes: x86 and its bare-metal image, and on ARM the default, one-mode exact (`A64_EXACT=1`) and ARMv8.0 builds and the bare-metal images. Qwen3.5 files keep the Q8_0 rows on every build; the x86 `AVX1=1` and `FAST_Q8=0` builds are outside exact mode's definition ([EXACT.md](EXACT.md)).
- `--fast` and `--fast-prompt` differ from exact mode in two places: Q4_K matrices read in prompt chunks, whose activations are rounded to 8 bits with one scale per 256 values, as llama.cpp's q8_K does, but each 32 of them have the 1 to 8 eighths of it that they need (x86 q4kf on AVX-512 VNNI and AMX, q4kf2 on AVX2; ARM q4kb), and the KV cache, kept in 16-bit floats (`--kv f16`, below). Everything else, Q8_0 matrices included, is exact mode's arithmetic in every mode. The bytes are the same at any thread count, with `--no-batch` and in `--chat`; `--fast-prompt`'s are the same on ARM and x86, and so are `--fast`'s where ARM keeps no second rows for writing ([below](#kernel-selection)), except on Intel CPUs with AMX: there the activations have 15 bits, one scale per 256 values, and a weight's code times its scale is rounded to 8 bits, which is nearer still to the unrounded matrix; `--no-q4k-batch` turns the Q4_K prompt kernel off, which with `--kv f32` gives exact mode's bytes. The x86 Qwen3.5 build reads prompts in the same chunks as the ARM engine (all but the last prompt token, in chunks of up to 128, a chunk of one excepted), with the same per-token arithmetic, so Qwen3.5's output matches on both engines in exact mode and with `--fast-prompt`. On x86 the mode flags run on any CPU the engine runs on: without AVX512F, DQ, BW, VL and AVX512_VNNI, and with `--kernel avx2`, the Q4_K prompt kernel is q4kf2 (`vpmaddubsw`, `vpmaddwd`: the same integers and the same two fused steps per super-block as q4kf, so the same bytes; `make test-q4kf`) and every other matmul runs on the exact AVX2 kernels.
- `--fast-native` is `--fast-prompt`, and while generating it reads a GGUF file's Q6_K matrices as the file has them (6.56 bits a weight) instead of the 8.5-bit Q8_0 rows they become at load, and a q|k|v group whose attn_v is Q6_K next to Q4_K attn_q and attn_k (half the layers of a Q4_K_M file) as Q4_K and Q6_K rows instead of one Q8_0 group. Per 32-weight block it keeps exact mode's order: one exact integer total (the Q6_K codes times their 16-weight scales against the 8-bit activations) and one fused multiply-add. While it reads a prompt (every prompt token, in chunks or one at a time) it reads the Q8_0 rows with `--fast-prompt`'s arithmetic, so the loader keeps both: more memory (peak RSS on c7a: Qwen3-1.7B Q4_K_M +11%, Mistral-7B +20%, Qwen3-14B +16%; [BENCHMARKS.md](BENCHMARKS.md#amd---fast-native-december-2026)), prompts at `--fast-prompt`'s speed. The LM head and a tied embedding are Q6_K rows only, in a prompt too (an embedding row is widened as the loader would when it is looked up), so the logits after a prompt differ from `--fast-prompt`'s only where the LM head is Q6_K. The output is not `--fast-prompt`'s; it is the same on ARM and x86 and at every thread count (`make test-fast-native-x86`, `make test-arch-parity`). A file without Q6_K matrices, and an .asmbin, give `--fast-prompt`'s bytes. Qwen3.5, Qwen3.6, Qwen3.8 and Qwen4 on x86-64 with AVX-512 VNNI are different: there a matrix of Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q3_K or IQ3_S, the embedding and the LM head too, stands in memory in the file's bits only (the last two in Q6_K's), for prompts and for generating, so it takes less memory than `--fast-prompt`, and the output isn't ARM's ([MODELS.md](MODELS.md#compact-rows)). On AVX2 CPUs (and with `--kernel avx2`) the Q6_K rows run on AVX2 kernels (q6v2, and q6c2 for an embedding row) with the same bytes. The server turns it on by itself on AMD CPUs with AVX-512 VNNI (Zen 4 and later) and on x86 CPUs without AVX-512 VNNI (AVX2, FMA and F16C: Zen 3 and earlier, Haswell to Skylake), where generating reads fewer bytes for each token and runs faster; Intel and ARM keep their modes (`--fast-native` runs there too, slower on Graviton4 and Graviton2). The ARM one-mode builds (`A64_EXACT=0` or `1`) refuse it (the exact build runs exact mode, which reads the Q6_K rows the same way).
- On an NVIDIA GPU, fast mode also adds the parts of a large product in an order that depends on the card, so the last bits of its scores can differ from exact mode's and from another card's.  A sampled answer can then leave exact mode's at some word ([why](GPU-OPS.md#fast-split-products)).
- `--kv f16` stores each K and V row rounded to 16-bit floats (round to nearest even) and widens it exactly when attention reads it, before the same 32-bit arithmetic as `--kv f32`: the cache takes half the memory, decoding at long contexts reads half the bytes, and the bytes are the same on ARM and x86 and at every thread count, in every mode. It is the default with `--fast` and `--fast-prompt`; exact mode keeps 32 bits unless `--kv f16` is given. Accuracy and speed: [VERIFICATION.md](VERIFICATION.md#16-bit-kv-cache), [BENCHMARKS.md](BENCHMARKS.md#16-bit-kv-cache-december-2026).
- `--kv q8` stores each K and V row in blocks of 32 as llama.cpp's q8_0 does (32 int8 and a 16-bit scale: 8.5 bits a value, a quarter of the 32-bit cache plus 6%) and reads it as llama.cpp reads a q8_0 K cache: the query is quantized the same way and each score is int8 dot products per block (exact integers), scaled by the two blocks' scales and added in a fixed order; V values are widened exactly (int8 times scale) before the 32-bit arithmetic. The same bytes on ARM and x86 and at every thread count, in every mode. Opt-in; nothing uses it by default. Accuracy and speed: [VERIFICATION.md](VERIFICATION.md#8-bit-kv-cache), [BENCHMARKS.md](BENCHMARKS.md#long-contexts-december-2026).
- On x86 prompt chunks of 16 tokens or more (in fast mode for Q4_K matrices all) run on AMX-INT8 where the CPU has it (Sapphire Rapids and later), for Q8_0 matrices and for Q4_K matrices in both modes, else on AVX-512 VNNI, else on AVX2; `--kernel vnni` keeps AMX out, `--kernel avx2` uses AVX2 only. All give the same bytes, except in fast mode for Q4_K matrices with AMX (below).
- Both engines cut prompt text with the reference tokenizer's pre-tokenizer before BPE ([MODELS.md](MODELS.md#tokenizer)), in every build; `--no-pretok` gives upstream's tokenization (the text as one piece), `--pretok` is the default spelled out. The expression is the one of the model's architecture: Qwen3.5's counts combining marks as letters.

The ARM engine has five int8 matmul kernels (all exact), a `clone()` + `futex()` thread pool, weights placed interleaved across nodes on NUMA machines, and a default thread count taken from a container's CPU quota. The sections below describe each.

## ARMv8.0 build

`A64_PORTABLE=1` builds the ARM engine for CPUs without dotprod and without LSE atomics. Give it a build directory of its own:

```bash
make inference-a64-exact inference-a64-fast A64_PORTABLE=1 BUILD=build/portable
```

| | Default build | `A64_PORTABLE=1` |
|---|---|---|
| CPU check at startup | dotprod and LSE atomics | Advanced SIMD only |
| int8 dot product | `sdot` | `smull`, `smull2`, `saddlp`, `addp`: the same four 32-bit lanes for every input |
| Thread pool | LSE (`ldaddal`, `casal`, `swpal`) | `ldaxr` / `stlxr` loops and `stlr` |
| Exact build | every model | every model |
| Fast build | kernel chosen at startup (`Q8_VARIANT=rt`), or one fixed variant | one fixed variant: `Q8_VARIANT=15` (the default here), `1` or `2`. Q8_0, Q4_0 and Q4_K models |
| Does not assemble | | `Q8_VARIANT=16` and `19`, the run-time selection build, a tunable build with `Q8T_R=4` or `Q8T_REPACK=1`: `matmul.s` stops with an error |

- The exact build gives the x86 engine's bytes, as the default exact build does. The fast build gives the bytes of the same `Q8_VARIANT` in the default build.
- No instruction of a later architecture is in either binary (`make test-portable-a64` looks). The Q4 kernels are the default build's, with the `sdot` total computed by `smlal` / `sadalp`, so Q4_0 and Q4_K models give the default exact build's bytes too.
- One `BUILD` directory holds the objects of one setting. Changing `A64_PORTABLE` in a directory rebuilds every A64 object there.
- The bare-metal image is not built this way: its platform code uses LSE.
- It has run under `qemu-aarch64 -cpu cortex-a72` and on Graviton2 (`c6g`, beside the default build) only ([TESTING.md](TESTING.md#armv80-build)). The contributor's measurements on a Radxa ROCK 4D, not reproduced by the project, are in [rock-4d/](../rock-4d/).

## Kernel selection

The fast build picks its matmul kernel at startup from the CPU (MIDR_EL1, read from sysfs) and the thread count. The decode statistics line ends with `kernel=<name>`, and the [cpu line](#the-cpu-line) says which chip was seen and why the kernels are the ones they are.

| CPU | AWS | kernel | Q4 kernel |
|---|---|---|---|
| Neoverse N1 | Graviton2, Azure Ampere Altra (Dpsv5) | `il4sdot` up to 16 threads, `r1legacy` above | `q4il` up to 16 threads, `q4r1` above |
| Neoverse V1 | Graviton3 | `il16sdot` | `q4il` |
| Neoverse V2 | Graviton4 | `il16sdot` up to 8 threads, `il8mmla` above | `q4il` |
| Neoverse V3 | Graviton5 | `il8mmla` | `q4il` |
| Neoverse N2 | - (Azure Cobalt 100: Dpsv6, Dplsv6, Epsv6) | `il8mmla` | `q4il` |
| Cortex-X925, Cortex-A725 | - (NVIDIA GB10, DGX Spark) | `il8mmla` | `q4il` |
| Apple | - | `il16sdot` | `q4il` |
| Qualcomm Oryon | - | `il8mmla` | `q4il` |
| any other / unreadable | - | `r2pf512` | `q4r1` |

- `--kernel <name>` forces one of `r1legacy`, `r1none`, `r2pf512`, `il16sdot`, `il8mmla`, `il4sdot`.
- Each engine takes the other one's kernel names (x86: `avx2`, `vnni`) and keeps its own automatic choice, so one `TIE_ENGINE_ARGS` works on both; any other name exits with status 1 and the same error line on both.
- `il8mmla` needs i8mm. Without it `--kernel il8mmla` exits with status 4, and a table row that picks it gets `il16sdot`.
- Where the table names `il16sdot` and the CPU has i8mm, the engine takes `il8mmla`, so that prompts can be read in chunks; turning the chunks off ([below](#prompts-in-chunks-batched-decode)) or `--kernel il16sdot` keeps the table's choice.
- `il16sdot` and `il8mmla` work on an interleaved layout of the weights, written as the model is loaded (the only copy in memory).
- With `q4il`, exact mode reads a file's Q6_K matrices as a 4-row int8 copy, except above 8 threads on Graviton5 and above 4 on the GB10, where it reads them as the file has them: fewer bytes per token where decode is bound by memory, the same output ([aarch64/DESIGN.md](../aarch64/DESIGN.md#kernel-selection-for-q4)).

The measurements behind each row are in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Run-time kernel selection".

Q4 matrices ([MODELS.md](MODELS.md#qwen3-with-4-bit-weights-q4_0-q4_k)) have their own two kernels, which give identical bytes:

| Kernel | Works on |
|---|---|
| `q4r1` | the file layout, one row at a time |
| `q4il` | a layout written at load time: four rows interleaved with their scale data inline, one sequential stream per row group |

- `--q4-kernel q4r1|q4il` forces the Q4 kernel. `--kernel` still selects the kernel for the Q8_0 matrices of the file, by default the embedding / LM head.
- With `--fast` or `--fast-prompt`, prompt chunks read Q4_K matrices with each token's activations quantized to int8 with one scale per 256 values, of which each 32 have the 1 to 8 eighths that they need, as the x86 engine does: `smmla` with i8mm (Graviton3 and later), `sdot` without it (Graviton2) or on the file layout. The bytes are the same on every ARM CPU, with either Q4 kernel and at any thread count, and differ slightly from reading the prompt one token at a time. `--no-q4k-batch` reads them with the one-vector Q4 kernel instead, the bytes of one token at a time. Exact mode reads them one token at a time.
- For a model with Q4 tensors the statistics line ends with `kernel=<name>, q4=<name>`.
- In exact mode a Q4 file gives the x86 engine's output byte for byte at any thread count, with every kernel.
- `--fast-native` on ARM: as on x86 (above), with the q|k copy of a mixed group kept in the file layout (`q4r1`) whatever Q4 kernel the other matrices take.
- `--fast` on ARM writes from the file's own Q6_K and Q5_K rows, where the engine may have half as much memory again as the weights then take, 6 GB more at most (10 GB for Llama-3.1-8B Q4_K_M). It keeps them beside the 8-bit rows that prompts read: 10 to 30% of the file more is resident (Qwen3-4B Q4_K_M 3.56 GB instead of 2.89, Llama-3.1-8B Q4_K_M 7.10 instead of 5.82, Qwen3.5-4B Q4_K_M 3.7 instead of 3.3), and Graviton5 with 16 cores writes 3 to 17% faster. With less memory, and in the bare-metal images, it writes from the 8-bit rows; those answers can differ.
- `--fast-prompt` on ARM keeps the weights in the file's layout, which the exact kernels read too (Q8 `r2pf512`, Q4 `q4r1`), with no interleaved copies and no NUMA copy, so prompts read somewhat slower than with `--fast`; the bytes are `--fast`'s.
- The NUMA placement and worker mode work with Q4 files.

The Q4 column comes from forcing each kernel on the real Qwen3-1.7B at 1, 8 and 32 threads on Graviton2-5. Decode tok/s, `q4r1` / `q4il`:

| | 1 thread | 8 threads | 32 threads |
|---|---:|---:|---:|
| Graviton2, Q4_0 | 9.7 / 12.1 | 64.3 / 76.5 | 116.6 / 118.3 |
| Graviton2, Q4_K | 7.5 / 10.0 | 52.1 / 65.6 | 115.2 / 115.6 |
| Graviton3, Q4_0 | 14.0 / 19.0 | 89.6 / 107.1 | 151.3 / 155.3 |
| Graviton3, Q4_K | 11.2 / 16.9 | 75.4 / 98.3 | 152.4 / 151.6 |
| Graviton4, Q4_0 | 17.1 / 20.9 | 105.8 / 118.1 | 213.7 / 217.6 |
| Graviton4, Q4_K | 13.5 / 19.4 | 89.0 / 110.8 | 197.8 / 210.5 |
| Graviton5, Q4_0 | 23.4 / 27.7 | 132.3 / 136.7 | 182.4 / 166.1 |
| Graviton5, Q4_K | 16.0 / 23.4 | 96.4 / 125.7 | 181.8 / 167.6 |

`q4il` is the faster kernel at 1 and 8 threads on all four chips. At 32 threads the two are level on Graviton2 to Graviton4 and `q4r1` is faster on Graviton5. Nothing was measured between 8 and 32 threads: the Graviton2 threshold is the Q8 one. Graviton5 took `q4r1` above 8 threads until December 16, 2026; it now keeps `q4il` (with the file's Q6_K rows above 8 threads), because `q4r1` read exact-mode prompts at 0.4 to 0.5 of `q4il`'s speed there ([BENCHMARKS.md](BENCHMARKS.md#nvidia-gb10-and-graviton5-the-kernels-of-cortex-x925-and-cortex-a725-december-16-2026)).

## The cpu line

Both engines write one line to stderr at startup, once the model is loaded (a refused model gets its error line alone), in the same format on ARM64 and x86-64: the CLI, the server's log (`engine cpu`) and the bare-metal image's console all show it. It costs nothing while tokens are generated: it is written once.

    cpu: arm64 · Qualcomm Oryon (0x51/0x001) · dotprod i8mm bf16 · kernels il8mmla + q4il (table)
    cpu: x86-64 · Intel (fam 6 model 143) · avx2 avx512 avx512vnni amx · kernel amx-vnni (features)
    cpu: arm64 · unknown (0x48/0xd01) · dotprod · kernels r2pf512 + q4r1 (fallback: chip not recognized)

`--cpu-info` writes the line alone to stdout and exits 0, without a model (with `-t`, `--kernel`, `--q4-kernel` and `--midr` taken into account). `tie chip` prints it; `tie chip --bench` times every kernel the chip runs ([below](#timing-the-kernels-of-a-chip)).

The grammar. Fields are separated by ` · ` (space, U+00B7 MIDDLE DOT, space); the line ends with a newline:

    cpu: ARCH · CHIP (ID) · FEATURES · KW KERNELS (WHY)

| Field | Values |
|---|---|
| `ARCH` | `arm64` or `x86-64` |
| `CHIP` | ARM64: the chips of the selection table (`Neoverse N1`, `Neoverse V1`, `Neoverse V2`, `Neoverse V3`, `Neoverse N2`, `Cortex X925`, `Cortex A725`, `Apple`, `Qualcomm Oryon`), else the maker of one of its rows (`Arm`, `Qualcomm`), else `unknown`. x86-64: `Intel`, `AMD`, `Hygon`, else `unknown` |
| `ID` | ARM64: `0x` + MIDR_EL1 implementer (2 hex digits) `/0x` + part number (3 hex digits), lowercase; `0x00/0x000` when MIDR_EL1 cannot be read. x86-64: `fam F model M`, decimal, extended fields added, as `/proc/cpuinfo` prints them |
| `FEATURES` | the ones that bear on the kernels, in this order. ARM64: `dotprod i8mm bf16 sve sve2` (AT_HWCAP / AT_HWCAP2). x86-64: `avx2 avx512 avx512vnni amx` (CPUID, with the register state enabled by the OS; `avx512` is F, DQ, BW and VL). `none` when there are none |
| `KW KERNELS` | ARM64: `kernels Q8 + Q4`, the kernel of the Q8_0 matrices and the one of the Q4_0 / Q4_K matrices (also for a model without Q4 tensors: the choice is made before the model is read). A build without run-time selection (`A64_EXACT=1`, a fixed `Q8_VARIANT`): `kernel fixed`. x86-64: `kernel NAME`: `avx2`; `vnni` (AVX-512 VNNI for prompt chunks and for one token); `vnni-avx2` (VNNI for chunks, AVX2 for one token's Q8_0 rows: CPUs other than Intel without `--kernel vnni`; one token's Q4_K rows take VNNI there too, with up to 2 of the pool's threads per L3 domain); `amx-vnni`, `amx-avx2` (AMX-INT8 for chunks); `avx` and `f32` in the `AVX1=1` and `FAST_Q8=0` builds |
| `WHY` | `table`: the selection table's row for this chip. `features`: a rule on CPU features (x86-64 always; ARM64 worker slots, which take `il8mmla` where i8mm is there). `forced`: `--kernel` or `--q4-kernel`. `build`: no choice in this build. `fallback: TEXT`: the engine wanted something else: `chip not recognized` (no row: the defaults), `MIDR unreadable` (the sysfs file is missing, as in some containers and under qemu-user on another architecture), `no i8mm` (the row names `il8mmla`; the CPU runs `il16sdot`), `no avx512vnni` (`--kernel vnni` on a CPU without it: AVX2) |

As a regular expression (`parse` in `aarch64/tests/cpu_line_test.py`, which the tests use):

    ^cpu: (arm64|x86-64) · ([A-Za-z0-9 ]+) \((0x[0-9a-f]{2}/0x[0-9a-f]{3}|fam [0-9]+ model [0-9]+)\) · ([a-z0-9]+( [a-z0-9]+)*) · (kernels?) ([a-z0-9-]+( \+ [a-z0-9-]+)?) \((table|features|forced|build|fallback: [A-Za-z0-9 ]+)\)$

with `0x..` IDs on `arm64` only, and `kernels` with two names, `kernel` with one. New chips, features, kernel names and fallback texts may appear; the shape does not change.

### Timing the kernels of a chip

    tie chip --bench [-m MODEL] [-t T ...] [-n TOKENS] [-r ROUNDS]

runs the engine's own pick and every forced kernel combination (ARM64: the six Q8 kernels times the two Q4 kernels; x86-64: `avx2`, `vnni`) that gives other kernels than the pick, skipping the ones the CPU refuses, with a prompt of about 600 tokens in exact mode, at each thread count (default: 4 or fewer if the machine has fewer CPUs, and all of them). Each setting runs `-r` times (default 3), the settings interleaved round by round; the estimate of runs and time comes first. It records prompt and decode tok/s (the median, with the lowest and highest round) and a checksum of each answer, then prints a GitHub issue body: the cpu line, `/proc/cpuinfo`, the release tag or commit, the model, the thread counts, the timings table, whether all checksums are equal (exact mode gives the same bytes with every kernel: `no` is a bug), and the forced combination that beats the engine's pick by 5% or more without losing over 2% elsewhere, in every round or by more than the rounds' spread, if one does. Progress goes to stderr, the issue body to stdout. Without `-m` it says so and downloads the Qwen3-1.7B Q4_K_M file of the site's Qwen3 page once (1.1 GB, checked against its SHA-256) into `~/.cache/tie` (`TIE_CACHE`). The engine is `--engine`, `TIE_ENGINE_PATH`, `/asm-llm`, the one that `make` wrote beside this `tie`, or `asm-llm` on PATH; where none of these is there it's the one that the release of `tie` published. On a Mac it runs with Docker or Podman.

## NUMA

On a machine with more than one NUMA node online, at 3 threads or more, both engines load the model into memory interleaved across the nodes (`set_mempolicy` around the load; no second copy).

Docker's default rights don't allow that call.  The engine then spreads the model itself: its loader goes to a CPU of each node in turn and touches that node's part of the memory first.  That gives most of the speed, and **`--cap-add SYS_NICE` gives all of it**:

| Writing, tok/s, 128 tokens | c8i.24xlarge, Qwen3-4B Q8_0 | Q4_K_M | c9g.16xlarge, Qwen3-4B Q8_0 | Q4_K_M |
|---|---:|---:|---:|---:|
| outside a container | 77 | 106 | 72 | 102 |
| in a container, before | 43 | 64 | 40 | 59 |
| in a container, now | 75 | 83 | 67 | 84 |
| with `--cap-add SYS_NICE` | 77 | 106 | not measured | not measured |

`--numa-interleave=0` or `=1` overrides the automatic choice. The table below was measured when this was a copy of mapped weights; the placement is the same, the load path is not, and it has not been measured again.

Measured on Graviton5 (2 nodes), decode tok/s:

| Threads | copy off | copy on |
|---:|---:|---:|
| 1 | 49.7 | 46.1 |
| 2 | 88.5 | 83.0 |
| 3 | 104.2 | 119.6 |
| 4 | 129.8 | 147.0 |
| 8 | 196.7 | 241.8 |
| 16 | 191.2 | 320.4 |

Below 3 threads no copy is made by default: it costs 7% at one thread and 6% at two.

With the interleaved placement on, the weights of the interleaved kernels (`il16sdot`, `il8mmla`, `q4il`) stay on 4 KiB pages; otherwise the engine asks for huge pages (`madvise`). Huge pages put each 2 MiB of a matrix on one node: on a c9g.16xlarge (two nodes) `il8mmla` decoded 20-25% slower with them (Qwen3-0.6B, 16 threads: 223 against 284 tok/s; Qwen3-1.7B: 117 against 138), at the same prompt speed. On a single node they make no clear difference and stay on.

## Context length

- `-c N` (the server's `TIE_CTX_LEN`) sets the context, the KV cache, in tokens: 2,048 by default, at most the model's own maximum (an `.asmbin`'s header, a GGUF file's `context_length`). A larger `-c` is lowered to that maximum. `-c auto` (or `-c 0`) is the server's default: the longest context that the memory allows, up to that maximum.
- `-c auto` counts what every slot needs to have a whole context at the same time: the KV cache, and once the attention scratch of a prompt's chunk and, for a model with a running state, that state with its [copies](../server/README.md#the-next-message-of-a-chat). All of it fits in three quarters of the memory available less 256 MiB. The rest is for the engine's other buffers, the answers that the server keeps, and whatever else runs. A model that runs one request at a time (Qwen3.5, 4-bit weights, Gemma 4 and others) needs one cache, whatever `--slots` says. The pages come as the context fills, so a long context that nobody uses costs no memory and no time at the start. It never gets fewer tokens than `-c 8192` would. Where the kernel counts a mapping as memory at once (`vm.overcommit_memory=2`) it stops at 8,192.
- A context of N tokens (`-c N`) is also lowered to what the memory available holds of the KV cache, so that a long request is refused ("prompt too long", the server's 400 `context_length_exceeded`) instead of the engine running out of memory part way through it. On Linux, once the model is loaded: MemAvailable of `/proc/meminfo`, at most the cgroup's limit less its usage without its file pages, which the kernel can drop (`memory.max`, `memory.current` and `memory.stat` at the cgroup mount root, or cgroup v1's `memory.limit_in_bytes`, `memory.usage_in_bytes`, `memory.stat`; of a mapped `.asmbin`, on x86, only the inactive ones; `--cgroup-root DIR` reads them under DIR), of which 7/8 may go to the KV cache, and 15/16 to it, the attention scratch of a prompt's chunk and that chunk's activations together: one copy per worker slot (`--slots`; one alone for a model that runs one request at a time), times `--mem-share N` when N engines share the machine (the server passes its `TIE_WORKERS`). Not below 256 tokens. The engine says so on stderr (`[asm-llm] context: N tokens, what the memory available holds of the KV cache (asked for M)`), and READY carries the lowered context. The image without an operating system doesn't lower a `ctx_len=N`; without the line it goes by the largest free piece of its memory as `-c auto` does, and takes 2,048 tokens at least ([BAREMETAL.md](BAREMETAL.md#requests-at-once)).
- Before the engine reads the weights of a GGUF file (on ARM64, of an `.asmbin` too) it looks whether they, and what a start takes beside them, fit into the memory available, swap included. If not, it ends with a line that has both numbers and with status 78, instead of being killed by the kernel. `--no-mem-check` leaves that out. Weights of less than 64 MiB aren't looked at.
- On an NVIDIA GPU the container goes by the card's free memory. `TIE_CTX_LEN=N` asks for N tokens, also for more than the engine takes by itself. If they don't fit, it takes as many as do and says so at the start ([GPU-OPS.md](GPU-OPS.md#the-context-by-itself)).  In the image without an operating system `ctx_len=N` in `LLM.CFG` does the same ([how to set it](build-your-own.md#another-context-length-for-a-gpu-disk)).
- The KV cache grows with `-c`: the per-model figures are in [MODELS.md](MODELS.md), in 32-bit floats; `--kv f16` (the default with `--fast`, `--fast-prompt` and `--fast-native`) halves them, `--kv q8` takes 17/64 of them.
- A prompt holds up to the larger of 8,192 tokens and the context (`-p`, `--tokens`, a worker request). Linux passes at most 128 KiB in one argument, so a longer `-p` text goes through the worker (`--worker`, the server) instead.
- A worker request is one frame (TOKENS, TEXT and CHAT segments together) of at most 16 bytes for each token of the context, 1 MiB at least and 16 MiB at most; `--max-request BYTES` gives it more, up to those 16 MiB; a TEXT segment needs room for its tokens, a CHAT segment its bytes plus 16.

## Thread count and CPU quotas

- Without `-t` (or with `-t 0`), both engines run one thread per usable CPU, at most 64 (the most `-t` takes). With more CPUs than 64 on fewer cores, the x86-64 engine and the server run one per core. Under a CPU quota (`docker run --cpus=N`) they run N threads: N beat N - 1 by 10 to 35%, and by 1 to 24% with another process busy in the container. On x86 with SMT (hyperthreads) too: 16 threads on 8 cores beat 15 in all but one case measured. Upstream left one CPU free everywhere, which cost up to 30% on a 4-vCPU instance. Every CPU means every CPU on AMD EPYC too: `-t 64` on the c7a.16xlarge runs 64 threads ([BENCHMARKS.md](BENCHMARKS.md#x86-every-cpu)).
- Usable CPUs are the CPUs in the process's affinity mask, capped by the CPU quota of its cgroup. The quota is found through `/proc/self/cgroup`, including quotas set on parent cgroups. The quota cap is this repository's addition.
- The server with `TIE_THREADS=0` passes the same count.
- So `docker run --cpus=4` on a larger host gives 3 threads.
- Speed by thread count and instance size, and which size to pick on Graviton4 and Graviton5: [BENCHMARKS.md](BENCHMARKS.md#thread-count-and-instance-size).
- `-t N` is clamped to [1, 64] on both engines, and the decode statistics line reports the pool size.
- Attention past 512 positions runs in chunks of 512 per head on both engines, merged in a fixed order, so long contexts use more threads and the output does not depend on the thread count ([aarch64/DESIGN.md](../aarch64/DESIGN.md)).
- Thread placement (x86 engine): the threads are spread over the L3 cache domains, one per physical core before any second hardware thread of a core. On an AMD chip with two L3 domains (CCDs), eight threads left to the scheduler can land on one domain and run at about half speed. No thread is bound to one CPU: each may run on every CPU of its domain (with two hardware threads per core on the first ones, or on the second ones), and on all of them while other programs keep the CPUs busy. So several engines on one machine, or containers with `--cpus`, find the CPUs that are free. Nothing is bound at all with one L3 domain and no SMT, with `--cpus`, or when `/sys/devices/system/cpu` has no topology. A tighter `taskset` or cpuset still applies, because only the CPUs in the affinity mask are used. The ARM64 engine binds nothing.

Containers: [docker/README.md](../docker/README.md#threads-and---cpus). Server: [server/README.md](../server/README.md#thread-count).

## Prompts in chunks, batched decode

Both engines read a prompt in chunks through a batched matmul, with the same
output as one token at a time: up to 128 tokens on ARM and in the x86 Linux
engine (each weight matrix is then streamed from memory once per 128 prompt
tokens), up to 32 in the x86 bare-metal kernel. With `--slots` an ARM slot
reads 32 at a time while another slot is busy, so the other slots' next
tokens wait no longer than before. The x86 engine does it
for Qwen3 models with Q8_0 weights (upstream pull request #80); `FAST_Q8=0`,
Qwen3.5 and Q4 weights read one token at a time. On a CPU with AVX-512 VNNI
the x86 engine's batched matmul is `q8v_batch_range` (`shared/matmul.asm`)
for matrices whose rows are whole 128-byte groups: tiles of 2 rows by up to 4
tokens, each weight vector loaded once per tile, with the AVX2 kernel's
integer lane dots, scale products, fused multiply-adds and reduction order,
so the output bytes are the AVX2 kernel's, the x86 recordings' and the ARM
exact build's (`make test-q8b` compares the kernels byte for byte;
`make bench-q8b` times them). On Intel CPUs with VNNI the 1-token matmul of
decode is `q8v_range`, the same arithmetic two rows at a time. Q4_K rows of
decode take `q4k1v_body` on CPUs with AVX-512 VNNI (on AMD with up to 2 of the
pool's threads per L3 domain, beyond which decode is bound by memory and the
AVX2 rows are as fast): four rows per pass,
one per 128-bit lane, with the AVX2 rows' float steps in their order, so the
same bytes (`make test-q4kv`). A prompt chunk's
attention runs as one pool job; with pairs of query heads (Qwen3) an item is
a pair of heads, a chunk of 512 positions and 8 of the chunk's tokens, which
read each cached K row and each block of 32 V rows once for all 8, with each
token's own operations in its own order (`ga_block`). On CPUs with AVX-512
(heads of 64 or 128) prompt and decode attention widen each block's K rows
once into a staging area laid out like the dot product's four accumulators,
sum eight scores' partials together and let two rows or heads share each V
row (`ga_block_z`, `gbz_*`): the same operations per score, the same bytes.
The x86 thread pool
hands out rows and items in chunks from a shared counter, so a slow thread
takes fewer of them; a 1-token matmul keeps one fixed slice of rows per
thread. Rows are independent, so the output does not change. The ARM fast build (every
kernel: `il8mmla`, `il16sdot`, `r2pf512`, `r1legacy`, `r1none`) and the ARM
exact build do it for Qwen3 models with Q8_0, Q4_0 or Q4_K weights (every
Q4 kernel: `q4il`, `q4r1`) and for Qwen3.5 models (Kev included), all but
the prompt's last token; in worker mode also for the prompts of SCORE and
POINT requests (`/v1/decide`, `/v1/systemone`). `--no-batch`
or `--no-batch-prompt` turns it off; both engines take both names, in worker
mode too.

To see where a prompt's time goes on ARM, `make inference-a64-trace` builds
`build/a64/trace/asm-llm`, which prints per chunk the wall time of each kind of
step (the four layer matmuls, attention, the per-token phases) and each
thread's busy time, wait and rows on stderr, then the totals, plus a startup
line with the CPU's MIDR_EL1 and the kernel. Format: [aarch64/DESIGN.md](../aarch64/DESIGN.md),
"Prompt-chunk trace build". The normal binaries contain none of it.

`--batch B` (2 to 16) benchmarks batched decode: B copies of the `-p` prompt,
sequence s starting from prompt token s, decoded together for `-n` tokens,
then one `GEN_TOKENS` line per sequence and the total speed. Each sequence's
tokens are those of a single run of the same token list.

## Worker mode and server

`asm-llm --worker` (both engines) loads the model once and answers framed requests on stdin/stdout. The protocol is specified in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Worker mode". With `--slots N` (2 to 16) the worker runs N requests side by side and decodes them together, each giving the bytes it would give alone: the ARM engine in every mode with every kernel (`il8mmla` reads the slots' vectors together, the others one at a time), the x86 engine in its default build (AVX2) in every mode, both for Qwen3 with Q8_0 weights. Where batched decode does not apply (Qwen3.5, Q4 matrices, the x86 AVX1 build) it has one slot. With more than one slot both engines also run SCORE and POINT requests (`/v1/decide`, `/v1/systemone`) in a slot while the others generate, and say so in READY. The server sets it from `TIE_SLOTS` (default 4).

The Go front end in [server/](../server/README.md) supervises a worker and serves an OpenAI-compatible API on port 8080:

```bash
make server
TIE_NO_API_KEY=1 build/server/server -listen 127.0.0.1:8080 -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
```

`TIE_NO_API_KEY=1` with `127.0.0.1` is for a try on your own machine.  Without it the server needs a token, `TIE_API_KEY` or `TIE_API_KEY_FILE`, or it doesn't start.

With a check file beside the model the server refuses a damaged file at
start (`make tie-crc`, then `build/tie-crc write models/qwen3-0.6b-q8_0.asmbin`
writes `models/qwen3-0.6b-q8_0.asmbin.crc`); without one it starts and says
the model is not verified; `TIE_VERIFY=0` skips the check
([server/README.md](../server/README.md#model-check-at-start)). The
bare-metal image does the same with `MODEL.CRC` ([BAREMETAL.md](BAREMETAL.md#the-model-check)).

### Chat templates

TIE writes a model's prompt itself, in a form of its own for each family.  At its start the server runs the chat template in the GGUF file on ten conversations and looks for the form that gives the same text.  So a file whose uploader has only worded the template anew starts like its maker's.  The log names the form:

```
level=INFO msg="chat template" form="Qwen3 2507" by="its text, the same as TIE's"
```

Some files' templates write only their functions otherwise than the maker's own does today, as Unsloth's and LM Studio's of Qwen3-Coder-30B.  TIE takes the form, writes functions as the maker does, and says so in a warning.  The gpt-oss files of Unsloth, LM Studio and bartowski leave out an empty line behind the system message that OpenAI's template has.  TIE writes it, and the log says that too.

If no form writes the same, the log has a warning with the first difference.  The model still starts if the engine knows its family by the template's control tokens, as with a fine-tune that has another system message.  If the engine doesn't know it, the start ends with `the chat template in the GGUF file is none the engine knows`.  A model that was made for one of the forms all the same starts with the form's name, or its number:

```bash
TIE_CHAT_FORM="Llama 3.1" ...        # the server; -chat-form
build/asm-llm -m model.gguf --chat-form 1 -p "Hello"
```

The engines alone don't run the template.  They know it by its text or its control tokens, and `--chat-form N` is what the server tells them.

| Form | N | | Form | N |
|---|---|---|---|---|
| Llama 3.1 | 1 | | Granite 4.2 | 16 |
| Llama 3 | 2 | | Nemotron 3.5 | 16 |
| DeepSeek-R1 | 3 | | Nemotron 3 | 17 |
| DeepSeek-R1, thinking | 4 | | Qwen4 | 18 |
| Qwen2.5 | 5 | | Muse Glimmer | 21 |
| ChatML | 6 | | Inkling 2 | 22 |
| Mistral v0.3 | 7 | | Granite 3.0 | 23 |
| SmolLM2 | 8 | | Qwen3 2507 | 24 |
| Granite 3.1 | 9 | | Phi-4 | 25 |
| Phi-4-mini | 10 | | Qwen3 | 32 |
| Gemma 4 | 11 | | Qwen3.5 | 34 |
| Gemma 4 E | 12 | | Ornith 1.5 | 35 |
| gpt-oss | 13 | | Qwen3.8 | 36 |
| Granite 4.0 | 14 | | Qwen3-Next | 38 |
| Granite 4.1 | 15 | | Qwen3-Coder-Next | 39 |
| | | | Qwen3-Coder (30B) | 40 |

### Guess-ahead

Much of what a model writes stood in the prompt or in its answer before: the code that it changes, the names in a summary, the keys of a JSON list.  So the CPU engines look where the
last tokens stood before, take what followed there as a guess, and compute the scores behind up to 15 guessed tokens in the same pass as those for the next one.  This is on by default.  To switch it off:

| | |
|---|---|
| the engine by itself | `--guess off` |
| a container | `TIE_ENGINE_ARGS="--guess off"` |
| an image without an operating system | `engine_args=--guess off` in `LLM.CFG`, behind the words that are there |

The program for AMD GPUs doesn't have it, and doesn't know the setting.  The one for a Mac's GPU guesses with files that have the model's [own guessing layer](#the-models-own-guessing-layer), and with no others.

- **On a CPU the answer is the same, byte for byte,** in exact and in fast mode.  Every token is chosen as always, greedily or drawn, with a schema, a `logit_bias` or `logprobs`.  When it is the one that was guessed, the scores for the next are there already.  When it isn't, the rest is thrown away.
- It needs no second model, and looks only at the request's own text.
- **With `tools`, a call's names and signs can be guessed from its first token on.**  The server and the images without an operating system write an outline of the calls behind the prompt, each function once with a place for each value, in the words that the model has for them.  From a call's first token on the guesser goes along there, and waits at such a place until the model has written the value.  Only the guesser reads it: it isn't part of the prompt, and isn't counted as such.
  Functions whose names and arguments together are beyond 6,000 bytes are left out of it.  Models with [TIE's own form](TOOLS.md) of calls have no outline, and neither has DeepSeek V4.1, for which the engines don't guess.
- `--guess auto`, the default, starts once a text has shown that it repeats, and stops when guessing no longer pays: it adds up what each guess would have won or lost, also of those that it doesn't run, and runs them only while that is a gain.  It measures what a pass takes with more tokens in it, on this machine and at this length of text.  Guesses run
  only if every request in the pass could bear it should all of them be wrong: it may lose half a pass, 0.4% of its time, part of what guesses have won for it, and an eighth of what they are worth in its text by then.  Guesses that can't run are looked at all the same, so a text whose first guesses were wrong gets them later if it repeats.
- `--guess N` always checks N guesses (1 to 15), whether it pays or not.  It is for tests.
- With `--guess` given, the engine says at its end on stderr how many guesses were right.
- **Someone who watches an encrypted stream can see how much of an answer repeats, and roughly where,** because tokens that were guessed right arrive together; never the words ([SECURITY.md](SECURITY.md)).  `--guess off` ends that.
- **The NVIDIA container has it too,** with two or more slots, for the models that take several requests at a time: Qwen3, gpt-oss, Gemma 4 and Llama on an A10G, an L4 and an L40S.  It is on by default where two or three rounds of six to eight kinds of text on that card had none that got more than 0.5% slower:
  in both modes for Qwen3-4B, Qwen3-8B and Gemma 4 12B on all three cards, in fast mode for Gemma 4 26B-A4B on the L40S, and in both modes for Llama 3.1 8B on the A10G, and on the L4 with `TIE_SLOTS=2` or more (Q4_K_M files).  Three kinds of text do get slower, all in exact mode: new code with Qwen3-4B by 0.1% on the A10G and 0.4% on the L40S, and a chat with Qwen3-8B by 0.3% on the A10G.  Elsewhere `--guess auto` asks for it.  With gpt-oss-20b it hardly pays.
  - Here guesses start later than on a CPU: only once they would have saved three passes in this text, or with the outline of a request's functions, and only as many as make a pass better by half.  When guesses have won two passes for the request, a quarter is enough.
  - In exact mode the answer is the same byte for byte.  In fast mode a request's scores with guesses are those that it has beside other requests, which can differ from those it has alone ([docs](GPU-OPS.md#fast-mode-beside-others)), so an answer can be another one than with `--guess off`.
  - Whether and how much it guesses follows from the request and from constants for the model and the card, never from a clock.
- **Which models on CPUs:** Qwen3, Llama, Qwen2, Granite and the others whose layers keep nothing but their keys and values, gpt-oss, Gemma 4, Qwen3.5, 3.6 and 3.8, Qwen4, Qwen's mixtures, and those with Mamba-2 layers (Nemotron 3 and 3.5, Granite 4.0-H).  On x86-64 the output matrix has to be Q8_0 (or a type that is read as Q8_0), but for Gemma 4.
  Qwen3.5 to 3.8, Qwen4 and Mamba-2 layers carry a state from token to token that a wrong guess would change.  The guesses of a pass leave it alone: the engine keeps what each would have changed, and the next pass applies that for those that were right.  Nothing runs twice, and when several requests write at the same time, a wrong guess touches no other request's state.  (Qwen4 runs one request at a time.)  Inkling 2 runs as without guesses.

#### The model's own guessing layer

Some files of Qwen3.5, 3.6, 3.8 and Qwen4, of models made from them, and of Nemotron 3.5 Lightning have a small extra layer that was trained to guess the token after the next one (multi-token prediction, `nextn_predict_layers` 1).  For Gemma 4 Google has trained small models that do the same, in files of their own: one for each size, with four layers that read what the big model has kept of the text.  The CPU engines use either as a second source of guesses, also in a text that never repeats.  It makes one guess at a time and says how sure it is of it.  How often it's right when it is so sure, each text shows as it goes.  So the engine checks as many of its guesses as pay, up to seven in a pass, and stops where the layer isn't sure enough.  With a model that carries a running state (Qwen3.5 to 3.8, Qwen4, Mamba-2) three is the most.  Whatever gives more tokens for the time runs: the text's guesses, the layer's or none.  The answers stay the same, byte for byte, in every mode.

| | |
|---|---|
| on where it pays (the default) | `--guess-layer auto` |
| off, and not loaded | `--guess-layer off`, or `--guess off` for all guesses |
| always N of its guesses, 1 to 7 (3 with a running state), where the text has none (for tests) | `--guess-layer N` |
| from a file of its own | `--mtp FILE`; the server: `TIE_MTP_PATH`; `tie serve`: by itself, see below |

**The layer in a file of its own.**  For Gemma 4 and some other models the layer is published beside the model, as `mtp-*.gguf` (ggml-org's files, and some of Unsloth's).  Name it with `--mtp`:

```
asm-llm -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --mtp mtp-Qwen3.6-35B-A3B-Q8_0.gguf -p "..."
```

- `tie serve MODEL.gguf` takes the one that lies beside the model by itself.  `--mtp get` downloads the one that goes with the model, at a pinned revision, and checks its SHA-256: Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B, Qwen3.5-4B, Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.8-27B and Nemotron 3.5 Lightning.  `--mtp FILE` names one, `--mtp off` leaves it out.
- The layer's file may come from somebody else than the model's, and have other types.  Only the layer is read from it.  Its embedding and output matrix, if it has them, stay in the file: the model's own are used.  Gemma 4's files have an output matrix of their own, much smaller than the model's, and that one is used.
- A file that is damaged, or isn't this model's, is refused before the model is loaded, with one line that says why: another architecture, another number of layers, another width or other settings, or the embedding of another model or version (Qwen3.6-27B's file with Qwen3.8-27B).  Gemma 4's files are held against the model by its width, its attention heads and its windows, which differ between the five sizes.  Models made from one of the sizes can use its file.  `tie check MODEL --mtp FILE` looks at the headers alone.
- [Receipts](RECEIPTS.md) and `/v1/models` say whether the engine uses the file, `used` with its SHA-256 or `not used` and why.  [Attestation](ATTESTATION.md) measures it, as it does the model.
- The CPU engines read it, and the engine for NVIDIA cards on x86-64.  There it is as with a file that has the layer inside: it guesses for as long as that pays, and `TIE_DRAFT=0` leaves it out.  On a card that hasn't run a model of this kind with its layer, or has no room for the layer, the engine says so and starts the model without it.
- On a Mac's GPU `tie-metal` reads it for Qwen3.5, 3.6 and 3.8.  With another model it starts without the file and says so there.

- How often its first guess is right, with Ornith 1.5 9B and greedy answers: 58% in a story, 80% in new code, 91 to 97% in edits, JSON and tool calls.
- With Nemotron 3.5 Lightning 30B-A3B: 75% of its first guesses, over a story, new code, an edit, JSON, a summary and tool calls together.
- **Which files have it:** the table is in [MODELS.md](MODELS.md#files-with-a-guessing-layer).  A file without it runs as before.
- It guesses for each of several requests that write at the same time, too: what it has read of one stays with that one, and is wiped when the request ends.  A pass has room for 16 tokens, so 16 requests at once leave none for guesses.
- **On a Mac's GPU** (`tie-metal`) it is on by default as well, with the same switches, in fast and in exact mode: up to three guesses in a pass, the text's or the layer's, for its one request at a time.  Here too the answer is the same, byte for byte.  A call's outline is read there, too.
- **On a DGX Spark** (`tie-nv`) `--guess-layer auto` asks for it, in both modes.  It has run on the emulator only.
- Gemma 4's takes the memory of its weights alone, 45 MB for E4B and 0.3 GB for 12B.  Qwen's takes that of its weights (about one layer's), keys and values as those of one more attention layer for each slot, and less than two more running states, for all slots together.
- With `--guess` or `--guess-layer` given, the engine says at its end how many of the guesses were the layer's, and how many of those were right.
- The NVIDIA container uses the layer of Qwen4, 3.8, 3.6 and 3.5 files too, in each text for as long as it pays; `TIE_DRAFT=0` leaves it out ([QWEN4.md](QWEN4.md#drafting)).  The container for AMD's V710 does the same with files of Qwen3.5 to 3.8 ([GPU-AMD.md](GPU-AMD.md#qwen35-on-the-v710)).  On the A10G, L4 and L40S the layer of Qwen3.5 to 3.8 guesses for several requests at a time, too.  Files of Qwen3.5 to 3.8 with such a layer start on NVIDIA's cards in fast mode on the L40S and the RTX PRO 4500, the mixtures on an A10G too, and in exact mode on the RTX PRO 4500, but for Qwen3.8-27B's, which start on more ([gpu/README.md](../gpu/README.md)).

`make test-guess-x86`, `make test-guess-a64` and, on a Mac, `make test-metal-guess` and `make test-metal-mtp-file` compare every frame of an engine's answers with and without guesses.  `tests/guess/bench.py` measures a model of yours.  How fast it is by task, and against llama.cpp: [BENCHMARKS.md](BENCHMARKS.md#by-task-with-guess-ahead-december-29-2026).

### Speculative decoding

With `TIE_DRAFT_MODEL_PATH` the server runs a small draft model of the same
tokenizer beside the model and decodes greedy requests speculatively: the
draft proposes tokens, the model checks them in one batched pass and keeps
those that are its own, so the text is the model's own byte for byte
([server/README.md](../server/README.md#speculative-decoding)). Both
engines speak the SPEC frame it uses ([aarch64/DESIGN.md](../aarch64/DESIGN.md#speculative-decoding-spec-frames)).

```bash
TIE_NO_API_KEY=1 build/server/server -listen 127.0.0.1:8080 -engine build/asm-llm -model Qwen3-14B-Q4_K_M.gguf \
    -draft-model Qwen3-0.6B-Q8_0.gguf
```

Defaults: up to 6 drafts a pass (`-draft-k`), cut at the first one the draft gives below 0.6 (`-draft-p-min`).

### Embeddings and reranking

With Qwen3-Embedding-0.6B the server answers `POST /v1/embeddings` (OpenAI's shape), with Qwen3-Reranker-0.6B `POST /v1/rerank` (query, documents, `top_n`); see [server/README.md](../server/README.md#embeddings-and-reranking-v1embeddings-v1rerank) and [MODELS.md](MODELS.md#embeddings-and-reranking-qwen3-embedding-qwen3-reranker). From the CLI, `--embed FILE` writes the L2-normalised embedding of the prompt (with `<|endoftext|>` appended) as float32 values and generates nothing:

```bash
python3 scripts/export_weights.py --model-dir Qwen3-Embedding-0.6B --out qwen3-embedding-0.6b-q8_0.asmbin
build/asm-llm -m qwen3-embedding-0.6b-q8_0.asmbin --raw -p "Paris is the capital of France." --embed vec.f32
```

### Decisions instead of text

For yes/no checks, routing and classification the server has a second way to ask: `POST /v1/decide` runs the prompt through the model once and reads the model's scores for a fixed set of options at the position where the answer would start. Nothing is generated. It works with the stock Qwen3 and Qwen3.5 weights, on both engines, behind the same bearer token and TLS as the other `/v1` routes.

```bash
curl -s localhost:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "input": "URGENT!!! You have won $1,000,000. Click here to claim your prize now.",
  "questions": [{"id": "spam", "prompt": "Is this message spam?", "type": "bool"}]}'
```

Qwen3-0.6B answers (x86-64 engine, numbers rounded):

```json
{"id": "decide-8c11a701a14d1cbbc340a0f2", "object": "decision", "created": 1796104772, "model": "qwen3-0.6b",
 "decisions": [
  {"id": "spam", "choice": "yes", "index": 0,
   "probabilities": {"no": 0.0681, "yes": 0.9319},
   "logprobs": {"no": -2.6862, "yes": -0.0706},
   "tokens": {"no": 1, "yes": 1}, "option_mass": 1.0, "ms": 1493.9344}
 ],
 "usage": {"forward_passes": 55, "prompt_tokens": 55},
 "timing": {"prefill_ms": 1493.2013, "queue_ms": 0.0008, "score_ms": 0.7331, "total_ms": 1494.5995}}
```

- A question has `"type": "bool"` (the options `yes` and `no`) or its own `"options": ["billing", "shipping", "technical"]`. The answer gives the chosen option, the probabilities normalized over the options, the raw log-probabilities and timing.
- A yes/no question costs exactly one forward pass per prompt token. Several questions about one input share the passes over the input.
- `"messages": [...]` in place of `"input"` decides about the last user message of a conversation.
- On `/v1/chat/completions`, `"logprobs": true` with `"top_logprobs": N` (up to 20) reports the same kind of scores for generated tokens, and `"logit_bias"` adjusts them.  Both work in the GPU container for NVIDIA cards too, not on a Mac's GPU.

### Structured output

For field extraction (invoices, claims, forms) `/v1/chat/completions` takes OpenAI's `response_format`: with `{"type": "json_schema", "json_schema": {"schema": {...}}}` the reply is a JSON value of the schema, with `{"type": "json_object"}` a JSON object. The engine allows only tokens that continue a valid value, so a reply that ends with `finish_reason` `"stop"` always parses and matches; a schema outside the supported subset is refused with a 400 that says where. The bare-metal image serves it too, and so do the GPU container and the GPU image for NVIDIA cards ([on a GPU](STRUCTURED.md#on-a-gpu)). Supported keywords, examples, cost and limits: [STRUCTURED.md](STRUCTURED.md).

Agents can use OpenAI's `tools` with [every model](TOOLS.md) that chats: the model answers with calls of your functions, and their arguments fit the schemas ([TOOLS.md](TOOLS.md)).

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Claim HP-4471902, Maria Gonzalez, burst pipe on 2026-01-22, estimate $7,850."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "claim", "schema": {
    "type": "object", "properties": {"policy": {"type": "string"}, "date_of_loss": {"type": "string", "format": "date"},
                                     "estimate": {"type": "number"}},
    "required": ["policy", "date_of_loss", "estimate"], "additionalProperties": false}}}}'
```

This reads a general chat model's scores. It is not a model trained or calibrated for decisions, and how good a 0.6B model's decisions are has not been measured: the request and answer in full, the cost, the limits and a benchmark that would measure it are in [server/README.md](../server/README.md#decisions-v1decide). The bare-metal image does not serve this route.

The server can terminate TLS itself: `-tls-cert` and `-tls-key` (`TIE_TLS_CERT`, `TIE_TLS_KEY`) switch it to HTTPS (TLS 1.2 or later, HTTP/1.1 and HTTP/2), and `-tls-client-ca` (`TIE_TLS_CLIENT_CA`) requires client certificates. Renewed certificate files are picked up without a restart. Without these it serves plain HTTP. `TIE_API_KEY` or `TIE_API_KEY_FILE` (`-api-key`, `-api-key-file`) requires `Authorization: Bearer <token>` on everything except `/healthz` and `/readyz`; without a token or a client CA the server starts only with `TIE_NO_API_KEY=1`. Details: [server/README.md](../server/README.md#tls). The bare-metal images that a release has speak HTTPS themselves, with a key that each start makes anew ([SECURITY.md](SECURITY.md#https-in-the-image)); on a cloud an image takes its bearer token from a `TIE_API_KEY=<token>` line in the instance's user data, falls back to `api_key=` in its `LLM.CFG`, and refuses every `/v1/` request without either ([BAREMETAL.md](BAREMETAL.md#token-from-the-instance-metadata)), so one released image serves every deployment.

## Images and AWS

Prebuilt images (linux/amd64 and linux/arm64 under one tag, Qwen3-0.6B Q8_0 weights included):

```bash
docker run --rm -it ghcr.io/jpr5/tie:eval-qwen3-0.6b                       # chat REPL
docker run --rm ghcr.io/jpr5/tie:eval-qwen3-0.6b -p "Hello" -n 64           # one-shot
docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 ghcr.io/jpr5/tie:server-qwen3-0.6b   # OpenAI-compatible server
```

One `Dockerfile` builds an `eval` image (REPL or one-shot) and a `server` image; linux/amd64 carries the x86 engine and linux/arm64 the A64 engine, also as one multi-arch tag (`make image-server-multi`). See [docker/README.md](../docker/README.md).

ECS task and service templates for Graviton or x86, not yet applied to an AWS account: [deploy/aws/README.md](../deploy/aws/README.md).
