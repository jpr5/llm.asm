# Apple GPU (Metal): design

Roadmap item 9: TIE on the GPU of Apple M-series Macs, as a native macOS
program. Started Dec 15, 2026 on an M5 Max (40-core GPU, 128 GB), macOS
27.2.1, Xcode 27.3. Everything marked measured was run on that machine;
the rest is design.

## Form

A container on a Mac runs in Docker's Linux VM, which sees no GPU, so the
Apple GPU form is a native program: `tie-metal`, one arm64 Mach-O file.

- **The engine is a worker, the front end is TIE's Go server.** The Go
  server (`server/`) already builds for darwin/arm64 (it is pure Go; the
  Linux-only pieces have `_other.go` twins). It starts an engine as
  `ENGINE_PATH -m MODEL -c CTX ... --worker` and speaks the worker protocol
  ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Worker mode") over stdin and
  stdout. `tie-metal --worker` is the planned third engine behind it, beside
  the arm64 and x86-64 CPU engines and the NVIDIA GPU worker
  (`gpu/vfio/worker.asm`). TLS (Go's `crypto/tls`), the bearer token, limits,
  the queue and streaming are the container images' own: the form changes
  where the program runs, not the front end (decision 68).
- **Packaging (planned):** `tie build --form macos` makes a directory (and a
  `.tar.gz`): `bin/server` (`GOOS=darwin GOARCH=arm64`, the same flags as the
  images' `/server`), `bin/tie-metal`, `model/model.gguf` with its `.crc`,
  `licenses/` with `BUILD.JSON`, and a launchd property list that runs the
  server as a user agent (or a daemon) with `ENGINE_PATH=bin/tie-metal`,
  `SLOTS=1`, `WORKERS=1`. Both binaries are ad-hoc signed by the linker; a
  Developer ID signature and notarization are a release-pipeline step for
  binaries downloaded through a browser (Gatekeeper), not needed for a
  `curl`/`tar` install. No installer, no kernel extension, no daemon of ours
  beyond the server.
- **What runs today:** `tie-metal -m MODEL.gguf --ids 1,2,3 -n N` (greedy
  from prompt token ids; ids to stdout, timings to stderr) and `--bench PP TG
  R` (llama-bench's pp and tg tests). Not yet: `--worker` (it needs the
  tokenizer and chat template; the plan is to assemble the arm64 CPU
  engine's `tokenizer.s`, `pretok.s` and worker framing for Mach-O, so the
  GPU program tokenizes exactly as the CPU engine does).

## Reaching Metal from assembly

TIE is assembly; Metal is an Objective-C API. The options:

| way | what the program carries | verdict |
|---|---|---|
| Objective-C or Swift shim | a second language, its compiler and runtime conventions in the build | no |
| metal-cpp (Apple's C++ headers) | C++, a C++ compiler, templates that end in `objc_msgSend` anyway | no |
| **the Objective-C runtime from assembly** | nothing: `objc_msgSend` with selectors registered at start | **chosen** |

Compiled Objective-C is nothing but `objc_msgSend(receiver, selector,
args...)`. `gpu/metal/mtl.s` does the same: at start it registers the 26
selectors it uses (`sel_registerName`), takes the device from
`MTLCreateSystemDefaultDevice` (Metal.framework's one C entry point) and
drives queues, buffers, pipelines and encoders by sending messages. The
only care needed is each method's C signature under AAPCS64 (e.g. an
`MTLSize` of three `NSUInteger` is a 24-byte struct, passed by reference).
Kernel names become strings through CoreFoundation's
`CFStringCreateWithCString` (toll-free bridged to `NSString`); the metallib
reaches `newLibraryWithData:error:` through libdispatch's
`dispatch_data_create`. Every command buffer is made inside an autorelease
pool (`objc_autoreleasePoolPush/Pop`), so nothing leaks across tokens.

macOS has no stable system-call ABI (Apple changes syscall numbers and
semantics between releases; only libSystem is the interface), so the few OS
services the program needs (`open`, `lseek`, `mmap`, `write`, the clock)
are libSystem calls, not `svc`. Linked: libSystem, libobjc, Metal.framework,
CoreFoundation. No libc++ and no Foundation code of ours.

**Kernels** are Metal Shading Language (`gpu/metal/kernels.metal`), compiled
ahead of time with Xcode's Metal toolchain (`-std=metal4.0`) into
`tie.metallib`, which `mtl.s` links into the program's `__TEXT` with
`.incbin`: one file, no shader compiler at run time, and the GPU code is a
fixed artifact covered by the binary's hash. (llama.cpp compiles its
shaders from source at start: about 5 s on this machine the first time.)

Build: `scripts/metal/build.sh` (Xcode command-line tools plus `xcodebuild
-downloadComponent MetalToolchain`) -> `build/metal/tie-metal`, about 170 KB
including the metallib.

## Memory: unified, and no weight copies

- The GGUF file is mapped read-only (`mmap`, `MAP_SHARED`) and the whole
  mapping becomes one `MTLBuffer` with `newBufferWithBytesNoCopy`: the GPU
  reads the file's pages where the page cache holds them. Kernels address a
  tensor by its byte offset in the file. No upload, no repacking, no
  dequantized copy, no second copy of anything (decision 53); a tied LM head
  is the embedding table itself.
- One arena (`newBufferWithLength`, shared storage) holds everything else:
  activations for a prompt chunk of 512 tokens, the decode scratch, and the
  KV cache (half precision, `layers x kv_heads x ctx x 128`, sized by `-c`).
  Measured: Qwen3-0.6B at `-c 4096` 483 MiB (KV 448 MiB), Qwen3-4B 661 MiB
  (KV 576 MiB). llama.cpp's f16 cache at the same context is the same size.
- Both buffers are bound once per command encoder (indices 0 and 1); a
  dispatch sends only its pipeline, its argument block (`setBytes`) and its
  grid.

## Kernels and the forward pass

All weights are read in the GGUF block formats: Q4_K, Q6_K (the two types of
a Q4_K_M file) and Q8_0.

| op | decode (one token) | prompt (chunks of up to 512 tokens) |
|---|---|---|
| EMBED | `k_embed`, one row, and the row's partial sums of squares | `k_embed`, B rows |
| NORM | no launch: the GEMVs that read the normalized vector apply it, from partial sums of squares that the kernel which wrote x left (one per simdgroup) | `k_norm` (adds the previous projection's residual first; writes half rows) |
| MATMUL | `k_mv_q4k`, `k_mv_q6k`, `k_mv_q80`: 2 simdgroups x 4 rows, up to three stacked matrices per launch (q \| k \| v, gate \| up), codes decoded in registers, input mode (plain, rmsnorm, silu*up) a template parameter; `y += W x` and partial sums for the two residual projections | `k_mm_*`: Metal 4 tensor ops (`matmul2d`, the M5's GPU neural accelerators), 64 weight rows x 128 tokens per threadgroup; weight blocks decoded to half in threadgroup memory per K step of 64, activation rows (half, or f32 for `k_mmf_*`) read in place |
| ROPE_KV | no launch: done by the attention kernel | `k_rope_b`, in place on the packed q \| k \| v rows: a threadgroup per token, angles once, one head per simdgroup; K and V to the cache, q back into its row as half |
| ATTENTION | `k_attn_dec`: a threadgroup per (query head, 256 positions), 4 lanes per key, online softmax; `k_attn_red` merges chunks past 256 positions | `k_fa`: flash attention on the tensor units, 32 queries x 64 cache rows per step, lazy rescaling |
| SWIGLU | no launch: read by the down GEMV | `k_swiglu`, in place on the packed gate \| up rows (half h over the gate's first bytes, a threadgroup per row) |
| LAST_ROW | (x is one row) | `k_lastrow`, with the pending residual |
| ARGMAX | `k_argmax` on the GPU | the same |

The argmax writes the next token id where the next step's embedding reads
it (the state block's token), so decode steps are queued three deep
without the CPU waiting for each token; the CPU reads ids as their command
buffers complete and stops at EOS (steps queued past it are discarded). One
command buffer per token, one concurrent compute encoder, barriers only
where a launch depends on an earlier one: q | k | v (one or two launches,
by weight type) and gate | up are one wait each, so a decode layer has five.

## The op layer (roadmap item 7)

`OPLAYER-INTERFACE.md` (v1 Dec 15, 11:58 pm; v2 Dec 16, 1:15 am) defines the
shared op numbers, the family programs (`.opb`, which the macros of
`gpu/bm/runtime/ops/opg.inc` write from `gpu/bm/runtime/ops/families/<family>.asm`), an op
runtime per host ISA and a backend table. This engine runs the shared `qwen3.opb`
(Dec 16):

| piece | here |
|---|---|
| op set and record | `gpu/metal/ops.inc`: the shared numbers and the shared 304-byte op call record (OPA v2: W / W1 / W2, M, K, ADD, IN, IN2, OUT, LDY, AUX, A3..A7, ROWS) |
| family | the shared `qwen3.opb`, assembled at build time (`nasm -f bin`) from the op layer's `qwen3.asm` and built into the binary (`--opb FILE` runs another) |
| interpreter (arm64) | `gpu/metal/prog.s`: the `.opb` header, expressions over the GGUF's metadata (`gguf.s` indexes every key and tensor), tensor templates per layer with their type lists, scalars, activations, views, per-layer states, `for` / `if` graph code; fills the record and hands it to the runtime. A dry run of the forward graph at load sizes the runtime's own buffers (the residual scratch, decode attention's partials) |
| op runtime (arm64) | `gpu/metal/opsrt.s`: picks the first pack row whose op, weight type, input form and row count match; keeps each activation's form; views (columns of another activation's rows); asks for a barrier only when a launch reads or overwrites columns that a launch since the last barrier wrote |
| pack | `gpu/metal/pack.s` (rows, argument writers) and `kernels.metal` (pipelines); every weight type's layout is the GGUF file's (no conversion, no copy) |
| backend table | `gpu/metal/backend.s`: `alloc`, `upload`, `download`, `map`, rows, layouts, `graph_begin`, `launch`, `graph_end`, `graph_run`, over `mtl.s` |

How the record is read here:

- **Stacked matmuls** (`w=wq w1=wk w2=wv`, `w=wgate w1=wup`): one call per
  run of matrices of one type and row length whose boundaries fall on 64
  rows; the kernels take up to three base addresses (the matrices stay
  where they are in the file), and a run's rows land in a view of OUT at
  its first column. In a Q4_K_M file q | k is one launch and v (often
  Q6_K) another; in a Q8_0 file q | k | v is one.
- **In-place packed rows**: ROPE_KV `in=qkv out=qkv` and SWIGLU `in=gu
  in2=up out=gu` write their half-precision outputs over the first bytes of
  their own rows; the readers take the row stride of the packed activation.
- **NORM's last-row flag** normalizes row B-1 of the chunk (with its
  pending residual added, not written back); LAST_ROW and the head's calls
  are one row while B in expressions stays the chunk's.
- **RoPE**: the kernels compute the angles, so a rope's fields carry its
  theta instead of table addresses; no tables are allocated.
- **Hazards** are column ranges of base activations, so the stacked calls'
  outputs into different columns of one row run together.

Forms are this backend's private activation formats (the interface leaves
formats other than f32 to each backend): `MNORM` (rmsnorm of a source, not
written: computed by the reader), `MSWI` (silu(gate) * up, not written),
`MROPE` (q/k norm and RoPE, done by the attention kernel), `MH` (half rows,
the tensor units' operand, at twice the f32 row stride in halfs) and `MADD`
(f32 rows that still owe a prompt GEMM's residual, folded into the next
norm). A pack row that only describes its output launches nothing; that is
how NORM, SWIGLU and ROPE_KV fuse into their readers in decode without the
program knowing.

`qwen3.ops` lists Q4_K and Q6_K (what the sm86 pack lays out); this pack
also runs Q8_0. A Q8_0 file is refused with the shared program ("does not
list the type") and runs with a build of the program whose lists add
`q8_0` (`--opb`).

What this backend asks of the interface (OPLAYER-INTERFACE.md, "Requests
from Metal"): `graph_end` submits and `graph_run` waits, so decode steps
queue before the first is waited on; ARGMAX writes the state block's token
as well as `out_tok`, so a queued step reads its input on the GPU; a call's
own row count beside the chunk's B; and Q8_0 in `qwen3.ops`.

## The worker (`--worker`)

`tie-metal -m MODEL.gguf -c CTX|auto [-t N] [--fast] --worker` speaks the
CPU engines' worker protocol (aarch64/DESIGN.md, "Worker mode") on stdin and
stdout, so TIE's Go server (`server/`) runs it as it runs `asm-llm`:
`ENGINE_PATH=tie-metal`, `MODEL_PATH=MODEL.gguf`, `SLOTS=1`, `WORKERS=1`
(`-t` and `--fast`, which the server passes, are accepted and change
nothing). `gpu/metal/worker.s`:

- READY: 36 bytes, one slot; the server renders the Qwen3 template itself
  and sends TOKENS and TEXT segments (CHAT works too).
- GENERATE with RESET: greedy runs as `--ids` does (the GPU's argmax feeds
  the next step, steps queued three deep) and sends each TOKEN as its step
  completes; with a temperature the CPU engine's `sample_top_p` picks from
  the logits where the GPU left them (shared memory), one step at a time.
  Stops at EOS, `max_tokens` or the context; CANCEL and end of input are
  polled between tokens, as the CPU engine does.
- SCORE (`/v1/decide`): the prefix once, each group's own tokens after it,
  each candidate's first token from the group's logits and one pass per
  further token; ln p as the CPU engine computes it (`rs_prep` / `rs_lp`:
  `softmax_avx2`, `argmax_f32`, `log_f64`), SCORED frames, DONE.
- Refused with ERROR 5 and the reason (the server answers 400 "... is not
  supported"): LOGPROBS, BIAS, GRAMMAR (logprobs, logit_bias,
  response_format), POINT (embeddings, systemone), a GENERATE without RESET.

**The tokenizer is the CPU engine's own code.** `scripts/metal/macho.py`
turns `aarch64/gguf.s`, `tokenizer.s`, `pretok.s`, `arch.s`, `math.s` and
their includes into Apple-assembler sources (`adrp`/`:lo12:` to
`@PAGE`/`@PAGEOFF`, `.type`/`.size`/`.arch` dropped, `.rodata` to
`__DATA,__const`, `.L` labels to Mach-O's `L`), and the build assembles and
links them; nothing in them is edited. `gpu/metal/cpuglue.s` gives that code
what the rest of the CPU engine would: its context and loader state, the
loader's read and allocation functions over tie-metal's mapping of the
file, and `tok_load`, which runs the CPU engine's `gg_parse` and
`gg_tokenizer` as its loader does for a GGUF file. `tie-metal --tokenize
TEXT` prints the chat prompt's ids; `gpu/metal/tests/tokcheck.py` compares
them with the CPU engine's (Dec 16: the same ids for all 14 prompts,
compare.py's eight and six of accented Latin, CJK and emoji, Greek,
Cyrillic, Hebrew and Arabic, code with tabs, runs of spaces, URLs).

Checked end to end (Dec 16, 10:16 to 10:22 am, the server built for
darwin/arm64 from `server/`, Qwen3-4B Q4_K_M, `CTX_LEN=4096`):
`/v1/chat/completions` greedy, streamed, sampled with a seed (twice the same
text), with thinking on, multi-turn with a system message, a 1,383-token
prompt (three chunks), `max_tokens` reached (`length`), a prompt past the
context (400 `context_length_exceeded`), a client that disconnects mid-stream
(`cancelled`, no engine restart), logprobs refused (400); `/v1/decide` with a
bool and a four-option question. The same SCORE frame on the CPU engine
(`--fast`) gives scores within 0.3 of tie-metal's (-28.44 / -31.23 / -38.87
against -28.69 / -31.36 / -38.70). `server/integration_worker_test.go`
(written for the NVIDIA worker) expects `/v1/decide` to be refused, which
tie-metal serves, so it stops at that check.

## Correctness

The GPU's fast-mode arithmetic is checked against llama.cpp's Metal backend
on the same token ids and for identical reruns, not against the CPU's exact
bytes (decision 63). `gpu/metal/tests/compare.py` tokenizes eight chat
prompts (6 short, 542 and 1,972 tokens) with TIE's CPU engine (`--fast`,
linux/arm64 container), gives the ids to tie-metal and to llama-server
(llama.cpp 3f4c934, Metal, greedy), and compares up to 64 generated tokens.

Measured Dec 16 (op-layer build 19d1afc5; Qwen3-0.6B, 1.7B and 4B again on
the benchmarked build d2ab727b and its successor; at 1:50 am all four again
on the build that runs the shared `qwen3.opb`, Q8_0 with the program's
type lists widened: the same counts):

| model | tokens equal to llama.cpp, from the first | prompts with identical reruns |
|---|---|---|
| Qwen3-0.6B Q4_K_M | 295 of 327 | 8 of 8 |
| Qwen3-1.7B Q4_K_M | 335 of 335 | 8 of 8 |
| Qwen3-4B Q4_K_M | 265 of 265 | 8 of 8 |
| Qwen3-0.6B Q8_0 | 311 of 311 | 8 of 8 |

The one place they part (Qwen3-0.6B, the 542-token prompt, token 28) is a
near tie: llama.cpp's own log-probabilities there are -0.799 (" multiple",
tie-metal's pick) and -0.820 (" tasks", what llama.cpp's decode picked); TIE's
CPU engine in fast mode parts from tie-metal at the same token.

## Speed

`gpu/metal/tests/bench.sh` runs `tie-metal --bench` and `llama-bench`
(llama.cpp 3f4c934, its Metal backend with the M5's tensor API, flash
attention on, n_ubatch 512) interleaved: for each round, every test on both
engines, the order alternating by round, each run after 10 s of idle GPU (a
laptop GPU slows by 20-30% under minutes of sustained load, which would favour
whichever engine runs first). pp N: a prompt of N tokens from an empty cache;
tg128: 128 tokens one at a time from an empty cache. One warm-up run, then the
timed run; tok/s.

Measured Dec 16, 12:52 to 1:05 am Pacific, tie-metal d2ab727b, M5 Max, three
rounds, under the benchmark lock; the machine as quiet as it got that night
(57-69% idle: other agents' containers, Spotlight and a backup, no other
GPU work). Means, with the range of the three rounds:

| model | test | tie-metal | llama.cpp Metal | tie-metal vs llama.cpp |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | pp128 | 13,170 (13,144-13,213) | 11,101 (11,094-11,115) | +18.6% |
| | pp512 | 28,798 (28,703-28,898) | 24,313 (24,133-24,468) | +18.4% |
| | pp2048 | 24,900 (24,879-24,916) | 19,998 (19,931-20,039) | +24.5% |
| | tg128 | 604 (599-608) | 481 (469-493) | +25.6% |
| Qwen3-1.7B Q4_K_M | pp128 | 7,475 (7,395-7,565) | 6,614 (6,610-6,618) | +13.0% |
| | pp512 | 12,747 (12,713-12,778) | 11,110 (9,857-11,769) | +14.7% |
| | pp2048 | 12,037 (12,022-12,046) | 10,619 (10,581-10,661) | +13.4% |
| | tg128 | 316 (315-317) | 285 (278-290) | +10.9% |
| Qwen3-4B Q4_K_M | pp128 | 3,080 (3,072-3,092) | 2,812 (2,808-2,817) | +9.5% |
| | pp512 | 5,673 (5,657-5,686) | 5,108 (5,088-5,126) | +11.1% |
| | pp2048 | 5,231 (5,179-5,307) | 4,492 (4,425-4,615) | +16.5% |
| | tg128 | 151 (150-152) | 153 (147-157) | -1.0% |

Ahead in 11 of 12 and in aggregate for every model; Qwen3-4B decode is level
(inside llama.cpp's own spread). Tried for it, A/B under the lock, four
alternating rounds each: 2 or 8 rows per simdgroup (140, 145 against 151
tok/s), 4 or 8 simdgroups per threadgroup (151, 145: no gain), the GEMV
loops unrolled twice (144), unaligned 32-bit loads for Q6_K (no change),
the normalized input staged in threadgroup memory as half (135: fewer
threadgroups fit on a core).
Earlier the same night, before the op-layer restructuring, a cooler machine
gave 160-162 against llama.cpp's 152-153 for the same test.

Running the shared `qwen3.opb` (Dec 16, 1:51 to 1:59 am, under the lock,
69% idle, against the hand-written family of d2ab727b, interleaved, three
rounds): Qwen3-4B pp128 3,091 vs 3,092, pp512 5,677 vs 5,675, pp2048 5,320
vs 5,259, tg128 154.7 vs 151.7; Qwen3-0.6B pp128 13,186 vs 13,103, pp512
28,772 vs 28,855, pp2048 24,973 vs 25,030, tg128 599 vs 612 (the stacked
gate | up GEMV is slower on this small model; see "What is left").
The arena at `-c 4096` is 650 MiB for Qwen3-4B (packed q | k | v and
gate | up rows, no separate q, h or half-q buffers), 31 MiB less.

Memory at `-c 4096`, Qwen3-4B (d2ab727b): tie-metal's arena was 681 MiB beside the
mapped model file (KV cache 576 MiB); llama-server at the same context
allocates 576 MiB of KV cache, 81 MiB Metal and 24 MiB CPU compute buffers
and a 0.6 MiB output buffer (682 MiB), also beside its mapped file.

What made the difference, in order: queuing decode steps without a CPU
round trip (argmax and embedding on the GPU); decode attention per query
head with RoPE angles computed once; norm and SwiGLU fused into the GEMVs
(and the sum of squares carried from the kernel that wrote x); prompt
attention and GEMMs on the tensor units; no barrier between independent
launches.

## What is left

1. **The worker's refusals:** logprobs and logit_bias (the logits are in
   shared memory; the CPU engine's `w_emit_logprobs` and bias code can run
   on them), structured output (the CPU engine's `jgram.s` through the same
   Mach-O path), POINT, continuing a conversation without RESET, more than
   one slot. Then `tie build --form macos` (directory and launchd plist).
2. **Sampling** is the CPU engine's `sample_top_p`, one step at a time;
   sampled decode does not queue steps on the GPU yet.
3. **More families on the same ops:** Qwen2.5, Llama, Mistral (no q/k norm,
   biases, other RoPE flags: new pack rows, no new runtime); Qwen3.5 needs
   the CONV_L2, DELTA and GATED_NORM kernels.
4. **Stacking policy:** stacked gate | up cost Qwen3-0.6B decode 2%
   (599 vs 612 tok/s, under the lock, 1:51-1:59 am) and gained Qwen3-4B
   2%; single A/B runs the same night put the loss on gate | up (q | k
   alone 609-610, none stacked 608-609, gate | up alone 601-602). So matmuls
   stack only when the first matrix has at least `STACK_MINROWS` rows
   (build setting, 4096): Qwen3-4B keeps both stacks, Qwen3-0.6B runs its
   matrices apart. Not yet re-measured on a quiet machine with this rule.
5. **Limits today:** head dim 128; one MTLBuffer for the whole model file
   (`maxBufferLength`: larger files need the weights split over several
   buffers); context up to 65,536.
6. **Exact mode on Metal** is roadmap item 10.
7. **Qwen3-4B decode** is level with llama.cpp, not ahead. A diagnostic
   build without barriers (wrong results) ran far faster on Dec 16 morning
   (not a quiet machine, so no figure here): the drain and ramp at the five
   barriers of each layer, not the GEMVs' bandwidth, is where the time
   goes. The five phases per layer (q | k | v, attention, wo, gate | up,
   down) are the dependencies themselves; what is left is shortening each
   phase's tail. `MV2_MAXM` (build setting, 0 = off) gives the GEMVs of at
   most that many rows two rows per simdgroup (twice the threadgroups, same
   results); it is built and checked (same tokens) but not yet measured
   quietly. Earlier note: the GEMVs stream
   the model file once per token in 6.6 ms (about 380 GB/s overall); next
   to try: q/k/v and gate/up as one launch each (stacked rows, one grid
   instead of three and two), and a Q4_K GEMV with llama.cpp's
   arithmetic order (masked 16-bit codes scaled once per sub-block).
