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
| MATMUL | `k_mv_q4k`, `k_mv_q6k`, `k_mv_q80`: 2 simdgroups x 4 rows, codes decoded in registers, input mode (plain, rmsnorm, silu*up) a template parameter; `y += W x` and partial sums for the two residual projections | `k_mm_*`: Metal 4 tensor ops (`matmul2d`, the M5's GPU neural accelerators), 64 weight rows x 128 tokens per threadgroup; weight blocks decoded to half in threadgroup memory per K step of 64, activation rows (half, or f32 for `k_mmf_*`) read in place |
| ROPE_KV | no launch: done by the attention kernel | `k_rope_b`: a threadgroup per token, angles once, one head per simdgroup |
| ATTENTION | `k_attn_dec`: a threadgroup per (query head, 256 positions), 4 lanes per key, online softmax; `k_attn_red` merges chunks past 256 positions | `k_fa`: flash attention on the tensor units, 32 queries x 64 cache rows per step, lazy rescaling |
| SWIGLU | no launch: read by the down GEMV | `k_swiglu` (half rows) |
| LAST_ROW | (x is one row) | `k_lastrow`, with the pending residual |
| ARGMAX | `k_argmax` on the GPU | the same |

The argmax writes the next token id where the next step's embedding reads
it (the state block's token), so decode steps are queued three deep
without the CPU waiting for each token; the CPU reads ids as their command
buffers complete and stops at EOS (steps queued past it are discarded). One
command buffer per token, one concurrent compute encoder, barriers only
where a launch depends on an earlier one: q, k and v GEMVs run side by side,
as do gate and up, so a decode layer has five.

## The op layer (roadmap item 7)

`OPLAYER-INTERFACE.md` v1 (Dec 15, 11:58 pm) defines the shared op numbers,
the family programs (`.opb`), an op runtime per host ISA and a backend table.
This engine has that shape (Dec 16):

| piece | here |
|---|---|
| op set | `gpu/metal/ops.inc`: the shared numbers (EMBED 1 .. QUANT 9) and an op call record (OPA: op, weight and type, M, K, ADD, rows, activation slots A0..A3, AUX) |
| family | `gpu/metal/qwen3.s`: Qwen3 dense as op calls; no kernel names. It stands in for `qwen3.opb` until the shared programs and their encoding exist (the oplayer worktree had no code yet on Dec 16, 12:45 am); then an arm64 interpreter of the `.opb` replaces it and nothing else changes |
| op runtime (arm64) | `gpu/metal/opsrt.s`: picks the first pack row whose op, weight type, input form and row count match; keeps each activation's form; asks for a barrier only when a launch reads or overwrites what a launch since the last barrier wrote |
| pack | `gpu/metal/pack.s` (rows, argument writers) and `kernels.metal` (pipelines); every weight type's layout is the GGUF file's (no conversion, no copy) |
| backend table | `gpu/metal/backend.s`: `alloc`, `upload`, `download`, `map`, rows, layouts, `graph_begin`, `launch`, `graph_end`, `graph_run`, over `mtl.s` |

Forms are this backend's private activation formats (the interface leaves
formats other than f32 to each backend): `MNORM` (rmsnorm of a source, not
written: computed by the reader), `MSWI` (silu(gate) * up, not written),
`MROPE` (q/k norm and RoPE, done by the attention kernel), `MH` (half rows,
the tensor units' operand) and `MADD` (f32 rows that still owe a prompt
GEMM's residual, folded into the next norm). A pack row that only describes
its output launches nothing; that is how NORM, SWIGLU and ROPE_KV fuse into
their readers in decode without the family knowing.

What this backend asks of the interface, for the coordinator: `graph_end`
submits and `graph_run` waits, so a caller can queue graphs (decode steps)
before waiting on the first; ARGMAX writes the state block's token as well
as `out_tok`, so a queued step reads its input on the GPU; and an op call
needs its row count (the head after LAST_ROW is one row inside a prompt run).

## Correctness

The GPU's fast-mode arithmetic is checked against llama.cpp's Metal backend
on the same token ids and for identical reruns, not against the CPU's exact
bytes (decision 63). `gpu/metal/tests/compare.py` tokenizes eight chat
prompts (6 short, 542 and 1,972 tokens) with TIE's CPU engine (`--fast`,
linux/arm64 container), gives the ids to tie-metal and to llama-server
(llama.cpp 3f4c934, Metal, greedy), and compares up to 64 generated tokens.

Measured Dec 16 (op-layer build, 19d1afc5):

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
interleaved, round by round, under the shared benchmark lock.
