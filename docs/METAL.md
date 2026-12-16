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
| embedding | `k_embed`, one row | `k_embed`, B rows |
| RMSNorm | fused into the GEMVs that read the normalized vector: each threadgroup takes the sum of squares itself | `k_norm` (rows; adds the previous projection's residual first; writes half) |
| projections | `k_mv_q4k`, `k_mv_q6k`, `k_mv_q80`: 2 simdgroups x 4 rows, 8 lanes per 256-weight block, codes decoded in registers; `y += W x` for the two residual projections; down reads `silu(gate) * up` on the fly | `k_mm_*`: Metal 4 tensor ops (`matmul2d`, the M5's GPU neural accelerators), 64 weight rows x 128 tokens per threadgroup; weight blocks decoded to half in threadgroup memory per K step, activation rows read in place |
| q/k norm, RoPE (NeoX), KV store | inside `k_attn_dec` | `k_rope_b` |
| attention | `k_attn_dec`: a threadgroup per (query head, 256 positions), 4 lanes per key, online softmax; `k_attn_red` merges chunks past 256 positions | `k_fa`: causal flash attention on simdgroup matrices, 32 queries x 32 keys per step |
| SwiGLU | fused into the down GEMV | `k_swiglu` |
| LM head, argmax | GEMV with the final norm fused, `k_argmax` on the GPU | the last row only |

The argmax writes the next token id where the next step's embedding reads
it, so decode steps are queued three deep without the CPU waiting for each
token; the CPU reads ids as their command buffers complete and stops at EOS
(steps queued past it are discarded). One command buffer per token, one
concurrent compute encoder, explicit buffer barriers only between dependent
dispatches (q, k and v GEMVs run side by side, as do gate and up): five
barriers per layer in decode.

## Correctness

The GPU's fast-mode arithmetic is checked against llama.cpp's Metal backend
on the same token ids and for identical reruns, not against the CPU's exact
bytes (decision 63). `gpu/metal/tests/compare.py` tokenizes eight chat
prompts (6 short, 542 and 1,972 tokens) with TIE's CPU engine (`--fast`,
linux/arm64 container), gives the ids to tie-metal and to llama-server, and
compares 64 greedy tokens.

## Speed

`gpu/metal/tests/bench.sh` runs `tie-metal --bench` and `llama-bench`
interleaved, round by round, under the shared benchmark lock.

## The op layer (roadmap item 7)

`OPLAYER-INTERFACE.md` v1 (Dec 15, 11:58 pm) defines the shared op numbers,
the family programs (`.opb`), an op runtime per host ISA and a backend table
(`alloc`, `upload`, `download`, `map`, pack rows and layouts, `graph_begin`,
`launch`, `graph_end`, `graph_run`). Mapping of this engine onto it:

- backend table: `mtl.s` (alloc = `mtl_new` / `mtl_wrap`, map = the shared
  buffer's `contents`, graph = one command buffer and encoder, launch =
  `mtl_dispatch` + `mtl_barrier`, graph_run = commit + wait);
- pack: `kernels.metal` plus a row table (op x weight type -> pipeline,
  argument writer, grid); the layout of every weight type is `GGUF`;
- op runtime: an arm64 interpreter of the family programs, replacing
  `qwen3.s`, which is today's hand-written Qwen3 graph in the same ops
  (EMBED, NORM, MATMUL, ROPE_KV, ATTENTION, SWIGLU, ARGMAX, LAST_ROW).

Two needs of this backend for the interface: decode steps that are queued
without a wait (the state block's `out_tok` feeding the next step's `token`
on the GPU), and fused rows (NORM into MATMUL; ROPE_KV into ATTENTION;
SWIGLU into the down MATMUL).
