# Apple GPU (Metal)

TIE on the GPU of Apple M-series Macs, as a native macOS program: a
[download](#the-download) with each release, or built from source
(`make metal-macos`, [Packaging](#packaging)).

| Family | Fast mode | Exact mode (the CPU engines' bytes) |
|---|---|---|
| Qwen3 | yes | yes |
| Qwen3.5 | yes | yes |
| Qwen3.5 / 3.6 mixture of experts | yes | yes |
| Qwen4 | yes | yes |
| gpt-oss | yes ([speeds](#gpt-oss-the-gptoss-program)) | yes |
| Llama 3.x, Mistral v0.3, SmolLM2, Qwen2.5, Phi-4-mini | yes | yes |
| Qwen3's mixture of experts (Qwen3-30B-A3B) | yes | yes |
| Gemma 4: 12B, 31B, E2B, E4B, 26B-A4B | yes | yes |
| Muse Glimmer 1.5, Granite 3, 4.1 and 4.2 | yes | yes |
| Nemotron 3 Nano 4B and 30B-A3B, Nemotron 3.5 Lightning 30B-A3B | yes | yes |

Of the larger files of these families some have answered questions on a Mac, and others have only been started: each family's
section says which. Granite 4 with Mamba-2 layers, Inkling 2, Qwen3-Next and DeepSeek V4.1 don't run on Metal.
Everything here marked measured was run on an M5 Max (40-core GPU, 128 GB), macOS 27.2.1, Xcode 27.3.

## The download

In Terminal, in any folder:

```bash
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")
F=tie-$V-macos-arm64
curl -fL --remote-name-all https://github.com/jpr5/llm.asm/releases/download/$V/$F.tar.gz{,.sigstore.json}
cosign verify-blob $F.tar.gz --bundle $F.tar.gz.sigstore.json \
  --certificate-identity https://github.com/jpr5/llm.asm/.github/workflows/release.yml@refs/tags/$V \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com &&
  tar xzf $F.tar.gz && $F/bin/tie-serve qwen3-4b-q4_k_m
```

That finds the newest release, downloads it (4 MB), checks who made it, and starts the server on
`http://127.0.0.1:8080`. It takes cosign 3.1.3 or newer (`brew install cosign`), or
2.6.5 or newer of the 2.x line: [older ones](https://github.com/sigstore/cosign/security/advisories/GHSA-fx35-mq7g-6g98)
can be made to accept a file somebody else signed. The first start downloads the model (2.5 GB) into the
folder and checks it; later starts use that file. Ctrl-C stops the server. In a
second window:

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

- **Models by name:** `qwen3-4b-q4_k_m` and `qwen3.5-4b-q4_k_m`. `tie-serve` alone
  lists them. **Your own file:** `tie-serve MODEL.gguf`, of a family in the table above.
- **Another port:** `TIE_LISTEN=127.0.0.1:9000` before the command. On an address that
  other machines reach, it needs a token, `export TIE_API_KEY=$(openssl rand -hex 32)`,
  or `TIE_NO_API_KEY=1` to do without. **Exact mode:**
  `TIE_EXACT=1`. Everything else is the server's own ([settings](../server/README.md)).
- **To remove it,** delete the folder. Nothing is installed and nothing outside it
  is written.

### Checking who made it

The release also has a `.sha256` beside the archive. It shows that a
download is whole, not who made it: whoever could replace one could replace both.
The signature shows who, which is why the command above goes by that.

`Verified OK` means that the release workflow of this repository made this very
file for tag `$V`, and a public log has the signature. It does not say that the source at that
tag is good: that is for you to read, or to trust us with. The archive holds the
sha256 of each model `tie-serve` downloads by name, so the model is checked by way of
the same signature. A model file of your own is not.

### Which Macs

| | |
|---|---|
| macOS | 26 or newer. The GPU programs use the Metal 4.0 language, which came with it. macOS 15 refuses them, and `tie-serve` says so |
| M5 | run: M5 Max, macOS 27.2.1 |
| M1 to M4 | not run by us. 92 of the 114 GPU programs compile for the M1 and M3 with Apple's compiler. The other 22 multiply matrices with Metal's tensors, and that compiler can't build those for any chip, the M5 included. [Apple](https://developer.apple.com/metal/capabilities/) lists Metal 4 for every M chip |
| Intel | no |
| a virtual Mac | no: Apple's virtual GPU has no tensors (seen on GitHub's runners, macOS 26 and 27) |

Where the GPU can't run them, the server stops and its last line says "this Mac's
GPU cannot run the kernels".

### Use curl, not the browser

macOS marks what a browser downloads, and stops marked programs that Apple has not
approved. TIE has no Apple signature, so:

| the archive came | what happens |
|---|---|
| with `curl` | it has no mark, and TIE runs |
| with a browser | it is marked. Finder and `tar` both pass the mark on to the programs, and macOS stops `tie-metal` with a warning |

So use the commands above. The missing mark says nothing about the file: what shows
that it is ours is the [signature](#checking-who-made-it). Seen on macOS 27.2.1; Finder's part
on macOS 26.7.3.

## Form

A container on a Mac runs in Docker's Linux VM, which sees no GPU, so the
Apple GPU form is a native program: `tie-metal`, one arm64 Mach-O file.

- **The engine is a worker, the front end is TIE's Go server.** The Go
  server (`server/`) already builds for darwin/arm64 (it is pure Go; the
  Linux-only pieces have `_other.go` twins). It starts an engine as
  `TIE_ENGINE_PATH -m MODEL -c CTX ... --worker` and speaks the worker protocol
  ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Worker mode") over stdin and
  stdout. `tie-metal --worker` is another engine behind it, beside
  the arm64 and x86-64 CPU engines and the NVIDIA GPU worker
  (`gpu/vfio/worker.asm`). TLS (Go's `crypto/tls`), the bearer token, limits,
  the queue and streaming are the container images' own: the form changes
  where the program runs, not the front end.
- **Packaging:** `make metal-macos [MODEL=FILE.gguf]` (`scripts/metal/package.sh`),
  "Packaging" below.
- **What runs:** `tie-metal -m MODEL.gguf [--exact | --fast] --ids 1,2,3 -n N
  [--dump-logits FILE]` (greedy from prompt token ids; ids to stdout, timings
  to stderr; the file gets the last step's logits, with `-n 1` the prompt's,
  which is what the CPU engine's `--dump-logits` writes), `--bench PP TG R` (llama-bench's pp and tg tests) and
  `--worker` (below). The mode flags are the CPU engines': exact mode is the
  default, `--fast` takes fast mode's kernels ("Exact mode" below).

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
  activations for a prompt chunk of 2,048 tokens, the decode scratch, and the
  KV cache (half precision, `layers x kv_heads x ctx x 128`, sized by `-c`).
  Measured: Qwen3-0.6B at `-c 4096` 483 MiB (KV 448 MiB), Qwen3-4B 661 MiB
  (KV 576 MiB). llama.cpp's f16 cache at the same context is the same size.
- Both buffers are bound once per command encoder (indices 0 and 1); a
  dispatch sends only its pipeline, its argument block (`setBytes`) and its
  grid.

## Kernels and the forward pass

All weights are read in the GGUF block formats: Q4_K, Q6_K (the two types of
a Q4_K_M file) and Q8_0.

| op | decode (one token) | prompt (chunks of up to 2,048 tokens) |
|---|---|---|
| EMBED | `k_embed`, one row, and the row's partial sums of squares | `k_embed`, B rows |
| NORM | no launch: the GEMVs that read the normalized vector apply it, from partial sums of squares that the kernel which wrote x left (one per simdgroup) | `k_norm` (adds the previous projection's residual first; writes half rows) |
| MATMUL | `k_mv_q4k`, `k_mv_q6k`, `k_mv_q80`: 2 simdgroups x 4 rows, up to three stacked matrices per launch (q \| k \| v, gate \| up), codes decoded in registers, input mode (plain, rmsnorm, silu*up) a template parameter; `y += W x` and partial sums for the two residual projections | `k_mm_*`: Metal 4 tensor ops (`matmul2d`, the M5's GPU neural accelerators), 64 weight rows x 128 tokens per threadgroup; weight blocks decoded to half in threadgroup memory per K step of 64, activation rows (half, or f32 for `k_mmf_*`) read in place |
| ROPE_KV | no launch: done by the attention kernel | `kf_rope*` (`fam.h`), in place on the packed q \| k \| v rows: a threadgroup per token, one head per simdgroup; K and V to the cache, q back into its row as half |
| ATTENTION | `kf_attn*`: a threadgroup per (query head, 256 positions), from 2,048 positions on per (2, 4 or 5 query heads with the same K and V, 256 positions); online softmax; `kf_red*` merges the parts past 256 positions | `kf_fa*`: flash attention on the tensor units, 16 queries x 64 cache rows per step (32 before Dec 30), lazy rescaling |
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
`TIE_ENGINE_PATH=tie-metal`, `TIE_MODEL_PATH=MODEL.gguf`, `TIE_SLOTS=1`, `TIE_WORKERS=1`
(`-t`, which the server passes, is accepted and changes nothing).
`gpu/metal/worker.s`:

- READY: 36 bytes, one slot; the server renders the Qwen3 template itself
  and sends TOKENS and TEXT segments (CHAT works too). With `--slots`, 8 bytes more
  for a model whose prompts it keeps.
- What is kept of a prompt ([server/README.md](../server/README.md#the-next-message-of-a-chat)):
  the CPU engine's own plan (`aarch64/keep.inc`, `shared/keep_rules.inc`; `gpu/metal/cpukeep.s`
  has what the worker calls). The rows stay in the caches, and the next prompt of the same owner goes on from a multiple
  of 128 tokens; an owner that is a key also from the end of its last message, any token, as on the CPUs. In exact mode the answer has the bytes of a prompt read whole; fast mode rounds by the chunk, so there it is near them.
  Families without a running state can go back to any position. Qwen3.5 and Qwen4 have a state that has seen
  every token, so they go on from copies of it (`aarch64/keep_state.inc`, over `prog_states`, which SCORE uses too), in fast mode
  at multiples of 512 (`STATE_STEP`) and at a key's last message's end, because each copy ends a chunk:
  the worker reads a prompt in pieces that end where a copy is wanted (`keep_next`).
  `make test-keep-metal` compares it with prompts read whole, on this Mac's GPU (exact mode byte for byte, fast mode by the
  likeliest tokens' probabilities, 0.05 apart at most), and `test-keep-metal-null` without one.
- GENERATE with RESET: greedy runs as `--ids` does (the GPU's argmax feeds
  the next step, steps queued three deep) and sends each TOKEN as its step
  completes; with a temperature the CPU engine's `sample_top_p` picks from
  the logits where the GPU left them (shared memory), one step at a time.
  So does a request with LOGPROBS, BIAS or GRAMMAR (`logprobs`,
  `logit_bias`, `response_format`, `tools`): the pick, the mask and the
  frames are the CPU engine's own code (`aarch64/pick.inc`, `logprobs.inc`,
  `jgram.s`; `gpu/metal/cpupick.s`) on those logits, so in exact mode they
  are its bytes.
  Stops at EOS, `max_tokens` or the context; CANCEL and end of input are
  polled between tokens, as the CPU engine does. With PROMPT the prompt's ids
  come back first, for [receipts](#receipts).
- SCORE (`/v1/decide`): the prefix once, each group's own tokens after it,
  each candidate's first token from the group's logits and one pass per
  further token; ln p as the CPU engine computes it (`rs_prep` / `rs_lp`:
  `softmax_avx2`, `argmax_f32`, `log_f64`), SCORED frames, DONE.
- Refused with ERROR 5 and the reason (the server answers 400 "... is not
  supported"): POINT (embeddings, systemone), a GENERATE without RESET.

**The tokenizer and the grammars are the CPU engine's own code.** `scripts/metal/macho.py`
turns `aarch64/gguf.s`, `tokenizer.s`, `pretok.s`, `arch.s`, `math.s`, `jgram.s` and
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
darwin/arm64 from `server/`, Qwen3-4B Q4_K_M, `TIE_CTX_LEN=4096`):
`/v1/chat/completions` greedy, streamed, sampled with a seed (twice the same
text), with thinking on, multi-turn with a system message, a 1,383-token
prompt (three chunks), `max_tokens` reached (`length`), a prompt past the
context (400 `context_length_exceeded`), a client that disconnects mid-stream
(`cancelled`, no engine restart), logprobs refused (400, as it was then); `/v1/decide` with a
bool and a four-option question. The same SCORE frame on the CPU engine
(`--fast`) gives scores within 0.3 of tie-metal's (-28.44 / -31.23 / -38.87
against -28.69 / -31.36 / -38.70). `server/integration_worker_test.go`
(written for the NVIDIA worker) expects `/v1/decide` to be refused, which
tie-metal serves, so it stops at that check.

### Receipts

In exact mode (`TIE_EXACT=1`) a request can ask for a [replay receipt](RECEIPTS.md) (`"receipt": true`), as on the
other engines. The bytes are the CPU engine's, so the receipt is too: it says nothing of a Mac, replays on a
CPU, and a CPU's receipt replays here. `tie replay ANSWER REQUEST --engine build/metal/tie-metal --model MODEL.gguf`
needs no server; for that, the engine takes `--kv f32`, exact mode's KV cache, and refuses every other format.

Run on the M5 Max on December 24, 2026 (`scripts/metal/test_receipt.sh`), with small files of random weights of Qwen3, Qwen3.5,
Qwen3.5's mixture of experts and Qwen4: byte for byte the ARM64 engine's receipts, and replays in both directions.

`scripts/metal/build.sh null` builds the engine without a GPU: its own worker, loader and tokenizer, with made-up
tokens (`gpu/metal/tests/null.s`). GitHub's Macs can test the protocol with it.
`make test-metal-hostile` gives the engine files that contradict themselves, very long tokens and ids that the model
doesn't have (`-null`: without a GPU).

### Steering

[Steering](STEERING.md) works as in the CPU containers: `TIE_STEERING=1`, `TIE_STEER`, `TIE_STEER_DIR` and the others, and a choice for each
request.  It works for every program, in both modes.

The programs are the shared ones, which call `steer` at the three places ([GPU-OPS.md](GPU-OPS.md)).  `gpu/metal/steer.s` checks the
plan with the CPU engine's own routine, puts the directions into the arena beside the activations, and gives each request its
strengths.  One kernel, `x_steer`, does the steps of [EXACT.md](EXACT.md#steering) for a row in a threadgroup: the sums first, then a
barrier, then the values.  It is the same one in both modes, subnormals and all, so in exact mode a steered answer has the CPU
engines' bytes.  In fast mode the rest of the layer is fast mode's own.

Without a file no launch is added, and with one a layer that nobody steers has none.

Checked by `make test-metal-steer`, on small made-up files of every program: exact mode's logits against the Python reference, with files at
all three places; requests that pick a file, one after the other, against a start with that file alone; files that don't fit; and the
server with it, `tie replay` too.  With Qwen3-1.7B (Q8_0) an M5 Max computes the answer of `tests/steer/example`, which a Graviton4
machine signed, again to the same bytes.  Its speed with a file wasn't measured.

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

### Dec 18: decode GEMVs by block count, argmax in two launches

Read against llama.cpp's `kernel_mul_mv_q4_K_f32` / `_q6_K_f32`
(`ggml-metal/kernels/mul_mv.metal`, 3f4c934; N_R0 2, N_SG 2 for both):
their Q6_K GEMV gives each block 16 lanes and keeps two blocks in flight,
so a row of K = 2560 (Qwen3-4B's width: 10 blocks of 256) splits 5 / 5
over the slots, where TIE's four slots of 8 lanes split it 3, 3, 2, 2: the
simdgroup waits on its longest lane, 20% more steps than the mean. That
width is what sets Qwen3-4B apart from 0.6B (K = 1024) and 1.7B (2048),
which divide evenly. `k_mv_q4k` and `k_mv_q6k` now take llama.cpp's
16-lane, two-block arrangement when the block count is not a multiple of
4 (Q4_K too: lane t % 16 takes sub-block pair t / 4 and 8 of its bytes),
and keep their own otherwise; the argmax is two launches (a threadgroup per
2,048 logits, then one over the pairs) where one threadgroup over 151,936
logits took about 25 us a token (TIE_PROF). Same ids as before on
Qwen3-0.6B, 1.7B, 4B Q4_K_M and 0.6B Q8_0 (64 tokens).

Not measured on a quiet machine: the Mac stayed loaded all evening (load
average 15 to 60 on 18 cores: a VM, a backup, a browser; the GPU ran at
less than half its usual decode speed). Interleaved rounds there (Dec 18,
9:30 to 9:40 pm, Qwen3-4B tg128) gave the build before the change 60.0 to
64.0 tok/s, the change 61.7 to 63.5, and llama.cpp Metal 87.6 to 102.1: on
the loaded machine llama.cpp loses less (0.6 of its quiet figure) than TIE
(0.4), with TIE's GPU time equal to its wall time (the GPU busy, not
waiting on the CPU). A residency set for the model and arena buffers
(llama.cpp's `ggml_metal_buffer_rset_init`) changed nothing there; since
December 25 the engine has one, for large files ([gpt-oss](#gpt-oss-the-gptoss-program)). The 12-cell table above is the last quiet measurement; Qwen3-4B decode
is still to be re-measured against llama.cpp on a quiet machine.

### Dec 30: 32 weights at a time, K and V read once

Reading: a prompt's products spend about half their time making half values of the weights (an expert's tile of the
Qwen3.5-35B by TIE_PROF, with the decoding or the products left out).  `deq32` takes a sub-block of 32 weights by words, one
unit a thread, where there were two of 16 by bytes, each with the block's scales read again.  The logits after prompts of 40, 700 and
3,000 tokens are the same bits (Qwen3-4B, Qwen3.5-2B and 35B, gpt-oss-20b, Llama 3.2 1B).  Medians of three in turns, reading 512 tokens, tok/s:

| | before | now |
|---|---:|---:|
| Qwen3-4B Q4_K_M | 5,643 | 6,277 |
| Qwen3.5-35B-A3B Q4_K_M | 3,444 | 3,893 |
| Gemma 4 E4B Q4_K_M | 8,139 | 8,884 |
| gpt-oss-20b MXFP4 | 4,472 | 4,834 |

Writing behind a long prompt: heads that share K and V read them together (above).  Qwen3-4B behind 8,000 tokens, 64 written:
108.8 before, 115.4 now, llama.cpp b13810 112.2.  With less than 2,048 positions a threadgroup per head stays: more of them were
faster there.  `--bench-behind` read its prompt twice before it wrote, `llama-bench -d` once, and this Mac writes slower after more work; now both read
it once.

Tried without gain: an expert's gate and up as one product of 128 rows; 128 of K a step instead of 64.

## Exact mode (roadmap item 10)

`tie-metal` gives the CPU engines' exact bytes ([EXACT.md](EXACT.md), the
contract) for Qwen3 dense: the same prompt logits, bit for bit, and the
same generated ids. It is the default, as on the CPU engines; `--fast` takes
fast mode's kernels. Under the Go server the mode is the server's choice, as
for the CPU engines: `--fast` on arm64, exact with `TIE_EXACT=1`.

How it plugs in: the exact kernels are `gpu/metal/kernels_exact.metal`,
built with `-fno-fast-math -ffp-contract=off` into the same metallib; the
pack's exact rows (`EROW`, `PM_EXACT`) sit in `pack.s` beside the fast ones,
and the runtime (`opsrt.s`) takes only rows of the run's mode (`ops_mode`):
an op without an exact row stops the run ("no pack row"), so exact never
gets fast bytes. The program's `EXACT` is 1, so the KV cache is f32.
Activations into every matrix product are `FMT_Q8E` (per row, in the f32
row's bytes: K int8 codes, K/32 `xs`, K/32 `xsum`), written by the norm,
attention and SwiGLU kernels themselves. RoPE's cos / sin tables are made at
load by the CPU engine's own `init_rope_freqs` and `compute_rope_cs`
(`aarch64/math.s`, linked through `scripts/metal/macho.py`).

Weight rows, as the CPU loader chooses them ([EXACT.md](EXACT.md),
`aarch64/gguf.s`): generating reads the file's Q4_K and Q6_K rows; a
prompt reads a layer's Q6_K matrices as their Q8_0 rows (integer route) and
the Q4_K `attn_q` / `attn_k` of a layer whose `attn_v` is Q6_K as theirs
(float route); the head reads the file's rows always. In a Qwen3.5 or Qwen4
file every Q6_K matrix, the head too, and a head of its own in Q4_K read as
Q8_0 rows, in prompts and while generating (the `head-*` cases of
`tests/exact/models_test.py`). The Q8_0 rows are
made in the kernels from the file's blocks, a block at a time
(`q6k_block_q8`, `q4k_block_q8`): no converted copy is stored
(`prog.s` marks a call's rows in `OPA_XCV`).

The kernels:

| op | exact kernel |
|---|---|
| EMBED | `kx_embed`: Q8_0, or Q6_K widened by the integer route |
| NORM | `kx_norm_q`: a threadgroup a row; every simdgroup takes the sum of squares in the contract's lane order (so no barrier), then quantizes blocks to `FMT_Q8E` |
| MATMUL, one token | `kx_g_q4k`, `kx_g_q6k` (the file's rows): 16 rows a threadgroup; per chunk of 32 blocks, lane l takes block l for four rows (the activation codes once), the integer totals and scale terms go to threadgroup memory, then thread 4 row + r folds chain r of its row in block order. `kx_mv_*` (a simdgroup a row, chains folded by shuffles) for a one-token prompt's Q8_0 rows |
| MATMUL, a prompt | `kx_t_q4k`, `kx_t_q6k` (Q8_0 rows by the integer route), `kx_t_q80` (Q8_0, or Q4_K by the float route): 64 rows x 64 tokens, 8 simdgroups; four 32-blocks of the 64 rows (as int8) and their scale terms staged into threadgroup memory by all 256 threads under one barrier, then per block an int8 x int8 -> int32 `matmul2d` on the tensor units (exact: integer accumulation) and each element's chain step `F[j mod 4]` in one thread, in block order, with no barrier between blocks; each thread's (row, token) indices worked out once; Q4_K's `G` chains in a second pass, staged the same way |
| ROPE_KV | `kx_rope`: q/k norm, RoPE from the tables, K and V to the f32 cache |
| ATTENTION | `kx_attn` (`kx_attn2`, `kx_attn1` for two / one query heads a kv head): a threadgroup per (token, up to four query heads of one kv head), 128 threads a head; scores 32 (head, position) pairs a simdgroup, lane l running accumulator l of each with coalesced K reads, the 32-lane tree by a reduce-scatter over the tree's own xor pairs (8, 16, 4, 1, 2); softmax in the contract's order, `o` by fma over positions ascending, a thread per dim running all the group's heads (each V value read once for them); with more than one chunk of 512, each chunk's M and S first, then each chunk's `o` made again and merged in order; output to `FMT_Q8E` |
| SWIGLU | `kx_swiglu`: the contract's SwiGLU, then `FMT_Q8E` over the gate's row, 16,384 values at a time, up to 52,416 |
| ARGMAX, LAST_ROW | fast mode's kernels (integer compares, a copy) |

Integer totals are taken in float (every partial sum an integer below
2^24: exact in any order) or in int32 (`matmul2d`). Two things the Apple GPU
does that the contract does not allow, measured on the M5 Max (Dec 18):

- **binary32 subnormals are flushed**, operands and results, with fast math
  off too (the Metal Shading Language allows it; a probe of `*`, `+`,
  `fma`, `/`, `sqrt` gave every IEEE result except where an operand or the
  result is subnormal; no compiler option changes it). An addend that small
  changes a sum only where the sum is a rounding tie, but that happens:
  "Subnormals" below has what is done about it.
- **division by `float(half)` is not correctly rounded**: the compiler
  takes a reciprocal that is an ulp off for about half of all fp16 values
  (`1.0f / float(h)`, fast math off), though `1.0f / x` of the same values
  read as floats is exact. Every fp16 value a division reads is widened by
  its bits (`h2f`); before that fix the Q4_K float route gave other codes
  in a few blocks (3 of 1024 codes in a row of Qwen3-0.6B's `attn_q`).

Checked against the CPU engine (aarch64 build of this tree, `--exact`,
linux/arm64 container on the same Mac; `--raw -p "Explain why the sky is
blue, briefly." -n 32`, VERIFICATION.md's run): the prompt's logits md5 and
the 32 generated ids.

| model | prompt | CPU logits md5 | tie-metal | ids |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 (Qwen) | 10 tokens | `41844d28b3b06e30770259d4d9ec584f` | same | same 32 |
| Qwen3-0.6B Q6_K (Unsloth) | 10 | `df388aeb0cc95465c7f59a22198a8146` | same | same |
| Qwen3-0.6B Q4_K_M (Unsloth) | 10 | `9b080e0d4b36c4eeb86b818c73525473` | same | same |
| Qwen3-0.6B Q4_K_M | 1 ("Hello") | `8bf739cd2335e1abf6dfa262d33b9572` | same | same |
| Qwen3-1.7B Q4_K_M (Unsloth) | 10 | `8ecfa373317036585a84016f56ea537d` | same | same |
| Qwen3-4B Q4_K_M (Qwen) | 10 | `6e143fd2df623ada77b2ea8cf5146f09` | same | same |
| Qwen3-4B Q4_K_M | 1,310 (three chunks; attention merges three 512-position chunks) | `986beea0fbe2d675df540002ee451a4d` | same | same |
| Qwen3-4B Q8_0 (Qwen) | 10 | `990e49521127e85c1307c5e280f828e4` | same | same |

The 32-bit hashes of Qwen3-0.6B Q8_0, Qwen3-1.7B Q4_K_M and Qwen3-4B
Q4_K_M are VERIFICATION.md's published ones. The CPU engine writes only the
prompt's logits, so generated tokens' logits are compared through their
ids, not byte for byte; the kernels generating uses are the prompts'
except the Q4_K / Q6_K GEMVs, which every prompt's head (Q6_K) and
one-token prompts run too.

Speed against fast mode (the same loaded machine, Dec 18, Qwen3-4B
Q4_K_M, one run each, interleaved): tg128 exact 58.3 to 61.6 tok/s against
fast 68.8 to 72.5 (0.84 to 0.87); pp512 exact 253 against fast 3,092 (0.08).
After the prompt products' rework (Dec 18 evening, load 10 to 35, so
these are ratios more than speeds): pp512 exact 1,264 against fast about
3,200 (0.39) at load 10, and 522 / 521 against 1,720 / 1,759 (0.30) at load
35, tg128 55.6 / 55.0 against 67.6 / 67.3. TIE_PROF of the 512-token chunk,
per call: `kx_t_q4k` 11 to 13 ms before, 2.1 to 3.7 ms after (fast
`k_mm_q4k` 1.5 ms in the same run), `kx_t_q6k` 9.6 before, 1.8 to 3.1 after
(fast 0.7), `kx_t_q80` 5.5 before, 0.7 to 1.2 after. Decode is near the
10-15% budget; prompts are still outside it ("What is left"). Reruns give the same bytes (two exact runs,
64 tokens: same ids and logits).

Not covered: `--kv f16` and `--kv q8` (the cache is f32), other weight
types (refused). Qwen3.5, Qwen3.5 MoE and Qwen4 have sections below.

### Subnormals

The contract keeps values below `2^-126` (EXACT.md, "Notation"), and the GPU
gives 0 for them. Since tie-exact/0.2 every kernel gives the contract's bytes
all the same; there is no list of exceptions. ["Too small"](EXACT.md#too-small)
makes them rare: what an exponential gives is 0 or at least `2^-64`, and so is
the largest value of a block of activations. What can still come out below
`2^-126` is a product or a sum of such values.

A step that can is done as before, and looked at afterwards: a result of
`2^-126` or less in magnitude that is not a true 0, or a partial sum that was
one, is computed again in integers (`gpu/metal/sf32.h`: fma, mul, add, div,
round, correctly rounded with subnormals). Chains and lane trees keep the
smallest partial sum they saw, and one that was too small has the whole sum
made again. Infinities and NaN stay with the float steps, which have them right.

A number can also be subnormal before the step: a weight or a bias that the
file has so. The GPU takes it for 0 however large the result is, so looking at
the result isn't enough. Sums are looked at up to `2^-100` for that (above it, a
subnormal number changes nothing beside factors of at most 1), and where a
factor can be larger, at the operands themselves. The router's experts are
ranked by their logits' bits: a comparison of floats takes a subnormal one for 0.
Up to v0.9.3 this was missing, and a mixture whose router has such weights or
biases could take other experts than on the CPUs; no published model that we
know has any.

| step | |
|---|---|
| products (`kx_*`, `xm_*`) | a block's scale is 0 or large enough ("Too small"), so its terms need no look |
| `kx_attn`, `x35_attn` | the scores' accumulators and tree; softmax; `o` and the merge of chunks |
| `x35_delta` | per column, the smallest nonzero exponents of the factors tell whether a product or partial sum can be subnormal; where none can, the step is as before |
| norms, `x35_l2` | the sum of squares, the root's quotient and the rows it scales |
| RoPE, SwiGLU, conv, gates, the F32 dots | each product and sum; `x35_ab`'s dots leave out the terms whose weight is 0 |

The integer versions are functions of their own (not inlined): inlined, they
cost registers in loops that never call them. In exact mode logits that are
not finite give token `0xffffffff`, which the worker answers with error 15;
the caches are cleared after it.

`tests/exact/drv/tiny_steps.m` runs each of these steps on the GPU beside the
same step in integers, with operands of every size, and the `gpt-oss-tiny-*`
models of `tests/exact/models_test.py` have routers whose choice hangs on them.
`tests/exact/gpu/sf32_test.cc` checks `sf32.h` against the host's floats (100
million cases on x86-64, 20 million on the M5 Max).

Speed in exact mode, tok/s, v0.8.6 and 0.2 in turns on the M5 Max on Dec 23, at
loads of 8 to 21 (so the pairs count, not the speeds):

| model | pp512 v0.8.6 | pp512 0.2 | tg64 v0.8.6 | tg64 0.2 |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 1,914 / 1,760 / 1,592 | 1,792 / 1,685 / 1,600 | 88.7 / 83.0 / 77.0 | 87.8 / 85.3 / 79.6 |
| Qwen3.5-2B Q4_K_M | 3,300 / 3,186 / 3,090 | 3,150 / 3,110 / 3,023 | 67.6 / 64.9 / 64.3 | 65.9 / 65.7 / 63.9 |
| Qwen3.5-35B-A3B Q4_K_M | 159 | 166 | 19.1 | 19.2 |

Real text has shown why this matters: Qwen3.5-35B-A3B has a DeltaNet head in
layer 0 (head 11) whose decay is `e^-91.6` = 1.7e-40 for every token. In 0.2
that decay is 0.

### Checks (`make test-exact-metal`)

`tests/exact/metal.sh` runs the golden records through these kernels, the
kernels whose threads work together 40 times each (`attn_stress.m`: every
run must give the same bytes), and the whole-model cases through `tie-metal`
([EXACT.md](EXACT.md#golden-suite)). Every golden record it has a kernel for
passes, and 23 of the 94 model cases run and pass; the others are families,
types and shapes `tie-metal` refuses, or a 16-bit or 8-bit KV cache.
`tests/exact/finite_test.py --gpu` (its help has the flags) checks the answers
that are not finite. The suite found, and fixed:

- a file's YaRN scaling was ignored, in both modes: exact mode applies it
  now, fast mode refuses the file;
- `ssm_alpha` / `ssm_beta` of a type other than Q8_0 ran as 8-bit products;
- Q4_K `attn_q` and `attn_k` beside an `attn_v` of another type than Q4_K or
  Q6_K (a Q8_0 one) were read as Q4_K; the CPU engines read them as Q8_0 rows;
- while the above was being written, `x35_attn` gave other bytes in every
  run once a row read more than 512 cells: a thread's array indexed by a loop
  variable (`acc[i & 31]`) next to the integer steps. No threads race in the
  source, and other builds of the same source were right, so it is taken for a
  fault of the driver's compiler (macOS 27.2.1). The array is gone, the kernel
  is stable over thousands of launches, and `attn_stress.m` watches it. No
  release had it;
- `/v1/decide` on Qwen3.5 and Qwen4 did not put the DeltaNet and conv states back
  before the next question or option (`prog_snap`), and counted the logits
  of rows past the tokenizer's last id; greedy decoding could pick such a row.

## Qwen3.5 (the qwen35 program)

The shared `qwen35.opb` (gpu/bm/runtime/ops/families/qwen35.asm) is built in
next to `qwen3.opb`; `prog_setup` picks it when `general.architecture` is
`qwen35`. What Metal adds for it, fast mode (Dec 18):

| piece | Metal |
|---|---|
| Q5_K matrices (`attn_qkv`, `ssm_out` in Q4_K_M files) | `k_mv_q5k` (Q4_K's 8-lane GEMV with the fifth bits, plain / silu / norm inputs, 4- and 2-row forms), `k_mm_q5k` / `k_mmf_q5k` (the tensor-unit GEMM's Q5_K decoder) |
| CONV_L2 | `x35_conv` (a thread per channel, the rows in order, the history `[3][C]` in the layer's state, zero when a pass starts at 0) then `x35_l2` (q, k L2 norms, q times fl(1/sqrt(128))): one row, two launches |
| DELTA | `x35_delta`: a threadgroup per value head, thread j holds column j of S in registers, the rows in order; value head h reads key head h mod Hk |
| GATED_NORM | `x35_gnorm`: a simdgroup per (head, row) |
| FFN_GLU | not a kernel: `prog.s` records it as the stacked gate \| up MATMUL into A3 and a SWIGLU of A3's halves (a view) |
| ROPE_KV with ATF_QGATE | `x35_rope_h` / `_f`: per row, the head's RMSNorm over 256, split-half RoPE on the first `rot` dims (angles in the kernel), K and V to the half cache (f32 in exact mode) |
| ATTENTION with ATF_GATE | `x35_attn_h` / `_f`: a threadgroup per (head, row), the exact attention's order (head dim 256), then the sigmoid gate |

These kernels are written in the contract's arithmetic where docs/EXACT.md
gives it (kernels_exact.metal), but the decay and write strength are binary32
(the contract's are binary64) and the angles are the kernel's, so they are
fast mode's for now. Rows `PF_Q35` (opsrt.s) match ROPE_KV / ATTENTION only
when the call has ATF_QGATE, so Qwen3's rows are untouched; a NORM row reads a
prompt's MADD rows for the head (the qwen35 head has no `last_row`).

Checked (Qwen3.5-2B, unsloth Q4_K_M and Q8_0, sha256 against Hugging Face):
the 10-token prompt's logits against the CPU engine (which reads Qwen3.5 as
Q8_0 rows): rms 0.044 (Q4_K_M), 0.039 (Q8_0), the same top 5; the 16 greedy
tokens equal the CPU engine's and llama.cpp Metal's text. The Q8_0 file needs
a program that lists Q8_0 for its tensors (the shared one does not); it was
run with such a copy, not committed. Not measured against llama.cpp (the
machine's load stayed above 4).

### A prompt in fast mode (Dec 29)

These kernels went through a prompt row by row, and the gated attention made its scores one position at a time. Both now
use the tensor units (`gpu/metal/delta.h`, `fam.h`); exact mode keeps what is above, and fast mode with 2 to 7 rows does but
for its attention:

| piece | now |
|---|---|
| CONV_L2, 8 rows or more | `kd_conv`: a simdgroup per (128 channels, row) does the conv, silu and the L2 norm; q and k as half values, k's row right after q's. `kd_conv_st` then keeps the last three rows |
| DELTA, 8 rows or more | `kd_delta`: blocks of 32 rows. Written out over a block, the rule is four matrix products and one short triangular solve (delta.h has the formulas) |
| CONV_L2, one row (Dec 30) | `kd_conv1`: conv, silu, the L2 norm and the state's move in one launch, before three |
| DELTA, one row (Dec 30) | `kd_delta1`: the output is `d (q S) + (q k) D`, so the state is read once for both products and written once, in one launch |
| GATED_NORM, any rows (Dec 30) | `kd_gnorm`: a simdgroup per (head, row) |
| ROPE_KV, ATTENTION | `fam.h`'s kernels, which take q with its gate (`FM_QGATE`), for prompts and for one token |

Against the kernels before, Qwen3.5-2B Q4_K_M, a text of 8 to 4,000 tokens, after it and after eight written ones: the
same tokens, KL at most 1.4e-6. Speed, one round in turns with llama.cpp (build b13810, flash attention on, `-ub` 512 and
2,048), at a load of 40 to 43, in tok/s:

| reading | before | now | llama.cpp | with `-ub 2048` |
|---|---:|---:|---:|---:|
| 512 tokens | 6,000 | 9,186 | 5,980 to 8,558 | |
| 2,048 | 3,850 | 8,167 | 6,872 to 8,137 | 6,921 to 8,227 |
| 8,000 | 1,772 | 4,410 | 3,820 to 4,577 | 3,792 to 4,279 |

(llama.cpp's lower figures are from the same round as TIE's, the higher ones from two rounds 20 minutes earlier.)

Writing 128 tokens on December 30, the Mac otherwise quiet: 207 and 218 tok/s before the one-row kernels, 262 and 263 with
them; in turns with llama.cpp 263 and 244 against 234 and 238.

### Exact mode (Dec 19)

The CPU engines' bytes for Qwen3.5 dense files. What exact mode adds:

| piece | exact |
|---|---|
| weight rows | as the CPU loader keeps them for a Qwen3.5 file (`g_x35`, prog.s), in every graph, the head too: Q4_K rows as they are (a gate or up whose partner is of another type: its Q8_0 rows), Q6_K by the integer route, Q5_K (any file) by the float route in `kx_*_q80` (flags 8), Q8_0 as they are; an embedding of Q4_K or Q5_K by the float route |
| `ssm_alpha`, `ssm_beta` | `x35_ab`: f32 dots of the f32 rows the loader makes (`fl(float(q) * d)`), or of the file's own F32 rows, with the layer's RMSNorm made again from its input (the norm's record keeps its source, weight and eps); the MATMUL with A3 and the Q8_0 MATMUL after it on the same input |
| decay and write strength | `x35_dngate` before `x35_delta`: binary64 in integer arithmetic (`gpu/metal/sf64.h`: fma correctly rounded, add and mul through it, a long division; `exp_f64` and `log_f64` of aarch64/math.s step for step), in place over the alpha and beta rows |
| RoPE | the host's tables (rope 0: `rot` dims), `fma(-x2, s, fl(x1 c))` |
| gated norm, attention | their output as FMT_Q8E rows (`EROW`, flags) |

The program's KV cache is f32 in exact mode (`kvb`, as qwen3.asm's).
`sf64.h` was checked on the host against the CPU's double (3 million
random fma / add / mul / div / rint / conversions, every bit pattern class,
and 400,000 exp_f64 / log_f64 against a C copy of the arm64 routines): no
difference.

Checked once (Qwen3.5-2B, unsloth Q4_K_M; its tensors Q4_K, Q5_K, Q6_K,
Q8_0 alpha / beta): the CPU engine (aarch64 exact build of this tree,
Linux arm64) and `tie-metal --exact` on the same 10 ids give the same bytes
for the prompt's logits (md5 `4987eec3...`), the same 8 greedy tokens, and
the same bytes for the logits of the eighth step (decode on Metal, a
17-token prompt on the CPU: md5 `6cef1944...`). Qwen3.5-2B Q8_0 (a copy
of the program that lists Q8_0, not committed): the prompt's logits md5
`52e862cc...`, the CPU's, and its 8 tokens. Prompts of 511 to 640 tokens
(the attention's chunk merge) are cases of `make test-exact-metal`. Not checked:
Q4_K embeddings, the server's exact mode on Qwen3.5.

### Guesses with the model's own layer (Dec 31)

A file with a guessing layer ([which](MODELS.md#files-with-a-guessing-layer)) guesses up to three tokens ahead, in fast and in
exact mode ([how to switch it off](USAGE.md#the-models-own-guessing-layer)). Which guesses run, the text's, the layer's or
none, is decided by the ARM64 CPU engine's own code (`aarch64/guess.s`), from what passes of 1 to 4 tokens take on this Mac.

- **The layer** (`gpu/metal/draft.s`) is recorded like any other of the program's. It reads the hidden rows of the pass before
  it. Its arithmetic is fast mode's in both modes, because a guess decides nothing.
- **A pass with guesses in exact mode** is one forward with 2 to 4 rows: exact mode's bytes don't depend on how many tokens
  are read at once. What goes from token to token (CONV_L2, DELTA) runs one token after the other.
- **In fast mode** a prompt's kernels and one token's round differently. So each token of the pass is recorded with one token's
  kernels (`gpu/metal/lanes.s`), and products of the same matrix are merged into one launch for 2 or 4 tokens
  (`gpu/metal/mv.h`). There both widths come from one template with a fixed order of the sums, so a token gets the same bits
  in any company.
- **After a wrong guess** the running states of the last right token are the ones that go on: each token of a pass writes its
  own copy, four in all, and nothing is moved. Keys and values behind it are written over.
- **At a request's end** the layer's keys and values, its picks and the guesser's copy of the tokens are cleared.

- **The outline of a request's functions** ([what it is](USAGE.md#guess-ahead)) comes behind the prompt and goes to the guesser
  alone. The prompt's length, its kept rows and its answer are those without it.
- **A layer in a file of its own** (`--mtp`) is mapped behind the model's pages, and the program sees one file with the layer
  inside (`gpu/metal/cpuparts.s`, with the ARM64 engine's reader and refusals: `aarch64/parts_mtp.inc`).

`make test-metal-guess` compares every frame with and without guesses, and looks at the layer's memory after each request.
`make test-metal-mtp-file` does it with the layer in its own file, and gives it damaged files and other models'.

Writing with Qwen3.8-27B UD-Q4_K_M in fast mode, up to 128 tokens, greedy (`tests/guess/bench.py`; medians of three rounds in turns on
December 31, on a Mac that did other work, too), in tok/s:

| text | `--guess off` | as it comes | |
|---|---:|---:|---:|
| prose | 13.8 | 15.3 | 1.11x |
| new code | 13.8 | 16.0 | 1.16x |
| an edit | 13.7 | 24.2 | 1.77x |
| JSON | 13.9 | 20.1 | 1.44x |
| tool calls | 13.8 | 18.7 | 1.35x |

## Qwen3.5 MoE (the qwen35moe program)

`gpu/bm/runtime/ops/families/qwen35moe.asm` is qwen35.asm with the
feed-forward of the mixture of experts; three ops are new in the op layer
(ops.inc, opg.inc: `moe_route` 14, `moe_glu` 15, `gate_add` 16; Metal
only so far, the NVIDIA recorder refuses ids from 14 and the program is not
in its list). A layer's FFN:

    moe_route in=xn out=rt w=router m=experts used=k flags=1   ; top k of the softmax, renormalized
    moe_glu   in=xn in2=rt out=o a3=eh w=gate_exps w1=up_exps w2=down_exps m=expert_ff used=k
    ffn_glu   (the shared expert's gate | up) ; matmul (its down) -> og
    gate_add  in=og in2=xn a3=o out=x w=shared_gate             ; x += sigmoid(w . xn) og + o

(`gate_add` takes the routed sum as A3 so that every read of `xn`, which in a
decode step is the deferred rmsnorm of `x`, comes before `x` changes.)
Metal's kernels (kernels.metal, fast mode): `k_moe_route` (a threadgroup per
row: the f32 router's logits, top k, softmax), `k_moe_gu` (a simdgroup per
(expert row, row, slot): gate and up, silu times up) and `k_moe_down` (a
simdgroup per (output row, row), the k experts in order), `k_gate_add`;
rows of any block type through the 16-weight decoders, inputs as f32, half
or deferred-norm rows. That is the form for decode and prompts of fewer
than 32 rows (`MX_MINB`); it reads each expert's rows once per (token, slot).
Experts of MXFP4 rows have kernels of their own there (`ko_gu`, `ko_down`: four rows a simdgroup).

A prompt of 32 rows or more runs `moe_glu` grouped by expert, as llama.cpp
Metal's `kernel_mul_mm_id_map0` / `kernel_mul_mm_id` (3f4c934,
`ggml-metal/kernels/mul_mm.metal`): `k_moe_map` (one threadgroup, a thread
per expert, or up to eight) counts each expert's (row, slot) entries, sorts them by expert
and cuts them into tiles of at most 64 entries of one expert (`MX_NT`); `k_moe_gath` puts the
entries' input rows in that order, as half; then
`k_moe_mgu_*` per (tile, 64 rows of the expert): gate and up on the tensor
units (`matmul2d`, 64 entries x 64 rows x 64 of K a step, the expert's blocks decoded
once per tile), silu(gate) * up to half rows in the entries' sorted order;
`k_moe_mdown_*` per (tile, 64 output rows): down, reading those rows in
place; `k_moe_comb`: each row's sum over its slots in slot order (the plain
form's order). The program gives the expert count (`nexp`), a scratch for
the down products (`a4`, `used x dim` a row: 32 MiB at 512 rows, the size of
llama.cpp's own `mul_mat_id` output) and the map (`a5`); a program without
them keeps the plain form. Checked (Dec 18, 11:20 pm, load 73 to 88, so not
a speed measurement): Qwen3.5-35B-A3B Q4_K_M, a 57-token prompt, 16 greedy
tokens equal llama.cpp Metal's; a 513-token prompt 4,200 / 4,407 ms before,
1,122 / 1,167 ms after (same 4 tokens).

### Faster experts (Dec 29)

Against llama.cpp, Qwen3.5-35B-A3B was a quarter slower at reading and a fifth at writing. TIE_PROF gave the causes, and
`gpu/metal/moe.h` has the repairs:

| cause | now |
|---|---|
| one token: the router's 2 MB of F32 rows read by one core, 533 us a layer | gpt-oss's two launches (`k_moe_route_l`, `_k`) for every family; they leave the normed row as half values for the experts, the shared expert and the gate |
| one token: the experts' rows went through a scalar loop | `ke_gu_*`, `ke_down_*`: the products' own inner loops (`mv_any`), four rows a simdgroup |
| one token: `gate_add` left no sums of squares, so the next norm was a launch | it leaves them |
| a prompt: the router row by row, 1,657 us a chunk of 512 | its logits are a product like the others (`k_mm_f32`), then `ke_topk` takes the choice, a simdgroup a row |
| a prompt: tiles of 64 entries, of which most held a dozen | the product is 16, 32 or 64 entries wide, by what the tile holds |
| a prompt: the map searched all entries once an expert | `ke_map`: a bit per (expert, row); the same order |

One round in turns on the M5 Max at a load of 34 to 36, so not a quiet Mac; tok/s, and the GPU's energy for the test:

| Qwen3.5-35B-A3B Q4_K_M | before | now | llama.cpp b13810 | with `-ub 2048` |
|---|---:|---:|---:|---:|
| reading 512 | 2,374 (23.5 J) | 3,025 (19.4 J) | 2,773 (21.2 J) | |
| reading 2,048 | 1,346 (61.5 J) | 1,601 (48.1 J) | 1,513 (54.4 J) | 1,698 (45.7 J) |
| writing 128 | 57.8 (50.7 J) | 95.5 (34.2 J) | 88.1 (34.5 J) | |

One more on December 30: the shared expert's gate and up products run beside the choice of experts and its down product
beside theirs, and a row that `k_mv_q80_h` has turned into half values stays so for every product that reads it, so fewer
launches wait for each other. With DELTA's one-row kernels (above), writing 128 tokens, three rounds in turns on a quiet Mac,
medians: 116.3 tok/s, llama.cpp 114.5.

Prompts of 200 to 700 tokens against exact mode: KL 1.8e-3 to 2.0e-2, before 2.1e-3 to 2.5e-2, the same first choices.

A chunk of a prompt is up to 2,048 rows since that evening, before 512, in both modes: an expert's block is decoded once for all the
rows of a chunk that go to it, so more rows a chunk make the experts' products cheaper.  The bits stay those of chunks of 512:
Qwen3.5-35B-A3B and 2B, gpt-oss-20b and Qwen3-4B, prompts of 1 to 3,000 tokens and eight written ones each, gave the same logits
bit for bit as the build before.  80 runs of one 5,000-token prompt on the 35B gave one result (a first form of `ke_map` with its bits
in device memory gave others in about one run of twenty, and was dropped).  A prompt of 2,048 tokens on the 35B, twice in turns:
3,103 and 3,058 tok/s before, 4,408 and 3,457 after.  It costs memory: 0.1 to 0.9 GB more in fast mode with 8,192 positions,
1.3 GB for Gemma 4 26B-A4B in exact mode.

Matrices of F32 rows, as Qwen3.6's files have for alpha and beta, run in fast mode through `k_mf32` (until December 29 it refused
these files).

Qwen3's own mixture (`qwen3moe.asm`, Qwen3-30B-A3B) runs with the same kernels, on Qwen3's attention. Built for Metal it names
the scratch rows of the grouped form. Exact mode gives the contract's bytes on four small files (`models_test.py --metal`,
`*qwen3-moe*`); fast mode was compared with exact mode on two of them; no published file was run yet.

Checked (unsloth Qwen3.5-35B-A3B Q4_K_M, 22 GB, sha256 against Hugging Face,
on the internal disk): the 16 greedy tokens of the 10-token prompt equal
llama.cpp Metal's (the CPU engine's run on this file gave no tokens within 15 minutes at load 60, so it was not compared). Speed (load about 50, one run): the 10-token prompt 5.5 s,
decode 26.6 tok/s.

### Exact mode (Dec 19)

| op | exact (kernels_exact.metal) |
|---|---|
| MOE_ROUTE | `xm_route`: a threadgroup per row; the router's f32 dots (the 32-lane tree) on the layer's RMSNorm made again from its input (as `x35_ab`), then moe.inc's steps in one thread: the ranked list (an equal logit never displaces a lower id; NaN as -inf, -0 as +0), `e_j = (float) exp_f64(l_j - l_0)` (sf64.h), S in rank order, `w_j = e_j / S` |
| MOE_GLU | four launches: `xm_gu` (a simdgroup per (row, token, route): gate and up rows against the token's FMT_Q8E row, Q4_K rows as they are when both are Q4_K, else each its Q8_0 rows) into A4; `xm_h` (silu(gate) * up, quantized per route) into A3; `xm_down` (the route's down row, Q4_K as it is, else its Q8_0 rows) into A4; `xm_comb` (`fma(y_j, w_j, acc)` over the routes in ascending expert id from +0, then `+ OUT` with add) |
| GATE_ADD | `xg_add`: the shared gate's f32 dot on the norm made again, `gs = (float)(1 / (exp_f64(-d) + 1))`, then `OUT + fma(gs, A0, A3)` |

The FFN_GLU MATMUL is recorded without A3 (prog.s), so only Qwen3.5's
alpha has one. Checked (no CPU run of the whole 35B file fits the
container's memory): the file cut to its first 4 layers (three DeltaNet,
one gated attention, a mixture of experts in each; `block_count` 4, the
chat template the 2B file's, which the CPU engine knows): the CPU engine
and `tie-metal --exact` give the same bytes for the 10-token prompt's
logits (md5 `0fc1d28a...`), the same 8 greedy tokens and the same bytes for
the eighth step's logits (`5e8e2e01...`). The whole file: exact and fast
mode give the same 12 greedy tokens. Not checked: the grouped prompt form
(exact runs the per-route kernels at any prompt length; their speed was not
measured), qwen3moe (not built in on Metal).

## Qwen4 (the qwen4 program)

`gpu/bm/runtime/ops/families/qwen4.asm` runs `qwen4exp` files (Qwen4-35B-A3B),
after llama.cpp's `src/models/qwen4exp.cpp`: the
residual is four hyper-connection streams of `dim`; before each token mixer
and each mixture of experts a mix makes the block's input from them, and
after it the block's output goes back into every stream with its own
weight. The token mixers are Qwen3.5's (Gated DeltaNet in three layers of
four, with a sigmoid output gate; gated full attention in the fourth) and
the experts Qwen3.5 MoE's (`moe_route`, `moe_glu`, the shared expert's
`gate_add`). Six ops are new in the op layer (ops.inc, opg.inc, opdump.py;
numbered from 20; sm86's fast rows: docs/GPU-OPS.md "Qwen4 on sm86"):

| op | | Metal |
|---|---|---|
| `hc_pre` 20 | rmsnorm of each stream (its own weights) | `k_hc_pre`, a threadgroup per (row, stream) |
| `hc_act` 21 | silu(x / streams) of the low-rank projection | `k_hc_act` |
| `hc_mix` 22 | the streams' mean of norm(stream) * sigmoid(gate) | `k_hc_mix` (half rows out for a prompt's GEMMs) |
| `hc_add` 23 | stream s += 2 sigmoid(inject_s / streams) * out (`flags=1`: every stream = out, after the embedding) | `k_hc_add` |
| `ple_rows` 24 | the PLE table's rows of the hashes of each token's n-grams, of 2 to `ngram_size` tokens (3 in Qwen4-35B-A3B, 4 at most here) (the GGUF's `ple.layer_multipliers`, `head_offsets`, `head_vocab_sizes`, read where they lie in the file; an EOS or the start cuts the window; the last three tokens kept in a state) | `k_ple_rows` (IQ4_NL rows decoded), `k_ple_tok` |
| `ple_mix` 25 | the PLE gate per stream (normed key . normed stream, a signed square root, sigmoid), the gated value, its rmsnorm, the depthwise conv dilated by the n-gram size over a history of 9 rows, stream += gated value + silu(conv) | `k_ple_gate`, `k_ple_conv` |

The matrices around them (the mixes' down / inject and up, PLE key and value)
are the existing `matmul` rows; `gated_norm` takes `flags=1` for the sigmoid
gate (`GNA_FLAGS`).

The PLE table (`per_layer_token_embd.weight`, 11.5 GB IQ4_NL) is not in
the model's GGUF but in a second one: `tie-metal --ple FILE` (or `TIE_PLE_PATH`),
as llama.cpp's `--ple`. `gguf.s` maps both files into one read-only range
(the model file, then the table; `MAP_FIXED` into a reservation, no copies),
indexes the table's tensors after the model's, and the one weights buffer
covers both. The nextn (MTP) layer is not run.

A context of no more positions than the indexer keeps (`top_k` + 3) attends to all of
them, so the program leaves the indexer out there.  In a longer one
the full-attention layers attend as Qwen4's QSA does (llama.cpp's
`build_qsa_sel` / `build_qsa_mask`): op `qsa_index` (26) normalizes and
rotates the indexer's queries (4 heads of 128, from the BF16 `q_proj`: the
BF16 rows `k_mv_bf16`, `k_mm_bf16` / `k_mmf_bf16` are new in the pack), keeps
each cell's raw key (f16, a state), pools each block of 4 cells once it is
complete (mean, `k_norm`, RoPE at its first cell; f16, a state), scores the
blocks complete at a row by sum over heads of relu(q . key) and keeps the
row's top 512 (2,048 / 4; ties to the lower block): `k_qsa_prep`,
`k_qsa_score` (a simdgroup per (block, row)), `k_qsa_sel` (a threadgroup
per row: a radix select over the scores' bits, then the kept blocks in
order). `attention ... a4=` takes that list: the row's selected blocks and its
incomplete tail, or every cell while the context is at most 2,048 tokens
(the x35 attention kernels, `PSel`).

Checked (Dec 19, 12:00 to 12:15 am, load 62 to 76): a 3,186-token prompt
(docs/METAL.md's first 11,000 bytes, so the selection runs from token
2,048 on), 16 greedy tokens: llama.cpp Metal's decode gave `1103 11 524
5605 851 13 271 ...`, tie-metal's `1103 11 524 264 9626 13 271 ...` (13 of 16
equal, apart at the fourth). At that point llama.cpp's own prompt pass (the
prompt and the three tokens as one prompt, `n_probs`) picks 264 too, with
log-probabilities -1.69 (264), -1.91, -2.23 (5605): the two engines' prompt
passes agree, and llama.cpp's decode parts from its own prompt pass there.

Checked (Dec 18, 11:40 pm; a full-size Q4_K_M file, not one of
Qwen's or Unsloth's, and unsloth's PLE shard, sha256 against Hugging Face, both on an external
drive): the 16 greedy tokens of a 40-token prompt equal llama.cpp
Metal's (3f4c934, `--ple`). At load 69 (not a measurement): decode 26.3
tok/s, llama.cpp 12.1 in the same minutes; the first prompt of a run waits
for the 33.5 GB of both files to come off the drive (172 s on that run).

### Exact mode (Dec 19)

aarch64/qwen4.inc's arithmetic, op for op:

| piece | exact |
|---|---|
| a MATMUL of f32 rows (the mixers' `hn`, `lh`, `x`, the PLE rows) | `kx_quant` (the rows as FMT_Q8E, quant32, into the scratch `g_xq`: the widest product input times the chunk's rows, made in exact mode only) then the Q8E product; a barrier before the next row (the runtime does not see the scratch). The weights as the loader keeps them (`g_x35`: qwen4exp is read as qwen35moe): Q4_K as they are, Q6_K by the integer route, BF16 (the indexer's projections) by the float route (flags 16) |
| `ssm_beta_alpha` | `x35_ab` on `x` as it is (the program's `a3` hint on that MATMUL), the loader's f32 rows of Q4_K (`fl(fl(fl(d sc) q) - fl(dmin m))`) |
| HC_PRE, HC_ACT, HC_MIX, HC_ADD | `xh_pre` (each stream's RMSNorm), `xh_act` (`silu(fl(lo / hc))`), `xh_mix` (`((xn_0 sig(g_0) + xn_1 sig(g_1)) + ...) * fl(1 / hc)`, sigmoid_mul's steps), `xh_add` (`res_s + fl(w_s o)`, `w_s = sig + sig` of `fl(inj_s / hc)` in binary64) |
| PLE_ROWS, PLE_MIX | `xp_rows` (`d * kvalues[q]`), `xp_gate` (the normed key and query's dot times `fl(1 / sqrt(dim))`, `sig(sgn(s) sqrt(max(abs(s), 1e-6)))` in binary64, the gated value's RMSNorm), `xp_conv` (conv4_step's order on rows `n` apart, `res + (g + silu(c))`) |
| QSA_INDEX | `xq_prep` (f32 key stores, the pooled key `((r_0 + r_1) + ...) * fl(1 / 4)`, RMSNorm, RoPE from the host's tables), `xq_score` (the 32-lane tree per head, relu, the heads summed in order), `k_qsa_sel` (integers only: kept) |
| the DeltaNet gate, attention, MoE | `x35_gnorm` with sigmoid_mul's steps; `x35_attn` over the selection, FMT_Q8E out; `xm_route` / `xg_add` on `x` as it is; MOE_GLU's input quantized first; GATE_ADD without A3: `fma(gs, A0, OUT)` (moe.inc's chain) |

The fast writers serve these rows; `xremap` puts the exact kernels in
their launches. The program's KV cache and indexer key stores are f32 in
exact mode (`kvb`).

Checked once, against the CPU engine on a Graviton3 (r7g.4xlarge spot,
aarch64 exact build of fork main 93f2bb2a, both files fetched there from
Hugging Face at the pinned revisions, sha256 checked). The full files, `tie-metal --exact`
on the CPU's ids: the 36-token prompt gives the same bytes for its logits
(md5 `2e0b7ed1...`), the same 16 tokens and the same bytes for step 16's
logits (`30bcdcae...`); the 3,186-token prompt (the indexer's selection from
token 2,048 on) the same bytes for its logits (`71e0832d...`), the same 8
tokens (`1103 11 524 5605 851 13 271 550`) and the same bytes for step 8's
logits (`99b4ff30...`). Not checked: thinking on, the server's exact mode on
Qwen4, prompts past one chunk of the runtime's rows; exact mode's speed was
not measured (the 3,186-token prompt took 26 to 30 s on this machine at a
load above 100, the decode about 11 tok/s).

The n-gram rows with n-grams of 2, 3 and 4 tokens: `make test-metal-ngram` compares exact logits of small files with the
CPU engine's, for written tokens and prompts that go on in a second chunk. `make test-metal-ngram-kernels` needs no Mac:
it compiles the kernels' own text for the CPU and checks every row that they take.

## gpt-oss (the gptoss program)

`gpu/bm/runtime/ops/families/gptoss.asm`, the program the NVIDIA engines run, for ggml-org's MXFP4 files. Built for
Metal (`-DMETAL`) it names two more scratch rows, for the grouped experts and for exact mode.

| what the family has | fast mode | exact mode |
|---|---|---|
| biases on q, k and v; RoPE with YaRN by correction dimensions | `ko_rope`: a threadgroup per row, K and V to the half cache, q back as half rows. cos and sin from the host's tables in both modes (`oss_yarn`, shared with the ARM64 NVIDIA engine) | `xo_rope`, f32 cache |
| heads of 64, a sliding window on every second layer, a sink a head | `ko_fa` for a prompt (`kf_fa` with the window's blocks alone and the sink in the last sum), `ko_attn` for one token (a threadgroup per head and 256 positions of the window; `ko_attn_red` when there are more) | `xo_attn`: Qwen3.5's steps, chunks at multiples of 512 positions with a window or without |
| a bias on the output's product | `ko_bias` for one token (with the sums of squares the next norm reads), else `xo_bias` | `xo_bias` |
| a router with a bias | `k_moe_route`; a prompt's rows and up to 64 experts: `k_moe_route_t`, one product for 32 rows | `xm_route` |
| MXFP4 experts with biases, gpt-oss's gate | `ko_gu`, `ko_down` for one token; a prompt's grouped as [above](#qwen35-moe-the-qwen35moe-program) (`k_moe_mgu_mx`, `k_moe_mdown_mx`) | `xm_gu`, `xm_h`, `xm_down`, `xm_comb`; an MXFP4 row by `xrow_mx`, again in integers where a scale is so small that a sum could be subnormal |

The prompt's ids: the CPU engine's tokenizer takes the file's own word split (`tokenizer.ggml.pre`: gpt-4o's here,
up to three digits a token), set by `gg_tokflags` on both engines.

Checked on the M5 Max on December 25, 2026, with ggml-org's `gpt-oss-20b-MXFP4.gguf` (12,109,566,624 B, sha256
`27cd6c43`...; the file `scripts/dist/pins/gpt-oss-20b-mxfp4.tsv` names):

| check | result |
|---|---|
| exact mode against the recorded answers (`tests/exact/answers.py run`), prompts of 79 to 1,514 tokens | 5 of 5, the CPU engines' tokens |
| fast mode against exact mode: 48 tokens after three chat prompts (77, 84 and 1,522 tokens) | the same tokens |
| the same, the first two prompts: the logits after 12 to 44 written tokens (with the kernels before the last changes below) | KL at most 1.8e-3 |
| `tie-serve` with `reasoning_effort` low, a sum and a capital | right in both modes, the same text |
| memory beside the mapped file, with a context of 8,192 tokens | 0.65 GB in fast mode, 1.05 GB in exact mode |

Speed, beside llama.cpp's Metal backend (1.1.1, build 12977, Homebrew's) on the same file, `gpu/metal/tests/bench.sh`:
three rounds, the engines in turns, medians in tok/s. The Mac was in use meanwhile, with a load of 40 to 90 on its 18
cores, so these aren't the speeds of a quiet one (exact mode ran afterwards, by itself):

| test | tie-metal, fast | llama.cpp Metal | tie-metal, exact |
|---|---:|---:|---:|
| reading 512 tokens | 3,516 (3,466-3,560) | 3,270 (3,191-3,319) | 148 |
| reading 2,048 tokens | 1,312 (1,302-1,336) | 1,267 (1,255-1,273) | 144 |
| writing 128 tokens (six rounds with the kernels below, load 13 to 24) | 145 (127-147) | 129 (83-142) | 48.0 |

At first TIE wrote at two thirds of llama.cpp's speed. A Mac in use gives the GPU full power for some tenths of a second
only (the counters showed 42 W, then about 10 W at much lower clocks), so the energy a token costs decides the speed.
What made the difference, in the order found:

- `tie-metal --bench` wrote 128 tokens to warm up before the 128 it timed, `llama-bench` one. Now both write one.
- The first command buffer mapped the 12 GB file for the GPU, which was on meanwhile, most of the time at its highest
  clock: 18 to 30 J for a single token in some starts, against 2.3 J for llama.cpp. The engine now asks for the memory
  beforehand, with a residency set on the queue (`mtl_resident`): 0.7 to 1.9 J.
  Where Metal gives none, as on GitHub's virtual Macs, `tie-metal` goes on without.
- Every four rows of the wide Q8_0 matrices (q | k | v, and the 201,088 rows of the output matrix) read the input, the
  norm's weights and the partial sums again in 32 bits, more bytes than the weights themselves. Now the normed row is
  written once, as half values (`args_mvn`, `k_mv_q80_h`), as the router does it for the experts (`MR_XH`), and the
  attention's output is in half precision too.
- The MXFP4 kernels (`ko_gu`, `ko_down`) read four codes at a time as bytes. Now a lane takes eight codes as 32-bit
  words, and decodes them two at a time into the two halves of a register (`mxdot`): a code's bits are a half's
  exponent and mantissa as they stand.
- The router ran on one core, which reads its weights slowly. Now nine threadgroups make the logits and one simdgroup
  chooses (`k_moe_route_l`, `k_moe_route_k`).

For 128 tokens the GPU now takes 27.6 J, llama.cpp 31.3 J (medians of the same six rounds). A run on a quiet Mac is
still to come. What could be tried next, the largest first: the experts' launches read their weights at about half the
output matrix's rate, so their arithmetic is the limit; the eleven launches of a layer each wait for the one before
them, and the attention output's bias could go into the product before it; q | k | v and the attention's output matrix
could take the RoPE and the residual with them.

And with small files of random weights:

| check | result |
|---|---|
| exact mode against the contract's reference (`models_test.py --metal`): the logits after each prompt length and each of four written tokens. A plain file, one of edge values in the MXFP4 blocks, a window over 640 tokens, and one with the 20B's 64 heads on 8 and 32 experts | the same bytes |
| the server in exact mode: the x86-64 engine's receipts replayed on Metal, chat prompts of 193 to 1,391 tokens (`test_receipt.sh`) | the same bytes |
| fast mode against the family's float64 reference (`make test-metal-gptoss`): prompts of 1 to 300 tokens, then written ones | KL at most 4.2e-5 |

## Llama, Qwen2.5 and Phi

The shared programs `llama.asm`, `qwen2.asm` and `phi3.asm`, built for Metal (`-DMETAL`): there they take Q5_K rows (Phi's also
Q8_0) and leave the q and k rows in the file's order, since nothing is copied, with RoPE on adjacent pairs where the file has pairs.

One set of attention kernels serves them, `gpu/metal/fam.h` (exact mode: `fam_exact.h`), for heads of 32 to 512 values: biases,
norms on q, k and v, RoPE on halves or pairs, on all of a head, a part or none, a sliding window whose cache is a ring. cos and
sin come from the host's tables in both modes (`ropes.inc`: a file's own divisors and factor, shared with the ARM64 NVIDIA
engine). A program is chosen by the architectures that it names (`fam.s`, `prog_find`).

| check | result |
|---|---|
| exact mode against the contract's reference (`models_test.py --metal`: `llama-f32`, `llama3-freqs`, `qwen2`, `phi3`, `phi3-mix`), prompts of up to 1,100 tokens and four written ones | the same bytes |
| fast mode against a float64 reference (`make test-metal-families`): seven small files, prompts of 1 to 700 tokens, then written ones | KL at most 1.8e-7 |
| Llama-3.2-1B and Qwen2.5-0.5B, Q8_0, a question in each mode | right, the same tokens in both modes |

Fast mode refuses a file whose matrices have rows that are no multiple of 64 values; exact mode takes it.

## Gemma 4 (the gemma4 program)

The shared program `gemma4.asm`, built for Metal: 12B and 31B, E2B and E4B with their per-layer inputs and shared caches, and
26B-A4B with its experts.  Attention is `fam.h`'s (norms on q, k and v, windows, caches of a layer of its own size); the steps on
whole rows that Gemma has beside Qwen's are in `gpu/metal/rows.h` (exact mode: `rows_exact.h`), their arguments in `rows.s`:

| op | kernel | does |
|---|---|---|
| `scale`, `softcap` | `kr_scale`, `kr_softcap` | the embedding times sqrt(width); c tanh(x / c) of the logits, where what isn't finite becomes a NaN |
| `norm_add`, `norm_mul` | `kr_norm_add`, `kr_norm_mul` | (x + rmsnorm(y) w) s, the sandwich norms with the layer's scale; the router's norm, times 1 / sqrt(width) |
| `geglu` | none for one token (the next product reads both), `kr_geglu` | gelu(gate) up, GELU by its tanh form |
| `ple_in`, `ple_gate` | `kr_ple_in`, `kr_ple_gate` | E2B's and E4B's per-layer inputs, and each layer's gate over its own |

The experts are Qwen's kernels with GELU, one matrix of gate and up, and each expert's scale (`moe_glu` flags 4, `ds`). A state's
slots are as wide as its widest layer needs, since Gemma's global layers may have more K and V than the sliding ones.

| check | result |
|---|---|
| exact mode against the contract's reference (`models_test.py --metal`: `gemma4*`, `ask-gemma4*`; a window over 640 tokens, Q4_K to Q6_K, per-layer inputs, experts), four written tokens | the same bytes |
| fast mode against a float64 reference (`make test-metal-families`): eight small files, prompts of 1 to 700 tokens, then written ones | KL at most 5.5e-5 |

In one row of the mixture's file the last expert taken and the first left out are as good as equal (scores of 0.1255228 and
0.1253844 in float64, 0.1252837 and 0.1253751 in the engine); there the test's reference takes the engine's choice, by name.
Rounding to half values moves scores by up to 8e-4 here, so fast mode's choice between two that close is not the exact one.

A whole file, Unsloth's `gemma-4-E4B-it-Q4_K_M.gguf` (5.0 GB), on the M5 Max, December 29: six questions, prompts of 21 to 2,665
tokens and up to 64 greedy ones.  Fast mode wrote llama.cpp Metal's tokens (b13810) in all six, exact mode in five; in the sixth it
said the same in other words.  `scripts/test_tools.py` through the server, in exact mode: all ten checks.
`gemma-4-E2B-it-Q4_K_M.gguf` (3.1 GB), December 30, the same questions: fast mode wrote llama.cpp's tokens in four, exact mode in
three.  In one of the others two first tokens are nearly equal (0.53 and 0.47 in fast mode, 0.44 and 0.56 in llama.cpp), and the
answers go on in other words; the last differs after 58 tokens.  `test_tools.py`: all ten.  12B, 31B and 26B-A4B have only been
started, from their files' headers with made-up weights.

## Muse Glimmer and Granite

The shared programs `muse.asm` and `granite.asm`, built for Metal, on the kernels of `fam.h` and `rows.h`.  Muse's gate on the
attention's output is the attention kernels' own here (`FM_GATE`: rows of a gate beside the q | k | v rows), not an op after them.

| check | result |
|---|---|
| exact mode against the contract's reference (`models_test.py --metal`: `muse`, `muse-window`, `muse-q4`, `muse-q6`, `ask-muse`, `granite`) | the same bytes |
| fast mode against a float64 reference (`make test-metal-families`): three small files, prompts of 1 to 700 tokens, then written ones | KL at most 2.4e-7 |
| the published files' headers (Muse Glimmer 1.5 30B Q4_K, Granite 4.2 3B Q4_K_M) with zeros for weights | both modes start |

No whole file of either has answered on a Mac yet.

## Nemotron

The shared programs `nemotronh.asm` (Nemotron 3 Nano 4B) and `nemotronmoe.asm` (3 Nano 30B-A3B, 3.5 Lightning 30B-A3B), built for
Metal. The Mamba-2 mixer has kernels of its own, `gpu/metal/ssm.h` (exact mode: `ssm_exact.h`, writers: `ssm.s`): the convolution
over a layer's last three rows, a threadgroup per state-space head, whose states stay in registers over a prompt's rows, and the
norm of each group of channels. The attention is `fam.h`'s, without RoPE. The experts are the mixtures' (`moe.h`) with
relu(x)^2 and no gate, the router's scores sigmoids.

| check | result |
|---|---|
| exact mode against the contract's reference (`models_test.py --metal`: the `nemotron` cases, 18 small files), prompts and written tokens | the same bytes |
| fast mode against a float64 reference (`make test-metal-families`): four small files, among them one of each published shape, prompts of 1 to 700 tokens, then written ones | KL at most 5.7e-7 in 37 of 38 rows, 1.1e-3 in one, over the limit of 1e-4: there the last expert taken and the first left out score 1.2e-4 apart, and fast mode, whose products take their inputs as half values, takes the other one |
| NVIDIA's Nemotron 3 Nano 4B (Q4_K_M, 2.8 GB), exact mode through `tie-serve`: the five recorded requests of `tests/exact/answers` | the CPU engines' tokens, five of five |
| the same file, fast mode beside exact mode: seven texts of 28 to 4,109 tokens, 48 tokens written | KL after the prompt 1.5e-5 to 1.1e-3; five of the seven answers the same to the end, the two longest texts' for 16 and 3 tokens |
| Nemotron 3.5 Lightning 30B-A3B and 3 Nano 30B-A3B | small files of their shapes alone: neither whole file has run on a Mac |

A mixer takes up to 128 states a channel and 256 channels a head. Fast mode needs rows of a multiple of 64 values, as elsewhere.

## More weight types

`gpu/metal/types.h` has the blocks of Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ3_S, IQ4_NL and IQ4_XS and the values of F16 and BF16 for
fast mode, one set of kernels for all of them (`k_mv_rest*`, `k_mm_rest`, `k_mmf_rest`, `k_moe_*_rest`, `ke_*_rest`), and
`types_exact.h` their Q8_0 rows for exact mode. A matrix that may be Q4_K may be any of them, and Q5_K, Q6_K and Q8_0: `opg.inc` adds
them to each program's lists for Metal. So Unsloth's UD files run, and the Q4_0 files of Gemma 4 from Google and ggml-org. All are read
where the file has them. F32 matrices run in both modes: whole tiles of a prompt on the tensor units (`k_mmf_f32`), the rest in `k_mf32`.

A matrix in a type that its place doesn't take even so is rewritten while the model loads (`gpu/metal/standin.s`), by the CPU
engines' own loader (`aarch64/gguf.s`), to the type that `shared/stand_in.inc` says: Q8_0 mostly. The rows lie behind the file in the
same buffer, and a line at the start says how many matrices there are and how much memory they take. gpt-oss's Q4_K matrices are such
ones, F32 matrices in a place of Q8_0 ones, and all of IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q1_0 and Q2_0, as in Unsloth's
smallest files (`make test-metal-types`: the bytes that the same weights have in F32 or Q8_0).
Fast mode reads an expert's gate and up rows in one launch, by one type. Where a layer's two have two types, both are rewritten as Q8_0
too (`prog.s` `same_exps`; `make test-metal-near-fast`); exact mode reads each where the file has it.

## Results that are not finite

Where a prompt's chunk enters the last layer that writes something for later tokens, `k_finite` looks at every row of it (one launch;
`prog.s` `finite`, on what the head's first operation reads), and the GPU's `argmax` at the logits: one that isn't finite, or all of them the same number, ends the request with `the model's
output is not finite` and gives no token ([EXACT.md](EXACT.md#lm-head-argmax-sampling)). Both modes do so. A written token has one row, whose logits tell.
Each look counts itself, and a prompt with fewer than were recorded ends the same way: one that never ran found nothing either.

The request ends alone. What it had read and what it had taken from a kept prompt is thrown away, and the caches are zeros again. Then,
once a minute at most, the worker reads a prompt that is known to be sound: 2,048 tokens, as many as the longest chunk has, and one
written token. If that isn't finite either, the worker says so and ends with status 6. The server starts it with `TIE_PROVE=1`, and
then it reads that prompt before it is ready; if the GPU still computes wrongly, it ends with 78, and the server gives up with its line.

`make test-metal-finite` puts a NaN and an infinity into a row of what the embedding wrote, in seven small models and both modes.
A mixture's router chooses by comparing, and no comparison says anything of a NaN. So the test has a router read such a row, too, in
five mixtures: the request ends, and every expert that was named is one of the file's.
`make test-metal-weights` puts them into a weight of each kind of tensor and type of every small model instead: the file is refused, and the line
names the tensor.

## Packaging

`make metal-macos [MODEL=FILE.gguf [PLE=FILE.gguf] [LINK=1]]`
(`scripts/metal/package.sh`) makes `build/metal/tie-macos/` and its
`.tar.gz`:

| path | |
|---|---|
| `bin/tie-metal` | the engine (`scripts/metal/build.sh`) |
| `bin/server` | TIE's Go server, `GOOS=darwin GOARCH=arm64`, the images' flags (`-trimpath -ldflags="-s -w"`, no cgo) |
| `bin/tie-serve` | runs the server on the engine: `tie-serve [MODEL.gguf or NAME] [server flags]`, `127.0.0.1:8080` unless `TIE_LISTEN` says otherwise (no token there: it sets `TIE_NO_API_KEY=1` itself on a loopback address), `TIE_SLOTS=1`, `TIE_WORKERS=1` |
| `models.tsv` | the models `tie-serve` downloads by name (`ROWS`), from `scripts/dist/pins`: file, sha256, size, URL. The server downloads and checks them (`TIE_MODEL_URL`) |
| `model/` | the model and its check file `.crc` (`tie-crc`), when `MODEL` is given; `PLE`'s table in `model/ple/`; with `LINK=1` neither is copied: `model/model.path` and `model/ple.path` hold their absolute paths |
| `licenses/` | TIE's licence and Go's, `NOTICE.TXT`, `BUILD.JSON` (version, commit and each file's sha256, served at `/v1/build`); with a model, the repository's `licenses/` too |

The binaries carry only their linkers' ad-hoc signatures (`codesign -dv`:
`adhoc,linker-signed`); nothing is installed, no launchd job is written,
nothing outside the directory is touched. `build.sh` names macOS 26.0 as the
oldest system (`MACOS_MIN`); left out, the tools name the version of the Mac that
builds. The kernels give the same bytes either way (Qwen3-0.6B and Qwen3.5-2B
Q4_K_M, both modes).

`scripts/dist/mac.sh` makes the release's download with it, and
`scripts/metal/test-package.sh PACKAGE.tar.gz [MODEL.gguf NAME]` tries a package as
a user has it: every file against `BUILD.JSON`, what it says when it refuses, and
with a model an answer in fast mode and exact mode's
[reference answers](EXACT.md#reference-answers). Run on the M5 Max on December 23,
2026: Qwen3-0.6B, Qwen3-4B and Qwen3.5-4B Q4_K_M gave all five.

`tie-serve` names a Qwen4 model's PLE table to the server as `TIE_PLE_PATH` (the one
that is set; else the file in `model/ple/`, else the one that `model/ple.path` names), and the server hands it to the engine.  It says so and stops when
a linked file is not there (a drive not attached), and runs the server with
the model's own context (`TIE_CTX_LEN=auto`, up to 65,536 tokens and
no more than fit beside the model) unless
`TIE_CTX_LEN` says otherwise. The worker's READY carries the file's template as
the CPU engine's worker does (76 bytes for a Qwen3.5 file, 64 with the kind
of a template the tokenizer knows); Qwen4's is kind 18 in the server
(`server/archtmpl.go`): its system turn "Reasoning effort is set to E."
(`off`, `high` with thinking on, or the request's `reasoning_effort`:
`xhigh`, `high`, `low`, `off`), every message as the file's template writes
it, an assistant's reasoning between `<think>` and `</think>`, and with the
effort off the reply opened by `<think></think>`. The tokenizer is the CPU
engine's Qwen4 code (`aarch64/gguf.s`, `arch.s` template 18).

### Running Qwen4

The model (a Qwen4-35B-A3B Q4_K_M file: Q4_K, Q5_K, Q6_K, Q8_0 and BF16
matrices, and since Dec 29 IQ4_XS ones too, as Unsloth's UD-Q4_K_M has; the one checked
below is not one of Qwen's or Unsloth's, 22.0 GB) and the PLE table it needs (unsloth's
`Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, 11.5 GB, the same bytes as
alesha-pro's `Qwen4-35B-A3B-ngram-IQ4_NL.gguf`; `scripts/fetch_qwen4.sh`
upstream pins it) are two files. With both in one directory D:

    make metal-macos MODEL=D/Qwen4-...-Q4_K_M.gguf PLE=D/Qwen4-...-PLE.gguf LINK=1
    build/metal/tie-macos/bin/tie-serve         # 127.0.0.1:8080, fast mode

or with the [download](#the-download), without a build:

    TIE_PLE_PATH=D/Qwen4-...-PLE.gguf tie-serve D/Qwen4-...-Q4_K_M.gguf

then any OpenAI client on `http://127.0.0.1:8080/v1/chat/completions`
(model id: the file name without `.gguf`). Drop `LINK=1` to copy both files
into the package (33.5 GB). The first request of a run waits while the GPU
maps both files in (about 3 minutes from a USB drive on Dec 19; seconds from
the page cache after that). Straight from the engine:
`tie-metal -m MODEL.gguf --ple PLE.gguf --fast --ids 1,2,3 -n 16`.

Checked (Dec 19, 12:14 to 12:18 am, both files on the USB drive, linked):
`/v1/chat/completions` from `tie-serve`, a coding question (41 prompt
tokens, 120 generated, coherent code; 178 s, the first run's mapping) and a
system message plus a question (37 and 14 tokens, ended at `<|im_end|>`, 1.6
s). Not checked: streaming, sampling with a seed, thinking on, tools,
`/v1/decide`.

## What is left

1. **The worker's refusals:** POINT, continuing a conversation without RESET,
   more than one slot.
2. **Sampling** is the CPU engine's `sample_top_p`, one step at a time;
   sampled decode does not queue steps on the GPU yet, nor does an answer
   with a grammar.
3. **More families on the same ops:** Granite 4 with Mamba-2 layers, Inkling 2.
4. **Stacking policy:** stacked gate | up cost Qwen3-0.6B decode 2%
   (599 vs 612 tok/s, under the lock, 1:51-1:59 am) and gained Qwen3-4B
   2%; single A/B runs the same night put the loss on gate | up (q | k
   alone 609-610, none stacked 608-609, gate | up alone 601-602). So matmuls
   stack only when the first matrix has at least `STACK_MINROWS` rows
   (build setting, 4096): Qwen3-4B keeps both stacks, Qwen3-0.6B runs its
   matrices apart. Not yet re-measured on a quiet machine with this rule.
5. **Limits today:** head dim 128; one MTLBuffer for the whole model file
   (`maxBufferLength`: larger files need the weights split over several
   buffers); context up to 1,048,576 tokens and the model's own (`-c N`: more than one MTLBuffer or
   the Mac's memory holds is refused, with both figures; `-c auto` takes up to 65,536, and no more than fit beside
   the model in Metal's `recommendedMaxWorkingSetSize`, but at least 8,192: `make test-metal-room`).  Exact mode behind 66,100 tokens gives the ARM64 CPU engine's bytes
   (`make test-metal-context`, four small files).
6. **Exact mode's prompt speed.** 0.30 to 0.39 of fast mode on Qwen3-4B
   pp512 before the Dec 18 evening changes below. What was wrong: the per-element step after each block's product
   asked the cooperative tensor for the element's (row, token) every time
   (now once a thread), and each 32-token tile converted the weights again
   (64-token tiles halve that; 128 tokens with 16 simdgroups was slower).
   What remains, TIE_PROF on the loaded machine: the products are 2.5x
   (Q4_K) and 4.5x (Q6_K rows made by the integer route) fast mode's, from
   the per-block fp32 steps the contract fixes and from making the Q8_0 rows;
   exact attention for prompts was 12x fast mode's flash attention
   (`kx_attn` 3.7 to 3.9 ms a call); with the group's heads in one
   threadgroup, the scores' tree by reduce-scatter and V read once for the
   heads it is 1.9 ms (fast mode's 0.33). Its `o` chains (one per head,
   token and dim, serial over positions by the contract) are now its larger
   part: TIE_PROF with them left out drops it to 0.7 ms, and with V read
   from threadgroup memory instead of the device (wrong values) by a third.
   pp512 at load 35: exact 668 / 713 tok/s against fast 2,319 / 2,691.
   Then the products again (TIE_PROF, per call): Q4_K's G pass picked its
   chain by a run-time choice among the four accumulators, which put them
   in memory (`kx_t_q4k` 2.84 ms, 0.93 with the pass left out); with the
   four steps written out it is 1.22 ms, below fast `k_mm_q4k`'s 1.47. The
   Q6_K rows' integer route divided in floating point per value; the same
   floor by integers (a reciprocal estimate corrected by one) and the bytes
   packed four to a word take `kx_t_q6k` from 2.15 to 1.16 ms. Summed over
   a 512-token chunk of Qwen3-4B the exact kernels are now about 266 ms
   against fast's 200 (attention 60 against 12 is the largest gap);
   pp512 at load 42: exact 1,300 / 1,030 / 1,055 against fast 2,182 /
   2,601 / 2,646, too loaded to give the ratio.
   Then (TIE_PROF sums over the chunk): reading V eight positions ahead
   took attention from 60 to 37 ms (scores about 21, `o` about 14). Query
   tiles (8 rows of one kv head a threadgroup, V and K read once for them,
   rows with their own lengths and chunk counts) were written and gave the
   same bytes, but took 41 ms: `o` fell to about 11.5, the scores (8 rows'
   q in registers) rose to about 25, so they were not kept. The scores are
   bound by their own arithmetic (four fma and about four tree steps per
   pair and lane), not by reads. The sums now: exact 235 ms against fast
   153 (0.65): Q4_K products 127 + 13 (float-route rows) against 99 + 15,
   Q6_K rows 40 against 19, attention 37 against 8.6, norms 8.8 against
   2.7. In the products, making the rows (Q6_K by the integer route: 27 of
   its 40 ms; Q4_K's nibbles and scales: 25 of 127) is redone for every
   64-token tile; 32-row x 128-token tiles, to make each row once per 128
   tokens, ran far slower (`kx_t_q4k` 349 ms) and were not kept.
   The kv-head grouping now takes the largest of 4, 2, 1 dividing G (G = 5
   in Qwen3-14B fell on a wrong grouping before); `kx_attn1` was run by
   forcing it on Qwen3-0.6B Q8_0 (same md5).
7. **Qwen3-4B decode** was level with llama.cpp, not ahead (Dec 16); the
   Dec 18 GEMV change above is not yet measured quietly. A diagnostic
   build without barriers (wrong results) ran far faster on Dec 16 morning
   (not a quiet machine, so no figure here): the drain and ramp at the five
   barriers of each layer, not the GEMVs' bandwidth, is where the time
   goes. The five phases per layer (q | k | v, attention, wo, gate | up,
   down) are the dependencies themselves; what is left is shortening each
   phase's tail.
   Earlier note: the GEMVs stream
   the model file once per token in 6.6 ms (about 380 GB/s overall); next
   to try: q/k/v and gate/up as one launch each (stacked rows, one grid
   instead of three and two), and a Q4_K GEMV with llama.cpp's
   arithmetic order (masked 16-bit codes scaled once per sub-block).
