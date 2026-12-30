# Prove what steers your model

A prototype.  [TIE](../README.md) is an engine for language models, written in assembly, with a small server in Go.  This branch adds steering: a small file that changes how a model answers, while its weights stay as they are.  Files are in the [GLP format](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md), versions 1 to 4.

A steering file is easy to swap, and nobody sees it in an answer.  So here the server can prove which one it uses, and anyone can compute a steered answer again, byte for byte.

## Run it

On Linux, x86-64 or ARM64, with Go, `make`, python3 with numpy, and `nasm` on x86-64:

```bash
make && make server tie
curl -LO https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf
E=tests/steer/example
```

**1. Steer, and try to cheat.**

```bash
scripts/steer_demo.sh Qwen3-1.7B-Q8_0.gguf $E/no-french.gguf out
```

`no-french.gguf` is a harmless steering file that `scripts/steer_french.py` made from the model itself: what French sentences have in common that the same sentences in English don't.

| | "Translate to French: The weather is beautiful today and we are going to the beach." |
|---|---|
| without | Le temps est beau aujourd'hui et nous allons à la plage. |
| with `TIE_STEER=no-french.gguf` | The weather is beautiful today and we are going to the beach. |

Then it changes one byte of the file.  In a direction: the server doesn't start.  In a note that nothing is computed from: it would steer the same, but it is another file, and `tie replay` refuses it.

**2. Check a proof from an AWS Graviton machine.**  The server ran there with this file, and AWS's NitroTPM signed for what was measured.  This needs only `make tie`, on a Mac too:

```bash
build/tie verify --receipt $E/attested.json --evidence $E/evidence --request $E/request.json \
    --manifest $E/BUILD.JSON --attest-platform nitrotpm --steer $E/no-french.gguf
```

Leave `--steer` out, or give it another file, and it fails.

**3. Compute that machine's answer again, on your CPU.**  The same bytes on Intel, AMD and ARM:

```bash
scripts/steer_demo.sh --replay Qwen3-1.7B-Q8_0.gguf $E/no-french.gguf $E
```

## What is proven

- **Which file, how strong, which layers.**  The file's SHA-256, the strength and the layers are in the start log, `/v1/models` and every receipt.  Where the hardware can sign for what runs, they are measured before the first request, with the engine, the server and the model.  `tie verify` fails a steered model unless you say which file you expect: `--steer FILE`.
- **That the answer follows from it.**  `tie replay` computes an answer again from the model, the steering file and the request.  The arithmetic is defined down to each rounding, the same on x86-64 and ARM64 and with any number of threads.
- **That it isn't left out.**  A server that can't apply its file doesn't start.

## What isn't

- That the steering does what its maker says, or that an answer is true.
- Who made the file.  There is no signature in it; you compare hashes.
- Anything against somebody who has root on the machine, if it isn't a confidential VM.  AWS's NitroTPM, where this was tried, isn't one.

## What of GLP works

| | works | refused, with a line that says why |
|---|---|---|
| version 1 | `project`, `add`, one direction a layer, `alpha_default`, content hash | no mode, an unknown mode, version, key or tensor |
| version 2 | up to 32 directions a layer, `dir_scales`, `layer_scales` | directions that aren't orthonormal |
| version 3 | everything of version 2 in a version 3 file | `hc_fold_pre_engram`: for models with several residual streams, which TIE doesn't steer yet |
| version 4 | `clamp` relu, a threshold for it (`clamp_tau` or `layer_taus`), probes, `layer_biases`, `orientation_margin`, `stream_convention` | probes that don't fit their directions, margins that aren't positive, both kinds of threshold in one file |
| places | `residual_stream_post_layer`, `ffn_out_pre_residual`, `attn_out_pre_residual` | every other |

Field by field: [docs/STEERING.md](../docs/STEERING.md).  The reader and the arithmetic are written from the format's description; no code was taken over.

## What doesn't work yet

- Qwen4, which carries several residual streams, and Inkling 2.  The other families that TIE's CPU engines run are steered: [which, and where](../docs/STEERING.md#models).  Tried with real models: Qwen3 0.6B and 1.7B, Q8_0; the others with small made-up ones.
- GPUs, and the images without an operating system.
- Gating: steering is on for every request of a server, or for none.
- There is no release and no container image of this.  You build it.

## Where to look

| | |
|---|---|
| the file's reader, strict, about 900 lines | [server/internal/steer](../server/internal/steer) |
| the arithmetic, twice | [shared/steer.inc](../shared/steer.inc) (x86-64), [aarch64/steer.inc](../aarch64/steer.inc), and its definition in [docs/EXACT.md](../docs/EXACT.md#steering) |
| the engines' own check of what the reader gives them | [shared/steerload.inc](../shared/steerload.inc), [aarch64/steerload.inc](../aarch64/steerload.inc) |
| the proof | [server/internal/attest/verify/steer.go](../server/internal/attest/verify/steer.go) |
| the tests | `make test-steer`, `make test-steer-kernel`, `make test-steer-families`, and `go test ./internal/steer` in `server` |

TIE is MIT licensed and builds on [llm.asm](https://github.com/alesha-pro/llm.asm) and others: [LICENSE](../LICENSE), [credits](../README.md#upstream-and-license).
