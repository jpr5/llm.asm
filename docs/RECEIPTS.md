# Replay receipts

A receipt is a small JSON record that comes with an answer when you ask for one. It holds what it takes to produce the answer again and to check that it is the same. It holds fingerprints, not text, so it can sit in a log without giving away the prompt.

[Asking for one](#asking-for-one) · [What it proves](#what-it-proves-and-what-it-does-not) · [Replaying](#replaying) · [What to keep](#what-to-keep) · [Format](#format) · [The model's fingerprint](#the-models-fingerprint)

## Asking for one

Add `"receipt": true` to a chat request. The server must run in exact mode: `TIE_EXACT=1` for the container, `engine=--exact` in `LLM.CFG` for the bare-metal images.

```bash
printf '%s' '{"messages":[{"role":"user","content":"Name three rivers."}],"temperature":0.7,"max_tokens":40,"receipt":true}' > request.json
curl -s http://localhost:8080/v1/chat/completions -d @request.json > answer.json
```

The answer has one more field, `receipt`. With `"stream": true` the receipt comes in a chunk of its own, the last one before `[DONE]`, with an empty `choices` list as the usage chunk has. Without the field, or with `false`, answers are as they always were.

The container's first receipt waits while the server reads and hashes the model file ([below](#the-models-fingerprint)); later ones add nothing you would notice.

A request that cannot have a receipt is refused with a 400 and the code `receipt_unavailable`: the server runs in a fast mode (its answers differ between chips), the engine is one of the GPU engines (they do not report the prompt's tokens), or a bare-metal image does not have its model's fingerprint.

## What it proves, and what it does not

- It proves that the answer follows from this model file, this request and these settings. Anyone with the three can check it, on Intel, AMD or ARM, without trusting whoever made the receipt.
- It does not prove that the answer is right.
- It is not signed. Anyone can write one. It does not show who produced the answer, or that it was given on that day; `created` is only what the server's clock said.
- It covers the model's tokens, not what your application did with them.
- An agent that called tools needs the tools' results in the request you keep.

## Replaying

```bash
scripts/tie replay answer.json request.json --url http://localhost:8080
scripts/tie replay answer.json request.json --engine build/asm-llm --model model.gguf
```

The first asks a running server, a container or a bare-metal image. The second starts the server on this Linux machine with that engine and model, in exact mode, and stops it afterwards. The receipt can be a file of its own or the whole answer. `tie replay` checks that the request is the one the receipt was made for, runs it with the receipt's settings, asks for a new receipt, and compares:

```
MATCH: 24 output tokens, sha256 e0ccaf5d2fa07558637034efdb5b19d68671775f5ca427c268c1d34b96df1c9b
```

or names the first field that differs, and exits with 1:

```
NO MATCH: arithmetic: the receipt has "tie-exact/0.2", the replay "tie-exact/0.1"
  exact mode's arithmetic is defined differently there: replay on the release that made the receipt
  a version 0.N is from before the final release: the arithmetic can change in any release, and an answer replays only on the same 0.N
  the output tokens are the same
```

Exit status 2 means the replay could not be run: no server, a server in a fast mode, a file that is no receipt. Another engine version, commit or arithmetic version is always "no match", even if the tokens agree, because the receipt names the engine it was made with. The model's name and the context length are not compared: two servers can differ there and give the same answer.

## What to keep

The receipt, the request body byte for byte as it was sent, and the model file. The release that made the receipt must still be available too: its image or the source at `engine.commit`.

## Format

```json
{"spec":"replay-receipt/0",
 "model":{"name":"qwen3-4b","sha256":"…"},
 "engine":{"name":"tie","version":"1.2.3","commit":"…"},
 "arithmetic":"tie-exact/0.1",
 "mode":"exact",
 "input":{"sha256":"…"},
 "prompt":{"sha256":"…","tokens":27},
 "settings":{"temperature":0.7,"top_p":0.95,"seed":5241258477405124,"max_tokens":40,"thinking":false,"context":2048,"kv":"f32"},
 "output":{"sha256":"…","tokens":24,"finish_reason":"stop"},
 "created":1797987043}
```

| Field | What it holds |
|---|---|
| `spec` | the version of this format |
| `model.name` | the name the server gives the model |
| `model.sha256` | SHA-256 of the model file. `model.ple_sha256`: of its second file (Qwen4's PLE table), only for models that have one |
| `engine` | `tie`, the release and the source commit. A build that was not made by `scripts/tie build` says `unknown` for the version |
| `arithmetic` | the version of exact mode's definition, `tie-exact/` and a number ([EXACT.md](EXACT.md#version)). `0.N`: before the final release, where any release can change it and an answer replays only on the same `0.N`; `N` is a count, so 0.10 comes after 0.9. `1`, `2`, ...: from the final release on, where a version is kept |
| `mode` | always `exact` |
| `input.sha256` | SHA-256 of the request body as received, before anything is parsed |
| `prompt` | fingerprint and count of the token ids the model read: the chat template's tokens and yours |
| `settings.temperature`, `top_p` | the 32-bit floats the engine used, in the fewest digits that give them back |
| `settings.seed` | the seed used: yours, or the one the server picked when the request had none (1 to 2^53 - 1, so every JSON reader keeps it exactly) |
| `settings.max_tokens`, `thinking`, `context` | as used, defaults filled in; `context` is the server's context length |
| `settings.kv` | the KV cache's number format (`--kv`): `f32` unless the server was started otherwise |
| `settings.reasoning_effort` | only for models whose template has one (gpt-oss, Qwen4) |
| `settings.prompt_date` | only for models whose template writes today's date into the prompt (gpt-oss), `YYYY-MM-DD`. A request can set it with `"prompt_date"`, which is how `tie replay` gets the same prompt on another day |
| `output` | fingerprint and count of the token ids the model wrote, without the end-of-turn token, and why it stopped (`stop` or `length`) |
| `created` | the answer's `created`: Unix time in seconds |

What else a request can hold (`response_format`, `logit_bias`) is covered by `input.sha256` and used again from the request you kept.

**Encodings.** Every fingerprint is a SHA-256 in 64 lowercase hex digits. A token sequence is hashed as its ids in order, each as 4 bytes, little-endian, with nothing between, before or after. The receipt itself is JSON with no blanks and the keys in the order above, so the container and the bare-metal images write the same bytes for the same facts (the example is broken into lines for reading).

A receipt can be checked without TIE's tools: hash the request, hash the model file, run them, and hash the token ids.

## The model's fingerprint

**Container.** The server notes the model file at start (device, inode, size and modification time) and hashes it at the first request for a receipt, so a server that is never asked pays nothing. That first request waits for the hash. If the file at that path is no longer the one noted at start, now or at any later receipt, the answer is an error (500, `receipt_failed`): restart the server. A file rewritten in place with its size and time put back is not noticed.

How long the hash takes depends on whether the CPU has SHA instructions. Measured with Go's `crypto/sha256`, one thread, on data in memory; reading the file from a slower disk or a Docker Desktop bind mount comes on top and can dominate:

| CPU | rate | a 2.5 GB model (Qwen3-4B Q4_K_M) |
|---|---:|---:|
| Apple M5 Max, Linux container (SHA2 instructions; machine under other load) | 1.0 to 1.2 GB/s | 2 to 3 s |
| Intel Xeon 2.80 GHz with AVX-512 VNNI, no SHA extensions | 0.28 GB/s | 9 s |

The times for the model are computed from the rate.

**Bare metal.** The image does not hash the model. `scripts/dist/raw-image.sh` hashes it when it builds the disk and writes the result into `LLM.CFG`, tied to the [model check](BAREMETAL.md#the-model-check) the image makes at every boot:

| `LLM.CFG` | |
|---|---|
| `model_sha256=` | the model file's SHA-256 |
| `model_crc=` | the CRC of the check file `MODEL.CRC` made with it: the u32 at offset 28, 8 hex digits |
| `engine_version=`, `engine_commit=` | the release and the commit |

The image gives receipts only when the model passed the check at this boot and `MODEL.CRC` is the file `model_crc=` names. A CRC finds damage, not a deliberate change: someone who can edit the disk can make the image name another model. A replay shows it, since the answer then does not follow from the file the receipt names.

The released ARM64 bare-metal images start in fast mode, so they refuse receipts until `engine=--fast` in `LLM.CFG` is changed to `engine=--exact`.

## Limits

- Exact mode only, and the CPU engines only.
- The server cannot tell a build that is outside exact mode's definition ([EXACT.md](EXACT.md)): the x86 `AVX1=1` and `FAST_Q8=0` builds. Their receipts do not replay on other builds.
- Chat completions only: `/v1/embeddings`, `/v1/rerank`, `/v1/decide` and `/v1/systemone` have none.

## Tests

| Target | What it checks |
|---|---|
| `make test-server` (`receipt_test.go`) | the receipt's exact bytes, streamed and not; off by default; refused in fast mode, by an engine that cannot give the prompt's tokens and after the model file changed; gpt-oss's date; the arithmetic version against the golden suite |
| `make test-receipt-x86`, `test-receipt-a64` | the server with a real engine on a small model: prompt and output fingerprints against the token ids the engine's own CLI prints; `tie replay` matching, and naming each changed field |
| `make test-sha256-x86`, `test-sha256-a64` | the bare-metal SHA-256: the official vectors, and Python's `hashlib` on 361 random messages, with the CPU's SHA instructions and without |
| `make test-baremetal-receipt-x86`, `test-baremetal-receipt-a64` | the images under QEMU: the same receipts as the container's server byte for byte except `created`, replays in both directions, the refusals |
