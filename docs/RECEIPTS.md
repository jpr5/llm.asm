# Replay receipts

A receipt is a small JSON record that comes with an answer when you ask for one. It holds what it takes to produce the answer again and to check that it is the same. It holds fingerprints, not text, so it can sit in a log without giving away the prompt.

[Asking for one](#asking-for-one) · [What it proves](#what-it-proves-and-what-it-does-not) · [Replaying](#replaying) · [Signed receipts](#signed-receipts) · [What to keep](#what-to-keep) · [Format](#format) · [The model's fingerprint](#the-models-fingerprint)

## Asking for one

Add `"receipt": true` to a chat request, or to one for [`/v1/decide`](#decisions). The server must run in exact mode: `TIE_EXACT=1` for the container, `engine_args=--exact` in `LLM.CFG` for the bare-metal images.  It's the same on an NVIDIA GPU and for `tie-serve` on a Mac, and the bare-metal GPU image also takes `TIE_EXACT=1` from the instance's user data.

```bash
printf '%s' '{"messages":[{"role":"user","content":"Name three rivers."}],"temperature":0.7,"max_tokens":40,"receipt":true}' > request.json
curl -s http://localhost:8080/v1/chat/completions -d @request.json > answer.json
```

The answer has one more field, `receipt`. With `"stream": true` the receipt comes in a chunk of its own, the last one before `[DONE]`, with an empty `choices` list as the usage chunk has. Without the field, or with `false`, answers are as they always were.

The container's first receipt waits while the server reads and hashes the model file ([below](#the-models-fingerprint)); later ones add nothing you would notice.

A request that cannot have a receipt is refused with a 400 and the code `receipt_unavailable`: the server runs in a fast mode (its answers differ between chips), or a bare-metal image does not have its model's fingerprint.

## What it proves, and what it does not

- It proves that the answer follows from this model file, this request and these settings. Anyone with the three can check it, on an Intel, AMD or ARM CPU, an NVIDIA GPU or a Mac's GPU, without trusting whoever made the receipt.
- It does not prove that the answer is right.
- Unless a server that attests made it, it is not signed: anyone can write one, and it does not show who produced the answer. [Signed receipts](#signed-receipts) do.
- It does not show that the answer was given on that day; `created` is only what the server's clock said.
- It covers the model's tokens, not what your application did with them.
- An agent that called tools needs the tools' results in the request you keep.

## Replaying

```bash
tie replay answer.json request.json --url http://localhost:8080 --model model.gguf
tie replay answer.json request.json --engine build/asm-llm --model model.gguf
```

The compiled `tie` (`make tie`) has the same command, `tie replay`: the same options, output and exit status, without Python.

The first asks a running server, a container or a bare-metal image. `--model` is your copy of the model file: its SHA-256 has to be the receipt's. Without it, that the server ran this file is the server's word, and a note says so. Qwen4 has a second file, its PLE table: `--ple FILE`, in both forms. The second starts the server on this machine with that engine and model, in exact mode, and stops it afterwards (the server is the one that `make server` wrote beside a `tie` in `build/`, or `--server FILE`): on Linux `build/asm-llm`, on a Mac `build/metal/tie-metal`. For a server with a self-signed certificate, name it in `SSL_CERT_FILE` (macOS's own `python3` ignores it, `tie` doesn't). The receipt can be a file of its own or the whole answer; of a whole answer (not a stream's chunk) the text, every other field of the message and of the choice, and why it stopped, are compared too (but for the log-probabilities, and a note says so), which the receipt alone does not cover. Where the file is an answer with no text in it, a note says so; one that has a name twice, or its text under another name than `choices`, is refused. `tie replay` checks that the request is the one the receipt was made for, runs it with the receipt's settings, asks for a new receipt, and compares:

```
MATCH: 24 output tokens, sha256 e0ccaf5d2fa07558637034efdb5b19d68671775f5ca427c268c1d34b96df1c9b, and the same text
```

or names the first field that differs, and exits with 1:

```
NO MATCH: arithmetic: the receipt has "tie-exact/0.1", the replay "tie-exact/0.2"
  exact mode's arithmetic is defined differently there: replay on the release that made the receipt
  a version 0.N is from before the final release: the arithmetic can change in any release, and an answer replays only on the same 0.N
  the output tokens are the same
```

Exit status 2 means the replay could not be run: no server, a server in a fast mode, a file that is no receipt or can't be read, options that don't go together. Another engine version, commit or arithmetic version is always "no match", even if the tokens agree, because the receipt names the engine it was made with. When the tokens differ too, and one of the two releases is from before one that [corrected an error](EXACT.md#corrections-to-01), `tie replay` says that the correction can be the reason: replay such a receipt on the release that made it. The replay goes by the receipt's settings. Where the request asked for others, a note says so: the server answered with settings of its own. The model's name and the context length are not compared: two servers can differ there and give the same answer.

### The context length

`settings.context` says how many tokens the server had room for.  It isn't compared, because a longer context doesn't change an answer that fits both.  But an answer that needs more room than the replaying server has ends early there, and `tie replay` says "no match" with that reason; a prompt that doesn't fit is refused (exit status 2).  Start the server with the receipt's `TIE_CTX_LEN` then.

An engine takes no more than the model file's own `context_length`.  Up to v0.8.7 the GPU engine did for Qwen3.5, 3.6, 3.8 and Qwen4 files that say less than 65,536.  A receipt for an answer past the file's own context replays only on an NVIDIA GPU, with the release that made it.

## Signed receipts

A container that attests ([ATTESTATION.md](ATTESTATION.md): every server image, on a machine that can prove what runs on it) signs every receipt it gives. At start it makes an Ed25519 key in its own memory and measures it together with the engine, the server and the model, so the evidence for that start names the key. TIE writes the key nowhere, and it is gone when the server stops. There is nothing to switch on, and every other server's receipts are unsigned, as before.  The no-OS image does it [another way](#receipts-of-the-no-os-image).

Save the evidence once for every start of the server, while it runs. After that the check is offline, and the server can be gone:

```bash
tie verify --attest https://HOST:8443 --token "$TOKEN" --manifest BUILD.JSON --save evidence/
tie verify --receipt answer.json --evidence evidence/ --request request.json --manifest BUILD.JSON --model model.gguf
```

`--receipt` takes the receipt or the whole answer that carried it. `--model` is your copy of the model file (or give `--model-sha256`), and `--ple` or `--ple-sha256` the same for Qwen4's PLE table. A manifest that names no model, or no table where one was measured, needs them, or the check fails. `--manifest`, `--snp-measurement` and `--tdx-measurement` pin what the evidence must show, as they do for `--attest`; without them the check says which engine and model were measured, not that they are the ones you expect. Evidence from Azure whose launch measurement is neither pinned nor [one TIE has seen there](ATTESTATION.md#azures-launch-measurements) fails. It prints one line per check and exits with 0 if none failed, 1 if one did, 2 if it could not run:

- the evidence itself, with every check of `tie verify --attest` except that the nonce is a new one and that the TLS key is the connection's: the signature chain of AMD, Intel or AWS, the launch measurement, the measurements, the manifest;
- the receipt's signature fits the receipt and its key;
- the evidence names that key;
- the measured model (and PLE table) is the manifest's, and the one you gave;
- the receipt's model (and PLE table) is the measured one, and its engine version and commit are those of the measured build manifest;
- with `--request`, the receipt was made for that request, byte for byte;
- when the file is the whole answer, its text and why it ended are the receipt's.  A message with anything else in it, or a second answer, fails: the receipt doesn't cover that.

**The evidence can be older or newer than the receipt.** A live check needs a new nonce, because evidence says what was running when it was made. Here the evidence has one job, to tie the key to the measurements, and a key belongs to one start only. Evidence from any moment of that start does it, whoever asked for it.

**AMD's certificates expire**: the one behind AWS's reports after about a year, a chip's own after about seven. For evidence older than that, `--at YYYY-MM-DD` checks them as of the day the evidence was saved. That day is then your word, not something the evidence proves. Evidence from Intel TDX with Intel's collateral beside it (`--fetch-certs --save`) needs it after about a month, when the [collateral](ATTESTATION.md#what-the-check-covers) runs out; without collateral it does not, and a warning says that the TCB status was not checked. `nitrotpm` evidence needs no `--at`: AWS's certificates last hours, and the check goes by the time AWS signed into the document.

### Receipts of the no-OS image

The confidential VM image, and on AWS the ordinary image ([CPU](ATTESTATION.md#on-awss-cpu-instances), [GPU](ATTESTATION.md#on-awss-gpu-instances)), have no key to sign with.  Their receipts are unsigned, but [the hardware can vouch for one](ATTESTATION.md#evidence-for-a-receipt).  On AWS NitroTPM does, and `tie verify` needs `--attest-platform nitrotpm`.  Ask while the image runs.  `PIN` is [the key of its HTTPS](build-your-own.md#https-in-a-disk-without-an-operating-system), and `KEY` the same in hex, as the image's console shows it.  With `TIE_ATTEST_OPEN=1` in the user data `--machine-id` does in place of `--tls-key`:

```bash
curl -sk --pinnedpubkey "sha256//$PIN" https://HOST:8443/v1/chat/completions -H "Authorization: Bearer $TOKEN" --data-binary @request.json > answer.json
tie verify --attest https://HOST:8443 --insecure-tls --token "$TOKEN" --tls-key "$KEY" --receipt answer.json --request request.json \
    --manifest BUILD.JSON --efi BOOTX64.EFI --config LLM.CFG --fetch-certs --save evidence/
tie verify --receipt answer.json --evidence evidence/ --request request.json --manifest BUILD.JSON --efi BOOTX64.EFI --config LLM.CFG
```

The second line asks for evidence for this one receipt and checks both.  The third checks the same again later, offline.  When it passes, the image you named, running that model on a genuine confidential VM, got exactly this request and gave exactly this text.  Nobody between you and the VM changed either.

Over HTTPS, which the images have from v0.9.0 on, they can't read them either.  An image without it gives no secrecy.

`tie replay` works in both directions between a container and an image without an operating system.  With gpt-oss and Muse Glimmer the prompt names the day and a reasoning effort, and the receipt carries both.  The image takes the day (`prompt_date`), and of the efforts the one that its prompt has anyway: `medium` for gpt-oss, `xhigh` for Muse Glimmer and for Qwen3.8 when it thinks, `high` or `off` for Qwen4.  A receipt with another effort replays on a container only.

The image remembers its last 1,024 receipts, until it stops.  Exact mode only (`engine_args=--exact`), as for every receipt.  The confidential VM image has done this on Azure, on an AMD machine (DC2as_v5); on Intel TDX only under QEMU so far.  The GPU image did it on AWS, on an A10G, an L4 and an L40S, and the CPU image on a c7i, a c7a and a c7g.xlarge.

### What a verified receipt proves

- This receipt was made by a process that held a key measured, on an AMD SEV-SNP or Intel TDX confidential VM, together with this engine, this server, this build manifest and this model. (On [AWS Graviton](ATTESTATION.md#aws-graviton-nitrotpm) it is AWS that vouches for the measurements, not a CPU vendor, and the machine is not a confidential VM: `--receipt` takes such evidence only with `--attest-platform nitrotpm`. On [Google Cloud with an NVIDIA GPU](ATTESTATION.md#google-cloud-with-an-nvidia-gpu) it is Google, and `--attest-platform google-vtpm`.) The key existed only in that server's memory.
- Nothing in the receipt has changed since: the request's fingerprint, the settings, the fingerprints of the prompt's and the answer's tokens and of the answer's text.

### What it still does not prove

- **That nobody with root in the VM interfered.** Root can read the key from the server's memory, or run another program that has the right digests measured with a key of its own. Someone who rents a confidential VM can do that too, so evidence is worth what you know of the VM it came from: save it yourself, from a server you or someone you trust runs. [ATTESTATION.md](ATTESTATION.md#limits-and-unknowns) has the whole list.
- **When the answer was given.** `created` is signed, but it is still the server's clock. The key puts the answer after that start of the server, no more.
- **That the answer is right.**
- **For a receipt from v0.8.6 or earlier, that the text you hold is the answer.**  It has the fingerprint of the tokens, not of the text, and the check says so.  `tie replay` with the whole answer compares the text.

A replay and a signature answer different questions. `tie replay` shows that the answer follows from the model and the request, and trusts nobody. The signature shows which server gave it. `tie replay` reads signed receipts and leaves the signature alone.

### The signature

It is the receipt's last member. Everything before it is the unsigned receipt, byte for byte, and the format stays `replay-receipt/0`: a reader that does not know `signature` can ignore it.

```json
{"spec":"replay-receipt/0", … ,"created":1797987043,
 "signature":{"alg":"ed25519","key":"MCowBQYDK2VwAyEA…","value":"…"}}
```

| Field | What it holds |
|---|---|
| `signature.alg` | `ed25519`, the only one |
| `signature.key` | the public key, base64 of its SubjectPublicKeyInfo (DER): the text between the `BEGIN PUBLIC KEY` lines of a PEM file. Its SHA-256 is the `receipt` event of the matching evidence, which is how to find it among several |
| `signature.value` | base64 of the 64-byte signature over the receipt without `signature`: the bytes from `{` to the end of `created`'s value, and `}` |

The signature is over bytes. Blanks added or taken out do no harm, since the check removes them; keys in another order or a number written another way do. Keep the answer as it came.

It can be checked without TIE's tools: `openssl pkeyutl -verify -pubin -rawin` for the signature, and the evidence as [ATTESTATION.md](ATTESTATION.md#the-evidence) describes it.

## What to keep

The receipt, the request body byte for byte as it was sent, and the model file. The release that made the receipt must still be available too: its image or the source at `engine.commit`. For a signed receipt, also the evidence of the server start that made it: once the server has stopped, nobody can ask for it again.

## Format

```json
{"spec":"replay-receipt/0",
 "model":{"name":"qwen3-4b","sha256":"…"},
 "engine":{"name":"tie","version":"1.2.3","commit":"…"},
 "arithmetic":"tie-exact/0.2",
 "mode":"exact",
 "input":{"sha256":"…"},
 "prompt":{"sha256":"…","tokens":27},
 "settings":{"temperature":0.7,"top_p":0.95,"seed":5241258477405124,"max_tokens":40,"thinking":false,"context":2048,"kv":"f32"},
 "output":{"sha256":"…","tokens":24,"finish_reason":"stop","text_sha256":"…"},
 "created":1797987043}
```

| Field | What it holds |
|---|---|
| `spec` | the version of this format |
| `model.name` | the name the server gives the model |
| `model.sha256` | SHA-256 of the model file. `model.ple_sha256`: of its second file (Qwen4's PLE table), only for models that have one. `model.mtp_sha256`: of the file with its [guessing layer](USAGE.md#the-models-own-guessing-layer), only where that is a file of its own. It changes no answer, so a replay without it has the same one |
| `model.mtp`, `model.ple` | only on a server that was given such a second file: what the engine that wrote this answer says of it. `used`: it loaded the file, whose hash stands beside this. `not used: ` and the reason: it started without, for instance because guessing is off, a GPU doesn't start the model together with the layer, or the layer couldn't be downloaded; then there is no hash. `model.ple_sha256` without `model.ple`: a GPU engine, which doesn't start without its table |
| `steering`, `steering_list` | only where a [steering file](STEERING.md) is loaded: the file, its strength and its layers, or `none` for an answer that wasn't steered; and, where requests choose, the digest of all the loaded files |
| `engine` | `tie`, the release and the source commit. A build that was not made by `tie build` says `unknown` for the version. `+own` after the version: the image has an engine or a server that its builder compiled ([docs](build-your-own.md#an-engine-that-you-changed)) |
| `arithmetic` | the version of exact mode's definition, `tie-exact/` and a number ([EXACT.md](EXACT.md#version)). `0.N`: before the final release, where any release can change it and an answer replays only on the same `0.N`; `N` is a count, so 0.10 comes after 0.9. `1`, `2`, ...: from the final release on, where a version is kept |
| `mode` | always `exact` |
| `input.sha256` | SHA-256 of the request body as received, before anything is parsed |
| `prompt` | fingerprint and count of the token ids the model read: the chat template's tokens and yours |
| `settings.temperature`, `top_p` | the 32-bit floats the engine used, in the fewest digits that give them back ([EXACT.md](EXACT.md#how-numbers-are-written)) |
| `settings.seed` | the seed used: yours, or the one the server picked when the request had none (1 to 2^53 - 1, so every JSON reader keeps it exactly) |
| `settings.max_tokens`, `thinking`, `context` | as used, defaults filled in (`thinking` is true for a model that thinks by default); `context` is the server's context length |
| `settings.kv` | the KV cache's number format (`--kv`): `f32` unless the server was started otherwise |
| `settings.reasoning_effort` | only for models whose template has one (gpt-oss, Qwen3.8 when it thinks, Qwen4, Muse Glimmer, Inkling 2) |
| `settings.prompt_date` | only for models whose template writes today's date into the prompt (gpt-oss, Muse Glimmer), `YYYY-MM-DD`. A request can set it with `"prompt_date"`, which is how `tie replay` gets the same prompt on another day |
| `output` | fingerprint and count of the token ids the model wrote, without the end-of-turn token, and why it stopped (`stop`, `length` or `tool_calls`) |
| `output.text_sha256` | SHA-256 of the answer's text ([which bytes](#the-text)).  Receipts from v0.8.6 and earlier don't have it |
| `output.stop_sha256` | only when a [stop text](../server/README.md#stop-texts) of the request ended the answer: SHA-256 of that text |
| `output.reasoning_sha256` | only for a request [with tools](TOOLS.md), when the answer has `reasoning_content`: its SHA-256, as for the text |
| `output.calls_sha256` | only when the answer has `tool_calls`: SHA-256 of each call's name and arguments in order, as UTF-8 with a zero byte after each of the two.  The calls' ids aren't in it: the server makes up new ones for every answer |
| `created` | the answer's `created`: Unix time in seconds |
| `signature` | only from a server that attests: [its signature](#the-signature) |

What else a request can hold (`response_format`, `tools`, `logit_bias`) is covered by `input.sha256` and used again from the request you kept.

**Encodings.** Every fingerprint is a SHA-256 in 64 lowercase hex digits. A token sequence is hashed as its ids in order, each as 4 bytes, little-endian, with nothing between, before or after. The receipt itself is JSON with no blanks and the keys in the order above, so the container and the bare-metal images write the same bytes for the same facts (the example is broken into lines for reading).

A receipt can be checked without TIE's tools: hash the request, hash the model file, run them, and hash the token ids.

### The text

`output.text_sha256` is over `choices[0].message.content`: the string after JSON decoding, as UTF-8, with nothing added.  How the JSON was written (`<` or `\u003c`) makes no difference.  The bytes aren't normalized, so an `é` in one code point and one in two give different fingerprints.

- **Streaming**: the `delta.content` strings of all chunks, joined in order.  It's the same text and the same fingerprint as without `stream`.
- **Thoughts**: without `tools` in the request, a `<think>` block that the model writes is in `content`, and so in the fingerprint.  Taking it out before you compare changes it.
- **Tools**: an answer to a request with tools has its calls and its thoughts in fields of their own, `tool_calls` and `reasoning_content`, and the receipt has a fingerprint for each.  `content` is `null` when there is no text beside the calls, and its fingerprint then is that of an empty text.
- **Stop texts**: the text ends in front of the stop text, and `output.stop_sha256` says which one it was.  `output.sha256` and `output.tokens` cover the model's tokens up to the one that completed it, so there are more of them than the text shows.  The stop texts are in the request, which the receipt covers, and `tie replay` ends at the same place.  Releases up to v0.9.1 refuse such a request.  The end-of-turn token isn't in the text.
- **Bytes that aren't UTF-8**: a token can hold half a letter, and a model can write bytes that never become one.  Each such byte is one U+FFFD (`EF BF BD`) in the answer, and a letter that the end of the answer cuts off is a single one.  The fingerprint is over what you get, U+FFFD included.
- **An empty answer** has the SHA-256 of nothing, `e3b0c442…7852b855`.

To check a streamed answer by hand, put its text in a file without a newline at the end and run `sha256sum`.  The server, the x86 image and the ARM image are held to one list of cases, [`tests/receipt/text.json`](../tests/receipt/text.json).

### Decisions

A receipt for `/v1/decide` has the same `spec`, the same signature, and is replayed and checked with the same commands.  It holds what decides the scores, and a fingerprint of everything the answer says about the questions:

```json
{"spec":"replay-receipt/0","model":{…},"engine":{…},"arithmetic":"tie-exact/0.2","mode":"exact",
 "route":"/v1/decide",
 "input":{"sha256":"…"},
 "prompt":{"tokens":111},
 "settings":{"context":2048,"kv":"f32"},
 "output":{"decisions":3,"decisions_sha256":"…"},
 "created":1797987043}
```

| Field | What it holds |
|---|---|
| `route` | `/v1/decide`.  A chat's receipt has no such field |
| `input.sha256` | SHA-256 of the request body as received: the input or the messages, the questions, the options and their order |
| `prompt.tokens` | how many tokens the model read.  There is no fingerprint of them |
| `settings` | `context`, `kv` and, where the template has a date, `prompt_date`, as for chat.  A request can set `prompt_date` here too.  Nothing is sampled and thinking is off, so there is nothing else |
| `output.decisions` | how many decisions the answer has |
| `output.decisions_sha256` | SHA-256 of the answer's `decisions`: the bytes from `[` to `]` as the server sent them, without blanks and without the `ms` of each decision |

So the receipt covers every choice, probability, log-probability, `option_mass` and token count, bit for bit, and not the times.  Keep the answer as it came: a number written another way, or keys in another order, give another fingerprint.

`tie` up to v0.9.1 doesn't know these receipts.  `tie replay` refuses them there, and `tie verify --receipt` checks the signature but not the decisions.

## The model's fingerprint

**Container.** (Of a model [in several files](MODELS.md#models-in-several-files) the fingerprint is one over all of them, and all of this holds for each.) The server notes the model file at start (device, inode, size and modification time) and hashes it at the first request for a receipt, so a server that is never asked pays nothing. That first request waits for the hash. If the file at that path is no longer the one noted at start, now or at any later receipt, the answer is an error (500, `receipt_failed`): restart the server. A file rewritten in place with its size and time put back is not noticed.

How long the hash takes depends on whether the CPU has SHA instructions. Measured with Go's `crypto/sha256`, one thread, on data in memory; reading the file from a slower disk or a Docker Desktop bind mount comes on top and can dominate:

| CPU | rate | a 2.5 GB model (Qwen3-4B Q4_K_M) |
|---|---:|---:|
| Apple M5 Max, Linux container (SHA2 instructions; machine under other load) | 1.0 to 1.2 GB/s | 2 to 3 s |
| Intel Xeon 2.80 GHz with AVX-512 VNNI, no SHA extensions | 0.28 GB/s | 9 s |

The times for the model are computed from the rate.

**Bare metal.** The image does not hash the model, so a receipt costs nothing at boot. `scripts/dist/raw-image.sh` (for a GPU, `scripts/gpu/image.sh`) hashes it when it builds the disk and writes the result into `LLM.CFG`, tied to the [model check](BAREMETAL.md#the-model-check) the image makes at every boot:

| `LLM.CFG` | |
|---|---|
| `model_sha256=` | the model file's SHA-256 |
| `model_crc=` | the CRC of the check file `MODEL.CRC` made with it: the u32 at offset 28, 8 hex digits. For a model stored in [parts](BAREMETAL.md#models-of-4-gib-and-more) both are the whole file's |
| `engine_version=`, `engine_commit=` | the release and the commit |

The image gives receipts only when the model passed the check at this boot and `MODEL.CRC` is the file `model_crc=` names. A CRC finds damage, not a deliberate change: someone who can edit the disk can make the image name another model. A replay shows it, since the answer then does not follow from the file the receipt names.

The released ARM64 bare-metal images start in fast mode, so they refuse receipts until `engine_args=--fast` in `LLM.CFG` is changed to `engine_args=--exact`.  The GPU images start in fast mode too: start them with `TIE_EXACT=1` in the user data.  Those of v0.8.4 and earlier give no receipts.

**NVIDIA GPUs.** Exact mode gives the CPU engines' bytes there, so a GPU receipt is the CPU's: the same model file, request and settings give the same receipt, except `created`, and `settings.context` when the two servers' contexts differ.  Nothing in it says that a GPU made it.  It replays on a CPU server, and a CPU server's receipt replays on a GPU.  It works for the models that have exact mode on the GPU ([the list](EXACT.md#reference-answers)); the others do not start in exact mode.

**Apple GPUs.** The same holds for `tie-serve` with `TIE_EXACT=1` on a Mac, for the models that [run there](METAL.md): its receipts are the CPU's, and they replay both ways.  Up to v0.8.6 the Mac's engine gives none, and the answer is a 400.

## Limits

- Exact mode only, on the CPU engines, the NVIDIA GPU engine, the AMD Radeon PRO V710 and Apple GPUs.
- The server cannot tell a build that is outside exact mode's definition ([EXACT.md](EXACT.md)): the x86 `AVX1=1` and `FAST_Q8=0` builds. Their receipts do not replay on other builds.
- `/v1/embeddings`, `/v1/rerank` and `/v1/systemone` have none.
- On Apple's GPU, up to v0.9.2, `logprobs`, `logit_bias`, `response_format` and `tools` are refused, and a CPU receipt of a request that has one of the last three does not replay there.  Later engines take them, and such receipts replay both ways, as they do on an NVIDIA GPU.
- Only a server that attests signs.  Of the releases, that is the CPU container.  The containers for NVIDIA GPUs and for the V710 and the Mac download don't attest, so their receipts are unsigned.  So are the no-OS images'; on a confidential VM the hardware [vouches for one](#receipts-of-the-no-os-image) when asked.  On Google's g4-standard-48 the CPU container [attests](ATTESTATION.md#google-cloud-with-an-nvidia-gpu) and signs, but computes on the CPU.  Our image for that machine's GPU signs too, and is [not released](GPU-CC.md#the-server-on-this-engine).

## Tests

| Target | What it checks |
|---|---|
| `make test-server` (`receipt_test.go`) | the receipt's exact bytes, streamed and not; off by default; refused in fast mode, by an engine that cannot give the prompt's tokens and after the model file changed; gpt-oss's date; the arithmetic version against the golden suite |
| `make test-attest` | signed receipts against the TPM simulator, go-sev-guest's test signer and the recorded evidence, through the server's API and `tie verify --receipt`: a good one, streamed and not; a changed one, field by field; one from another start; one whose model, PLE table, engine version or request is another; an unsigned one; evidence with the key written in; an expired certificate; receipts and evidence recorded on confidential VMs on AWS, Azure and Google Cloud (SEV-SNP, and Intel TDX on the last two) and on AWS Graviton, each over two starts of the server ([what was run where](ATTESTATION.md#tested)) |
| `make test-server` (`decide_receipt_test.go`), `make test-attest` (`decisions_test.go`, `replay_test.go`) | the same for `/v1/decide`: the receipt's exact bytes and its refusals; an answer that was changed, or that programs could read in two ways |
| `make test-attest` (`replay_test.go`, `replay_script_test.go`) | `tie replay` against stand-ins for the server: the exit status and the words for each field, setting and refusal, and the receipt saved |
| `make test-receipt-text-x86`, `test-receipt-text-a64` | the text and its fingerprint in the bare-metal images, whole and in pieces, on the cases of `tests/receipt/text.json`; `make test-server` runs the same cases through the server |
| `make test-receipt-x86`, `test-receipt-a64` | the server with a real engine on a small model: prompt and output fingerprints against the token ids the engine's own CLI prints; `tie replay` matching, and naming each changed field and a changed text |
| `make test-sha256-x86`, `test-sha256-a64` | the bare-metal SHA-256: the official vectors, and Python's `hashlib` on 361 random messages, with the CPU's SHA instructions and without |
| `make test-answer-x86`, `test-answer-a64` | the images' answers and receipts, chat's and `/v1/decide`'s, against the server's on thousands of requests |
| `make test-baremetal-receipt-x86`, `test-baremetal-receipt-a64` | the images under QEMU: the same receipts as the container's server byte for byte except `created`, for chat and `/v1/decide`, replays in both directions, the refusals |
| `make test-gpu-receipt` | the NVIDIA forms without a GPU (root, one 1 GiB hugepage): the container's receipts byte for byte the CPU container's except the output, replays, the refusals; the bare-metal GPU image under QEMU against the container, its model in one file and in parts |
| `scripts/metal/test_receipt.sh` | the Mac's engine and the CPU engine, each on its own system, each with the other's answers: the same receipts byte for byte, for Qwen3, Qwen3.5, its mixture of experts and Qwen4 with its second file; replays in both directions, on a server and with `--engine`; the refusals.  `make test-metal-receipt-null` does the Mac's part without a GPU, as CI does: everything but the output's fingerprint |
| `gpu/metal/tests/frames_test.py` | how the Mac's engine reports the prompt's tokens: in order, complete, before anything else, and none for a request it refuses; broken frames at random |
| `gpu/vfio/receipt_test.py --same` | on a GPU: the container's receipts byte for byte the CPU container's, replays in both directions |
