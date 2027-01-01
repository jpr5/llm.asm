# Bare-metal UEFI image (ARM64)

`aarch64/baremetal/` builds `BOOTAA64.EFI`: a UEFI application of about
100 KB that boots an ARM64 machine straight into the inference server. There
is no operating system under it: no Linux, no libc, A64 assembly only (GNU as
or clang). It serves the same chat-completions API as `server/`, with the
same engine as the Linux binary and the same output.

It runs on AWS Graviton (c7g: 4 and 64 vCPU; m7g; c6g.large and c8g.large), on Azure ARM64 VMs (Hyper-V;
Cobalt 200 and Ampere: [Azure](#azure)), on Google Cloud C4A instances ([Google Cloud](#google-cloud)) and under
QEMU. Every release boots its Qwen3-4B image on m7g.large, Standard_D2ps_v7 and
c4a-standard-2 and waits for an answer before it is published. What was checked where: [Verified on hardware](#verified-on-hardware),
[Verified under QEMU](#verified-under-qemu),
[Not tested and limits](#not-tested-and-limits).
The x86-64 counterpart, `x86/baremetal/` (`BOOTX64.EFI`), runs on AWS,
Azure and Google Cloud: [BAREMETAL-X86.md](BAREMETAL-X86.md).

    platform/   model-agnostic: UEFI entry and file reading, page tables,
                memory, serial console, ACPI, cores (PSCI) and a parallel-for
                pool, clock, network card interface and drivers (ENA, gVNIC,
                virtio-net, Hyper-V netvsc on VMBus), ARP/IPv4/ICMP/DHCP,
                TCP, HTTP server, chat-completions API, instance metadata
                client (the token at boot), console prompt loop
    engine/     what answers a request; one engine is linked in
                  asmllm.s + linux_abi.s   the engine of aarch64/*.s
                  echo.s                   no model; platform test

## Build and boot under QEMU

Needs `binutils-aarch64-linux-gnu`, `qemu-system-arm`, `qemu-efi-aarch64`,
`mtools`, `dosfstools`, `gdisk` (on an aarch64 host: the native binutils).

    make baremetal-a64                                # build/a64/bm/asmllm-dual/BOOTAA64.EFI (engine_args=--exact|--fast|--fast-prompt)
    make baremetal-a64 BM_ENGINE=echo                 # build/a64/bm/echo/BOOTAA64.EFI
    make baremetal-image-a64 MODEL=x.asmbin [BM_CFG=file]   # .../disk.img
    make baremetal-run-a64 MODEL=x.asmbin [BM_SMP=4 BM_RAM=2G BM_PORT=8080]

`baremetal-run-a64` starts `qemu-system-aarch64 -M virt -cpu max` with the
image on an NVMe disk and a virtio-net card (user networking, host port
`BM_PORT` forwarded to the guest's 8080); the serial console is on stdio.
The API is then on `127.0.0.1:BM_PORT`, path `/v1/chat/completions`.
### Without a network

If you build your own image, you can leave the network out of it:

    make baremetal-min-a64                                        # build/a64/bm/min-asmllm-dual/BOOTAA64.EFI
    make baremetal-image-a64 BM_NET=no MODEL=x.asmbin             # .../disk.img
    make baremetal-run-a64 BM_NET=no MODEL=x.asmbin               # no network card, the prompt on stdio
    make test-baremetal-min-a64

It answers one person at the serial console, one prompt at a time; each prompt starts a new conversation.
The drivers of the network cards, TCP/IP, the server and its API, HTTPS, the clouds' metadata, JSON answers,
receipts and attestation aren't linked in, so the image has no server and proves nothing about itself. The
model check, the watchdog and the stop signal stay (on Hyper-V that signal comes over VMBus, which stays
for it). `mode=server` goes to the console, and what `LLM.CFG` says about the network, the token or
receipts does nothing. There is no release of it, and it has run under QEMU only
(the answers of the ordinary image in exact mode, and a network card beside it that no driver starts).

### What the build makes

Platform objects are assembled once; `BM_ENGINE` picks the engine at link
time. The same disk on a USB stick, written with the writer's guards:
`./buildusb-writeusb.sh MODEL --target arm64` ([USB.md](USB.md)).

The disk image is GPT with one FAT32 EFI system partition:

    \EFI\BOOT\BOOTAA64.EFI
    \LLM.CFG
    \MODEL.BIN            the model (any name; see model_path=)
    \MODEL.CRC            its check file: the image refuses a damaged model (see The model check)
    \MODEL.BIN.2, .3 ..   the rest of a model of 4 GiB or more (see Models of 4 GiB and more)

Models: any file the ARM64 engine reads: `.asmbin`, or a GGUF file of any family in
[MODELS.md](MODELS.md), in one file. Qwen4 and DeepSeek V4.1 have a table of n-gram rows, often in
a file of its own: join the model's files first (`llama-gguf-split --merge` of llama.cpp). The image
keeps the table in memory, as it reads no disk once it runs. So the machine needs memory for the whole
file, 515 GB for DeepSeek V4.1 Flash, which hasn't been tried. The image writes the
prompt itself, from the file's chat template ([Chat templates](#chat-templates)). Files that
ran: Qwen3 and Qwen3.5 with Q8_0 or Q4_K_M weights ([MODELS.md](MODELS.md#gguf); on the image under QEMU
with generated files and the stock Qwen3-4B and Qwen3.5-4B Q4_K_M files, on EC2 with
the stock Qwen3-0.6B Q8_0 and a Qwen3-1.7B Q4_K_M file, [Models on the image](#models-on-the-image)).
Qwen3 with Q8_0, Q4_0 and Q4_K weights and Qwen3.5 (`.asmbin` v3 and GGUF) run in the same
image. The memory each
released image needs, and the instance types it boots on:
[DISTRIBUTION.md](DISTRIBUTION.md#instance-sizes).

Boot sequence: UEFI loads the image; it reads `LLM.CFG`; the engine's load
step reads the model through the firmware's file protocol (no disk driver of
the image's own) straight into the memory layout its kernels use; the image
leaves boot services, builds its own identity map, finds the console (ACPI SPCR), the
cores (MADT, PSCI) and the network card, starts the engine, on a cloud reads
the bearer token from the instance's user data
([Token from the instance metadata](#token-from-the-instance-metadata)), then
serves HTTP.
With no usable network card, or one that does not start, it says why on the
console and ends as `onexit` says ([Without a network](#without-a-network)).
When the engine starts, the console shows its
[cpu line](USAGE.md#the-cpu-line): the chip, its features and the kernels the
model was laid out for, with why (chosen before the load, the same way as on
Linux).

Before leaving boot services it prints, through the firmware's console, what
the ACPI tables say (SPCR UART type and address, MCFG, IORT), so that output
exists even if the platform's own console does not come up.

### An image for one model, without the other models' code

The boot file of `make baremetal-a64-tls` runs every model that the engine knows. An image has one model file on its disk, so
`scripts/dist/raw-image.sh` can leave out what that file never needs: with `ROW_PARTS=yes`, `scripts/image_parts.py` reads the
file's header (its family, its tensor types, its tokenizer) and builds the boot file without the rest. The release builds its images
like this. There is nothing to choose.
The drivers of all clouds stay in, so there is still one image for AWS, Azure and Google Cloud. `tie build` makes the general one.

- **What can be left out** is in `scripts/image_parts.tsv`, by part, with the reason why a model needs it. The x86-64 images have a list
  of their own, `scripts/image_parts_x86.tsv`, and the same files beside it (`RAW_ARCH=amd64`). The images for confidential VMs
  (`--attest`) are always whole.
- **Only a file that has run in such an image gets one.** Those files are in `scripts/image_parts_ran.tsv`, by their SHA-256. For
  every other file the build says so and makes the general boot file.
- **If the list were ever wrong,** the image would stop with a line that says so: a call to a part that isn't there ends in
  `tie_absent` (`platform/kernel.s`).
- **The tests:** `make test-image-parts` holds the catalogue's headers against the lists. `make test-image-parts-a64` (on an ARM64
  machine) and `make test-image-parts-x86` (on an x86-64 one with AVX-512 VNNI) compare an engine without each set of parts with
  the whole one, on small models of every family, and show that the parts are really gone from the image.

#### A new part

Code that only some models need (a family, a tensor type, a tokenizer) belongs into the lists, or every image carries it. The build
sees to that: `image_parts.py` stops at a Qwen3 image, the smallest one, when it has a function of the engine or a file of the
platform that no list names, and says which. `make test-image-lists` does the same in CI, without building HTTPS.

1. **Give it a file of its own with a few entry points,** and go to them only after a question to the model file's header, or through
   a table that is looked up by it. A test inside a loop that every model runs can't be left out.
2. **Name the entry points** in `scripts/image_parts.tsv` (ARM64) and `scripts/image_parts_x86.tsv`: the part, when a model needs it
   (families, or `tensor type` and the types), and the functions that everything else of the part is reached through. What only they
   call goes with them and needs no line. For a piece inside a larger function write `FILE:.Llabel`. A family that uses another
   one's code gets a line in `unneeded()` of `scripts/image_parts.py`, and a new family its name in `FAMILIES` there.
3. **If every model needs it,** it goes into `scripts/image_parts_all.tsv` and `scripts/image_parts_x86_all.tsv`:
   `RECORD=yes TRY=yes python3 scripts/image_parts.py build MODEL any DIR` adds what is missing there, with a Qwen3 file in Q8_0
   and one in Q4_K_M. Read each new line: this is the place where somebody has to say that all images grow.
4. **Add a small model of the family** to the generators in `aarch64/tests/`, and run `make test-image-parts-a64` and
   `make test-image-parts-x86`. They compare the engine with and without each set of parts. `image_parts_test.py run DIR --record`
   writes down the sets that passed (`_sets.tsv`), `image_parts_test.py calls DIR --record` the places that go to a part (`_calls.tsv`).
   A place that isn't written down fails the test. Look whether it asks the header first.
5. **Run the row's real file** in the whole image and in the one without the parts, with the same questions. If the answers are the
   same, its SHA-256 goes into `_ran.tsv`. Until then its image is the general one.

## Without a network

The released images only answer over the network. Without one the console says why, then `[exit 4]`, and
the machine ends as [`onexit`](#llmcfg) says: by itself it powers off.

- **No card that the image can drive,** or one that doesn't start: at once. Waiting doesn't change that.
- **A card that nobody gives an address:** the image goes on asking for five minutes (`NET_WAIT_S`), since the address may only
  be late: a switch port that is still starting, or a DHCP server that starts together with the machine.
  Then it ends. A cloud machine that is switched off shows as stopped, with the reason in its log, a group
  replaces it, and it costs less than one that runs and answers nobody.
- `onexit=reboot` tries again from the start, card included, for as long as it takes. That's for a machine that nobody
  else starts again.

### The prompt at the serial console

An image that you build for yourself can also answer at the serial console: `make baremetal-a64`,
`make baremetal-x86`, both without a network too (`BM_NET=no`), `scripts/gpu/bm.sh` and the USB sticks of `buildusb-writeusb.sh` have a prompt there,
for `mode=console` and `prompt=` in `LLM.CFG`, and when there is no network. The images with HTTPS, as releases
have them (`make baremetal-a64-tls` and the like), and those for confidential VMs don't have that code
(`BM_PROMPT` in the Makefile), and refuse `mode=console`: `[exit 2]`. They read nothing from the serial console: whatever is typed
there does nothing.

## LLM.CFG

`key=value` lines, `#` comments, 4,095 bytes at most. All keys are optional.  A key is a setting's name in small letters, without `TIE_`: `TIE_CTX_LEN` is `ctx_len`.  With a key that it doesn't know, a misspelled `api_key` for example, the image doesn't start: the console names the key, never its value.  Without the file the image starts
with the defaults; with a longer one, or one that cannot be read, it does not start, and says so.

A number is digits alone, at most 18 of them.  `ctx_len`, `threads`, `slots` and `default_max_tokens` also take `auto`, which is the
default.  With anything else in one of these four, or in `queue_size`, `port` or `stop_ms`, the image doesn't start: `ctx_len=8k` isn't 8, and 65616 isn't a port.  The console names the line:

    error: this line of LLM.CFG is unclear: "ctx_len=8k": digits alone, or auto

| key | default | |
|---|---|---|
| `mode` | `server` | `server`, or `console` in an image that has [the prompt](#the-prompt-at-the-serial-console) |
| `model_path` | `MODEL.BIN` | payload file in the volume root |
| `threads` | engine's choice | the engine uses every core, at most 64 |
| `ctx_len` | as the memory allows | context length in tokens; `0`, `auto` or no line: as long as the memory allows for each of the `slots`, up to the model's own, and 2,048 at least ([Requests at once](#requests-at-once)).  A GPU image takes as many as fit into the card's free memory ([GPU-OPS.md](GPU-OPS.md#the-context-by-itself)).  The images that we build have no such line |
| `port` | 8080 | the port it listens on, 1 to 65535.  The images with HTTPS come with `port=8443` |
| `api_key` | none | require `Authorization: Bearer <token>` on `/v1/*`. `api_key=` with nothing after it refuses every `/v1/` request (the console says so): a secret that failed to arrive does not open the API. On a cloud, `TIE_API_KEY` in the instance's user data wins over it, and without either every `/v1/` request is refused ([Token from the instance metadata](#token-from-the-instance-metadata)) |
| `model_name` | engine's id | model id reported by the API |
| `default_max_tokens` | 4096 (console: 128) | completion length when the request has none; the end of the context cuts it too |
| `slots` | 4 | chat requests the engine runs at once, 1 to 16 ([Requests at once](#requests-at-once)); a model without batched decode runs one |
| `queue_size` | 24 | chat requests that may wait for a slot; one more is answered 503.  With 4 running that leaves 4 of the 32 connections, so health checks still get in |
| `prompt_cache` | `client` | for whom the start of a prompt is kept: `client` (requests from one address that name the same user), `token` (everybody with the token; without a token as `client`, but for the user), `key` (as `client`, and only requests with a `prompt_cache_key`) or `off`; anything else stops the start ([Kept prompts](#kept-prompts)); `TIE_PROMPT_CACHE` in the user data can only make it stricter |
| `prompt` | | console mode: answer this prompt once, then exit |
| `engine_args` | | passed to the engine untouched (asmllm: extra CLI words, e.g. `--kernel il16sdot`, or `--no-pretok`: the image cuts prompt text with the reference tokenizer's pre-tokenizer by default, as the Linux binaries do, [MODELS.md](MODELS.md#tokenizer)) |
| `ip`, `gw` | DHCP | static `a.b.c.d/len` and gateway |
| `onexit` | `poweroff` | `poweroff`, `reboot` or `halt` when the engine exits or faults, or [without a network](#without-a-network). On Google Cloud (OEM id in the FADT) a power-off after a failed start or a fault waits 60 s first: Compute Engine gives no serial output of a machine that has stopped |
| `power` | from the ACPI tables | stop signal source: `off`, `ged:ADDR` or `pl061:ADDR,PIN[,SLEEPPIN]` (see [Stop and reboot requests](#stop-and-reboot-requests)); not an address where the firmware has memory |
| `sleep_button` | `off` | what the sleep button does: `off` (power off), `reboot` or `ignore` |
| `stop_ms` | 2000 | how long a request in flight may keep running after a stop request, 1000000000 at most |
| `watchdog` | 120 | seconds without a step of the engine after which the machine restarts, 1 to 86400; `0`: never ([Watchdog](#watchdog)); `TIE_WATCHDOG` in the user data wins over it |
| `attest_open` | off | `1`: an image that gives evidence gives it without the token ([ATTESTATION.md](ATTESTATION.md#evidence-without-a-token)), unless `api_key=` is in this file; `TIE_ATTEST_OPEN` in the user data wins over it |
| `trace` | 0 | 1: list the PCI devices and print every step of network bring-up (registers, admin commands in full, DHCP messages; on Hyper-V every VMBus message and offered channel) |
| `uart` | from the SPCR | console override: `pl011:ADDR`, `8250:ADDR` (byte registers), `8250w:ADDR` (32-bit registers), `pciserial:IOBASE` (16550 PCI card; QEMU test). An address where the firmware has memory is not used, and the console says so |
| `gvnic` | the driver's choice | gVNIC queue format: `gqi-qpl`, `gqi-rda`, `dqo-qpl` or `dqo-rda`, whether or not the device offers it (see [Google Cloud](#google-cloud)) |
| `metadata` | `auto` | where the token at boot comes from: `auto` (the cloud of the network card: ENA AWS, netvsc Azure, gVNIC Google Cloud; virtio-net none), `aws`, `azure`, `gcp`, or `off` (`api_key=` alone, as on QEMU) |
| `metadata_addr` | `169.254.169.254:80` | `A.B.C.D[:PORT]` of the metadata service; for tests |
| `allow_unprotected_memory` | off | `1`: serve even when memory protection could not be set up, with a warning ([Memory protection](#memory-protection)); `TIE_ALLOW_UNPROTECTED_MEMORY` in the user data wins over it |
| `tcp_peer_conns` | 16 | the TCP per-peer cap: connections (handshakes included) one client address may hold of the 32, 1 to 32; anything else keeps 16 with a console note ([Settings from the user data](#settings-from-the-user-data)); `TIE_TCP_PEER_CONNS` in the user data wins over it.  With a context of more than 65,536 tokens it's also the client's share of the eight buffers for requests over about 1 MB: 4 with 16, 8 with 32 |
| `allow_unprotected_tcp` | off | `1`: no TCP per-peer cap, with a warning; `TIE_ALLOW_UNPROTECTED_TCP` in the user data wins over it |
| `model_sha256`, `model_crc`, `engine_version`, `engine_commit` | none | what a [replay receipt](RECEIPTS.md#the-models-fingerprint) says of the image; `scripts/dist/raw-image.sh` and `scripts/gpu/image.sh` write them |
| `steering` | none | `1`: steering is on, and `steer` names the file; one without the other stops the image.  `0`: the file steers nothing ([Steering](#steering)) |
| `steer`, `steer_sha256` | none | a file beside the model that steers it, and its SHA-256 |
| `verify` | on | `0`: no [model check](#the-model-check); the model loads without being compared with its check file |

HTTP routes: `GET /healthz`, `GET /readyz` (`ready`, or `ready; no memory protection: WHAT`
when the image serves without memory protection; 503 once [the engine is lost](#watchdog)), `GET /v1/models`,
`POST /v1/chat/completions` (JSON or `"stream": true` server-sent events;
same request fields and answers as `server/`, structured output with
`response_format` and [`tools`](#tools) included: [STRUCTURED.md](STRUCTURED.md)), `POST /v1/embeddings`
and `POST /v1/rerank`, `POST /v1/decide` (both below), `GET /v1/attestation` (on an AWS instance with a
TPM: [ATTESTATION.md](ATTESTATION.md#on-awss-cpu-instances)), `GET /v1/internal/boot`,
and the [power routes](#stop-and-reboot-requests). Nothing else listens;
ICMP echo is answered. Up to `slots=` chat requests run at once and every
route is answered while they do ([Requests at once](#requests-at-once)).

### Chat templates

The engine recognises the file's template when it loads it, by its text or by the line that
`tie build` puts before it ([build-your-own.md](build-your-own.md#chat-templates)), and says which one it is in its
READY frame: a kind and the ids of the template's special tokens. The image has a program for
every kind, one table for ARM64 and x86-64 (`shared/chat_rules.inc`, run by `aarch64/chat.inc`
and `shared/chat.inc`): Qwen3, Qwen3.5, Qwen2.5, Llama 3.x, DeepSeek-R1, ChatML, Mistral,
SmolLM2, Granite 3 and 4, Phi-4, Phi-4-mini, Gemma 4, Muse Glimmer, gpt-oss, Inkling 2, Nemotron 3. System messages, several
turns, the think block and what is left out of a reply (gpt-oss's channel names, Muse Glimmer's recipients, Inkling 2's thoughts) are the Go
server's, byte for byte: `make test-chat-a64` and `test-chat-x86` compare the two on random
conversations, `make test-baremetal-chat-a64` and `-x86` boot a small file of each family.
A reply ends at the tokens the engine has for the family.

An engine that names a kind the image has no program for is refused chat, never answered from
another template: the console says so at start, and `POST /v1/chat/completions` gives a 400 with
the same reason. `tie check --raw` and `tie build --raw` name the template they found
and refuse such a file. `/v1/rerank` is for files with Qwen3's template and refused for others,
here and in `server/`.

gpt-oss's system message holds the date: the image takes it from its clock, and its replay
receipts carry it as `prompt_date`, as `server/`'s do.

### Tools

The image takes [`tools`](TOOLS.md) as `server/` does and gives its answers, byte for byte in exact mode.
How each model is told about functions, and how it may write a call, stands in one file for the server and
the images of both architectures: `server/internal/rules/tools.rules`. The server compiles it when it starts.
The images have the same instructions assembled in (`shared/tool_rules.inc`, written by
`go test ./internal/rules -write` in `server/`), and `platform/rulevm.asm` and `rulevm.s` run them. An image for
one model has the instructions of its own family alone.

Nothing of a request is an instruction or an address there. A request's functions, calls and results become a list
of values, and what they can cost has an end: the values, the text made of them, how deep they go, the steps, and
the size of what the engine gets. Past an end the request gets a 400, and nothing is left of it.
`platform/tools.asm` and `tools.s` write the calls into the answer, whole or streamed, and into the receipt.

Llama 3.1's words around the functions come [out of the model's file](TOOLS.md#llama-31-to-33-one-call-and-nothing-else),
which the image checks as it loads the model.

### Embeddings and reranking

`POST /v1/embeddings` and `POST /v1/rerank` take the requests of `server/`
and give its answers, byte for byte: the same checks in the same order and
the same error bodies, the inputs packed into engine frames (POINT,
SCORE) the way `server/` packs them, so `usage` adds up the same, and the
numbers printed as Go prints them (`platform/fmt.s`,
`x86/baremetal/platform/fmt.asm`: strconv's shortest digits for the
float32 embedding values, encoding/json's float64 for `relevance_score`,
and `server/`'s exactExp for the score). The route a model is for is the
model's business, as in `server/` ([server/README.md](../server/README.md#embeddings-and-reranking-v1embeddings-v1rerank)):
an image of Qwen3-Embedding-0.6B answers `/v1/embeddings`, one of
Qwen3-Reranker-0.6B `/v1/rerank`. An embeddings answer is built in the
request's 4 MiB answer buffer: one that does not fit gets 413
`answer_too_large` (`server/` has no such limit; 2048 inputs of 1024
dimensions fit). Without the engine's "SCORE and POINT in a slot" feature
a request of either kind runs while no other request does. The echo engine
has neither route (404).

Checked by `make test-baremetal-server-a64` / `-x86` against the Go server
on the same model (44 requests and errors, and on ARM, or on x86 with
`BMX_VEC_SPLIT=--vec-split`, 600 inputs and 300 documents that take two
frames), and the number formatting by `make test-fmt-a64` / `-x86`.

### Decisions

`POST /v1/decide` takes the requests of `server/`
([server/README.md](../server/README.md#decisions-v1decide)) and gives its answers:
the same prompt, choice, probabilities, `option_mass` and refusals, byte for byte in
exact mode, but for the id and the times. It runs in a slot beside chat requests, as in
`server/`. An answer that could be longer than the 4 MiB answer buffer is refused with 413
`answer_too_large` before the engine starts; that takes hundreds of long options, or
ids, full of characters that JSON writes as six. It takes `receipt` and
`prompt_date` too ([RECEIPTS.md](RECEIPTS.md#decisions)). An image with an NVIDIA GPU answers it too; there the
model runs one request at a time, and it has been tested without a card. The echo engine doesn't have the route (404).
`make DECIDE=0` builds the image without it.

Checked by `make test-answer-a64` / `-x86` (thousands of requests, and the engine's frame
for each, against the Go server), `make test-baremetal-server-a64` / `-x86` on a model, and hostile
requests by `make test-vec-attack-a64` / `-x86`.

### Steering

The images for CPUs steer the model as `server/` does ([STEERING.md](STEERING.md)): the same settings, the same field in a
request, the same answers, receipts and refusals.  `tie build` with `--raw` or `--gpu` and `--steer` or `--steer-dir` puts it all on the disk.
For an image that you put together yourself:

```bash
tie steer no-french.gguf --model MODEL.gguf --image STEER.BIN                            # one file for every request
tie steer steer/ --model MODEL.gguf --image STEER.BIN [--default NAME] [--max STRENGTH]  # a folder: requests choose
```

`STEER.BIN` goes beside the model.  The three lines that the command prints go into `LLM.CFG`:

    steering=1
    steer=STEER.BIN
    steer_sha256=...

It has at most 64 MiB, and it is read from the boot volume alone.  Everything is in it, the default and the limit too, so the
one hash covers them.  The image stops with a line on the console, and serves nothing, if `steer=` or `steer_sha256=` stands
there without `steering=`, or `steering=1` without a file, or if the file isn't there, isn't the
one that `steer_sha256=` names, isn't whole, or doesn't fit the model.  The images for NVIDIA GPUs take the same three lines, with
the models and GPUs that [the containers](STEERING.md#on-a-gpu) steer.  Each has run on a GPU at AWS, with Qwen3-1.7B
(Q8_0): on a g6.xlarge (L4), a g5.xlarge (A10G) and a g7.2xlarge (RTX PRO 4500).  In exact mode the 24 answers of a mix of files and
strengths were the CPU server's, and `tie verify` passed with the files named and failed without.  The image for a GPU in confidential mode and the one [without a network](#without-a-network) don't steer,
and stop at the line too.  The user data can't set, change or end the
steering.  An image from `tie build` without `--steering` has no code for it, and stops where `LLM.CFG` asks for it.

Where the image gives [evidence](ATTESTATION.md), what steers it is measured after the model and the GPU's firmware, as the event `steer`, and
`tie verify` fails until you [name the files](STEERING.md#what-is-proven).

Checked by `make test-steer-image-a64` / `-x86` (the image under QEMU against the Go server, and what mustn't start),
`make test-answer-a64` / `-x86`, and the evidence by `make test-baremetal-nitro-a64` / `-x86`.

### Requests at once

The engine runs up to `slots=` chat requests side by side in its slots
(`--slots N`, [DESIGN.md](../aarch64/DESIGN.md), "Slots"): every request
reading its prompt reads a chunk of it, then every request generating
advances one token in one batched step, each weight matrix read once for
all of them. Each request gets the bytes it would get alone, streamed or
not, chunk for chunk; the console says how many slots the engine has:

    http: slots 4, queue 24

A model without batched decode (Qwen3.5, 4-bit weights, an ARM CPU without
i8mm) has one slot: its requests run one after the other. A Qwen3.5 model
reads its prompts one token at a time on the image (`[asm-llm] prompt chunks:
no memory for their buffers` on the console, with 4 GiB and with 8 GiB alike):
the arenas of the extra sequences a prompt chunk reads are committed memory
here (address space until touched on Linux), and the engine's allocation of
them fails for this model. The answer is the same; the prompt takes longer. On ARM the load
step lays the weights out for the `il8mmla` kernel when there is more than
one slot and the CPU has i8mm, as the Linux engine does for `--slots`
(`--kernel` among the `engine_args=` words wins).

One loop on the boot core does everything else between two engine steps
(`platform/http.s`, `api.s`): it takes in what the network card has, answers
every request that has arrived and is not a chat request (`/healthz`,
`/readyz`, `/v1/models`, the internal routes, errors), checks chat requests
and queues them, starts the oldest waiting one when a slot is free, and moves
answers to TCP as far as each client takes them. The engine's main thread
runs as a coroutine on that core and gives way at every step; its other
threads keep the other cores. So a health check waits at most one engine
step (one token of the running requests, or one prompt chunk of up to 128
tokens, 32 while another request is running), never a whole generation, and
never a client.

- A chat request that arrives while every slot is busy waits in its
  connection, oldest first; with `queue_size=` requests waiting already it is
  answered at once with 503, `queue_full` (type `server_error`, message
  "too many requests waiting; retry later", `Retry-After: 1`), as by
  `server/`. Up to 32 connections in all (requests, waiting ones, health
  checks), at most 16 of them from one address (the TCP per-peer cap,
  [Settings from the user data](#settings-from-the-user-data)).
- Each running request writes its answer into a buffer of its own, 4 MiB, or 64 bytes for each token of a context longer than 65,536
  (the largest answer the image writes; text: 512 kB), from which it goes
  to TCP as the client takes it. A client that leaves its send buffer full
  for 10 s in all is reset, its request cancelled if still running. While
  there is an answer buffer for others, what it takes meanwhile gives it time
  back, a second for 16 KiB, so a slow line gets a long answer too. A client
  that lets its answer buffer fill is reset. Of a step of the engine, in which
  nobody looks at the network, 0.1 s counts at the most, here and in the
  other time limits. Twice as many answer buffers as
  slots, so that clients still reading finished answers do not keep a free
  slot idle.
- A [stop text](../server/README.md#stop-texts) ends the answer as in the
  containers, and the slot is free at the next step.
- [Log-probabilities](../server/README.md#log-probabilities-and-logit-bias)
  wait in the same buffer until their text goes out.  With 20 alternatives a
  token takes 1.5 to 2.5 kB of it, so an answer of a few thousand tokens that
  isn't streamed may not fit: it ends with a 400, `answer_too_large`.  A stream
  sends them as it goes.
- A client that closes its connection while its request waits or runs is
  dropped (`http: 499` on the console); a running request is cancelled and
  its slot is free at the next step.
- A stop request: waiting requests are reset, running ones go on for
  `stop_ms` and are then cut short with what they have, as before
  ([Stop and reboot requests](#stop-and-reboot-requests)).

Without `ctx_len=` the context is what the largest free piece of memory holds once every slot has a cache
of its own: three quarters of it less 256 MiB, by [the rule](USAGE.md#context-length) that the containers go by.
Where that is less than 2,048 tokens it's 2,048, with fewer slots if they don't fit. The memory is taken at the start.
Only the KV cache isn't cleared then, so a long context doesn't make the start longer: a place in it is written before it is read.

Memory: per slot the engine holds a KV cache of the whole context (context
x layers x KV width x 8 bytes in exact mode: 448 MiB for Qwen3-0.6B at
2048). On the image only the slots asked for get one; the ARM engine's
sequences for reading prompts in chunks borrow theirs (on Linux it gives
caches to all 16, which cost address space until used; here a mapping is
committed memory). Qwen3-0.6B Q8_0 at 2048 under QEMU, `memory_bytes.engine`:
0.67 GB with `slots=1`, 2.1 GB with 4, 7.7 GB with 16. Where the slots asked
for do not fit, the engine takes one fewer at a time until they do
(`slots=16` in 8 GiB: 15) and `http: slots` says how many; what the platform
needs after the engine has started (answer buffers, connections, 96 MiB in all
beside the slots' share) is a piece of memory of its own, out of the engine's
reach meanwhile (`make test-baremetal-room-x86`, `-a64`). On x86 every slot has a cache of its own.
The platform adds 9 MB per slot (two answer buffers and two text buffers).

### Kept prompts

An image keeps the last prompt of each slot, and the next request goes on where the two part, as
[the containers do](../server/README.md#the-next-message-of-a-chat): the same answer, `cached_tokens` in `usage`, a multiple of 128 tokens,
copies of the state for models that have a running one, and `Cache-Control: no-cache` to have a prompt read whole.

The images for NVIDIA GPUs have one slot, so one chat at a time finds its last prompt there. Another owner's request empties the cache, as the first one after a start finds it.

On an L4 (AWS g6.xlarge, Qwen3-4B Q4_K_M, December 29, 2026, one run) the second to fifth message of a chat of 5,200 tokens found 5,120 of them in exact mode and 4,096 in fast
mode. The whole answers of up to 48 tokens, over the internet: 0.6 to 1.3 s against 3.0 to 3.8 s in exact mode, 0.7 to 1.3 s against 1.4 to 2.0 s in fast mode. Every answer was that of the prompt
read whole, also with functions, and another `prompt_cache_key` found nothing. The other cards' images haven't run it.

- **Who shares it** is the same too: the requests from one address, unless they have a `prompt_cache_key` or name different users in `user` or `safety_identifier`. From another address nobody can try
  out what somebody has asked. The image doesn't read `X-Forwarded-For`, so behind a load balancer all are one address: they can find out how each other's last prompt
  begins by guessing it. A random key for each chat ends that, and so does `prompt_cache=key` or `off` in `LLM.CFG`, or `TIE_PROMPT_CACHE=key` or `off` in the
  [user data](#settings-from-the-user-data). `prompt_cache=token` shares among everybody with the token.
- **The stricter of the two holds:** `off` before `key` before `client` before `token`. `LLM.CFG` is measured and the user data isn't, so nobody can loosen there
  what your evidence says. The console and `prompt_cache` in `GET /v1/models` say which one holds:

      kept prompts: key (TIE_PROMPT_CACHE in the user data)

- **With a `prompt_cache_key` a chat gains from its second message on**, as [in the containers](../server/README.md#the-next-message-of-a-chat): on CPUs in every mode, on
  GPUs in exact mode.
- **Which slot a request gets:** the one that has the whole chat so far, else one whose first long message (1,024 bytes or more) begins the same, else the
  one that has been idle for the longest time (`platform/keep.s`). The engine compares the tokens itself, so a wrong slot costs time and nothing else.
- What was kept for one owner isn't wiped when another one takes the slot, but written over: the image has no other process that could read it.

### Token from the instance metadata

A published image carries no token. On a cloud the image reads it from the
instance's user data, asked of the cloud's metadata service right after
DHCP (`platform/metadata.s`), so one image serves every deployment with a
token of its own.

User data: text, one `KEY=value` per line. The image takes the line that
starts with `TIE_API_KEY=` (the last one if there are several) and ignores
every other line, so the same user data can carry a cloud-init script or
anything else. Other `TIE_` keys are kept for later settings. The value
runs to the end of the line; a trailing CR, spaces and tabs are dropped. It
must be 1 to 256 printable ASCII characters without spaces (`!` to `~`),
for example `openssl rand -hex 32`:

    TIE_API_KEY=3f6c0e1d9a...

Which token the API requires:

| | the API |
|---|---|
| `TIE_API_KEY` in the user data | requires it; `api_key=` of `LLM.CFG` is not used |
| `TIE_API_KEY` empty, longer than 256 characters, or with a space or control character | refuses every `/v1/` request |
| no `TIE_API_KEY` (no user data, or none in it), or no answer from the service | requires `api_key=` of `LLM.CFG` if there is one, otherwise refuses every `/v1/` request |
| not on a cloud (virtio-net), or `metadata=off` | requires `api_key=` of `LLM.CFG` if there is one, otherwise is open (as before) |

So an instance on a cloud never serves `/v1/` without a token unless its
image says `metadata=off`; the one exception is the evidence, with `TIE_ATTEST_OPEN=1`. `/healthz` and `/readyz` stay open in every case;
the power routes need the token like the rest of `/v1/`. The token is never
printed; the console says where it came from, or why there is none, and how
long the lookup took:

    metadata: token from the AWS user data (3 ms)
    metadata: no TIE_API_KEY in the Google Cloud user data; the api_key= of LLM.CFG is used (5 ms)
    metadata: nothing from the Azure metadata service (no HTTP answer); no api_key= in LLM.CFG: every /v1/ request is refused (11013 ms)

What is asked, on `169.254.169.254:80` in plain HTTP:

| card | cloud | requests | user data at launch |
|---|---|---|---|
| ENA | AWS | `PUT /latest/api/token` with `X-aws-ec2-metadata-token-ttl-seconds: 60` (an IMDSv2 session), then `GET /latest/user-data` with `X-aws-ec2-metadata-token`. If the PUT is refused the GET goes without it (IMDSv1) and the console line says `without an IMDSv2 session`; a 404 means no user data | `aws ec2 run-instances --user-data file://ud.txt` |
| netvsc | Azure | `GET /metadata/instance/compute/userData?api-version=2021-01-01&format=text` with `Metadata: true`; the answer is the base64 the user data is stored as, decoded by the image; an empty answer means none | `az vm create --user-data ud.txt` |
| gVNIC | Google Cloud | `GET /computeMetadata/v1/instance/attributes/user-data` (`Host: metadata.google.internal`) with `Metadata-Flavor: Google`; a 404 means none | `gcloud compute instances create --metadata-from-file user-data=ud.txt` |

The next hop is the gateway from DHCP (the service is not on the
instance's subnet on any of the three). The client is one TCP connection at
a time with its own small state machine beside `tcp.s` (which only accepts
connections): 3 s per request, the SYN and the request sent again from
0.25 s with doubling intervals, the answer read in order into a 260 KiB
buffer (256 KiB of user data is Google's limit) and ended by the
service's FIN or its `Content-Length`; chunked answers are joined. A
lookup that gets no usable HTTP answer is tried 3 times, a second apart
(11 s in all when the service accepts and never answers; about 2 s when
the connection is refused); no ARP answer from the next hop in 3 s ends
it. The answer buffer is cleared at the end of the lookup, whatever came of it.

The test rigs take `TIE_TOKEN_FROM=metadata` when the image is built (no
`api_key=` in `LLM.CFG`) and then pass `TIE_API_KEY=<the run's token>` as user
data at launch; `TIE_USERDATA=file` at launch passes a file of one's own
instead (AWS `1-upload-source.sh` / `3-launch.sh`, Azure `1-make-vhd.sh` /
`3-launch.sh`, Google `1-prebuilt.sh` or `1-upload-source.sh` /
`3-launch.sh`). On AWS, `TIE_IMDS_V2_ONLY=1` at launch turns IMDSv1 off for the
instance.

### Settings from the user data

Besides `TIE_API_KEY`, six lines in the user data change a protection at
launch, without a new image. Each is read like `TIE_API_KEY` (a line that
starts with the name, the last one counting, trailing blanks and CR
ignored) and, but for the last one, wins over its `LLM.CFG` key; without the line the key
decides, and without either the protection is on:

| user data | `LLM.CFG` | default | |
|---|---|---|---|
| `TIE_ALLOW_UNPROTECTED_MEMORY=1` | `allow_unprotected_memory=1` | refuse to serve | serve although memory protection could not be set up ([Memory protection](#memory-protection)); any other value in the user data refuses |
| `TIE_TCP_PEER_CONNS=N` | `tcp_peer_conns=N` | 16 | the TCP per-peer cap: at most N connections (handshakes and closing ones included) from one client address, N from 1 to 32; another value is ignored with a console note. The last four free records are for addresses that hold none, so one address gets at most 28, unless N is 32 |
| `TIE_ALLOW_UNPROTECTED_TCP=1` | `allow_unprotected_tcp=1` | cap on | no TCP per-peer cap; any other value in the user data keeps it on |
| `TIE_WATCHDOG=N` | `watchdog=N` | 120 | the machine restarts after N seconds without a step of the engine, 1 to 86400; `0` never; another value is ignored with a console note ([Watchdog](#watchdog)) |
| `TIE_ATTEST_OPEN=1` | `attest_open=1` | closed | `GET /v1/attestation` needs no token, on an image that gives evidence ([ATTESTATION.md](ATTESTATION.md#evidence-without-a-token)); any other value in the user data keeps it closed |
| `TIE_PROMPT_CACHE=key` or `off` | `prompt_cache=` | `client` | for whom the start of a prompt is kept ([Kept prompts](#kept-prompts)); only towards stricter: a line that is less strict than `LLM.CFG` is ignored with a console note, and one that is none of the four words counts as `off` |

The user data isn't measured, so a line changed there doesn't show in `tie verify`.
A key of `LLM.CFG` does on the images that measure that file
([ATTESTATION.md](ATTESTATION.md)).

The NVIDIA GPU image takes two more. `TIE_EXACT=1`: exact mode
([gpu/README.md](../gpu/README.md)). The CPU images take their mode from
`engine_args=` in `LLM.CFG` alone. `TIE_OFF_AFTER=N`: the machine switches itself off N
minutes after its start, 1 to 9999, for a test that nobody might be there to end.  On AWS the
instance then stops, or goes away if it was started with
`--instance-initiated-shutdown-behavior terminate`.  Another value is ignored with a console note.

What is in force is on the console before `http: listening`:

    tcp: per-peer cap 16 connections per client address

or, with the cap off, a `WARNING: TCP PER-PEER CAP OFF` banner. `GET
/readyz` carries it in a header, `X-TIE-TCP-Peer-Cap: 16` (or `off`), and
its text names what is off: `ready; tcp per-peer cap off`, after
`no memory protection: ...` if that is off too. With everything on it
says `ready`.

The cap keeps one host from holding all 32 connection records
([tcp.s](#adding-a-network-card-or-cloud), [SECURITY.md](SECURITY.md)).
Behind a load balancer every request comes from the balancer's own
addresses: with 16, a balancer with two addresses in the instance's
network gets 28 connections, and the last four records are left to
addresses that hold none. One that reaches the image
from a single address (one node, or a NAT) gets 16 connections; give it
more with `TIE_TCP_PEER_CONNS=32` (every record: none is kept back for
other addresses then) or turn the cap off with
`TIE_ALLOW_UNPROTECTED_TCP=1` where only the balancer can reach the port.

### Boot timings and memory

The image counts milliseconds from its entry point (generic timer) and
prints them when it starts listening and after the first request:

    boot ms since entry: model_loaded 30 exit_boot_services 31 platform_up 92 engine_ready 97 nic_up 101 address_bound 110 listening 113
    model read: 527 MiB/s through the firmware, 20681728 of 20681472 bytes in 28 ms, load step 29 ms
    memory bytes: payload 0, loaded 20684800, page tables 2101248, engine 3014656, in use besides payload and loaded 5377024, free 1005920256
    first request ms since entry: received 406, first token 426, done 452

(The example is a QEMU run with a 20 MB model; emulated time means nothing.)
`GET /v1/internal/boot` returns the same figures as JSON, behind the bearer
token like the rest of `/v1/`:

| field | |
|---|---|
| `boot_ms` | milliseconds since entry at each milestone; `model_loaded` is the end of the load step |
| `uptime_ms` | |
| `model_file_bytes`, `model_read_bytes` | size of the model file; bytes read from it (the header is read twice) |
| `model_read_ms`, `model_read_bytes_per_s` | time inside the firmware's read calls, or, where the image reads after ExitBootServices, the time for reading, checking and hashing together; and the rate that gives |
| `model_load_ms` | the whole load step: the reads plus what the engine did with the bytes |
| `memory_bytes.loaded` | what the engine's load step allocated and kept: the weights in their kernel layouts, tokenizer, norm vectors. About the file size (the interleaved Q4_K layout is 2.8% larger than the file's matrices) |
| `memory_bytes.loaded_peak` | the most the load step held at one time, its scratch included |
| `memory_bytes.payload` | the model file in memory as it is on disk: 0 unless the engine left the file to the platform (on x86-64 an `.asmbin` file, which is used where it is) |
| `memory_bytes.engine` | allocated while the engine started: KV cache and activations (context length times 224 KiB per slot for Qwen3-0.6B), thread stacks |
| `memory_bytes.page_tables`, `in_use_besides_payload`, `free` | the image's own allocator: page tables, everything handed out (engine included), and what is left. `payload` and `loaded` are in neither |
| `model_check`, `model_check_ms`, `model_check_reread_bytes` | the [model check](#the-model-check): `verified`, `unverified` (no check file), `off` (`verify=0`), or `none` (no model file); the time it took (hashing and the blocks read after the load step), and the bytes it read then |
| `cpus`, `threads` | |

Memory in use is `payload + loaded + in_use_besides_payload`. Time before the
image's entry (firmware, instance provisioning) is not in these numbers.

The model is read with the firmware's file protocol, at most 8 MiB per call:
a tensor the kernel reads as it is in the file goes straight to its final
address, the others pass through an 8 MiB buffer on the way into their
layout, so the file is never in memory as a whole. If the reads dominate a
boot, the options are larger pieces, the Block I/O protocol, or reading after
ExitBootServices with an NVMe driver of the image's own. The GPU images do the last
on AWS (`x86/baremetal/platform/late.asm`); there `model_loaded` comes after
`exit_boot_services`. The CPU images do none of these.

### The model check

A model file damaged on its way to the disk (a copy cut short, a block of
zeros, a flipped bit) can load without any error from the format checks and
then answer with confident garbage. The image compares the file with its
check file before the engine starts: `MODEL.CRC` beside `MODEL.BIN` (the
model's name with the extension replaced) holds one CRC32C for every 64 KiB
of the file. `raw-image.sh`, `tie build` and `make tie-crc` write it
(`build/tie-crc write -o MODEL.CRC model.asmbin`; `scripts/tiecrc.py` writes
the same file without Go). The model file's format is not changed.

The check runs on the bytes as the firmware reads them for the engine
(`platform/verify.s`), while they are still fresh in the caches. The firmware
reads whole blocks, each is compared, and only then the engine gets what it
asked for. So the bytes that it keeps are the ones that were compared, also
where it reads a place twice and the disk gives something else the second
time. A block that it needs a part of is read into a block of the image's own,
from which the next read goes on. Blocks that the engine does not ask for are
read after the load step and checked then. Nothing of it runs after the load
step: the engine's output is the same bytes with the check on or off.

- A block that does not match stops the boot like any other load error,
  before the image leaves the firmware: `error: MODEL.BIN is damaged: the
  block at offset N does not match MODEL.CRC`, then `model check failed`,
  exit status 2.
- A check file that is damaged or cut short, or one made for another file
  (another size), stops it the same way, with its own line.
- No check file: the image boots, says `model check: no MODEL.CRC, the model
  is not verified`, and `/v1/internal/boot` reports `"model_check":"unverified"`.
- `verify=0` in `LLM.CFG`: no check (`"off"`).
- A [replay receipt](RECEIPTS.md#the-models-fingerprint) names the model only
  when it passed this check with the check file `model_crc=` names.

CRC32C uses the CPU's CRC32 instructions (three streams at once, joined with
PMULL, where the CPU has it). It finds accidental damage, not a deliberate
change: the sha256 sums and signatures of the release are what stand against
that ([VERIFICATION.md](VERIFICATION.md)). The check file itself carries a
CRC of its own contents. What it costs: [The model check, measured](#the-model-check-measured).

### Models of 4 GiB and more

The firmware reads FAT, and FAT32 holds no file of 4 GiB. `mkimage.sh`
stores a larger model in parts of 4000 MiB (4,194,304,000 bytes):
`MODEL.BIN` is the first one, `MODEL.BIN.2` the next, and so on, the last
one shorter, up to 255. A model under 4 GiB is one file, as before.

The check file holds the length of a part (its u32 at offset 24, 0 for one
file; `tie-crc write --part 4194304000`) beside the size and the CRCs of
the whole file, so the number and the lengths of the parts are known before
anything is read. `raw-image.sh`, `tie build --raw` and
`buildusb-writeusb.sh` write it; `mkimage.sh` makes one itself for a model
of 4 GiB or more that comes without. `efi_file_read` turns an offset of the
whole file into a part and an offset in it (`platform/parts.s`,
`parts.asm`), and a read may cross from one part to the next: the engine,
the model check, a receipt's fingerprint and the confidential VM image's
measurement see one file. `/v1/internal/boot` has `"model_parts":N`.

The image does not start on a model that is not all there. Each case has
its line, then `model check failed`, exit status 2:

| | |
|---|---|
| a part is missing | `error: MODEL.BIN.2 is missing: MODEL.CRC expects MODEL.BIN in 3 parts` |
| a part is cut short, or is another one of another length | `error: MODEL.BIN.2 has N bytes, MODEL.CRC expects M in part 2 of 3: the part is cut short or not in its place` |
| one part too many | `error: MODEL.BIN.4 is there, but MODEL.CRC expects MODEL.BIN in 3 parts` |
| damaged, or swapped with one of the same length | `error: MODEL.BIN.2 is damaged or not in its place: the block at offset N of the model does not match MODEL.CRC` |
| no check file | `error: MODEL.BIN.2 is there, but no MODEL.CRC: a model in parts does not start without its check file` |

`verify=0` still compares the number and the lengths of the parts, not
their contents. Only the number after the last part is looked for: a stray
`MODEL.BIN.7` beside three parts goes unseen, and unread.

Memory: `raw-image.sh`, `tie check --raw` and `tie raw-memory MODEL.gguf arm64` (or `amd64`) print an estimate for each
architecture from the file's header (`server/internal/imagebuild/memory.go`): the rows the kernels
read for the types and shapes of its tensors, the KV caches at 2,048 tokens, and what the
firmware keeps. For the eight families under [Models on the image](#models-on-the-image)
it is never under what was in use and at most a sixth over (`make test-tie`,
`scripts/dist/raw-memory.json`). The x86-64 loader gives every layer the same places, so a
file whose layers differ takes more there: Nemotron 3 Nano 4B 7.6 GiB against 5.3 on
ARM64. An arm64 image with less memory than the estimate starts all the same and
reads prompts one token at a time. Exact mode is assumed; `engine_args=--fast` takes less.

**On EC2** (us-west-2, private AMIs; ARM64 on Dec 22, 2026, x86-64 on Dec 23):
Qwen's own Qwen3-8B Q4_K_M GGUF, 5,027,783,488 bytes, in two parts, with
`engine_args=--exact`, on EC2's UEFI firmware (on Graviton it calls itself "built at
09:00:00 on Nov  1 2018").

| | m7g.large (Graviton3, 2 vCPU, 8 GiB) | m7i.xlarge (Xeon, 4 vCPU, 16 GiB) |
|---|---|---|
| `/v1/internal/boot` | `model_parts` 2, `model_check` `verified` | the same |
| memory in use after the first answers | 7,801 MiB, 142 MiB free | 7,962 MiB, 8,047 MiB free; at most 7,297 MiB during the load step |
| model check | 0.80 s | 0.56 s |
| first boot of a new instance: listening after the image's entry | 287 s | 186 s |
| the read of the model in it, from a volume minutes old | 277 s, 22 MB/s | 174 s, 29 MB/s |
| after a reboot (the volume read once) | 53.1 s, at 138 MB/s | 40.2 s, at 182 MB/s |
| chat requests, temperature 0 and sampled with a seed: two on ARM64, five on x86-64 | text and token fingerprints of the Linux binary on Graviton3 | text and receipts of the Linux server on x86-64 |

- The receipts of both machines name the whole file's SHA-256 and differ from
  the Linux server's only in `created` and, where the request gave none, the
  seed. `tie replay` of the ARM64 machine's two answers on an x86-64 one (the
  image of Dec 22): `MATCH`.
- m7g.large has next to nothing to spare: take 16 GiB (r7g.large). On x86-64
  the model does not fit in 8 GiB.
- The image says what is missing when a model does not fit: `error: not
  enough memory for the model`, then `memory: at least N MiB needed, N MiB
  there; no room for N MiB in one piece`. The weights are one allocation, and
  the memory below and above 4 GiB are two pieces.
- A spare copy of the ARM64 disk with one byte changed in the middle of
  `MODEL.BIN.2`, on m7g.large: `error: MODEL.BIN.2 is damaged or not in its
  place: the block at offset 4611047424 of the model does not match
  MODEL.CRC`, `model check failed`, and the machine stopped by itself.

**The GPU image on EC2** (the same day, a private AMI, `nvidia-ga10x`): the
same file in two parts on g5.xlarge (A10G, 4 vCPU, 16 GiB), `TIE_EXACT=1` in
the user data.

| | |
|---|---|
| `/v1/internal/boot` | `model_parts` 2, `model_check` `verified` (0.39 s) |
| first boot of a new instance: listening after the image's entry | 348 s |
| the read of the model in it, from a volume minutes old | 336 s, 15 MB/s |
| five chat requests: temperature 0, two turns, code, sampled with a seed, a long prompt | text and token counts of the Linux CPU server in exact mode, 5 of 5 |

A copy of that disk with one byte changed in the middle of `MODEL.GGUF.2`, on
another g5.xlarge: `error: MODEL.GGUF.2 is damaged or not in its place: the
block at offset 4611047424 of the model does not match MODEL.CRC`, `model
check failed`, and the machine stopped by itself, 9 minutes after its launch:
its volume was slower still.

**On Google Cloud and Azure** (Dec 23, 2026): the same file in two parts,
`engine_args=--exact`, 4 vCPU and 16 GB each, images made with `publish-gcp.sh` and
`publish-azure.sh` (private; both take an image of this size as they are).

| | c4a-standard-4 (Axion) | c3-standard-4 (Xeon) | Standard_D4ps_v7 (Cobalt 200) | Standard_D4as_v7 (EPYC) |
|---|---|---|---|---|
| boot disk | hyperdisk-balanced | pd-balanced | Premium SSD, 5 GiB | the same |
| first boot of a new machine: listening after the image's entry | 43.1 s | 40.3 s | 412 s | 535 s |
| the read of the model in it | 172 MB/s | 194 MB/s | 15 MB/s | 10 MB/s |
| the same after a restart | 42.9 s, 172 MB/s | 39.8 s, 197 MB/s | 132 s, 49 MB/s | 108 s, 51 MB/s |
| model check | 0.60 s | 0.45 s | 0.49 s | 0.40 s |
| memory free after the start | 6,771 MiB | 8,355 MiB | 6,614 MiB | 8,298 MiB |

On each, on the first boot and after the restart: `/healthz`, 401 without the
token, and seven chat requests (48 tokens, the same streamed, prompts of 15,
513, 1,025 and 2,000 tokens, one sampled with a seed) with the text, finish
reason and token counts of the Linux server in exact mode on a c4a-standard-4.
A copy of each disk with one byte changed in the middle of `MODEL.BIN.2` was
refused: `error: MODEL.BIN.2 is damaged or not in its place: the block at
offset 4610981888 of the model does not match MODEL.CRC`, `model check failed`,
power-off.

**The first boot of a new volume is slow on EC2 and Azure with any image of
this size;** on Google Cloud it is as fast as the next one. On EC2 a volume made from a snapshot fetches each block from S3 when it is
first read, so an instance just launched from an AMI took 4 to 9 minutes to
read 5 GB of model (about 10 to 22 MB/s), with the console at `loading ...`
until then. That is not a hang: give health checks and scripts longer than
that. The CPU images took 40 to 53 s from the same volume after a reboot. On
Azure a disk made from a gallery image did the same: 7 and 9 minutes on the first
boot, about 2 after a restart.

Under QEMU, on synthetic models:

- `test-baremetal-parts-a64` and `-x86`: parts of 1 to 15 MB, 2, 3 and 20 of
  them, every line of the table above.
- A sparse file of 4,304,104,768 bytes in two parts of the real size, its
  embedding across the 2^32-byte mark and its layers above it
  (`test-baremetal-bigfile-a64` with a 3 GiB guest; on x86-64 the same disk
  by hand on a Mac's QEMU, with an 8 GiB guest): the bytes of the small model
  it was made from, and a byte changed in the second part refused.

Not run: the GPU image of this size on Google Cloud, a real model in three parts
or more, fast mode on a model of this size (CPU or GPU), other model
families, and the GPU image after a reboot or on an L4 or L40S.

### Memory protection

`platform/mmu.s` maps no page both writable and executable, and sets
`SCTLR.WXN` as well. RAM is read/write and never executable; device memory
is never executable; the image is mapped in 4 KiB pages by its parts
(`platform/link.ld`): code read/execute, constants and relocation tables
read-only once `efi_entry` has relocated them, data and bss read/write.
Model weights, KV cache and DMA rings stay in 2 MiB and 1 GiB blocks of
write-back memory, as before; only the image's own pages and the stacks
are in 4 KiB pages.

Every stack comes from an arena mapped in 4 KiB pages
(`plat_stack_alloc`): an unmapped page below each stack, and nothing mapped
in the arena beyond the stacks handed out. The main stack, each core's
kernel stack, the engine's stacks and its thread stacks (an anonymous
`mmap` of the engine's `WORKER_STACK_SIZE`, `engine/linux_abi.s`) are
there. The arena is the number of cores times 384 KiB plus 2 MiB, rounded
up to 2 MiB; it counts in `in_use_besides_payload`, not in `page_tables`. A
fatal exception moves to the core's exception stack before it saves
anything, so a stack that ran into its guard page is reported (`far is an
unmapped page of the stack arena: a stack overflowed its guard page`)
rather than faulting again.

There are no stack canaries: in hand-written assembly each function would
need its own by hand. Buffers on the stack are few and their copies are
bounded, and the guard pages catch a stack that grows too deep. The page tables are ordinary memory
that the image can write: a bug that writes anywhere can still change
them.

Without that protection the image does not serve. If `mmu.s` finds no
memory for its page tables, the firmware's map would stay in use (likely
writable and executable everywhere, no guard pages); on x86 the same goes
for a CPU without NX ([BAREMETAL-X86.md](BAREMETAL-X86.md#memory-and-page-tables-kernelasm-mmuasm)).
The console then says

    error: refusing to serve without memory protection (no page tables); TIE_ALLOW_UNPROTECTED_MEMORY=1 in the user data or allow_unprotected_memory=1 in LLM.CFG overrides

and the machine stops as `onexit=` says (`[exit 3]`). An operator who
accepts the risk lets it serve anyway with a line
`TIE_ALLOW_UNPROTECTED_MEMORY=1` in the instance's user data, read like
`TIE_API_KEY` ([Token from the instance metadata](#token-from-the-instance-metadata);
the last such line counts, and any value but `1` refuses even if
`LLM.CFG` allows), or with `allow_unprotected_memory=1` in `LLM.CFG` when the
user data has no such line. It then prints a banner,
`WARNING: SERVING WITHOUT MEMORY PROTECTION (no page tables)`, and
`GET /readyz` answers `ready; no memory protection: no page tables` (x86: `no NX`,
or `no page tables, no NX`) instead of `ready`, so a health check can see
it. The decision is made after the user data is read and before the HTTP
server starts (console mode: before the prompt).

`make test-baremetal-wx-a64` boots a test image (the platform assembled with
`BM_SELFTEST`, `platform/selftest.s`; never shipped) once per case, at EL1
and at EL2: a store into the code and into the constants, a branch into
bss, into `plat_alloc` memory and into the stack, and unbounded recursion
on the main stack and on a second core. Each must fault with the expected
exception class and status at the address the case names. Then, with
`selftest=no_page_tables` (`mmu_init` acts as if there were no memory for
its tables): refused without an override, served with
`allow_unprotected_memory=1` and with `TIE_ALLOW_UNPROTECTED_MEMORY=1` from a stand-in
metadata service (`/readyz` names what is missing), refused when the user
data says anything else or has no such line; and a protected boot whose
`/readyz` says `ready`. The x86 run adds `selftest=no_nx` and a CPU
without NX (`-cpu max,-nx`).

### Stop and reboot requests

A cloud stop or QEMU's `system_powerdown` reaches the guest as an ACPI
button event. `platform/power.s` finds its source by scanning the DSDT and
the SSDTs for fixed byte patterns (there is no AML interpreter) and prints
what it found:

| source | found by | read as |
|---|---|---|
| Generic Event Device (`ACPI0013`) as QEMU `virt` builds it | the first SystemMemory OperationRegion after the `_HID` | 32-bit event register; a read returns and clears the pending events, bit 1 is power-down |
| PL061 GPIO block (`ARMH0061`) with `_AEI` event pins (AWS Graviton; QEMU `virt-4.1` and older) | `Memory32Fixed` base and `GpioInt` pins after the `_HID` | each pin latches either edge in the raw interrupt status; the interrupts stay masked |
| Hyper-V shutdown channel (Azure) | not in the ACPI tables: the FADT names the hypervisor `MsHyperV` and the VMBus offers a channel of the shutdown type | the channel's ring is read and the request answered; a shutdown request asks for a power-off, a restart request for a reset ([Azure](#azure)) |

What a PL061 pin is follows from its `_Exx` / `_Lxx` method: the device it
notifies with 0x80 is the power button if its `_HID` is `PNP0C0C` and the
sleep button if it is `PNP0C0E`. Without such a device the first pin whose
method notifies, or a single pin, is the power button. A Graviton DSDT has
both: pin 3 the power button, pin 4 the sleep button, and a Generic Event
Device without an event register, which the scan passes over.

`power=ged:ADDR` or `power=pl061:ADDR,PIN[,SLEEPPIN]` names the source
instead of the scan (and instead of the shutdown channel on Hyper-V);
`power=off` ignores the signal. The address is probed
first: where nothing answers, or something that is not a PL061, the image
says so and runs on without a stop signal.

The power button asks for a power-off. So does the sleep button, unless
`sleep_button=reboot` (PSCI `SYSTEM_RESET`) or `sleep_button=ignore`. The
image cannot tell an EC2 stop from an EC2 reboot: FreeBSD's EC2 notes
describe both as the same power button, the instance powering off and EC2
starting it again for a reboot; the sleep button is EC2's hibernate signal
on other platforms. Neither has been observed here on a reboot.

No interrupt is taken. The source is read at most every 5 ms from the loops
that poll the network card and the console. After a request:

1. New connections are refused (RST); connections with no answer yet are
   reset, requests waiting for a slot included.
2. Requests in flight keep running for `stop_ms`. Those still generating
   then end there with `finish_reason` `"length"` and a complete HTTP
   answer. A send that still waits for its client 1 s later is given up.
3. Connections waiting on `/v1/internal/power/event` are answered, answered
   connections get up to 500 ms to close, then PSCI `SYSTEM_OFF` or
   `SYSTEM_RESET`, whatever `onexit` says.

At the console prompt the machine powers off at once; a console answer in
flight is cut after `stop_ms`.

Routes (all need the bearer token):

| | |
|---|---|
| `GET /v1/internal/power` | the source and what has been requested: `{"source":"pl061","address":151191552,"power_button_pin":3,"sleep_button_pin":4,"stop_ms":2000,"request":"none","action":"none"}`; also the `power` member of `/v1/internal/boot` |
| `GET /v1/internal/power/event` | held open (2 connections at most) and answered with the same object when a request arrives: `request` is `power button`, `sleep button`, `HTTP`, `Hyper-V shutdown` or `Hyper-V restart`, `action` is `poweroff` or `reset` |
| `POST /v1/internal/poweroff`, `POST /v1/internal/reboot` | the same as a button from the network; 403 unless the image has a token (`api_key=` or `TIE_API_KEY`) |

The console shows `power: ...` (the source and pins) at boot, then
`power: power button: stop requested` (or `sleep button`, `HTTP`;
`reboot requested`), and `power: off` or `power: reset`.

### Watchdog

When the engine stands still, the machine restarts by itself.  Without this,
an engine that hangs would take the whole machine with it: one program runs
here, and `/healthz` stops with it.  This holds for the CPU images on ARM64 and
x86-64 and for the GPU images (`platform/watchdog.s`, `watchdog.asm`).

**What counts as standing still.**  The server's loop does one step of the
engine per turn: a chunk of each prompt that is being read, and one token of
each answer.  `watchdog=` (120 s) is how long it may go without a step.  Long
prompts and long answers are many steps, however long they take.  Inside a long
step every layer counts too (on a GPU, every chunk of the prompt), so a slow
machine with a large model isn't restarted.  An engine that counts layers for
ever without finishing a step is stopped after 30 times as long.  Loading the
model, its check and the engine's start aren't timed.  Nor is the time in which
the host has paused the machine.

**Who watches.**  Nothing in the image takes interrupts, so the cores that wait
for work look at the two counters about ten times a second.  A machine with one
core has nobody to watch it, and says so on the console.  If every core hangs at
the same moment, nobody notices either.

**What an operator sees.**  On the console:

```
watchdog: the engine has made no step for 120 s
watchdog: restarting the machine, restart in a row: 1
```

and after the restart:

```
watchdog: this machine was restarted because the engine stood still, or was lost on 2026-12-24 at 16:40:51 UTC; restarts in a row: 1
```

`GET /v1/internal/boot` has the same under `watchdog`:
`{"seconds":120,"restarts_in_a_row":1,"restarted_at":1798159251,"served_s":5400}`.
`restarted_at` is in seconds since 1970, and `served_s` is how long the machine
had served before.  All three are 0 if the last start had another reason, and
`seconds` is 0 when nothing watches.  Requests that were running are lost, and
their connections end.

**An engine that is lost.**  An engine can also stop for good while the server goes on: its program ends by itself, or a GPU doesn't say
in time that its work is over.  Then the console says which it was (`watchdog: the engine has ended: every request gets an error`), every
request gets an error, `/readyz` answers 503, and after 3 seconds the machine restarts.  That is counted as the other
restarts are, and works on a machine with one core, too.  With `watchdog=0`, or after the third restart in a row, the machine stays up and
goes on answering 503, so a load balancer that asks `/readyz` leaves it out.

**Damaged memory.**  After an answer that ended with `output_not_finite` the CPU engine reads a known prompt, once a minute at most.  If that
has no finite result either, the engine computes wrongly and ends (`error: a known prompt gives no finite result either`), so the machine
restarts.  After a restart by the watchdog the engine reads the known prompt before it serves.  If it's wrong then, too, the model's file or the
machine's memory is damaged: the console says so, and the machine ends as `onexit` says, by itself with a power-off.
A GPU image does the same with its GPU: when a prompt of a full chunk that is known to be sound gives no numbers either, or the same number
everywhere, the console says `watchdog: the GPU computes wrongly`, no other request starts, and the machine restarts, three times in a row at
most.  In the container the engine ends (status 6), and the server starts another one, which has to prove itself before it serves: if it
can't, the server ends with that line.

**No restarts for ever.**  The number of restarts in a row and the time are kept
in a UEFI variable (`TieWatchdog`).  The next start reads it and deletes it.  A
machine that had served for an hour starts a new count.  After three restarts in
a row it isn't restarted again: it says so on the console and stays as it is, so
its health check fails and a load balancer leaves it out.  A restart by the owner
starts the count anew.  Where the firmware doesn't keep variables, and on Intel
TDX, where the image doesn't call the firmware, the machine is only restarted if
it had served for an hour.

**Firmware that hangs.**  The core that restarts the machine calls the firmware
once, to write the variable.  If that takes longer than 15 seconds, the console
says so, and a machine that has served for less than an hour is left as it is;
if the engine works again meanwhile, it isn't restarted.  Until that core is back
no other core tries.  On x86-64 the firmware's code is executable in that core
alone and only during the call.

**Attestation.**  The restarted image is measured as at any start, with the same
result: the variable isn't among those that firmware measures, and its content
decides nothing but the count.  `TIE_WATCHDOG=` in the user data isn't measured
either, so `tie verify` doesn't show what it was set to.  Whoever changes it can
only make the machine restart or stand still, which the cloud can do anyway.

**Tested.**  Under QEMU on both platforms, with an engine made to hang
or to end, and a model file that gives no finite result (`make test-baremetal-wd-a64`, `test-baremetal-wd-x86`), and the GPU image
without a GPU (`test-baremetal-wd-gpu`).  On AWS on Dec 24, 2026, on a c7g.large
(Graviton3) and a c7i.large (Intel), with a CPU image built to hang on a request
and `TIE_WATCHDOG=20`: it restarted and served again, three times in a row, and
stayed down after the fourth hang.  A restart by the owner started the count anew.
`tie verify` passed before and after, with the same PCRs.  Azure, Google Cloud,
confidential VMs and machines with a GPU haven't restarted this way yet.

## Engine interface

Eight functions, AAPCS64 (arguments x0.., result x0, x19-x28 and the low
halves of v8-v15 preserved, x18 never touched). They are called on the boot
core, one call at a time. Structure offsets are the `ENV_*`, `EI_*`, `GR_*`,
`MSG_*` constants of `platform/bm.inc`. The server uses `engine_start`,
`engine_step` and `engine_cancel`; the console uses `engine_generate`.

**`engine_load(env) -> LOAD_DONE | LOAD_WHOLE | negative`**, once, first,
while the firmware still owns the machine (before ExitBootServices): the
only time the model file can be read. Of the platform only the three
functions in `env` exist at this point: no `plat_*` service except
`plat_ncpus`, no console, no other core, no system call layer.

| field | meaning |
|---|---|
| `ENV_NAME`, `ENV_THREADS`, `ENV_CTX`, `ENV_OPTIONS` | as for `engine_init` |
| `ENV_FILE_SIZE` | bytes of the `model_path=` file (0 if the file is absent) |
| `ENV_READ` | `read(offset, length, destination) -> 0 or nonzero`: any byte range of the file, in any order |
| `ENV_ALLOC` | `alloc(bytes, flags) -> memory or 0`: page aligned, not zeroed (x86-64: zeroed with flag 2), the engine's for good |
| `ENV_FREE` | `free(block, bytes)`: give an `alloc` back |
| `ENV_ERRMSG` | out: one line of text for a negative result, or 0 |

- `LOAD_DONE`: the engine has taken what it needs of the file. The platform
  does not read it; `engine_init` gets `ENV_PAYLOAD` 0.
- `LOAD_WHOLE`: the engine has no use for a load step. The platform reads the
  whole file into memory, and
  `engine_init` gets it in `ENV_PAYLOAD`. `echo.s` returns this.
- negative: the file cannot be used. The platform prints `ENV_ERRMSG` on the
  firmware's console and again on its own after boot, then `engine_load
  failed`, and stops (`[exit 2]`) without calling `engine_init`.

The platform stays model-agnostic: it serves byte ranges and memory and does
not know what a tensor is.

**`engine_init(env) -> 0 or negative`**, once, after boot services are left;
from here on interrupts are masked and the `plat_*` services exist.

| field | meaning |
|---|---|
| `ENV_PAYLOAD`, `ENV_PAYLOAD_LEN` | the `model_path=` file, whole, in memory, after `LOAD_WHOLE`; otherwise 0, 0 |
| `ENV_NAME` | its file name |
| `ENV_THREADS` | `threads=`, 0 = the engine's choice |
| `ENV_CTX` | `ctx_len=`, 0 = the engine's choice |
| `ENV_OPTIONS` | the `engine_args=` string or 0; meaning is the engine's |
| `ENV_SLOTS` | `slots=`, 0 = the engine's choice |

**`engine_info(info)`** fills `EI_NAME` (model id for the API,
NUL-terminated), `EI_CTX`, `EI_MAX_TOKENS` (largest completion), `EI_THREADS`,
`EI_SLOTS` (requests at once).

**`engine_slots() -> n`**: requests `engine_start` can run at once, 1 to 16.

**`engine_beats() -> n`**: a number that moves while a step is under way (the
CPU engine: layers run; the GPU engine: prompt chunks).  Another core calls it
([Watchdog](#watchdog)): it only reads a counter.  An engine whose steps are
short returns 0.

**`engine_lost() -> 0 | LOST_*`**: whether the engine can answer nothing any more, and why
(`LOST_ENDED`: its program has ended; `LOST_GPU`, x86-64 alone).  The server asks after each step; the watchdog restarts the machine.

**`engine_start(req, slot) -> 0 | GEN_BAD_REQUEST | GEN_TOO_LONG | START_AGAIN | negative`**
starts a request (the fields of `engine_generate` below) in a slot that has
none and returns at once: 0, or the request is refused (`START_AGAIN`: not
now, try again after `engine_step`). Its output arrives through `GR_EMIT`
while `engine_step` runs; when it ends the engine stores the out fields,
`GR_STATUS` (`GEN_*`, or -1 if the engine is gone) and `GR_DONE` = 1, and
the slot is free.

**`engine_step() -> 1 | 0 | negative`** gives the engine one step: a prompt
chunk of every request reading its prompt and one token of every request
generating. 1: there is more to do; 0: no request is running; negative: the
engine is gone.

**`engine_cancel(slot)`**: the slot's request is to stop; it ends with
`GS_CANCELLED` at a later step.

**`engine_generate(req) -> GEN_OK | GEN_BAD_REQUEST | GEN_TOO_LONG | negative`**
(negative: the engine cannot continue).

| field | in/out | meaning |
|---|---|---|
| `GR_NMSG`, `GR_MSGS` | in | chat messages, `MSG_SIZE` bytes each: `MSG_ROLE` (`ROLE_SYSTEM`, `ROLE_USER`, `ROLE_ASSISTANT`), `MSG_TEXT`, `MSG_LEN` (UTF-8, not terminated) |
| `GR_MAX_TOKENS` | in | 1 .. `EI_MAX_TOKENS` |
| `GR_TEMP`, `GR_TOP_P` | in | float32; temperature 0 = greedy |
| `GR_SEED` | in | sampler seed |
| `GR_FLAGS` | in | `GRF_THINK`: reasoning on; `GRF_PROMPT`: `GR_RESULT` gets the prompt's token ids first |
| `GR_GKIND`, `GR_SCHEMA`, `GR_SCHEMA_LEN` | in | what the output has to be: 0 any text, 1 a JSON object, 2 a value of the JSON Schema, 3 a request with functions: `GR_SCHEMA` points at it (`TL_*`), and the engine has `tools_render` write the prompt and `rule_program` what the answer may be |
| `GR_LP` | in | 0, or 1 + the alternatives that each token's log-probabilities are to have |
| `GR_NBIAS`, `GR_BIAS` | in | logit bias: so many `{u32 token id, float32}` |
| `GR_EMIT`, `GR_CTX` | in | `emit(ctx, bytes, n, id, raw, nraw)` for each piece of output, as soon as it exists: its text as the client gets it, its token id, its bytes as the model wrote them; nonzero return = stop |
| `GR_RESULT` | in | `result(ctx, type, payload, len)`: what else there is to say, in the payloads of the worker protocol (`WT_PROMPT`, `WT_NOTES`; `WT_LOGPROBS` and `WT_CALL` before their token) |
| `GR_POLL` | in | `poll(ctx)`, or 0. Call it between pieces of work (at least once per token): it keeps the network alive and returns nonzero when the request should be cancelled |
| `GR_STOP` | out | `GS_STOP`, `GS_LENGTH`, `GS_CANCELLED` |
| `GR_NPROMPT`, `GR_NGEN` | out | token counts for `usage` |
| `GR_PREFILL_NS`, `GR_DECODE_NS` | out | timings |
| `GR_ERRMSG` | out | text for `GEN_BAD_REQUEST`, or 0 |

The messages are the conversation as the client sent it. Templating,
tokenization, sampling and what a "token" is belong to the engine. Output
bytes need not end on UTF-8 boundaries; the HTTP layer holds back incomplete
sequences.

## Platform services an engine may call

| function | |
|---|---|
| `plat_alloc(bytes) -> block or 0` | zeroed, page aligned (2 MiB aligned from 2 MiB up) |
| `plat_free(block, bytes)` | returns memory only if it was the latest allocation |
| `plat_clock_ns()`, `plat_unix_time()` | monotonic time, wall clock |
| `plat_ncpus()` | usable cores (also valid in `engine_load`) |
| `plat_parallel_for(fn, arg, n)` | `fn(arg, i, worker)` for i in 0..n-1 on all free cores and the caller |
| `plat_cpu_start(fn, arg) -> cpu or -1` | run one function on a free core; `plat_cpu_park()` |
| `plat_event_seq()`, `plat_event_wait(seq)`, `plat_event_wake()` | sleep until signalled (WFE / SEV) |
| `plat_set_trap_hook(fn)`, `plat_frame_resume(frame)` | for engines that run guest code (SVC traps) |
| `kputs`, `kwrite`, `kputu`, `kputx` | serial console |

## The two platforms of the asm-llm engine

The engine in `aarch64/*.s` is a Linux program: argv on the stack, sixteen
system calls made with `svc #0`, and in `--worker` mode a framed protocol on
fd 0/1 (aarch64/DESIGN.md, "Worker mode"). That triple is its platform
interface, and both platforms provide it to the same object files:

| | Linux | bare metal |
|---|---|---|
| model file | read by the loader (`aarch64/loader.s`) with `pread`, from `model_init` | read by the loader (`aarch64/loader.s`) in `engine_load`, through the platform's `read` |
| process start, system calls | the kernel | `engine/linux_abi.s`: `svc` traps served from `plat_*` (files in memory, `mmap` = `plat_alloc`, `clone` = one core per thread, `futex` = WFE/SEV) |
| other end of the worker protocol | `server/` (Go) | `engine/asmllm.s`: chat template (`aarch64/chat.inc`, [Chat templates](#chat-templates)), GENERATE/TOKEN/DONE frames per slot (`--slots`) |
| HTTP | `server/` (Go) | `platform/http.s`, `api.s`, with `tools.s` and `rulevm.s` for functions |

The load step is the one place where the image calls engine code directly
instead of running it as a guest: `engine_load` (`engine/asmllm.s`) picks the
kernels the way the engine's `main.s` does (`--kernel` / `--q4-kernel` among
the `engine_args=` words, otherwise the table row of this CPU and thread count),
then calls `model_load`, which makes no system call. `engine_init` starts the
guest with those kernels named on its command line; the guest's `model_init`
finds the model loaded and only allocates its arena. What the engine itself
has to refuse (an unknown kernel name, `il8mmla` on a CPU without i8mm) is
left to it: `LOAD_WHOLE`, and the guest prints its own message.

`linux_abi.s` has no model knowledge: it is "run a static Linux AArch64
program as the engine" and is reusable by any engine built the same way.

## Adding another model

- **A model the ARM64 engine reads** needs nothing: put the `.asmbin` or GGUF file on the
  image. A new chat template is a program in `shared/chat_rules.inc`, for both architectures.
- **Another engine of the same program shape** (a Linux binary with a
  `--worker` mode): link its objects instead of `aarch64/*.o`; `linux_abi.s`
  is unchanged. Its `engine_load` can
  return `LOAD_WHOLE` and let the guest open the file from memory. Add `BM_ENG_<name>` and the
  name to the `BM_IMAGE_RULES` list in the Makefile. A system call that
  `la_trap` does not serve returns `-ENOSYS`; add the case there.
- **A native engine** (no Linux shape, or not an LLM at all): write
  `engine/<name>.s` with the eight functions on top of `plat_*`, as
  `engine/echo.s` does in about 280 lines (requests in slots, a piece per
  step), and add the same two Makefile lines. The HTTP API stays chat-completions shaped; a payload with another
  API replaces `platform/api.s`, not the layers under it.

## Adding a network card or cloud

A driver is four entries (`platform/nic.s`): `probe()`, `tx(frame, len)`,
`rx(buffer) -> len`, and the MAC, all polled. Write `platform/<card>.s`, add
one line to `nic_drivers` and the file to `BM_PLAT_SRC`. `platform/pci.s`
finds a PCI device, in every entry of the MCFG table, its BARs and their sizes; `smmu.s` handles an SMMUv3 in
front of it. DHCP, TCP and HTTP are unchanged.

Two things a driver may add. A card on a network that carries less than
1500 bytes stores that in `g_nic_mtu` during `probe()`; TCP takes its segment
size from it. A card with more than one way to run names a fifth entry,
`retry()`: when the card started and DHCP got no answer in 20 s, it is
called to start the card the next way, and DHCP is tried again. A sixth,
`json()`, appends the driver's own counters to the `nic` member of
`/v1/internal/boot`, after the stack's (frames sent and received, sends the
card refused, wrong IP and TCP checksums, connections accepted, SYNs with
no free record, segments for no connection).

TCP keeps 32 connection records (10 MiB of buffers; a request waiting for a
slot waits in its record). A record still in its
handshake is freed when the peer resets it or when its SYN-ACK, sent again
after 0.5, 1, 2 and 4 s, stays unanswered for 8 s more; one the image has
answered and closed is freed when the peer has closed too, or after 5 s of
silence. A SYN that finds all 32 in use takes the oldest handshake whose
SYN-ACK has already gone unanswered once, or else the oldest closed
connection whose peer has acknowledged everything or been silent for a
second (that one is reset); connections the server is still working on are
never taken. One address holds at most the TCP per-peer cap's records (16
by default, [Settings from the user data](#settings-from-the-user-data)):
handshakes, open connections, and closed ones until the peer has finished
too. Its next SYN takes the place of one of its own handshakes or closed
connections, by the rule above, or is dropped (`tcp_peer_full`), with no
reset and no cookie, until one of them ends; the client sends it again. So
one host cannot hold every record and leave everyone else to cookies. The
last four free records go only to an address that holds none; for any other
the table is full by then, and the rule above and the cookie apply. When none gives way (`tcp_table_full`), the SYN is answered
with a SYN cookie and no record: the SYN-ACK's sequence number is 28 bits of
SipHash-2-4 of the addresses, ports, the SYN's sequence number and a 69 s
time slot, the slot's last bit, and the peer's MSS (one of 536, 1220, 1360,
1440, 1460, 8960). When no cookie was sent in this slot or the last one, an
ACK that brings one is refused.
The ACK that ends the handshake brings it back within two slots; only then
is a record taken, by the same rule as a SYN (a handshake whose SYN-ACK is
still on its way is not taken: that client's ACK would find no record and
get a reset). While none is free the ACK is dropped, and the client's next
segment brings the cookie again. A segment whose cookie does not check is
reset if it is a bare ACK; one with data or FIN is dropped without a reset,
since it may be a later segment of a client whose first ones came while no
record was free (Python sends a POST's header block and body as two
segments at once, and the cookie is made with the sequence number of the
first): the client sends again from its first unacknowledged byte, and that
segment checks. Both drops count in `tcp_syn_cookies_waiting`. A flood of
SYNs, spoofed or not, then holds no records. A SYN from an address and
port that still have a record is answered: again with the same SYN-ACK if it
is the same SYN, keeping the record's age and retransmission timer (a peer
that sends its SYN again and again does not keep a half-open record from
giving way); as a new connection in the same record if the old one was a
handshake or is answered and closing; with an ACK of the old connection if
that is still in use, to which a client that has forgotten it replies with a
reset.

Numbers a peer must not guess come from SipHash-2-4 under a secret drawn at
boot (`platform/siphash.s`): TCP's initial sequence numbers (RFC 6528: a
clock ticking every 4 us plus the hash of both addresses and ports), the
DHCP transaction id, and the metadata client's port and sequence number.
The secret comes from `RNDR` where the CPU has it (Graviton3 and 4), else
from a hash of the timer's jitter around memory accesses, the boot and
wall-clock times and the card's address (Graviton2, which has no `RNDR`);
the console says which (`net: keys from RNDR`). Once the bearer token is
known, it is hashed into the TCP keys as well. SipHash is a keyed hash, not
encryption; the image has no other cryptography.

DHCP answers count only with our transaction id, our card's address in
`chaddr` and a server identifier; an ACK or NAK only from the server whose
OFFER was taken (renewals included). The image keeps no ARP cache: it
answers requests for its own address and replies to the address a frame
came from. The one thing it looks up is the metadata client's next hop,
and that reply is taken only while the request is outstanding and nothing
has answered it yet, from the address asked about, naming us as its
target (not a gratuitous announcement) and a unicast address as the
answer; once resolved, later replies, gratuitous or not, do not change it
until the client asks again.

The stack's counters in `nic`, after the six above: `tcp_syn` (SYNs for the
port, repeats included; more than `tcp_accepted` means clients had to
repeat them), `tcp_syn_again` (the SYN of a handshake in progress, again:
the client did not get the SYN-ACK in time), `tcp_synack_again` (SYN-ACKs
sent again by the timer), `tcp_resent` (retransmission timeouts on open
connections), `tcp_given_up` (connections ended by a timer),
`tcp_reset_by_peer`, `tcp_reset_out_of_sequence` (ignored),
`tcp_port_reused`, `tcp_syn_on_open`, `tcp_evicted`, `tcp_syn_cookies_sent`,
`tcp_syn_cookies_accepted` (connections opened by a cookie),
`tcp_syn_cookies_waiting` (segments of cookie clients dropped without a
reset until a record frees or the first one comes again), and three about the
polling itself: `poll_gap_max_ms`, the longest time between two looks at the
card (anything that holds the boot core shows here: the engine between two
polls, a console that does not take bytes), `poll_gaps_over_1s`, and
`rx_burst_max`, the most frames found waiting at one look (32 is the limit
per look). A request that took seconds with `tcp_syn` equal to
`tcp_accepted`, nothing sent again and no poll gap did not lose its time in
the image.

`tls_gave_up_no_memory`, `tls_gave_up_no_random_number` and `tls_gave_up_other`
count the connections that the HTTPS code had to end: it can't go on without
memory or random numbers, or after a fault of its own. The next client isn't
affected.

When the server resets a connection, the console says so, for the first 16
after a start: `tcp: reset sent: client port 51234, connection open, timeout`.
The last words are the reason: `its client did not take the answer in time` and
`its request did not come to its end in time` are the image's own time limits.
It names the client's port, not its address, because the cloud keeps the
console. If a client reports a reset and there is no line with its port, and
there are fewer than 16, something between it and the image sent the reset.

| cloud | card | state |
|---|---|---|
| AWS | ENA | `platform/ena.s`; runs on c7g |
| QEMU, KVM hosts | virtio-net (modern PCI) | `platform/virtio_net.s` |
| Google Cloud (Arm machine types take gVNIC; virtio-net is not offered there) | gVNIC | `platform/gvnic.s`; runs on c4a-standard-4 |
| Azure | netvsc on VMBus (the SR-IOV function beside it, Mellanox or MANA, is not used) | `platform/vmbus.s`, `netvsc.s`; runs on Standard_D2pls_v5 |

A VMBus device is not on a PCI bus: `vmbus.s` connects to the host, lists
the offered channels and opens one (two ring buffers in guest memory);
`netvsc.s` is the driver on top. Another VMBus device needs only the channel
functions (`vmbus_find`, `vmbus_open`, `vmbus_write`, `vmbus_peek`,
`vmbus_next`), as `hv_ic.s` shows in 200 lines.

## AWS

What the image finds on a Graviton instance (c7g.xlarge and c7g.16xlarge):

| | QEMU virt | EC2 c7g |
|---|---|---|
| boot | UEFI (AAVMF) | UEFI, the default boot mode on Graviton |
| disk | NVMe, read through the firmware | EBS as NVMe, read through the firmware |
| console | PL011 named by the SPCR | 16550 with byte registers at 0x90a0000 (SPCR interface type 0) |
| exception level | EL1; EL2 with `virtualization=on` | EL1 (`.metal` types are not tried) |
| cores | PSCI, conduit from the FADT | PSCI, conduit from the FADT; 4 and 64 cores started |
| interrupt controller | GICv2 or GICv3; unused | unused: everything is polled |
| PCI | ECAM from the MCFG table | ECAM at 0x20000000 from the MCFG table: one entry with buses 0 to 255.  A c8g has three (bus 0, 1 to 35, 36 to 42) |
| network | virtio-net | ENA 1d0f:ec20 at 00:05.0, both BARs assigned by the firmware.  On a c8g at 27:00.0, behind three bridges |
| IOMMU | none, or SMMUv3 disabled | IORT present, no SMMU in front of the ENA function |
| TX queue | | low-latency queue, 32 entries (the first of: LLQ 32, LLQ 256, host memory 32, host memory 256) |
| firmware network stack | present after `ConnectController` on every handle | absent (`SNP no, TCP4 no`); the image does not use it |
| model file | 20 MB and 644 MB synthetic | Qwen3-0.6B Q8_0, 643 MB, to Qwen3-8B Q4_K_M, 5.03 GB in two parts (m7g.large) |

The ENA driver is written from the Linux headers and iPXE's polled driver
(sources named in `platform/ena.s`). Two paths in it have not met hardware
that needs them: placing a BAR the firmware left unassigned, and the SMMU
bypass entry.

### EC2 scripts (`scripts/baremetal/`)

Run from a workstation with the AWS CLI; settings in `config.sh` (region,
`TIE_MODEL_KEY` of the `.asmbin` in the bucket). The account's own settings
(`AWS_PROFILE`, `TIE_BUCKET`, the `TIE_LAUNCH` script for helper instances) come
from the environment or from a `config.local.sh` beside it that is not in
the repository; the Azure scripts take `TIE_SUBSCRIPTION` the same way. Ids of what exists are kept in `.state/`, results in
`out/`. `TIE_MODEL_KEY` is given to `1-upload-source.sh`, which records it and
the model id the API reports (the file name without `.asmbin`, or
`TIE_MODEL_NAME`); the later steps read them from the state. `TIE_RIG=<name>` keeps
a second set (`.state-<name>/`, `out-<name>/`) for another model beside the
first:

    TIE_RIG=q4k TIE_MODEL_KEY=in/<q4_k model>.asmbin ./1-upload-source.sh
    TIE_RIG=q4k ./2-make-ami.sh && TIE_RIG=q4k ./3-launch.sh c7g.xlarge && TIE_RIG=q4k ./5-http-test.sh
    TIE_RIG=q4k ./7-coldstart.sh c7g.xlarge 3 && TIE_RIG=q4k ./6-cleanup.sh

    cd scripts/baremetal
    TIE_MODEL_KEY=in/<model>.asmbin ./1-upload-source.sh   # git archive HEAD + LLM.CFG (trace=1, random token) to S3
    ./2-make-ami.sh                                    # helper builds, writes an EBS volume; snapshot; AMI
    ./3-launch.sh c7g.xlarge                           # instance from the AMI, port 8080 open to this address only
    ./4-console.sh 10                                  # poll the serial console into out/console-<id>.txt
    ./5-http-test.sh                                   # /healthz, /v1/models, chat (plain and streamed)
    ./6-cleanup.sh                                     # terminate, deregister, delete snapshots / volume / group

- `2-make-ami.sh` starts an arm64 Amazon Linux 2023 helper with
  `helper-userdata.sh` as user data (through `$TIE_LAUNCH TYPE arm64 FILE`, or
  `TIE_HELPER_ID=` for one started by hand). The helper needs S3 read and write
  on the bucket; all EC2 calls are made from the workstation. On the helper:
  build the image natively, run the ENA model test, record what the Linux
  binary prints for `TIE_PROMPT` / `TIE_MAX_TOKENS` with the same model
  (`expected.txt`), build `disk.img`, `dd` it to the volume the script
  attaches. The helper also packs its own ACPI tables and the ACPI lines of
  its kernel log into `out/acpi-tables.tgz` (the DSDT shows where the stop
  signal of that instance type comes from).
- `5-http-test.sh` passes only if the completion's content equals
  `expected.txt` byte for byte.
- The image has no SSH and no key pair. A power-off inside the instance
  (also `POST /v1/internal/poweroff`) terminates an instance started by
  `3-launch.sh` (`--instance-initiated-shutdown-behavior terminate`).
  `6-cleanup.sh --keep-ami` keeps the AMI for another `3-launch.sh`.
- What AWS doesn't say is gone stays written down in `.state/`: `6-cleanup.sh`
  then ends with an error, and you run it again. It has to be the same
  `AWS_PROFILE` and `AWS_REGION` as before. The scripts don't start a second
  instance or image while the first is written down.
- The first boot of each new instance reads its volume from the snapshot, about
  10 to 22 MB/s: 4 to 9 minutes for a 5 GB model
  ([above](#models-of-4-gib-and-more)).

Measurements ([Cold start, against Linux](#cold-start-against-linux)):

    ./7-coldstart.sh c7g.xlarge 3        # bare-metal AMI: launch, restart, 256-token requests
    ./8-linux-baseline.sh c7g.xlarge 3   # the same for Amazon Linux 2023 + server/ + the same engine and model

- `7-coldstart.sh` (`coldstart.py`): N fresh launches timed from
  `run-instances` to state `running`, to the first 200 from `/healthz` and
  to the first completed chat completion (polled every 150 ms; the time to
  `running` is a column of its own, so provisioning is not counted as boot).
  Then N stop / start cycles of one instance, timed the same way from
  `start-instances`. Each stop is a plain `stop-instances`, timed until
  state `stopped`; an instance not stopped after `STOP_TIMEOUT` seconds
  (default 120) is stopped with `--force`. The row records the time and
  which it was (`stop_s`, `stop_kind`). Then `REBOOTS` (default N)
  `reboot-instances` calls on the same instance: seconds until it stops
  answering, until `/healthz` answers from a new boot, and to a completion
  (rows of kind `reboot`; `result` says whether it rebooted, was left
  stopped and had to be started, or never went away). Around every stop and
  reboot a connection waits on `/v1/internal/power/event`: the image's
  answer is the row's `event` column (`power button -> poweroff`), its
  source the `power_source` column. The serial console is polled while the
  instance runs (a stopped instance returns none); its `power:` lines go to
  `console_power_lines`, the text to `out/stop-console-<type>.txt`. Then N
  requests of 256 generated tokens, and the image's own figures from
  `/v1/internal/boot`.
- `8-linux-baseline.sh`: a helper instance installs the Go server, the
  Linux engine and the model as a systemd service enabled at boot
  (`linux-userdata.sh`); an AMI is made from it, so the measured boots
  install nothing. Same launch / restart / request timings on the same
  instance type. The thread count is the engine's own rule on both sides
  (every usable core, at most 64) and is recorded for both. Memory:
  `MemTotal - MemAvailable` of the whole system and the resident size of the
  two processes, read from a small service on port 8081, next to what the
  bare-metal image reports. The first boot of a launch from the baked AMI
  includes cloud-init's first-boot work, as for any AMI; a restart does not.
- Both append to `out/coldstart.csv`; `summary.py` prints medians,
  `memory.py` the memory comparison. Everything the two scripts start is
  terminated and the baked AMI and its snapshots are deleted before they
  return; `6-cleanup.sh` removes anything an interrupted run leaves.
- `coldstart.py url` and `bench` have been run against a QEMU guest.

Cost, at on-demand prices of about $0.15/h (c7g.xlarge), $2.3/h
(c7g.16xlarge) and $0.07/h (c7g.large helper), from memory, not looked up:

| run | c7g.xlarge | c7g.16xlarge |
|---|---|---|
| AMI build and one test round (scripts 1 to 6) | under $0.10 | about $0.40 |
| `7-coldstart.sh TYPE 3` (about 20 instance-minutes) | about $0.05 | about $0.80 |
| `8-linux-baseline.sh TYPE 3` (helper 15 minutes, then about 20 instance-minutes) | about $0.07 | about $0.80 |

What the console shows, in order, and what a stop at each point means:

| last line seen | meaning |
|---|---|
| nothing | the AMI did not boot: boot mode, GPT or ESP |
| `acpi: SPCR ...`, `leaving boot services`, then nothing | the platform console does not work: compare the SPCR line with `platform/console.s`; `uart=8250:ADDR` or `8250w:ADDR` in `LLM.CFG` overrides it |
| `platform: EL1, N cpus, ...` | console, page tables and core discovery work |
| `engine: ..., threads N` | cores started (PSCI) and the model loaded |
| `pci: ...` lines | what the bus holds; the ENA function is `1d0f:ec20` or `ec21` |
| `smmu: ...` | whether an SMMU is in front of the card and what was done |
| `ena: admin command refused, status N`, then two hex lines | the command and the device's completion, 64 bytes each; the image then says `no network` |
| `ena: up ...`, `dhcp: ...`, `net: address ...` | the card sends and receives |
| `http: listening on A.B.C.D:8080`, `boot ms since entry: ...` | ready |

## Azure

Azure's ARM64 VMs (Cobalt 200: Dpsv7, Dplsv7; Cobalt 100: Dpsv6, Dplsv6, Epsv6; Ampere: Dpsv5, Dplsv5)
are generation 2 Hyper-V guests. The code was written from the sources named
below and against a model of the host written from the same sources
(`make test-hyperv-a64`). It runs on Cobalt 200 (Standard_D2ps_v7 and D2pls_v7,
NVMe disk), where every release boots it with a real model, and on
Standard_D2pls_v5 (Ampere, SCSI disk), whose first run is under
[Verified on hardware](#azure-standard_d2pls_v5). What that run did not
cover is listed at the end of this section.

What differs from AWS, and what the image does about it:

| | EC2 c7g | Azure ARM64 (from the sources; *seen*: observed on Standard_D2pls_v5) |
|---|---|---|
| hypervisor interface | none needed | Hyper-V: found by the FADT's hypervisor vendor identity `MsHyperV`; hypercalls are SMCCC calls through HVC (function id 0x46000001, control word in x1) [1]; *seen* |
| devices | PCI (ECAM from the MCFG) | VMBus channels (*seen*: 12 offered); no PCI bus unless a virtual function is attached (*seen*: no MCFG table) |
| network | ENA | netvsc: NVSP + RNDIS on a VMBus channel [4]; `platform/netvsc.s`; *seen* |
| interrupts | none taken | none taken: VMBus messages are read from the SynIC message page with SINT2 in polling mode, ring buffers are read directly (below); *seen*: the polling bit was accepted and messages arrived |
| console | 16550 at the SPCR's address | PL011 at 0xEFFEC000, named by the SPCR (a Linux boot log of an Azure ARM64 VM shows `ACPI: SPCR: console: pl011,mmio32,0xeffec000,115200` [6]); without an SPCR the image takes that address on Hyper-V. *Seen*: SPCR interface type 3 at 0xeffec000 |
| cores | PSCI, HVC, MADT | the same; *seen*: 2 of 2 cores started |
| clock | generic timer | generic timer; Hyper-V virtualizes it (Linux uses it there since 5.15 [7]); *seen* |
| RAM | from the UEFI memory map | from the UEFI memory map; RAM starts at address 0 there [6] (the allocator never hands out address 0) |
| disk | NVMe, read through the firmware | SCSI or NVMe (v6 and v7 sizes are NVMe-only [8]), read through the firmware: the firmware that loaded `BOOTAA64.EFI` from the volume has the file protocol on it. *Seen* with both |
| stop request | ACPI power button (PL061 pin) | no ACPI button: a message on the VMBus shutdown channel [5]; `platform/hv_ic.s`, polled like the other sources. *Seen*: the channel opens; a request arriving on it has not been confirmed |
| restart request | the power button, as for a stop | the same channel with other flags: the image resets (PSCI `SYSTEM_RESET`) |
| Secure Boot | off | must be off (security type Standard): the image is not signed |

### How it works without interrupts

- **Hypercalls** (`hv_call.s`, `vmbus.s`). The guest OS id register is
  written first; synthetic registers are read and written with the fast
  forms of `HvGetVpRegisters` / `HvSetVpRegisters` [1].
- **Messages.** The image gives the hypervisor a message page (SIMP), enables
  the SynIC, and sets SINT2, the source VMBus uses, to *polling*: the TLFS
  describes that bit as unmasking the source without generating an interrupt
  [2]. A VMBus control message then appears in slot 2 of the page; the image
  copies it, clears the slot's type and writes the EOM register, which lets
  the next message in. If the hypervisor refuses the polling bit, or no
  answer arrives in polling mode, SINT2 is unmasked the ordinary way: the
  hypervisor then raises an interrupt nobody takes (the CPU's interrupts stay
  masked and the GIC is not programmed), and the message is in the page all
  the same. So no interrupt handler exists in either case. The vector field
  of SINT2 is the interrupt number of the `VMBUS` device in the DSDT, or 18.
- **VMBus** [3]. `INITIATE_CONTACT` with protocol 5.3, 5.2, 5.1, 5.0, 4.0,
  3.0 in turn; `REQUESTOFFERS`; one `OFFERCHANNEL` per device. A channel's
  two ring buffers are described to the host by a GPADL (page frame numbers
  in a `GPADL_HEADER` and `GPADL_BODY` messages) and opened with
  `OPENCHANNEL`. The host is told about new data with `HvSignalEvent` when
  the ring was empty, and when it waits for room (`pending_send_sz`). In the
  other direction nothing is needed: the host's write index is read.
- **netvsc** [4]. NVSP version 6.1 down to 1; a 2 MiB receive buffer and a
  512 KiB send buffer, each named by a GPADL; RNDIS `INITIALIZE`, the MAC
  address by `QUERY`, the packet filter by `SET`. A frame is copied into a
  section of the send buffer; received frames are copied out of the receive
  buffer and each transfer is acknowledged.
- **Stop.** `power.s` opens the shutdown channel at boot when it finds
  Hyper-V and reads it every 5 ms. A channel that the host takes back is
  given up, and one that it offers later is opened. The request is answered (the host waits
  for the answer), then the image stops as on the other platforms:
  `/v1/internal/power` reports the source as `hyperv`, the event route
  answers with request `Hyper-V shutdown` (action `poweroff`) or
  `Hyper-V restart` (action `reset`).
- **DHCP.** On the Azure run the address arrived 6 s after the card was up:
  the server answered the fourth DISCOVER, and the image then repeated an
  unanswered DISCOVER only every 2 s. Nothing in the image explains the
  first three: the packet filter is set before the first DISCOVER, the
  receive ring is read continuously while waiting, and against the host
  model frames pass in both directions right after the probe. Whether the
  three frames were dropped on the way out or the virtual network was not
  ready for a VM that asks 0.1 s after its entry point is not known. The
  image now repeats after 0.25, 0.5 and 1 s, then every 2 s, prints which
  DISCOVER was answered, and `netvsc.s` prints the media state RNDIS reports
  at the probe and every status indication (media connect / disconnect), so
  a run shows which it is. In the two runs since, the first DISCOVER was
  answered and the media was connected at the probe; the wait has not been
  seen again and its cause is not known.

### The accelerated path is not used

With accelerated networking a second device appears beside the synthetic
one: an SR-IOV virtual function (Mellanox, or MANA on newer hosts). The image
has no driver for either and does not need one:

- Microsoft's description of accelerated networking [9]: the synthetic
  interface always exists; a VM whose image lacks the driver for the virtual
  function keeps working through the synthetic interface (at its lower
  speed on Mellanox hosts); and while the function is absent traffic flows
  through the synthetic interface without disruption.
- In the protocol the guest moves the data path: Linux sends NVSP
  `SWITCH_DATA_PATH` only once its VF driver is up (`netvsc_vf_changed` ->
  `netvsc_switch_datapath` [4]). The image never sends it, leaves the SR-IOV
  capability bit of `SEND_NDIS_CONFIG` clear, and only reports a VF
  association the host announces.
- `3-launch.sh` creates the network interface with accelerated networking
  off, so no function is attached at all. What the host does with
  accelerated networking on and this image is not known.

### Azure scripts (`scripts/baremetal/azure/`)

Run from a workstation with the Azure CLI signed in (`AZURE_CONFIG_DIR`,
`TIE_SUBSCRIPTION`, `TIE_LOCATION`, `TIE_RG`, `TIE_VM_SIZE` in `config.sh`). Every `az` call
names the subscription; the profile's default is not changed. Everything is
created in one resource group with a name of the run's own (`TIE_RG`, a hyphen and
16 hex digits) and the run's number as a tag, and `6-cleanup.sh`
deletes that group and no other. Names of what exists are kept in `.state/`, results in
`out/`. `TIE_ARCH=x64` does the same with the x86-64 image
([BAREMETAL-X86.md](BAREMETAL-X86.md#phase-8-hyper-v-azure)): built with
`make baremetal-image-x86`, an x64 disk, the sizes `Standard_D2s_v7`,
`D2as_v7`, `D2s_v5`, `D2as_v5` (the v6 and v7 sizes get the NVMe disk
controller). `TIE_CVM=1` runs the x86 confidential VM image
([BAREMETAL-X86.md](BAREMETAL-X86.md#the-confidential-vm-image)): built with
`make baremetal-image-x86-cvm` (`LICENSES_DIR=dir` puts its `BUILD.JSON` on
the volume), always with the token in the user data, the sizes
`Standard_DC2as_v5`, `DC2ads_v5` (`TIE_VM_SIZE=Standard_DC2es_v6` for Intel TDX,
`TIE_LOCATION=westus`); `3-launch.sh` makes a Compute Gallery
image definition of security type `ConfidentialVMSupported` in the rig's
group and boots a confidential VM from it (guest state encrypted, vTPM on,
Secure Boot off).

    cd scripts/baremetal/azure
    ./0-check.sh                               # read-only: account, resource providers, sizes offered in the region, vCPU quota
    TIE_IMAGE_ENGINE=echo ./1-make-vhd.sh                # build the image (no model), LLM.CFG with trace=1 and a random token, fixed VHD
    ./2-upload.sh                              # resource group, storage account, VHD as a page blob
    ./3-launch.sh                              # ARM64 generation 2 disk from the VHD; VM of the first offered size; port 8080 open to this address only
    ./4-console.sh                             # serial log into out/console-<vm>.txt, screenshot into out/screen-<vm>.bmp
    TIE_IMAGE_ENGINE=echo ./5-http-test.sh               # /healthz, /v1/models, chat (plain and streamed)
    ./7-stop-test.sh                           # az vm stop / start / restart, with a waiter on the image's power event route
    ./6-cleanup.sh                             # delete the resource group; waits until it is gone

- `1-make-vhd.sh` builds with the local toolchain (`TIE_BUILD=make`) or in a
  linux/arm64 container (`TIE_BUILD=docker`, the default on macOS), or takes a
  ready `disk.img` as its argument. With the inference engine:
  `TIE_MODEL=/path/x.asmbin ./1-make-vhd.sh`, and `5-http-test.sh` without
  `TIE_IMAGE_ENGINE=echo`; `TIE_EXPECTED=file` makes it compare the answer with the Linux
  binary's (`../out/expected.txt` of the EC2 rig is that file for the same
  model, prompt and length). `vhd.py` writes the fixed-size VHD: the image
  padded to whole MiB and the 512-byte footer, as
  `qemu-img convert -O vpc -o subformat=fixed,force_size` does.
- `3-launch.sh [SIZE]` does not make an image resource: it makes a managed
  disk from the VHD (`--hyper-v-generation V2 --architecture Arm64`) and
  attaches it as the OS disk. A disk attached that way is "specialized":
  Azure does not wait for a guest agent, which the image does not have. For
  a v6 size the disk is marked as supporting NVMe and the VM gets the NVMe
  controller [8]. Accelerated networking is off, the security type is
  Standard, boot diagnostics go to the rig's storage account. Another
  launch: `6-cleanup.sh --keep-image`, then `3-launch.sh` again.
- `0-check.sh` shows whether the resource providers `Microsoft.Compute`,
  `Microsoft.Storage` and `Microsoft.Network` are registered (on a new
  subscription they were not, and creating the storage account failed with
  `SubscriptionNotFound`; the script prints the command that registers one)
  and which sizes the region offers to the subscription. A trial
  subscription was refused every v6 (Cobalt) size in westus2 and offered v5
  and v7. `3-launch.sh` without an argument takes the first offered size of
  `TIE_VM_SIZES` (Standard_D2pls_v6, then Standard_D2pls_v5: 2 vCPU and 4 GiB
  each). The release's own script, `scripts/dist/boot-azure.sh`, uses the v7
  sizes (Cobalt 200).
- `TIE_HTTPS=1` is for an image with HTTPS of its own, as the released ones are.
  Give it to `1-make-vhd.sh`, which writes it down for the later steps. The
  token then goes only to the key that the machine's serial log names (the
  Google Cloud scripts do the same).
- `7-stop-test.sh` (`stoptest.py`) decides whether Azure's stop and restart
  reach the image, without the serial log: around `az vm stop` and
  `az vm restart` a connection waits on `GET /v1/internal/power/event`. An
  answer is the image saying what it was asked and what it will do; no
  answer before the VM is gone means the VM was stopped without the image
  being told. It also records when `/healthz` stops answering, when `az`
  returns, when `/healthz` is back, and the serial log before, during
  (polled: Azure starts the log again at each boot) and after, in
  `out/stop-test-<vm>.json` and `out/stop-console-<vm>-*.txt`.
- The resource group `NetworkWatcherRG`, which Azure creates by itself with the
  first virtual network of a region, stays. It costs nothing, and other
  networks may use it.
- Each script can be run twice: what exists is kept or reported. When Azure
  doesn't say clearly whether the group exists or whose it is, nothing is made
  or deleted. A group that an older version of these scripts made has no number:
  delete it by hand.

Cost, at pay-as-you-go prices of about $0.07/h for a 2 vCPU size, from
memory, not looked up: one round of scripts 0 to 7 keeps the VM for 10 to 20
minutes, about $0.03 with the disk, the public address and the storage
account. A trial subscription pays it from its credit. Nothing is billed
after `6-cleanup.sh` has reported the group deleted.

What the serial log shows, in order, and what a stop at each point means:

| last line seen | meaning |
|---|---|
| nothing in the serial log | the firmware did not start the image (boot mode, Secure Boot, disk controller, GPT or ESP), or it runs and the console is not where the SPCR says. `out/screen-<vm>.bmp` tells them apart: the lines the image prints through the firmware (`acpi: SPCR ...`, `leaving boot services`) are on the display if the image started. Then `uart=pl011:EFFEC000` in `LLM.CFG` |
| `platform: EL1, N cpus, ...` | console, page tables and core discovery work on Hyper-V |
| `hyperv: hypercall refused, status N` | the first hypercall (guest OS id) failed: the calling convention is not what `hv_call.s` does |
| `hyperv: host 10.0.26100, vp 0, sint2 vector 18` | hypercalls work; the SynIC registers were accepted (`, no polling mode` in that line: the polling bit was refused) |
| `vmbus: no message in polling mode, SINT2 unmasked` | no answer came in polling mode; the image went on with the source unmasked |
| `vmbus: no answer to INITIATE_CONTACT` | the message page stays empty either way: SIMP / SINT2 handling is wrong for this host |
| `vmbus: the host accepts none of the protocol versions` | every version was refused |
| `vmbus: version 5.3, 12 channels` | the bus is connected (with `trace=1`: one line per message and per channel, with its type GUID) |
| `power: Hyper-V shutdown channel` | GPADL and channel open work (the shutdown channel is the first one opened); `power: no Hyper-V shutdown channel`: they do not, or the host offers none |
| `engine: ..., threads N` | cores started (PSCI) and the model loaded |
| `netvsc: the channel did not open`, `... page list`, `... NVSP ...`, `... refused the receive or send buffer`, `RNDIS initialization failed` | the step of `netvsc.s` that failed; the image then says `no network` |
| `netvsc: up, nvsp 6.1, receive 1170 x 1792, send 85 x 6144, media connected` | NVSP and RNDIS are up, the MAC address is read (the media state is new since the Azure run) |
| `net: netvsc, mac ...`, then no `net: address` | frames do not get out or in: the ring or send-buffer path, or the packet filter |
| `net: address 10.0.0.4 ... (the DHCP server answered DISCOVER number N)` | the address is configured; N above 1 means earlier DISCOVERs went unanswered |
| `http: listening on A.B.C.D:8080`, `boot ms since entry: ...` | ready |
| `power: Hyper-V shutdown: stop requested`, `power: off` (after `az vm stop`) | the shutdown channel delivers the request; `power: Hyper-V restart: reboot requested`, `power: reset` after `az vm restart`. Azure's serial log starts again at each boot, so these lines are easily lost: `7-stop-test.sh` asks the image instead |

### Not tested on Azure, and limits

- Cobalt 100 (the v6 sizes): the subscription used is not offered them.
  Cobalt 200 (v7) and Ampere (v5) run.
- A restart request as such: Azure's restart reached the image as a
  shutdown request, so the `Hyper-V restart` path (action `reset`) has run
  against the host model only.
- The fallbacks the run did not need: SINT2 without the polling bit, VMBus
  versions below 5.3, NVSP below 6.1, the console default without an SPCR.
- Accelerated networking left on.
- The host taking the channel away and offering it again (`RESCIND`), as
  host servicing or a live migration may do: the image does not follow it
  and would lose the network until restarted (the x86 confidential VM image
  follows it for the shutdown channel only). Sub-channels are not used.
- The other integration channels (heartbeat, time synchronization, key-value
  exchange) are not opened: Azure will not show a guest agent or heartbeat.
- A confidential VM (SEV-SNP, TDX: shared-memory conversions, paravisor) is
  not supported on ARM; the x86 image has an SEV-SNP build
  ([BAREMETAL-X86.md](BAREMETAL-X86.md#the-confidential-vm-image)).
- Sustained traffic on netvsc: the run was one round of `5-http-test.sh`.

Sources:

1. Linux `arch/arm64/hyperv/mshyperv.c`, `hv_core.c`,
   `arch/arm64/include/asm/mshyperv.h`, `hyperv-tlfs.h` (v6.6): detection,
   `HV_FUNC_ID`, register numbers, hypercall forms.
2. Hypervisor Top-Level Functional Specification, "Inter-partition
   communication" (message page, EOM); the polling bit as quoted from TLFS
   5.0c in Linux commit 538f127cd3bc ("x86/hyper-v: Add polling bit to
   hv_synic_sint").
3. Linux `drivers/hv/hv.c`, `connection.c`, `channel.c`, `channel_mgmt.c`,
   `ring_buffer.c`, `include/linux/hyperv.h`.
4. Linux `drivers/net/hyperv/hyperv_net.h`, `netvsc.c`, `rndis_filter.c`,
   `netvsc_drv.c`, `include/linux/rndis.h`.
5. Linux `drivers/hv/hv_util.c` (`shutdown_onchannelcallback`).
6. A published kernel log of an Azure ARM64 VM (Ubuntu 6.5.0-1025-azure,
   openbenchmarking.org system log 2411290-NE-VIRTUALMA50): SPCR line and
   SRAT memory ranges.
7. linux-kernel, Michael Kelley, 2021-12-08, "RE: HYPVER-V/arm64 guest on
   win11/8cx based laptop dead hang": the 5.15 code relies on Hyper-V's
   virtualization of the generic timer.
8. Microsoft Learn, "FAQ for remote NVMe disks" and the Dpsv6 / Dplsv6
   size pages: generation 2 only, `Interfaces: NetVSC, ConnectX, MANA`,
   accelerated networking "Supported", NVMe marking of an OS disk
   (`supportedCapabilities.diskControllerTypes`).
9. Microsoft Learn, "How Accelerated Networking works in Linux and FreeBSD
   VMs".
## Google Cloud

Booted on c4a-standard-4 with the model-free engine and with real weights
([Google Cloud C4A](#google-cloud-c4a)). This section says what was read in
which source, what was then seen, and what is still assumed.

### What a Google Cloud Arm instance is

| | source | |
|---|---|---|
| network card | Google's "Using Google Virtual NIC" | Arm instances must use gVNIC (PCI `1ae0:0042`); machine series from the third generation on offer nothing else |
| machine series | Google's general-purpose machine pages | C4A (Axion, Neoverse V2) and N4A (Axion, Neoverse N3): Hyperdisk only, NVMe only. T2A (Ampere Altra): Persistent Disk, NVMe, no virtio-net |
| boot | iPXE's `contrib/cloud/gce-import`; `gcloud compute images create` reference | a custom image is given `--architecture ARM64 --guest-os-features UEFI_COMPATIBLE,GVNIC`; iPXE's arm64 image is imported that way |
| disk image | Google's "Manually import boot disks" | a raw file named `disk.raw`, a whole number of GB, in a gzip tar archive made with `--format=oldgnu` |
| stop | Google's "Suspend, stop, or reset" | the guest gets the ACPI G2 soft-off signal and 120 s (Spot: 30 s) before the stop is forced |
| console | | `gcloud compute instances get-serial-port-output` shows serial port 1 |

Not found in any source; seen on C4A (c4a-standard-4 booting the image,
c4a-standard-1 running Debian 12 for `8-facts.sh`, us-central1-a):

| | seen |
|---|---|
| console | SPCR interface type 3: a PL011 at 0x09000000. `platform/console.s` uses it as found |
| stop signal | the DSDT has a Generic Event Device (`ACPI0013`) with a 32-bit event register at 0x09080000, bit 1 notifying a power button (`PNP0C0C`), bit 2 a sleep button (`PNP0C0E`), bit 3 a hardware error device: QEMU `virt`'s device at QEMU's address. No PL061. `platform/power.s` finds it (`power: ACPI event register at 0x0000000009080000`) and a stop request arrives there as the power button |
| PCI | ECAM at 0x3f000000, buses 0 to 15; gVNIC `1ae0:0042` revision 3 at 00:00.0 with both BARs assigned (registers 0x10200000, doorbells 0x10100000, 1 MiB); the boot disk is an NVMe function `1ae0:001f` |
| interrupt controller | an ITS in the MADT (translation register 0x08090040); 9 MSI-X vectors on the gVNIC function |
| gVNIC queue formats | option ids 3, 4, 5, 6, 9, 10, 11, 14: GQI-QPL and DQO-RDA, not GQI-RDA or DQO-QPL. 4 TX and 4 RX queues, rings of 1024, 8 event counters, MTU 1460. Linux 6.1 on the same series runs DQO-RDA (`Driver is running with DQO RDA queue format`) |
| firmware | no network protocols left behind (`SNP no, TCP4 no`); boots the GPT disk with one FAT32 EFI system partition from a Hyperdisk |
| DHCP | answered at once: 10.128.0.2, mask 255.255.255.255, gateway 10.128.0.1 |

Not seen yet: a model file read from the Hyperdisk, N4A and T2A, more
than 4 cores.

`8-facts.sh` of the scripts below starts an Arm Linux instance of the same
cloud and saves its ACPI tables, the gVNIC function's configuration space
and the kernel's `gve` lines.

### gVNIC driver (`platform/gvnic.s`)

Written from the Linux `gve` driver's headers (registers, admin commands,
descriptors: `gve_register.h`, `gve_adminq.h`, `gve_desc.h`,
`gve_desc_dqo.h`), the kernel's `gve.rst`, and iPXE's polled driver
(`src/drivers/net/gve.c`), whose commit messages record what its author
found by experiment on Google Cloud. One TX and one RX queue, polled, 32
transmit and 64 receive buffers of 2048 bytes, frames copied in and out.

The device has two queue formats, GQI (in order, big-endian) and DQO (out
of order, little-endian), each with buffers named by offset into registered
pages (QPL) or by address (RDA). The device descriptor lists the
combinations it offers. All four are implemented; the first of GQI-QPL,
GQI-RDA, DQO-QPL, DQO-RDA that the device offers and that starts is used
(iPXE's order: a polled driver gets GQI completions without any interrupt
machinery). If that format starts and DHCP then gets no answer, the next
one is tried. `gvnic=` in `LLM.CFG` names one format instead.

On C4A that order picks GQI-QPL, which works there, while Linux picks
DQO-RDA from the same two. DQO-RDA is the format every Linux guest uses on
that host and the only one some newer machine types offer, so it is the
one more likely to stay. Forced with `gvnic=dqo-rda` it comes up on C4A,
with an address 1 ms after the card (so the MSI-X arrangement below does
its work on Arm) and 380 ms sooner than GQI-QPL, whose bring-up registers
page lists. It has lost one request through an IAP tunnel and none in the
305 after it ([Google Cloud C4A](#google-cloud-c4a)). GQI-QPL stays first
for now.

In DQO a transmit buffer is named to the device by a tag made of its number
and a count of its uses. A buffer whose packet got a "miss" completion and
no second one within 1 s (Linux waits as long), or no completion within
5 s, is taken back; a completion for an earlier use is ignored and counted.
The counters are in `/v1/internal/boot` (`nic`): frames, receive
completions dropped by reason (the first four of each kind also on the
console), transmit buffers in flight, miss, late and missing completions,
re-arms, restarts.

| | from | |
|---|---|---|
| reset and admin queue through the page register, 64 commands in one page, polled event counter | iPXE; `gve.rst` | read |
| every event counter the device has is handed over | iPXE (queue creation fails otherwise on larger types) | read |
| 64 receive buffers | iPXE (fewer lose packets on some types) | read |
| DQO: MSI-X enabled with vectors that lead nowhere, both queue interrupts re-armed while polling | iPXE (the device holds completions back until it asserts an interrupt) | read; done there on x86 with a memory address as the target. Here the target is the ITS translation register named by the MADT, which nothing has enabled. On C4A, DHCP was answered 1 ms after the card came up |
| DQO receive doorbell moved in steps of 8 buffers | Linux (`GVE_RX_BUF_THRESH_DQO`: "HW requires this value to be at least 8"); iPXE moves it by one | read |
| the device reset under the driver (live migration): checked once a second, queues rebuilt | iPXE's watchdog | read |
| MTU from the device descriptor; TCP segment size follows it | Linux | read. Google's networks default to an MTU of 1460 (from memory) |
| which formats a machine type offers | | C4A: GQI-QPL and DQO-RDA (seen). N4A, T2A: **not known**. iPXE reports types that offer DQO-RDA only |

### Google Cloud scripts (`scripts/baremetal/gcp/`)

Run from a workstation with `gcloud`; defaults in `config.sh`
(`TIE_ZONE`, `TIE_BUCKET`, `TIE_NETWORK`, `TIE_HELPER_TYPE`).
Names of what exists are kept in `.state/`, results in `out/`.
`TIE_ARCH=x86_64` takes the x86-64 image: an `X86_64` image, on virtio-net
machine types (`n2-standard-2`) and gVNIC ones (`c3-standard-4`,
`c4-standard-4`; [BAREMETAL-X86.md](BAREMETAL-X86.md#phase-7-second-half-gvnic-on-google-clouds-newer-x86-machine-types)).

    cd scripts/baremetal/gcp
    ./0-check.sh c4a-standard-4                        # changes nothing: account, APIs, network, machine type, quota
    TIE_IMAGE_ENGINE=echo ./1-prebuilt.sh                        # build the disk image (or TIE_MODEL=/path/x.asmbin, or a disk.img as argument); pack, upload, image
    ./3-launch.sh c4a-standard-4                       # instance from the image, no external address
    ./4-console.sh 10                                  # poll the serial console into out/console-<name>.txt
    ./5-http-test.sh                                   # through an IAP tunnel: /healthz, /v1/models, chat (plain and streamed)
    ./9-soak.sh 300                                    # 300 requests, one connection each; the image's counters
    ./7-stop.sh                                        # stop (timed, the image's answer kept), start, wait for /healthz
    ./6-cleanup.sh                                     # instances, firewall rule, image, the run's objects, the bucket
    ./8-facts.sh c4a-standard-1                        # separate: what an Arm Linux instance shows of its hardware

- Account settings are not in the repository: `PROJECT` (required) and
  `CLOUDSDK_CONFIG` (default: gcloud's own) come from the environment or
  from `config.local.sh` beside `config.sh`, which git ignores. The bucket
  is `llm-asm-bm-<project>` unless `TIE_BUCKET` says otherwise.
- `1-prebuilt.sh` without an argument builds the disk image from the
  checked-out tree, with the local toolchain (`TIE_BUILD=make`) or in a
  linux/arm64 `debian:bookworm-slim` container (`TIE_BUILD=docker`, the default
  on macOS), with a random token and `trace=1`; `TIE_GVNIC=dqo-rda` adds
  `gvnic=`. With `TIE_MODEL=` it also runs the Linux binary on `TIE_PROMPT` /
  `TIE_MAX_TOKENS` for `out/expected.txt`. The container path has not been run.
- `9-soak.sh N` sends N requests, each on its own connection, reports any
  that got no answer in 15 s or took more than 2 s, with the time the
  handshake took and the local port, and prints the `nic` member of
  `/v1/internal/boot`. Through the tunnel it measures the tunnel as well.
- `1-prebuilt.sh` takes the `disk.img` of `make baremetal-image-a64` (any
  engine). `pack.py` (python3 only, so it runs on macOS) pads it to whole
  GiB, writes the backup GPT at the new end and packs it as `disk.raw` in a
  GNU-format tar.gz; the result was checked with `sgdisk -v` and booted
  under QEMU. `TOKEN=` is the `api_key=` of the image's `LLM.CFG`;
  `TIE_EXPECTED=file` is what the Linux binary prints for `TIE_PROMPT` /
  `TIE_MAX_TOKENS` with the same model. Without `TIE_EXPECTED` the HTTP test only
  asks for an answer.
- The run id is kept until `6-cleanup.sh`; every name is
  `llm-asm-bm-<run>...` and carries the label `rig=llm-asm-baremetal`.
- `3-launch.sh` gives the instance no external address (organisations may
  forbid them), no service account and no SSH key, leaves Secure Boot off
  (the image is not signed) and picks the boot disk type by series
  (Hyperdisk Balanced; Persistent Disk on T2A). Its firewall rule admits
  35.235.240.0/20, the range IAP TCP forwarding connects from, to the HTTP
  port of the instance's network tag. `TIE_EXTERNAL_IP=1` gives an external
  address instead and opens the port to the workstation's address only.
- `5-http-test.sh` and `7-stop.sh` reach the instance at its external
  address if it has one, and otherwise open `gcloud compute
  start-iap-tunnel` to `127.0.0.1:18080` (`TIE_TUNNEL_PORT`) and close it
  again. If another program has that port, they stop: the token goes only
  through the tunnel that they opened. IAP does not know a new instance for some seconds (error 4047, met
  on the first run) and refuses while the guest does not listen (4003):
  both are tried again for 2 minutes (`TUNNEL_WAIT`). The owner account of
  the project could open the tunnel without further roles. If the tunnel
  does not open, gcloud's message is printed and the network lines of the
  serial console are shown instead.
- `7-stop.sh` keeps a connection waiting on `/v1/internal/power/event`
  while it stops the instance: the image's answer (`out/stop-event.json`)
  is the record that it saw the request, the console's `power:` lines the
  second source. Then it starts the instance and times the way back to
  `/healthz`; through the tunnel that time includes IAP's delay.
- `8-facts.sh TYPE` starts a stock Debian 12 arm64 instance with no
  external address and no service account whose startup script
  (`facts-startup.sh`, nothing installed) prints to the serial console: the
  kernel's console, ACPI and `gve` lines (the queue format Linux chose),
  the PCI functions, the gVNIC function's configuration space, and the
  SPCR, DSDT, SSDTs, MADT, IORT, MCFG and FADT as gzip + base64. The script
  saves that as `out/facts-TYPE.txt`, decodes the tables into
  `out/facts-TYPE/` and deletes the instance (which also deletes itself
  after 30 minutes).
- Building in the cloud instead: `TIE_MODEL=/path/x.asmbin ./1-upload-source.sh`
  and `./2-make-image.sh` in place of `1-prebuilt.sh`. A Debian helper
  (default Compute Engine service account, given access to the bucket)
  builds natively, runs the driver tests, records `expected.txt` and packs
  the image. It installs packages and so needs an external address, which
  an organisation policy refused; it has not run.
  The model is in the bucket under its SHA-256 (`in/<sha256>.asmbin`), and
  the helper takes no other bytes.
- Each script skips what this run has made already, so a second run does no
  harm. Something of the same name that the run didn't make ends the script.
  Every instance is created with `--max-run-duration` (`TIE_MAX_RUN`, 2 h):
  Compute Engine deletes it then, whatever the workstation does.
- `6-cleanup.sh` closes a tunnel left open, deletes by recorded name alone,
  and the bucket only if the rig created it. `--keep-bucket` keeps
  the bucket for the next run; `--keep-image` also keeps image and run id
  for another `3-launch.sh`.

Cost, from price lists on the web, not from a bill: c4a-standard-4 about
$0.18/h, c4a-standard-1 about $0.045/h. One round (a test instance for 20
minutes, 10 GB of disk for that time, the image and its archive until
cleanup) stays under $0.10; `8-facts.sh` a cent or two.

What the console shows, in order, and what a stop at each point means
(the lines before `gvnic:` are those of [AWS](#aws)):

| last line seen | meaning |
|---|---|
| nothing, or firmware lines only | the image did not boot: image features, GPT or ESP; Secure Boot on |
| `acpi: SPCR ...`, `leaving boot services`, then nothing | the platform console does not work: `uart=` from the SPCR line |
| `pci: ...` lines without `1ae0:0042` | no gVNIC function: the instance was not given `nic-type=GVNIC` |
| `gvnic: FAILED: a BAR is not assigned` | the firmware left the card unconfigured; `pci_bar_fix` (as for ENA) would be the next step |
| `gvnic: no MSI-X capability ...` or `... MSI-X left off` | DQO will run with late completions (see below) |
| `gvnic: FAILED: no device description after 3 tries` | reset or admin queue: the register dump lines above it show how far it got |
| `gvnic: options offered ... <bits>` | bit 2 GQI-RDA, 3 GQI-QPL, 4 DQO-RDA, 7 DQO-QPL: what this machine type has |
| `gvnic: admin command refused, status ...`, then a hex dump | the command the device did not take, 64 bytes; `queue format did not start` follows and the next format is tried |
| `gvnic: up, queue format X, ...` | queues exist in format X |
| `net: no DHCP answer in 20 s; frames sent N, received 0` | nothing comes back in this format; `gvnic: nothing received ...` and the next format follow |
| an address only after 10 s or more, slow answers, in a DQO format | completions arrive in batches: the MSI-X arrangement does not work on this machine |
| `http: listening on A.B.C.D:8080`, `boot ms since entry: ...` | ready |
| `gvnic: the device was reset by the host; starting it again`, `gvnic: up again` | a live migration (or other reset) was survived |

## Verified on hardware

Times taken from outside are single requests from a workstation over the
internet (on Google Cloud, through an IAP tunnel), end to end: rough
figures, not benchmarks.

### AWS

us-west-2, real Qwen3-0.6B Q8_0 weights (643 MB), AMI built by
`scripts/baremetal/`.

| | c7g.xlarge (Graviton3, 4 vCPU) | c7g.16xlarge (Graviton3, 64 vCPU) |
|---|---|---|
| Boot to the engine | EL1, 4 cores, 7380 MiB free, 3 engine threads | EL1, 64 cores, 128340 MiB free, 32 engine threads |
| Console | 16550 at the SPCR's address | same |
| ENA | low-latency TX queue of 32 entries; RX queue; DHCP | same |
| `5-http-test.sh`: `/healthz`; `/v1/models` 401 without the token, 200 with it; chat completion equal to the Linux binary's answer byte for byte (25 prompt + 48 completion tokens); streamed completion ending in `[DONE]` | pass | pass |
| One request, end to end | 25 prompt + 63 completion tokens in 0.86 s | 22 prompt + 256 completion tokens in 1.10 s |

### Models on the image

c7g.xlarge, 3 engine threads, medians of 3, each file the image's only
model:

| | Qwen3-0.6B Q8_0 `.asmbin` | stock `Qwen3-0.6B-Q8_0.gguf` | stock `Qwen3-1.7B-Q4_K_M.gguf` |
|---|---|---|---|
| `5-http-test.sh`: completion equal to the Linux binary's answer on the same file | pass | pass | pass |
| model file | 613 MiB | 609 MiB | 1056 MiB |
| loaded | 613 MiB (643538944 bytes) | 614 MiB (643870720) | 1197 MiB (1255772160) |
| memory in use | 1075 MiB (engine 450 MiB) | 1076 MiB | 1659 MiB |
| file read / whole load step, one boot | 4876 / 4977 ms | 28763 / 28930 ms | 13594 / 15918 ms |
| image listening after its entry, the same boot | 6511 ms | 7459 ms | 51759 ms |
| launch to the first completion (listening) | 22.50 s (17164 ms) | 26.95 s (20979 ms) | 34.17 s (27665 ms) |
| stop, start to the first completion (listening) | 9.91 s (4081 ms) | 10.07 s (4507 ms) | 16.81 s (10294 ms) |
| reboot to `/healthz` | 8.84 s | 9.47 s | 15.17 s |
| 25 prompt + 63 completion tokens, end to end | 0.87 s (100.8 tokens/s) | 0.90 s (103.8 tokens/s) | 2.12 s (40.6 tokens/s) |
| plain stops / reboots | 3 of 3 / 3 of 3 | 3 of 3 / 3 of 3 | 3 of 3 / 3 of 3 |

- Real Qwen3-0.6B exported as Q4_K (423 MB) also gives the Linux binary's
  answer: 25 + 63 tokens in 0.74 s (106.6 tokens/s) against 0.92 s for
  Q8_0, and listening 2.5 s after its entry on a stop and start against
  4.1 s.
- The first read on a freshly launched instance varies widely: 4.9 to
  28.8 s for the 0.6B files, 13.6 to 51.6 s for the 1.7B file. After a stop
  and start it is steady (listening after 4.1 to 4.5 s, 10.3 s for the 1.7B
  file). A fresh launch reads a volume just made from a snapshot. Whether
  the loader's many positioned reads make that first read slower than one
  read of the whole file is not known. From a volume read before they cost
  what the firmware's walk along the file's cluster chain costs, from its
  start each time the loader goes back: Qwen3-4B Q4_K_M on m7i.large read at
  105 MB/s with 4 KiB clusters and at 152 MB/s with the 32 KiB ones
  `mkimage.sh` now makes (one boot each; the whole file in one read: 140).
- The Q4_K_M file takes 141 MiB more in memory than on disk: its Q6_K
  tensors become 8-bit at load ([MODELS.md](MODELS.md#q4_k_m-files)), about
  2.3 s of the load step on one core.
  (Measured before December 15, 2026. Exact mode now also keeps a Q6_K
  copy of those tensors for generating, which the load step lays out for
  the mode before the engine starts, [EXACT.md](EXACT.md): more memory,
  not measured on the image. The released arm64 images run `--fast`; the
  amd64 ones run exact mode, `scripts/dist/raw-image.sh`.)

Files of eight families, booted once on each architecture (m7i and m7g, one disk image
with both boot files, exact mode, a first launch from a new snapshot): eleven requests (system messages,
several turns, thinking, streaming, sampling, `json_object`) answered as the Go server answers
them with the Linux binary on the same file, refusals included (Mistral's template takes no
system message). The memory is what the model and the engine use at `ctx_len=2048`, which was the default then.

| | size | file, MiB | m7i: listening, memory | m7g: listening, memory |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | large | 610 | 6.5 s, 2499 MiB | 8.1 s, 2679 MiB |
| Qwen2.5-0.5B-Instruct Q8_0 | large | 644 | 8.4 s, 933 MiB | 6.8 s, 1109 MiB |
| Llama-3.2-1B-Instruct Q8_0 | large | 1260 | 8.7 s, 1874 MiB | 10.3 s, 2048 MiB |
| Phi-4-mini-instruct Q4_K_M | large | 2376 | 35.7 s, 3570 MiB | 25.4 s, 5192 MiB |
| Nemotron-3-Nano-4B Q4_K_M | xlarge | 2706 | 48.4 s, 7819 MiB | 32.3 s, 5388 MiB |
| Granite-4.0-H-Micro Q8_0 | xlarge | 3240 | 40.0 s, 4123 MiB | 34.3 s, 4259 MiB |
| Mistral-7B-Instruct-v0.3 Q4_K_M, in two parts | xlarge | 4170 | 61.4 s, 7050 MiB | 47.5 s, 8178 MiB |
| Gemma-4-E2B-it Q8_0, in two parts | xlarge | 4737 | 66.0 s, 5521 MiB | 66.9 s, 4906 MiB |

Not booted on hardware: gpt-oss, DeepSeek-R1, SmolLM2, Granite 3 and 4.1 / 4.2, Qwen3-Next, Qwen3-MoE
(generated files under QEMU, `make test-baremetal-chat-a64`, `-x86`; DeepSeek-R1 in `test-chat-*` only).

### What the load step saves

c7g.xlarge, Qwen3-0.6B Q8_0, medians of 3. Before the load step the
firmware read the whole file and the engine then made its own copy of the
weights, so both were resident.

| | whole file read | load step |
|---|---|---|
| memory in use | payload 613 MiB + 1066 MiB (engine 1054 MiB) = 1679 MiB | loaded 613 MiB + 462 MiB (engine 450 MiB) = 1075 MiB |
| model file read inside the firmware / whole load step | | 4757 ms / 4858 ms |
| 25 prompt + 63 completion tokens, end to end | 0.89 s (98.4 tokens/s) | 0.86 s (102.8 tokens/s) |

Console line: `memory bytes: payload 0, loaded 643473408, page tables
2105344, engine 472518656, in use besides payload and loaded 484622336`.
`python3 memory.py - out/boot-c7g.xlarge.json` prints it.

The commands:

    cd scripts/baremetal
    TIE_MODEL_KEY=in/<model>.asmbin ./1-upload-source.sh
    TIE_MODEL_KEY=in/<model>.asmbin ./2-make-ami.sh
    ./3-launch.sh c7g.xlarge
    ./4-console.sh 10
    ./5-http-test.sh
    ./6-cleanup.sh --keep-ami
    ./7-coldstart.sh c7g.xlarge 3
    ./6-cleanup.sh

### Cold start, against Linux

Medians of 3 (`7-coldstart.sh`, `8-linux-baseline.sh`), Qwen3-0.6B Q8_0.
Times are from the API call to the answer, taken from a workstation over
the internet. Linux is Amazon Linux 2023 with the engine, the Go server and
the model in the AMI, started by systemd; both sides run the same number of
engine threads. The image here read the whole file (memory as in the left
column above); launch times include instance provisioning, which varies.

c7g.xlarge, 3 engine threads:

| | bare metal | Linux |
|---|---|---|
| launch to `/healthz` | 14.8 s | 25.6 s |
| launch to the first completion | 15.5 s | 50.0 s (33.7 to 55.4 s) |
| stop, start to `/healthz` | 8.7 s | 10.1 s |
| stop, start to the first completion | 9.4 s | 15.2 s |
| 25 prompt + 63 completion tokens, end to end | 0.89 s (98.4 tokens/s) | 0.91 s (97.0 tokens/s) |
| memory in use | 1679 MiB | 971 MiB (`MemTotal - MemAvailable`; engine resident 790 MiB, page cache 733 MiB) |

c7g.16xlarge, 32 engine threads:

| | bare metal | Linux |
|---|---|---|
| launch to `/healthz` | 15.4 s | 22.3 s |
| launch to the first completion | 15.7 s | 32.7 s |
| stop, start to `/healthz` | 9.0 s | 9.7 s |
| stop, start to the first completion | 9.3 s | 14.4 s |
| 25 prompt + 63 completion tokens, end to end | 0.34 s (257.2 tokens/s) | 0.34 s (254.9 tokens/s) |
| `stop-instances` to `stopped` | 7.3 s | 17.2 s |
| memory in use | 1681 MiB | 2145 MiB (`MemTotal - MemAvailable`; engine resident 790 MiB, page cache 733 MiB) |

The image listens 9.7 s after its entry on a launch and 4.1 s after a stop
and start; all but about 0.24 s of that is the firmware reading the model.

### Stop and reboot requests

c7g.xlarge (`7-coldstart.sh`), two images (Q8_0 and Q4_K weights), 3 stops
and 3 reboots each:

| | result |
|---|---|
| source the image finds | PL061 at 0x09030000, power button pin 3, sleep button pin 4 |
| `stop-instances` without `--force` | 6 of 6 reached `stopped`, in 7.0 to 13.7 s (median 8.1 s); the image reported `power button -> poweroff` each time |
| `reboot-instances` | 6 of 6 rebooted: the request arrives on the power button, the image powers off 1.6 to 1.9 s later and EC2 starts it again; `/healthz` answers 6.2 to 11.5 s after the request |
| power off without a request | none seen |

The image's answer on `/v1/internal/power/event` is the record of each
request: the EC2 console returns the image's `power:` lines only now and
then.

### Google Cloud C4A

us-central1, c4a-standard-4 (Axion, 4 vCPU), images made by
`scripts/baremetal/gcp/1-prebuilt.sh`, no external address, HTTP through an
IAP tunnel. The model-free engine is `BM_ENGINE=echo`.

| | GQI-QPL (the driver's choice), model-free | DQO-RDA (`gvnic=dqo-rda`), model-free | GQI-QPL, Qwen3-0.6B Q8_0 (643 MB) |
|---|---|---|---|
| Boot | EL1, 4 cores, 16352 MiB free; PL011 console from the SPCR | same | same; 4 cores, 3 engine threads; payload 613 MiB + 1066 MiB in use |
| Listening, ms after the image's entry | 487 | 103 | 4774 and 4851 (two boots), of which 4.2 s is the firmware reading the model (147 MiB/s) |
| `5-http-test.sh`: `/healthz`; `/v1/models` 401 without the token, 200 with it; chat completion; streamed completion ending in `[DONE]` | pass | pass | chat completion equal to the Linux binary's answer in 7 of 7 rounds; see below for requests lost |
| `9-soak.sh`, one connection per request | 300 of 300, none slower than 2 s | 300 of 300, none slower than 2 s | 100 of 100 |
| Counters after the soak (`nic` in `/v1/internal/boot`) | 310 connections accepted, no frame dropped, no bad checksum, nothing refused | the same; no stale or miss completion, no buffer taken back | 109 accepted, no drop |
| Stop request (`7-stop.sh`) | seen: the image answered the waiting connection `"request":"power button","action":"poweroff"`, source the event register at 0x09080000; `TERMINATED` 17 s after the request | seen, `TERMINATED` after 19 s | seen, 18 s |

Requests lost: with the model, 3 of the 35 test requests got no answer, all
in the first round through a newly opened tunnel and none of them in the
image's HTTP log. On DQO-RDA one request of five got no answer before the
transmit-buffer timeouts went into the driver, and none in 305 since.
Whether the driver or the tunnel lost them is not known.

Not run there: a timed cold start (the tunnel's delay is in every figure
taken from outside) and an instance with an external address.

### Azure: Standard_D2pls_v5

westus2, Standard_D2pls_v5 (Ampere Altra, 2 vCPU, 4 GiB, SCSI disk
controller, generation 2, security type Standard, accelerated networking
off).

| | |
|---|---|
| Console | PL011 at 0xeffec000 (SPCR interface type 3) |
| Hyper-V | host 10.0.26100; hypercalls; SINT2 in polling mode (vector 18); no interrupt taken |
| VMBus | version 5.3, 12 channels offered; shutdown channel and network channel opened |
| Boot to the engine | EL1, 2 cores, 4064 MiB free; no PCI (no MCFG table) |
| netvsc | NVSP 6.1; receive buffer 1170 sections of 1792 bytes; 85 send sections of 6144 bytes; MAC read |
| DHCP | address from 168.63.129.16 on the first DISCOVER in two runs; in a third, after four DISCOVERs (bound 6.1 s after entry, [Azure](#azure), DHCP) |

| | model-free engine | Qwen3-0.6B Q8_0 (643 MB, real weights) |
|---|---|---|
| Image built by | this project's build, passed to `1-make-vhd.sh` as `disk.img` | `1-make-vhd.sh` in a `debian:bookworm-slim` arm64 container |
| Engine | 2 threads | 1 thread (2 cores), 3450 MiB free |
| Listening after the image's entry | 125 ms | 12.9 s, of which 12.7 s is the firmware reading the model (48 MiB/s) |
| `azure/5-http-test.sh` | pass (the echo engine answers the prompt in upper case) | pass; the chat completion equals the Linux binary's answer on Graviton3 |
| `az vm stop` (`7-stop-test.sh`) | the image answered `Hyper-V shutdown -> poweroff` 1.3 s after the command; `/healthz` gone after 2.3 s; `az` returned after 33.8 s | 1.7 s; 2.9 s; 31.7 s |
| `az vm restart` | arrives as `Hyper-V shutdown -> poweroff` too (42.6 s after the command); Azure starts the VM again; `az` returned after 72.2 s | 16.1 s; `az` returned after 41.8 s |
| Memory in use | | payload 613 MiB + 1068 MiB |

The serial log Azure keeps shows no `power:` request lines; the image's
answer on `/v1/internal/power/event` is the record.

## Verified under QEMU

`qemu-system-aarch64` 8.2 (TCG) with AAVMF 2024.02, synthetic models
(`make test-baremetal-a64` and the targets in
[TESTING.md](TESTING.md#bare-metal-image)). TCG is emulation: none of this
measures speed.

| | result |
|---|---|
| Console output against the Linux binary, exact and fast builds, 2 Qwen3 Q8 models x 3 prompts x {1, 4} cores x {GICv2, GICv3, EL2} | 36 boots per build, generated bytes identical |
| The model check (`make test-baremetal-verify-a64`): Qwen3 Q8, Q4_K and GGUF models with their check files, the engine's kernels and a forced interleaved layout, blocks of 4 KiB and 8 MiB; the last 75% zeroed, one byte flipped, the check file cut short, changed or made for another model, the model cut short, no check file, `verify=0`, the three states in `/v1/internal/boot` | verified boots give the Linux binary's bytes; each damaged case stops the boot with its own line and `[exit 2]` |
| The same for Q4_K and Q4_0 weights and for Qwen3.5 (`.asmbin` v3), fast build, 1 and 4 cores; Q4_K and Qwen3.5 also on the exact build | identical |
| HTTP against `server/` driving the Linux binary (fast build, 4 cores), on a Qwen3 model and on a Qwen3.5 model: 36 chat requests (plain, streamed, sampling, history, system role, content parts, escapes, thinking, refusals) and the other routes | same status, content, finish reason, usage, error type / code / param |
| HTTP server alone: 200 kB body, oversized body, request in 7-byte pieces, 6 clients at once, client gone mid-stream, idle connection, curl with `Expect: 100-continue`, curl streaming, bearer token, static address, `/v1/internal/boot` | pass |
| `BM_ENGINE=echo`, 4 cores: parallel-for pool, 119 kB answer, 1.5 MB event stream | pass |
| Requests at once (`make test-baremetal-multi-a64`, `tests/multi_test.py`), shipped image, 4 cores, `slots=4`, `queue_size=4`: 8 requests (plain and streamed, greedy and seeded sampling, history, thinking, UTF-8) one at a time, then all at once, staggered 0.15 s, and 4 of them twice side by side; 4 streams together; `/healthz`, `/readyz` and `/v1/models` during a 300-token answer; 11 requests at once; clients gone while running and while waiting; a Q4_K model (one slot); with the echo engine a client that never reads (1 MB stream) and one that reads 16 kB every 50 ms | every answer the bytes it had alone (id and created aside), chunk for chunk; every stream's first token before any stream's end; health checks answered in 0.03 s or less; the first 8 answered, 3 refused with 503 `queue_full` and `Retry-After`; the others answered and every slot free again, 499 logged; the Q4_K model one slot, its requests in turn and each its own answer; the reader that never reads costs the others nothing and is reset after 10 s (`tcp_given_up`), the slow one gets every byte |
| Kept prompts (the same test, `kept`), generated Qwen3 and Qwen3.5 files, `slots=4`: a chat, two chats in turns, a second question about a long text; another `prompt_cache_key`; `prompt_cache=key` without a token; `prompt_cache=of` | every answer that of the prompt read whole (`Cache-Control: no-cache`), `cached_tokens` a multiple of 128; 0 with another key; only with a key of 32 characters or more; the start stops with a line |
| TCP against a peer driven by hand over a QEMU socket network (`make test-baremetal-tcp-a64`, `tests/tcp_test.py`): 400 connections in a row, SYN-ACK lost, SYN twice, handshake ACK lost, 20 connections reset after the SYN-ACK, 12 SYNs never followed up, a port used again while its old connection lingers or is open, 40 answers reset by the client, 8 clients gone after their request, 24 connections at once, 6 connections opened while the engine answers | pass; before the fixes the image answered no SYN after 8 reset or abandoned handshakes and ignored a SYN on a lingering connection's port |
| 16550 console code on a QEMU `pci-serial` card | same bytes as the Linux binary |
| Synthetic model of Qwen3-0.6B's shape and size (644 MB; 664 MB disk image, 3 GiB guest, 2 cores) | identical to the Linux binary |
| ENA driver against a device model (`make test-ena-a64`): every admin command, TX / RX / LLQ descriptor and ring step decoded with layouts transcribed from the Linux headers; the model refuses malformed queue creations and drives each rung of the TX queue ladder | pass in 4 modes |
| gVNIC driver against a device model (`make test-gvnic-a64`; `qemu-aarch64`, no system emulation): probe with a model configuration space (MSI-X table writes, with and without an ITS or the capability), reset and admin queue hand-over, every admin command and TX / RX descriptor decoded with layouts transcribed from the Linux headers, in GQI-QPL, GQI-RDA, DQO-QPL and DQO-RDA; rings wrapped several times; DQO completions out of order, twice, or naming no buffer; frames marked bad, oversized or in two buffers; a format that does not start; no answer from the network; a device reset by the host in mid-run; a device left configured, or left running, by someone else | pass in 24 modes, the DQO ones with completions held until the interrupt is re-armed, packets the model never completes and completions that arrive late; bugs planted in the driver (23 in the first version, 5 in the DQO additions) were each caught by the test of the time |
| TCP segment size from the card's MTU, virtio-net with the MTU set to 1460 by hand (one run, packet capture) | MSS 1420 offered, no IP packet over 1460 bytes in a 54 kB answer |
| `pci_bar_size` on QEMU's NVMe and virtio-net functions (one run by hand) | 16 KiB, 4 KiB and 16 KiB as QEMU defines them; command register and BARs unchanged afterwards |
| IORT lookup of the SMMU in front of a PCI function (`-M virt,iommu=smmuv3`) | finds it; SMMU disabled there, so no bypass is written |
| An image with the prompt: console fallback without a network card, prompt loop with typed input | works |
| An image without it (`make test-baremetal-defaults-a64`, `-x86`): no card; `onexit=reboot`; a card that gets no address; an address that comes late; `mode=console` | the reason and `[exit 4]`, off or started again; asks on first; serves; refused, `[exit 2]` |
| Stop request (`make test-baremetal-power-a64`): `system_powerdown` over QMP with the server idle, on the event register (`virt`: GICv2 / GICv3, EL1 / EL2) and on the PL061 pin (`virt-4.1`: GICv2 / GICv3, EL2); at the console prompt; `power=off`, `power=ged:`, `power=pl061:`, wrong addresses | powers off within 0.1 s of the request; ignored with `power=off`; a wrong address is reported and the image runs on |
| Stop in the middle of an answer, real engine, plain and streamed, EL1 and EL2: `stop_ms` 60000, 300, 0 | the answer runs to its end, or is cut `stop_ms` after the request with fewer tokens, `finish_reason` `"length"` and a complete body; power-off follows at once; a new connection in between is refused |
| Stop while the client of a 1.7 MB event stream has stopped reading (`stop_ms` 500) | off after 0.6 s |
| `POST /v1/internal/poweroff`: no `api_key=` configured, wrong token, `GET`, right token (with `onexit=halt`) | 403, 401, 405, 200 and power-off |
| The table scan as a Linux program (`make test-power-scan-a64`) on 15 tables built by the test: QEMU's two layouts, the Graviton3 layout (pins 3 and 4, power and sleep button, a Generic Event Device with interrupts only), the buttons, pins and methods in other orders, EisaId `_HID`s, `_Lxx` methods, scoped Notify targets, tables with nothing usable; and on the DSDT of a c7g.large | the pin of the `PNP0C0C` device is the power button in every order; c7g.large: PL061 at 0x09030000, power button pin 3, sleep button pin 4 |
| PCI layouts as a Linux program (`make test-pci-a64`): a c7g's one MCFG entry, a c8g's three with the card on bus 39, entries in another order, one that doesn't begin with bus 0, two segments with the same bus numbers and an SMMU in front of one of them, broken entries, more entries than there is room for, no table | every function is found once; the card's bridge, BARs and SMMU are its own; nothing outside the windows is read |
| Sleep button (QEMU's button wired to the sleep pin by `power=pl061:0x9030000,5,3`): default, `sleep_button=reboot`, `sleep_button=ignore`; `POST /v1/internal/reboot` | power-off; reset and listening again; nothing; reset and listening again |
| `GET /v1/internal/power`, the `power` member of `/v1/internal/boot`, and a client waiting on `/v1/internal/power/event` through each of the above; a third waiter; no token | source and pins as configured; the waiter gets the request and the action before the machine goes; 503; 401 |
| `scripts/baremetal/coldstart.py restart --reboots` against a stand-in `aws` command that drives a QEMU guest: plain stop, forced stop, a reboot that powers the guest off, a hard reset, a reboot that is not seen | each recorded as what it was, with the image's event where there was one |
| Synthetic model of Qwen3-0.6B's shape with Q4_K projections (424 MB, `make test-baremetal-big-q4k-a64`) | identical to the Linux binary |
| Hyper-V code against a model of the host (`make test-hyperv-a64`): hypercalls, SynIC registers and message slot, VMBus versions 5.3 / 5.1 / 4.0, offers, GPADLs of 8 to 512 pages, channel open, both rings wrapped twice in each direction (8200 frames out, 15000 and more in), NVSP 6.1 / 5 / 1, RNDIS, send-section and ring back pressure, 12 kinds of malformed input, VF announcement, shutdown and restart requests through `power.s` down to the PSCI call and the object `/v1/internal/power` returns | pass in 6 host variants; five planted bugs (ring trailer, GPADL message size, RNDIS data offset, receive-buffer bound, missing signal to a waiting host) each failed it |
| Linux binaries, which load through the same loader, against the binaries built before it: exact build on the 87 fixture files, fast build on 24 models with every kernel forced | same stdout, stderr and exit code |
| Token from the instance metadata (`make test-baremetal-md-a64`, `tests/md_test.py`): a stand-in for each cloud's metadata service on the host, reached through QEMU's user network with `metadata=` and `metadata_addr=`, checking paths and headers as the services do; IMDSv2 and the IMDSv1 fallback, Azure's base64, Google's with a 112 kB chunked answer; `TIE_API_KEY` over `api_key=`, no `TIE_API_KEY` with and without `api_key=`, an empty and an invalid `TIE_API_KEY`, a refused connection, a service that accepts and never answers, no ARP answer, a 300 kB answer, non-base64 Azure data, HTTP 500, `metadata=off`, virtio-net without `metadata=` | 17 boots: the right token only, `/healthz` open, power routes closed without a token, console line as above, the token never on the console |
| Memory protection (`make test-baremetal-wx-a64`), EL1 and EL2: stores into code and constants, branches into bss, heap and stack, recursion past the main stack and past a second core's stack | permission faults at the named addresses for the stores and branches, a translation fault in the guard page for the recursion; no fault in a control case that reads code and constants and writes data, heap and stack |
| DHCP and ARP from a hostile neighbour (`make test-baremetal-net-a64`): OFFERs with another xid, another `chaddr`, no server identifier; an ACK and a NAK from another server, an ACK for another `chaddr`; ARP replies for the gateway naming someone else as target, gratuitous (broadcast, target ourselves), from another address, naming a group address, and after the real one | none taken: no REQUEST, no restart, no address bound but the real ACK's; every segment to the metadata service goes to the gateway's real address |
| TCP per-peer cap (`make test-baremetal-net-a64`, `peer`): the default (16) and `tcp_peer_conns=8`; one address opens and holds 4 more connections than the cap; another address; one of the first address's connections ends; then 28 records held, and one more SYN of an address that holds some; then all 32, and one more address | the cap's worth answered, 4 SYNs dropped (no RST, no cookie, `tcp_peer_full`); the other address answered at once; the first address's next SYN answered; with 28 held a cookie for the address that holds some, an answer at once for one that holds none; the last address gets a cookie and is answered once a record frees |
| the same cap over connections that are closing (`closing`): 16 answered and closed by the image, their FIN never acknowledged while the client goes on sending ACKs, and 16 more SYNs from that address; one of the 16 is acknowledged; 11 s later | no SYN answered; another address answered at once; the finished one gives way to the address's next connection; all given up after 10 s |
| TCP per-peer cap from the user data (`make test-baremetal-md-a64`, `tcp_*`): `TIE_TCP_PEER_CONNS=8`, `TIE_ALLOW_UNPROTECTED_TCP=1` over `tcp_peer_conns=4`, `TIE_TCP_PEER_CONNS=99` over `tcp_peer_conns=8`, `TIE_ALLOW_UNPROTECTED_TCP=0` over `allow_unprotected_tcp=1`, `tcp_peer_conns=0` and `allow_unprotected_tcp=1` without user data | the console line and `X-TIE-TCP-Peer-Cap` say 8, off, 8 (with a note), 16, 16 (with a note), off; `/readyz` says `ready; tcp per-peer cap off` when off; with 8, the ninth connection from one address waits until one of the eight closes; off, a thirteenth is answered |
| SYN flood (`make test-baremetal-net-a64`): 40 handshakes nobody finishes, then a client; made-up cookies and a cookie brought back on another port; a SYN with MSS 1000 through a cookie; 3000 SYNs from as many ports in 1.3 s, then a client | the client is answered through a cookie; RST for the others and no connection; segments of at most 536 bytes; the client gets in on its second SYN, an ordinary request answered at once afterwards |
| Keyed numbers (`make test-baremetal-net-a64`): SipHash-2-4 on the 64 reference vectors (test image); initial sequence numbers of 64 connections from one peer with `RNDR` and on a Neoverse N1 model without it, the same peer and port again, two boots without `RNDR` | the reference values; all 64 different, no constant step, each bit set in 20 to 44 of 64; a little ahead with the 4 us clock; unrelated across boots |
| Sources assemble with clang | yes |

The load step (`make test-baremetal-load-a64`; the rows above pass with it too):

| | result |
|---|---|
| Generated bytes of the image against the Linux binary built before the loader existed: Qwen3 Q8_0 (v1, v2), Q4_K, Q4_0, Q4_0 embedding, Qwen3.5, 1 and 4 cores | identical |
| The same with the kernels forced through `engine_args=` (`il16sdot` + `q4il`, `il8mmla` + `q4r1`, `r1legacy`), so every interleaved layout is written by the load step | identical |
| A model file cut to two thirds; a file that is no model | the Linux binary's error line, `engine_load failed`, `[exit 2]` |
| `engine_args=--kernel nosuch` | left to the engine: whole file in memory, the engine's own message |
| Synthetic model of Qwen3-0.6B's shape and size (644 MB), 2 cores, 3 GiB guest, kernel `il16sdot` (the one a c7g selects) | before: payload 614 MiB + engine 1054 MiB; now: loaded 614 MiB + engine 451 MiB; same generated bytes |
| The same with the kernel QEMU's CPU gets from the table (`r2pf512`, file layout) | before: payload 614 MiB + engine 451 MiB; now: loaded 614 MiB + engine 451 MiB |
| Milliseconds from entry to `engine_ready`, same model, 3 interleaved rounds of the image before and after (emulated, on a shared host: a rough comparison only) | `il16sdot`: before 4768 / 4488 / 4724, now 3148 / 2868 / 3678; `r2pf512`: before 3428 / 3572 / 3412, now 3737 / 3652 / 2218 |

### The model check, measured

QEMU with HVF (`-accel hvf -cpu host`, the host's own cores, not
emulation) on an Apple M5 Max, 4 cores, 6 GiB, the image file in the host's
page cache, five boots each with the check on and with `verify=0`, server
mode. The host was busy with other work (load average about 20 on 18 cores),
so boot-to-boot spread is 20 to 30%; the check's own time is the figure to
read.

| model file | check (hashing, and the blocks read again) | read again | load step, check on / off (median) | listening, on / off (median) |
|---|---|---|---|---|
| Qwen3-1.7B Q8_0 `.asmbin`, 1.84 GB | 86 to 108 ms | 2.2 MB | 840 / 805 ms | 1054 / 1013 ms |
| Qwen3-4B Q4_K `.asmbin`, 2.47 GB | 97 to 114 ms | 2.9 MB | 938 / 952 ms | 1121 / 1150 ms |

That is about 20 GB/s of checking against firmware reads of 3.4 to 7 GB/s
from the page cache. On a cloud disk the firmware reads 17 to 530 MiB/s
([Verified on hardware](#verified-on-hardware)), so the check is under 3% of
the read there. The CRC routine alone, natively on the same CPU: 10 GB/s on
one stream, 25 to 27 GB/s on three; it matched a table-driven CRC32C on
40,000 random lengths and alignments. Not yet timed on Graviton, Ampere or
Cobalt.

## Not tested and limits

- Graviton5 (c9g). Graviton2 and Graviton4 ran on a c6g.large and a c8g.large only, with
  Qwen3-0.6B on December 27, 2026: a start, the proof, an answer and a restart. `.metal`
  instance types (EL2 runs under QEMU only); instance types with an SMMU in
  front of the ENA or with unassigned BARs.
- Sustained load, long uptimes, many clients: under QEMU only (the
  `multi` rows above); not measured on a cloud. Up to `slots=` chat
  requests at once (one for a model without batched decode), `queue_size=`
  waiting, then 503; at most 32 connections are open at once, 16 from one
  address (the TCP per-peer cap); one request per connection, of at most
  1 MiB + 64 KiB (headers and body; 413 past that), whose chat text goes to
  the engine in one frame of up to 1 MiB, as the Linux engines read. With a
  context above 65,536 tokens it's 16 bytes for each token, up to 16 MiB,
  and eight requests above 1 MiB may be there at once (503 past that). One
  client can still take every slot.
- Time limits on a connection, so that one client cannot hold the image
  (`platform/http.s`, `platform/tcp.s`, `platform/api.s`): a request has
  30 s from the moment the server first looks at its connection to arrive
  completely, however it trickles in; a client that leaves the 64 kB send
  buffer full for 10 s in all, but for a second for each 16 KiB that it takes while others
  have a buffer, is reset (nobody else waits for it: its
  answer waits in its own 4 MiB buffer); a connection the server has closed
  is given up 10 s later if the peer has not taken what was queued, or
  after 5 s of silence. A request waiting for a slot has no time limit of
  its own. A flood of SYNs
  holds no records (SYN cookies), and one address holds at most 16 records.
  What they do not prevent: two or more addresses that complete the
  handshake and open again every 30 s still fill the table;
  keep the port reachable only from the load balancer
  ([SECURITY.md](SECURITY.md)).
- [HTTPS](SECURITY.md#https-in-the-image) with a key of the image's own alone,
  never with your certificate. A load balancer in front can have that one.
  Without HTTPS (`make baremetal-a64`, `TIE_NOOS_HTTPS=0`) the bearer
  token crosses the network in clear text. Keep the instance
  in a private network and put the cloud's load balancer in front for
  anything external. The Linux and container builds can terminate TLS themselves
  (`-tls-cert`, `-tls-key`, [server/README.md](../server/README.md#tls)).
- TCP has no congestion control, no out-of-order reassembly and no window
  scaling; packet loss and reordering are untested beyond what the EC2 runs
  met. DHCP renewal has not been observed (it comes at half the lease).
- One real model of 4 GiB or more has been booted, on EC2 only
  ([Models of 4 GiB and more](#models-of-4-gib-and-more)).
- The load step on hardware: c7g.xlarge only, with an `.asmbin`, the stock
  Q8_0 GGUF and a Q4_K_M GGUF. Not run there: other instance types,
  `.asmbin` files with Q4 tensors, Qwen3.5. The first-read time on a fresh
  launch is not understood ([above](#models-on-the-image)).
- The weights are one allocation, so a model needs that much contiguous
  free memory in the firmware's map (the whole-file read needed the same).
- Real weights on the image, on hardware: Qwen3-0.6B Q8_0 and Q4_K,
  Qwen3-1.7B Q4_K_M, Qwen3-4B Q4_K_M. Qwen3.5-4B Q4_K_M under QEMU only
  (its x86-64 image boots on hardware in every release); Q4_0 under QEMU
  on synthetic models.
- Cold-start and Linux-baseline measurements: two instance types
  (c7g.xlarge, c7g.16xlarge), 3 runs each, with the image that read the
  whole file.
- Azure: Standard_D2pls_v5, D2pls_v7, D2ps_v7 and D4ps_v7; no Cobalt 100 size, no
  timing against Linux there.
  The list is in [Azure](#not-tested-on-azure-and-limits).
- Google Cloud: c4a-standard-2 and c4a-standard-4 only, through an IAP tunnel. Not run
  there: N4A and T2A; a live migration; an instance with an external
  address; cold-start timing; a soak longer than 300 requests. Requests
  lost among the first through a new tunnel (3 of 35 with a model, 1 of 5
  on DQO-RDA's first boot) are not explained. The sleep button bit of Google's event register (a suspend
  request, presumably) is reported on the console and not acted on. Of the
  scripts, the helper path (`2-make-image.sh`), the container build, the
  soak and the external-address mode have only met a stand-in for `gcloud`.
  Frames whose TCP checksum the sender left to its card (possible between
  two instances on one host) would be dropped; not looked into.
- More than 64 cores are not used (`MAX_CPUS`, and the engine's 64-thread
  pool).
- The secret of the network stack without `RNDR` (Graviton2) has run under
  QEMU's Neoverse N1 model only, where the timer's jitter is QEMU's; on the
  hardware it is as unpredictable as that hardware's timings, unless a
  bearer token is set, which is hashed in.
- Memory protection ([below](#memory-protection)) has run under QEMU only:
  EL1, and EL2 with the firmware's VHE (`HCR_EL2.E2H`) on. EL2 without VHE,
  which a `.metal` instance's firmware may use, has not run. Memory the
  engine gives back is reused only in stack order.
- Stop and reboot requests on EC2: c7g.xlarge and c7g.16xlarge only. The sleep button's pin
  has not been seen to fire there; it powers the machine off unless
  `sleep_button=reboot`. A stop request raised before the image starts
  polling is seen only if the source still holds it.
- Differences from `server/`: no `/metrics`, no `TIE_REQUEST_TIMEOUT`; the error
  `param` for a bad content part names the message, not the part.
- Console mode keeps no conversation history.
- The token from the instance metadata: every release boots with `TIE_API_KEY`
  in the user data on AWS, Azure and Google Cloud. Not handled: a user data
  that is gzip-compressed or a MIME multipart (a `TIE_API_KEY=` line must be in
  the text as stored), IPv6-only instances. The user data is read once, at
  boot: a new token takes effect when the instance restarts after its user
  data was changed.
