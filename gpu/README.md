# gpu

TIE's GPU engine: what the GPU images are, how to build and run them, and
which part comes from where.

## Ready-made images

They boot straight onto the card: no operating system, no NVIDIA driver to
install, no CUDA.  Qwen3-4B and Qwen3.5-4B (4-bit):

| Cloud | GPU | Image name |
|---|---|---|
| AWS, us-west-2 (owner 035136508051) | A10G (g5) | `tie-<model>-v<version>-amd64-nvidia-ga10x` |
| AWS, us-west-2 | L4 (g6), L40S (g6e) | `tie-<model>-v<version>-amd64-nvidia-ad10x` |
| AWS, us-west-2, from v0.9.1 on | RTX PRO 4500 Blackwell (g7), Qwen3-4B alone; RTX PRO 6000 Blackwell (g7e) | `tie-<model>-v<version>-amd64-nvidia-gb20x` |
| Google Cloud, project `tie-release-images` | L4 (G2) | family `tie-qwen3-4b-q4-k-m-amd64-nvidia-ad10x` or `tie-qwen3-5-4b-q4-k-m-amd64-nvidia-ad10x` |

`<model>` is `qwen3-4b-q4_k_m` or `qwen3.5-4b-q4_k_m`.  From v0.8.3, add `TIE_EXACT=1` to the user data for the same bytes as on a CPU.  They answer one request at a time.  Commands: [Qwen3](https://trustedinference.ai/models/qwen3/#aws-gpu), [Qwen3.5](https://trustedinference.ai/models/qwen35/#aws-gpu).

Larger models, on AWS alone, with the same names.  `tie start aws --gpu MACHINE --model MODEL` starts one, in exact mode, and [checks what it proves](../docs/ATTESTED-GPU.md):

| `<model>` in the name | `--model` | Cards | From |
|---|---|---|---|
| `gpt-oss-20b-mxfp4` | `gpt-oss-20b` | A10G, L4, L40S | v0.8.9 |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `gemma-4-26b-a4b-it` | A10G, L4, L40S; from v0.9.1 on RTX PRO 4500 Blackwell | v0.8.9 |
| `qwen3.8-27b-q4_k_m` | `qwen3.8-27b` | L40S | v0.8.9 |
| `qwen4-35b-a3b-ud-iq4_xs` | `qwen4-35b-a3b` | A10G, L4, L40S | v0.9.0 |
| `muse-glimmer-1.5-30b-q4_k` | `muse-glimmer-1.5-30b` | A10G, L4, L40S | v0.9.0 |

Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies to Muse Glimmer.

From v0.9.0 on they answer with HTTPS on port 8443, and no longer with HTTP on 8080: [how a client knows the key](../docs/build-your-own.md#https-in-a-disk-without-an-operating-system).

## Where the code comes from

Upstream's GPU engine lives in [`../00-engine`](../00-engine), exactly as
upstream has it, so upstream merges take its changes as they come. Nothing
in the CPU engine, the bare-metal platform, the server or the CPU images uses it.

Apple GPUs (M-series, Metal) have their own engine in [`metal/`](metal):
`tie-metal`, a native macOS program in arm64 assembly that drives Metal
through the Objective-C runtime, built with `scripts/metal/build.sh`. It
shares none of the NVIDIA code; design, results and status are in
[`../docs/METAL.md`](../docs/METAL.md).

`upstream/` holds the files it builds against that are not its own:
upstream's `shared/` and `scripts/check_isa.py`, at the commit in
`upstream/COMMIT`. This repository's `shared/` belongs to the CPU engine and has
diverged from upstream's (the GPU engine does not link against it).

- `make gpu` (or `scripts/gpu/build.sh [TARGET]`, default `nvidia-ga10x`):
  the GPU engine's Linux binaries in `build/gpu/TARGET/`, built in a
  staging tree that pairs `00-engine` with `upstream/`. There its reader for
  Qwen4's second file gets bounds (`scripts/gpu/ple_bounds.py`). The binaries are for
  development; no TIE image or package holds them. Give them your own model files only:
  `asm-llm-gpu` and `multi-arch` believe what the header of an `.asmbin` file says, and
  they can miss the most likely token when all scores are below about -10^30, which no
  real model's are. TIE's engines take GGUF files alone on a GPU, and check them; they
  have an argmax of their own. The HTTP server among them,
  `asm-llm-server`, has no login, and all its clients share one prompt cache:
  `cached_tokens` in a reply tells one client what another has asked. Keep it
  on 127.0.0.1, for one user. TIE's server is in [`../server`](../server).
- `scripts/gpu/refresh.sh COMMIT` after an upstream merge: `upstream/`
  from that commit.
- `make test-gpu-separation`: nothing outside the GPU paths names them,
  the container context leaves them out, and the CPU engine and the x86
  bare-metal image build to the same bytes with and without them.
- `make gpu-firmware`: NVIDIA's GSP firmware (`gsp_ga10x.bin`, for Ampere
  and Ada) and NVIDIA's licence, unmodified, in `build/gpu/firmware/VERSION/`.
  `scripts/gpu/firmware.sh` downloads NVIDIA's Linux driver package from
  NVIDIA, checks it and both files against the sizes and sha256 sums in
  [`firmware.pins`](firmware.pins), and extracts them with the package's own
  extractor (`NVIDIA_RUN=` a local copy of the package to skip the download).
  `firmware.sh install ESP` puts the firmware on an image's EFI system
  partition as `/GSP.DAT`, with `/NVIDIA/LICENSE.txt` and a
  `/NVIDIA/README.txt` naming its source; `make test-gpu-firmware` checks that
  on a scratch image. CI caches the checked files per pin set.

## NVIDIA's firmware

The no-OS GPU path boots the card with NVIDIA's signed GSP firmware. It is
NVIDIA's, not this project's: it is never committed here, and it is not under
this repository's MIT licence. NVIDIA's driver licence lets it be
redistributed for use with operating system kernels distributed under an
OSI-approved open-source licence, unmodified and with the licence included,
and it may only be used on NVIDIA hardware. `firmware.sh install` places it
that way: the file is byte-identical to NVIDIA's, and the licence goes on the
same partition. The booter code the loader embeds comes from NVIDIA's
open-source kernel modules, not from this firmware.

## The bare-metal GPU image (BM_GPU)

`scripts/gpu/bm.sh [FAMILY]` builds TIE's x86 bare-metal image with a GPU
engine linked in place of the CPU one: `build/gpu/bm/FAMILY/BOOTX64.EFI`
(`nvidia-ga10x`: A10G, AWS g5; `nvidia-ad10x`: L4 and L40S, AWS g6 and g6e,
GCP G2; `nvidia-gb20x`: RTX PRO 4500 and 6000 Blackwell, AWS g7 and g7e, GCP G4, below; or
`null` for testing without a GPU).
`tie build MODEL.gguf ... --gpu FAMILY[,FAMILY]` (or `--row ROW
--form gpu --gpu FAMILY`) makes the product image: `scripts/gpu/image.sh`
puts that EFI, `LLM.CFG` (no token: `TIE_API_KEY` comes from the instance's
user data), the model with its `MODEL.CRC`, the licences with `BUILD.JSON`
(its `gpu` object: family, EFI sha256, firmware pin) and NVIDIA's firmware
on one GPT disk. It takes the GGUFs of the families with a graph program
("What the images serve", below); the manifest's `gpu` object names the
program. They run on TIE's op runtime; a Qwen3.5 file its program does not
serve (projections of types the sm86 pack has no layout for) runs on
upstream's Qwen3.5 engine, which only an image for such a file carries. An image has
the code that its own model can reach, and no other model's
([docs/GPU-OPS.md](../docs/GPU-OPS.md#an-image-for-one-model)). Nothing GPU is built without `--gpu`. `bm.sh image FAMILY
GGUF OUT [LLM.CFG]` puts it on a GPT disk with `LLM.CFG`, the model as
`MODEL.GGUF` and, for NVIDIA families, the firmware and licence
(`firmware.sh install`). On a USB stick: `buildusb-writeusb.sh MODEL.gguf
--target ga10x|ad10x|gb20x` builds the `image.sh` disk and writes it to a USB drive
with the writer's guards ([docs/USB.md](../docs/USB.md)); CI builds each
family's stick (`gpu.yml`, `usb`). The layers, each behind one interface:

| layer | what | interface |
|---|---|---|
| HTTPS | in the images for A10G, L4 and L40S: [shared/tls](../shared/tls/README.md).  `image.sh` and `tie build --row` build it in unless `NOOS_HTTPS=0` (for `tie`: `TIE_NOOS_HTTPS=0`); `bm.sh` alone does with `NOOS_HTTPS=1` |
| platform | TIE's `x86/baremetal/platform`, as in `make baremetal-x86`, and what [attests on AWS](../docs/ATTESTATION.md#on-awss-gpu-instances) (`nitro.asm`, `make baremetal-gpu-objs`): UEFI entry, memory, page tables, PCI (ECAM or ports, and `pci_assign.asm`: memory BARs the firmware left unassigned, placed in the parent bridge's windows, as on EC2 g6 / g6e), console, clock, cores | `plat_*`, `pci_*`, `kputs`, ... (docs/BAREMETAL.md) |
| NIC | TIE's x86 drivers (ENA, netvsc, virtio-net, and gVNIC, ported from ARM: all four queue formats; run on Google Cloud's G2) | `nic.asm` records |
| HTTP API | TIE's `http.asm` / `api.asm`: auth, limits, hardening | the engine interface |
| GPU engine | `gpu/bm/engine.asm`: TIE's engine interface (`engine_load` .. `engine_step`): request loop, streaming, cancel, timing, sampling (TIE's CPU sampler, `shared/math.asm` `sample_top_p`, on the logits copied out of VRAM; temperature 0 is the GPU's argmax); loads the model engine blob below 2 GiB | `engine_*` (docs/BAREMETAL.md) |
| front end | `gpu/bm/front.asm`: every family's token ids and chat template, from the CPU engine's own sources (`shared/gguf.asm` built with `GG_TOK_ONLY`, `tokenizer.asm`, `pretok.asm`, `arch.asm`), in the CPU engine's two builds, and the conversation and the reply of the no-OS image's API, from the CPU images' `shared/chat.inc`; `gpu/bm/frames.inc`: the worker protocol's prompts, SCORE and POINT | `gpu/bm/front.inc` (`FE_*`), `engine_frame` |
| model families | `gpu/bm/runtime/ops/families/<family>.asm`: a family as data, a graph program (tensors, activations, per-layer state, the forward pass as op calls) in NASM source that the macros of `gpu/bm/runtime/ops/opg.inc` write as the program's bytes | the op vocabulary (`gpu/bm/runtime/ops/ops.inc`, [docs/GPU-OPS.md](../docs/GPU-OPS.md)) |
| op runtime | `gpu/bm/runtime/ops/prog.asm` runs a program (GGUF, tokenizer, tensors and their layouts, buffers, decode graphs per regime, prefill chunks), `graph.asm` records its ops into graphs: picks each op's row in the pack, settles activation formats between producer and consumer (held producers, conversion rows), fuses pairs the pack has one kernel for; `tok.asm` (upstream's tokenizers, for `tieops`); the layout of upstream's `00-engine/runtime/ops` (#509: docs/GPU-OPS.md, "Layout") | `hal/llm_ops.inc` (out), `bm_env` (in), `ops_probe` |
| graph encoder | `gpu/bm/runtime/ops/encoders/qmd3.asm`: NVIDIA's (QMD v3 launch chains, constant banks, pushbuffer submit) | `enc_*` / `ops_qmd` (docs/GPU-OPS.md, "Backends") |
| kernel pack | `gpu/bm/kernels/<isa>/ops_pack.asm`: one table per ISA, op x weight type x layout x B class x family (x condition, predicate) -> kernel, registers, shared memory, block, argument writer, launch shape; each weight type's device layout. `sm86`: upstream's dense sm86 kernels (its decode GEMVs included) for the dense family, upstream's qwen35 kernels for Qwen3.5 (`kernels/sm86/qwen35_rows.inc`), exact mode's own kernels (`kernels/sm86/exact_*.inc`) | `pack_table`, `pack_layouts` (`ops.inc` `PE_*`, `PL_*`) |
| model engine blob | the op runtime, programs, encoder and pack linked as one relocatable blob (`gpu/bm/blob.ld`, upstream's `m3/m3_blob.py`, `scripts/gpu/ops.sh`); and upstream's bare-metal Qwen3.5 engine (`00-engine/baremetal/qwen35`, `gpu/bm/q35blob.ld`) for the Qwen3.5 files no program serves | upstream's `hal/llm_ops.inc` table (model side) and `bm_env` (its GPU calls) |
| GPU family adapter | `gpu/bm/<family>/family.asm` (`ga10x`, `ad10x`): upstream's `drivers/nvidia_ga10x` sources, unmodified (Ada through upstream's own `GPU_TARGET_AD10X`), with TIE's glue `gpu/bm/nvidia/gsp.inc` that gives them what upstream's loader gave (PCI record, BAR maps, firmware, frames, console); each family file holds only its name, ISA and its cloud SKUs, matched before upstream's table (A10G 2237; L4 27b8, L40S 26b9: no display), and, through the glue's optional `NV_BEFORE_PROBE` hook, any step of its own before the driver's probe (the AD10x ERoT's grant of the EEPROM, without which the L40S's VBIOS reads as zeros, is upstream's probe's now, #438) | `gpu/bm/family.inc` (`GF_*`: preload, boot, alloc, dma_copy, submit, wait, fill_qmd, vram_free) |

Adding a family is a new `gpu/bm/<family>/`
and a row in `bm.sh`; adding a kernel pack or model engine is a new blob
behind the same family table. Cloud specifics stay out of `00-engine`
(the A10G's PCI ID is in the GA10x adapter's own table). TIE's sm86 kernel
work (prompt GEMMs on the stored Q4_K/Q5_K/Q6_K blocks and decode GEMVs for
the dense and the qwen35 engines, the k_rmsnorm_256 fix below, the scoreboard
stall fixes) is upstream's now (#436, #437, #443, #444, #500), so `00-engine`
is upstream's but for a separate cloud patch: every PCI configuration access
through one accessor pair (`pci_cfg.inc`, ECAM or type-1 ports: EC2 x86 has
no MCFG), and `kernels/sm86/tools/barscan.py`.

The adapter passes the whole prompt in one prefill call (`engine_args=chunk=N`
caps a call at N tokens). Long prompts were nondeterministic on the A10G and the L4 (Qwen3.5-4B
Q4_K_M): a register race in upstream's sm86 `k_rmsnorm_256` generic loop,
fixed by an edit inside `00-engine` (a general engine fix
meant for upstream). With it, four runs of a 514-token prompt matched TIE's
CPU engine exactly on both GPUs, and on the L40S (AWS g6e.xlarge) once the
AD10x adapter asked the ERoT for the EEPROM. The default was 64-token calls
until the prompt's projections became the kernel pack's GEMMs; since then
it is the whole prompt.

NVIDIA Blackwell (`nvidia-gb20x`): Q4_K_M files of Qwen3, Qwen3.5 and
Qwen3.5-35B-A3B; exact mode for the first two, and for the third on an RTX PRO 4500 alone: elsewhere `TIE_EXACT=1`
stops the image with the reason.  On an RTX PRO 4500 also Gemma 4 26B-A4B's UD-Q4_K_M file
from Unsloth, in both modes. Releases have it from v0.9.1 on. `tie build` makes images for that card from the files of
gpt-oss-20b, Qwen4-35B-A3B, Nemotron 3.5 Lightning, Nemotron 3 Nano 4B and Gemma 4 12B, too: the container has run them there. Upstream's
Blackwell driver (`00-engine/baremetal/drivers/nvidia_gb20x`) is a UEFI program
that needs the firmware's services, and TIE's platform has left them when the
GPU starts. So `gpu/bm/gb20x/family.asm` plays that firmware for it: the few
boot services, the PCI protocol and the files it asks for, on TIE's platform,
with upstream's program unchanged but for two things: the engine it would run
(`gpu/bm/gb20x/hook`), and the room for its page tables, which ends at about 47 GB of
GPU memory upstream (`scripts/gpu/bmb_gb20x.py` changes the build's copy). `make test-gpu-gb20x` boots the image under QEMU against
upstream's simulated GPU: chain of trust, GSP boot, channels, a kernel and a
copy, and the way out when the GPU does not answer; the simulated card has an RTX
PRO 6000's 96 GB. The engine's own launches need a card.

Run on December 23, 2026 on an RTX PRO 6000 Blackwell Server Edition (Google Cloud
g4-standard-48, not confidential), two machines, one boot each, with Qwen3-4B
Q4_K_M: `/healthz` answered 28 to 29 s after the machine was created.  In fast mode
three answers had the text that the container's engine gave on such a card under
Linux.  In exact mode the five recorded answers of tie-exact/0.2 came out the same,
text and counts.

Run on December 28, 2026 on AWS, an RTX PRO 4500 (g7.2xlarge) and an RTX PRO 6000
(g7e.2xlarge), one machine each, with Qwen3-4B Q4_K_M in exact mode: `tie start` had its
checked answer 18 s after the machine was there, and the five recorded answers came out the
same.  Not run in this image: Qwen3.5, a mixture of experts, fast mode on AWS, an RTX 5090,
a USB stick, long use.  The kernels under NVIDIA's driver:
docs/GPU-OPS.md, "The SM120 build (Blackwell)".

Exact mode ([docs/EXACT.md](../docs/EXACT.md)): the image starts in fast
mode. `TIE_EXACT=1` in the instance's user data, or `engine_args=--exact` in
`LLM.CFG`, starts it in exact mode: the CPU engines' bytes, with a 32-bit KV
cache (so a shorter context where memory is what limits it; `ctx_len=N` in
`LLM.CFG` asks for another one, as `TIE_CTX_LEN` does in the container). The user data
wins over `LLM.CFG`; another value there asks for fast mode. A model with an
op the pack has no exact row for does not start in exact mode, and the
console says why: an exact request never gets fast bytes. The op runtime
decides that from the pack's rows, so a family's exact rows are all it needs
to be served; "Not yet" below lists the families without them. To take the
user data's word the GPU image brings the network up before the engine
(`ENGINE_LATE`, built by `bm.sh` into its own `main.o` and `metadata.o`; the
CPU images' objects are unchanged). The console names the mode, on an L4 or
L40S `gpu engine: family nvidia-ad10x, kernels sm89, exact mode (the CPU
engines' bytes)`. Exact mode reads long prompts more slowly than fast mode: on
an A10G, Qwen3-4B reads 4,096 tokens in 2.24 s, against 0.8 s.
What was measured: docs/GPU-OPS.md, "Exact mode over HTTP" and "Exact attention
for long prompts".

Replay receipts ([docs/RECEIPTS.md](../docs/RECEIPTS.md)): in exact mode
`"receipt": true` in a chat request gives the CPU images' receipt, in the
container and in the no-OS image.  A GPU receipt replays on a CPU server, and a
CPU server's on a GPU.  They are the CPU forms' own code: the Go server's, and
the platform's (`x86/baremetal/platform/receipt.asm`).  The engine gives them
the prompt's token ids and says that it runs in exact mode.  The model's
fingerprint is in `LLM.CFG`, written with the image, so a boot takes no longer.
`make test-gpu-receipt` checks both forms without a GPU.

Run on an A10G (AWS g5.xlarge, NVIDIA's driver 610.43.02 for the container,
December 23, 2026) with Qwen3-4B and Qwen3.5-4B Q4_K_M, against an exact CPU
server on an Intel m7i.xlarge: for five fixed requests per model both GPU forms
gave the CPU server's receipts, except `created` and the context length.  Six
receipts per model made on the CPU server replayed on each GPU form, and six
made on each GPU form replayed on the CPU server.  The container's first receipt also waits while the
server hashes the model file: 1.8 s and 2.0 s there, once per start.

On an L4 (g6.xlarge) and an L40S (g6e.xlarge), the same day: the container's
engine behind the Go server gave the CPU server's receipts byte for byte except
`created`, and receipts replayed in both directions (`gpu/vfio/receipt_test.py
--same`; Qwen3-4B, Qwen3.5-4B, Qwen3-0.6B Q8_0 and Qwen3.5-0.8B on the L4, the two
small ones on the L40S).  The no-OS images of Qwen3-4B and Qwen3.5-4B, booted
once on each card, gave the reference answers, 5 of 5 each, and a receipt that
replays on the image.

Requests run one at a time; the platform's API queues the rest (`queue_size=`).
`/v1/rerank` runs on every model with Qwen3's vocabulary (it is made for
Qwen3-Reranker), `/v1/embeddings` on Qwen3-Embedding alone, which answers
nothing else: the GPU's programs end in logits or in a vector, not both.
`response_format` works from v0.8.9 on; `tools` are refused (400).

### What the images serve

On an A10G (AWS g5, NVIDIA's driver 610.43.02, December 22 and 23, 2026), each file
served by the Go server with the container's engine (`tie-gpu`), and by the CPU
server started with `--exact`.  Requests: five conversations (one sampled with
a seed, one of about 1,500 tokens), three embeddings requests or two rerank
requests.  Llama-3.2-1B Q8_0, Qwen2.5-0.5B and the Granite 2B and 3B files were
compared with the [reference answers](../docs/EXACT.md#reference-answers), which
ARM64 and x86-64 CPUs gave.

| File | Exact mode against the CPU server | Fast mode |
|---|---|---|
| Qwen3-4B, Qwen3.5-4B, Llama-3.2-3B (Q4_K_M) | the same answers, 5 of 5 | sensible answers, a word or more different in 1 or 2 of 5 |
| Qwen2.5-3B, Phi-4-mini, Granite-4.1-8B (Q4_K_M) | the same answers, 5 of 5 | sensible answers, the sampled one different |
| Llama-3.2-1B, Granite-3.1-2B (Q4_K_M) | the same answers, 5 of 5 | the same answers here, 5 of 5 |
| Qwen2.5-0.5B (Q8_0), Granite-4.1-3B, SmolLM2-1.7B (Q4_K_M) | the same answers, 5 of 5 | sensible answers, 1 or 2 of 5 different |
| Llama-3.2-1B (Q8_0), Granite-4.2-3B (Q4_K_M) | the same answers, 5 of 5 | not run |
| Qwen3-Embedding-0.6B (Q8_0) | the same vectors, 3 of 3 | close, not the same bytes |
| Qwen3-Reranker-0.6B (Q8_0) | the same scores, 2 of 2 | close, not the same bytes |
| Mistral-7B v0.3 (Q4_K_M) | the same answers, 5 of 5 | sensible answers, 2 of 5 different |
| Qwen3-30B-A3B, Qwen3.5-35B-A3B (Q4_K_M) | the same answers, 5 of 5, also on an L4 and an L40S | `tieops`' token ids for one prompt; answers all five |
| Qwen3.6-35B-A3B (Unsloth's UD-Q4_K_M), in the container | the same answers, 5 of 5, also on an L4 and an RTX PRO 4500 | how far from exact mode: [GPU-OPS.md](../docs/GPU-OPS.md#mixture-of-experts-ops-14-16) |
| Qwen4-35B-A3B (Unsloth's UD-IQ4_XS and its table), in the container | the same answers, 5 of 5, also on an L4, an L40S and an RTX PRO 4500 | sensible answers, 4 of 8 different; the same choice in 40 of 40 `/v1/decide` questions ([more](../docs/QWEN4.md#on-an-nvidia-gpu)) |
| Gemma 4 26B-A4B (Unsloth's UD-Q4_K_M) | the same answers, 5 of 5, also on an L4, an L40S and an RTX PRO 4500 | sensible answers, 1 of 5 different |
| Gemma 4 31B (Unsloth's Q4_K_M), on an L40S | the same answers, 5 of 5 | the same answers here, 5 of 5 |
| gpt-oss-20b (ggml-org's MXFP4 file), in the container | the same answers, 5 of 5, also on an L4, an L40S and an RTX PRO 4500 | sensible answers |
| Muse Glimmer 1.5 30B (Meta's Q4_K file), in the container | the same answers, 5 of 5, also on an L4 and an L40S | sensible answers, 3 of 3, also on an L4 and an L40S ([more](../docs/GPU-OPS.md#muse-glimmer)) |
| Nemotron 3 Nano 4B (NVIDIA's Q4_K_M), also on an L4 and an L40S | the same answers, 5 of 5 | sensible answers |
| Nemotron 3.5 Lightning 30B-A3B (ggml-org's Q4_0), also on an L4, an L40S and, exact mode, on an RTX PRO 4500 | the same answers, 5 of 5 | sensible answers |

Text can agree where the numbers do not, so exact mode's logits were compared
too, all of them, at every generated token: Phi-4-mini over 48 tokens, and
Qwen3-4B, Qwen3.5-4B, Qwen2.5-3B, Llama-3.2-3B, Mistral-7B and Granite-4.1-8B
over 16 each; Llama-3.2-1B, Qwen2.5-0.5B, Granite-4.1-3B, Granite-4.2-3B and
SmolLM2-1.7B over 200 each, and Granite-3.1-2B over 130; Qwen3-30B-A3B and
Qwen3.5-35B-A3B over 24, and over 16 after a prompt of 1,016 tokens, on the A10G
and on an L4.  All the same bytes as the CPU engine's.

On an L4 and an L40S (December 23, 2026) every file above that has exact mode
was run in it against the [reference answers](../docs/EXACT.md#reference-answers),
and Qwen3-0.6B (Q4_K_M, Q8_0) and Qwen3.5-0.8B (Q4_K_M) too: every answer the
same on both cards.  For the two mixtures the L4's were compared with a CPU
server's.  Logits at every generated token, on both cards: Llama-3.2-1B,
Granite-3.1-2B, 4.1-3B and 4.2-3B, SmolLM2-1.7B, Qwen2.5-0.5B and Qwen3-4B over
48, after a short prompt and after one of about 900 tokens, and the mixtures
over 24 (`tests/exact/gpu/gen_test.py`): the CPU engine's bytes.  Fast mode
there: one or two questions to each of these files, to Qwen3.5-4B and, on the
L40S, to the mixtures; sensible answers.

`docker run --gpus all` with the image `tie build` makes: Qwen2.5-3B,
Llama-3.2-3B, Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B, exact mode, the same
answers.  Both mixtures of experts ran there in fast mode with the file mounted,
not copied into an image: the same answers as without Docker.

The no-OS image booted on g5.xlarge in exact mode, the same answers as the CPU
server's: Qwen2.5-3B, Llama-3.2-3B, Mistral-7B, Phi-4-mini, Granite-4.1-8B
(5.35 GB, stored in two parts), Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B;
Qwen2.5-3B in fast mode too, as in the table.  The first boot from a new
snapshot reads slowly: Granite answered after 5 minutes, Phi-4-mini after one
(how to make it faster: "A large model on AWS", below).
On December 24, 2026 the no-OS images of five larger models ran on AWS in exact mode, with
[NitroTPM evidence](../docs/ATTESTATION.md#on-awss-gpu-instances): the CPU engine's five answers each, with
evidence for every receipt, and the CPU engine's receipts replayed on the image.  On December 27, 2026 Qwen4 ran
on the A10G and the L40S too, and Muse Glimmer in fast mode on the L4, without that replay.  "Fast" where fast mode ran too.

| no-OS image | A10G (g5.xlarge) | L4 (g6.xlarge) | L40S (g6e.xlarge) |
|---|---|---|---|
| gpt-oss-20b | exact | exact, fast | exact |
| Muse Glimmer 1.5 30B | exact, fast | exact, fast | exact |
| Gemma 4 26B-A4B | exact | exact, fast | exact |
| Qwen3.8-27B | not run | not run | exact, fast |
| Qwen4-35B-A3B, with its table | exact | exact, fast | exact |

- Attention heads are 128 values wide, or, in Llama, Qwen2.5, Granite and
  SmolLM2 files, 64, with up to eight query heads a key and value head.  Other
  widths do not start, and `tie build --gpu` refuses them.
- Qwen3.5 files have 1, 2, 4 or 8 query heads a key and value head.
- Qwen3.8-27B runs in fast mode on the A10G, L4, L40S and RTX PRO 4500, and in exact mode on the
  L40S: LM Studio's Q4_K_M file, 16.8 GB ([results](../docs/GPU-OPS.md#qwen38-27b)).
  Exact mode makes its own rows of the weights beside the file's, 35 GB together,
  more than the other three have.  Files of the same shape start on the same cards;
  Unsloth's Q4_K_M file of Qwen3.5-27B and LM Studio's of Qwen3.6-27B ran on the L4.
  Other files with an MTP block, such as Ornith 1.5's and Unsloth's MTP files of
  Qwen3.6-35B-A3B, start in fast mode on the L40S and the RTX PRO 4500, the mixtures on the A10G too, and in exact mode on the RTX PRO 4500,
  which gave the CPU's recorded answers.  Files whose `ssm_alpha` is F32
  have not run, so the engine does not start.  For a test on a card, `TIE_FAST=t` starts it in fast mode.
  With that switch, fast mode reads Unsloth's UD-Q4_K_M and UD-Q4_K_XL files of
  Qwen3.8-27B, whose matrices are of many types; exact mode refuses them.
- Of Gemma 4, the engine starts with the 12B, 26B-A4B and the 31B.  Unsloth's UD-Q4_K_M file of
  26B-A4B fits a 24 GB card with a context of 32,768 tokens.  Its files with Q5_K, Q6_K or
  Q8_0 experts are refused.  Use an L40S for the 31B.
  On an RTX PRO 4500 the 12B runs in both modes, and the 31B in fast mode: exact mode needs more than its 32 GB.
  There fast mode takes files whose `ffn_gate` and `ffn_up` are in Q4_K and `ffn_down` in Q4_K or Q6_K, as Q4_K_M has them; it refuses the others.
  Of the 12B and the 31B, Q4_K_M files have run ([more](../docs/GPU-OPS.md#gemma-4-12b-31b-26b-a4b)).
- gpt-oss-20b runs on the A10G, the L4 and the L40S, from ggml-org's MXFP4 file, in both
  modes.  Any other GPU refuses it.  `tie build` also makes a no-OS image of it ([more](../docs/GPU-OPS.md#gpt-oss-on-sm86)).
- Muse Glimmer 1.5 30B runs on the A10G, the L4 and the L40S, from Meta's Q4_K file,
  in both modes.  Any other GPU refuses it, and so do these with a file whose
  matrices are of other types.  The longest prompt that ran there had 5,000 tokens.
  `tie build` also makes a no-OS image of it
  ([more](../docs/GPU-OPS.md#muse-glimmer)).
- On AWS the no-OS image reads the model with its own disk driver, 16 requests at a time, after the firmware's
  services have ended (`x86/baremetal/platform/late.asm`).  Elsewhere, and on a volume that isn't FAT32 with clusters of
  4 KiB or more, the firmware reads it.
- The no-OS image takes a model file larger than the machine's memory, where it starts from
  an NVMe disk, as on AWS.  It reads the file once and hashes it, and keeps what fits above
  4 GB of memory.  The rest is read again when the GPU gets it, and each piece of 2 MiB has to
  have the SHA-256 of the first reading, or the image stops
  (`x86/baremetal/platform/pager.asm`).  Elsewhere the file has to fit in memory.
  Muse Glimmer (15.7 GB), Gemma 4 26B-A4B (16.9 GB) and Qwen4 (20.5 GB, and 11.5 GB of table) ran
  that way on machines of 16 GB.  1.3 to 3.2 GB were read twice, of Qwen4 17.7 GB.
- The model's rows must be a multiple of 128 values: SmolLM2-135M (576) and
  360M (960) are refused.  Nemotron 3 Nano 4B (3,136) has kernels of its own.
- Nemotron 3 Nano 4B and Nemotron 3.5 Lightning (ggml-org's Q4_0 file) run in exact mode on
  the A10G, the L4, the L40S and an RTX PRO 4500 alone.  Nemotron 3 Nano 30B-A3B, other files of 3.5 Lightning and
  Granite 4.0-H are switched off until a card has run them.  `tie build --gpu` takes
  no file of yours of these ([more](../docs/GPU-OPS.md#mamba-2-on-sm86-nemotron-3-nemotron-35-granite-40-h)).
- Qwen2.5-0.5B runs from its Q8_0 file.  Its 4-bit files have Q5_0 tensors,
  which the GPU engine does not read.
- Qwen2.5-3B in fast mode wrote nonsense for short prompts on the A10G: some
  CTAs of a Q4_K prompt GEMM read shared memory they had not written.  The
  launch now avoids that split (`kq_ctas`, `gpu/bm/kernels/sm86/ops_pack.asm`).
  On the A10G since: right in both modes.
- Phi-4-mini in fast mode faulted on a second prompt of 16 tokens or more (its
  Q5_K kernels read the prompt's length from the wrong word), and in exact mode
  its generated tokens read the file's Q6_K rows where the CPU engine reads
  Q8_0 rows: close numbers, not the same.  Both are fixed and in the table.
- When the GPU stops answering for 30 seconds, the container's engine ends.
  The request gets a 500, and the server starts the engine again.  A no-OS
  image still ends that answer early instead.
- Mixtures of experts run in exact mode on the A10G, the L4 and the L40S, and
  Gemma 4 31B on the L40S, the GPUs their logits were compared on.  Any other GPU refuses it.  Qwen3.5-35B-A3B
  then has a context of at most 32,768 tokens, and says so when it starts; a
  24 GB card has room for 12,800.
- A mixture of experts' file may be larger than the machine's memory: a
  g5.xlarge (16 GB) serves both.
- Qwen4 has a context of up to 32,768 tokens on the A10G, the L4, the L40S and the RTX PRO 4500, in either mode, as far as the card's
  free memory holds it ([more](../docs/GPU-OPS.md#contexts-that-ran)).
- A model the engine cannot run in the mode asked for, or a model file that is
  cut short, stops the container: exit status 1, and the last line of `docker
  logs` says why.  Any other failure still restarts the engine.
- Qwen4 needs its PLE table, a second file (`tie build ... --ple FILE`).  The no-OS
  image keeps the table in memory, 11.5 GB, and reads the model in pieces where it has to.
  Use Unsloth's UD-IQ4_XS, which fits a 24 GB card; UD-Q4_K_M
  has experts in types the GPU engine has no kernel for, and does not start.

A prompt has the CPU engine's token ids: the front end is the CPU engine's
tokenizer and chat template code, and the container's Go server renders a
conversation from the same READY frame. `gpu/vfio/front_test.py` checks that
without a GPU: the Go server's own frames for a set of conversations, a rerank
and an embeddings request, as ids on the CPU engine and on `tie-gpu`
(`scripts/gpu/vfio.sh null`), and the no-OS image's rendering of the same
messages (`build/gpu/vfio/null/front`):

```sh
(cd server && go build -o ../build/server .) && make inference build/asm-llm-qwen35 && sh scripts/gpu/vfio.sh null
echo 1 > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages    # root; without --gpu: no hugepage
python3 gpu/vfio/front_test.py --server build/server --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 \
  --front build/gpu/vfio/null/front --gpu build/gpu/vfio/null/tie-gpu MODEL.gguf ...
```

`gpu/vfio/refuse_test.py --server build/server --gpu build/gpu/vfio/null/tie-gpu`
checks the refusals the same way: the engine's status (78) and reason, and that
the server stops with it; and a GPU with too little memory left, which is no
refusal: the engine says how much was missing, and the server tries again.

Exact mode: the dense families, the embedding model, the reranker, and on the
A10G, the L4 and the L40S the mixtures of experts (`qwen3moe`, `qwen35moe`, `qwen4exp`,
Gemma 4 26B-A4B, gpt-oss, Nemotron 3.5 Lightning), Muse Glimmer and Nemotron 3 Nano 4B; on an RTX PRO 4500 Gemma 4 26B-A4B and 12B, gpt-oss, both Nemotrons, and the 35B-A3Bs of Qwen3.5, 3.6 and Qwen4.  Asked for exact mode where it has none, the engine does not
start and the console says so.

The model engines prefill it in chunks of up to 512 tokens themselves.

**A large model on AWS.**  A new disk fetches its blocks from the AMI's snapshot when they are
first read, once at only about 6 MB a second.  Ask EC2 to fetch them ahead, and for a faster disk:

```bash
aws ec2 run-instances --image-id "$AMI" --instance-type g6.xlarge --user-data file://ud.txt ... \
  --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeInitializationRate=300,VolumeType=gp3,Throughput=600,DeleteOnTermination=true}"
```

AWS charges for the first once per disk, by the size of the snapshot, and for the second by the
hour ([prices](https://aws.amazon.com/ebs/pricing/)).  `tie start aws --gpu` orders the same.  From launch to serving, one start each on December 25, 2026:

| | disk of 300 MB/s | 600 MB/s | 1,000 MB/s, 4,000 IOPS |
|---|---|---|---|
| gpt-oss-20b (12.1 GB), g6e.xlarge | 60 s | 45 s | 45 s |
| gpt-oss-20b, g6.xlarge | not run | 46 s | not run |
| gpt-oss-20b, g5.xlarge | 65 s | 54 s, ordered with 437 MB/s | not run |
| Qwen4-35B-A3B with its table (32.0 GB), g6.xlarge | 247 s | 166 s | not run |

A file that doesn't fit in memory, like Qwen4's on a g6.xlarge, is read twice.
How fast the machine itself can read is AWS's limit for its type ([table](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ebs-optimized.html)):

| | in bursts, half an hour a day | lasting |
|---|---|---|
| g5.xlarge | 437 MB/s | 87 MB/s |
| g5.2xlarge | 437 MB/s | 106 MB/s |
| g6.xlarge, g6e.xlarge | 625 MB/s | 125 MB/s |
| g6.2xlarge, g6e.2xlarge | 625 MB/s | 250 MB/s |
| g5.4xlarge | 593 MB/s | the same |
| larger ones | 1,000 MB/s and more | the same |

So a disk of more than 437 MB/s is money lost on a g5.xlarge, and one of more than 625 on a g6.xlarge.

A model file over FAT32's 4 GiB limit (Qwen3-8B Q4_K_M) goes on the image in
parts of 4000 MiB, `MODEL.GGUF`, `MODEL.GGUF.2` ... (`scripts/gpu/image.sh`,
so `tie build --gpu`, and `bm.sh image`). The platform reads them as one
file and checks all of them against `MODEL.CRC`
([docs/BAREMETAL.md](../docs/BAREMETAL.md#models-of-4-gib-and-more)): a part
that is missing, short or damaged stops the start with its name. Run under
QEMU with the `null` family (no GPU) and a small file in three parts, and on
an A10G (g5.xlarge, Dec 22, 2026) with Qwen3-8B Q4_K_M in two: both parts
verified, in exact mode the same five answers as the CPU server's, and a byte
changed in the second part refused. Fast mode was not run with it. Images up
to v0.8.3 carry their own boot program, which checks the first part only, and
boot as before; that program and a disk made here, or this one and an older
disk in two parts, do not go together.

`scripts/gpu/ops.sh` also builds `build/gpu/ops/tieops`, the op runtime
as a static Linux program on upstream's `nvrm.o` (NVIDIA's kernel driver):
`tieops MODEL ids FILE N` (greedy from token ids), `tieops MODEL bench PP TG
R` (TG steps after the PP prompt) and `lbench` (TG from an empty context,
llama-bench's measure), for a Linux GPU box; `nullids` / `nullbench` run
every host path without a GPU. `scripts/gpu/trace/` records an engine's
launch stream without a GPU and compares two (docs/GPU-OPS.md,
"Verification").

Not yet: more than one request at a time in the no-OS images, embeddings from a chat
model (docs/GPU-OPS.md, "Next").

`response_format`, `logprobs` and `logit_bias`: the GPU copies the last
position's logits to the host, and the CPU engine's own code chooses the token
(`shared/pick.inc`, `shared/jgram.asm`, linked into the front end `front.asm`),
as it does for a sampled request. All of a request that this needs is in one
record (`front.inc` `FR_*`, `shared/pickrec.inc`). `make test-gpu-choice` holds
it to the CPU engine without a GPU
([docs/STRUCTURED.md](../docs/STRUCTURED.md#on-a-gpu)).

A row of `scripts/dist/models.tsv` lists the GPU families it is released
for as forms `gpu-FAMILY` (as `tie build` writes them for a model of your
own); the release builds, signs and registers those images for the rows of
`DIST_GPU_ROWS`, and `gpu-amis.yml` makes their AMIs public once each has
booted and answered ([docs/DISTRIBUTION.md](../docs/DISTRIBUTION.md), "GPU images").

## The GPU container

**Which image for which card.**  The names are of `ghcr.io/jpr5/tie`, linux/amd64,
one model each:

| Card | Image tag | In releases | Modes |
|---|---|---|---|
| NVIDIA A10G, L4, L40S | `gpu-qwen3-4b-q4_k_m-vVERSION`, `gpu-qwen3.5-4b-q4_k_m-vVERSION` | v0.8.4 and later | fast, exact |
| NVIDIA A10G, L4, L40S | seven larger models, [downloaded at the first start](#images-that-download-their-model) | v0.8.7 and later | fast, exact |
| NVIDIA Tesla V100, with NVIDIA's 580 driver ([more](#tesla-v100)) | `gpu-qwen3-4b-q4_k_m-vVERSION` | v0.8.5 and later | fast, exact |
| NVIDIA RTX PRO 6000 Blackwell ([more](#rtx-pro-6000-blackwell)) | `gpu-qwen3-4b-q4_k_m-vVERSION`, `gpu-qwen3.5-4b-q4_k_m-vVERSION` | v0.8.7 and later | fast, exact |
| AMD Radeon PRO V710, on Azure's Standard_NV24ads_V710_v5 ([how to run it](../docs/GPU-AMD.md#the-container)) | `gpu-amd-v710-qwen3-4b-q4_k_m-vVERSION` | v0.8.7 and later | fast, exact |

For another model,
build the image from this repository (below).  Releases from v0.8.7 on also have every GPU container at
`public.ecr.aws/jpr5/tie`, under the same tags.  How to check a signature:
[docs/DISTRIBUTION.md](../docs/DISTRIBUTION.md#gpu-containers).

An NVIDIA card, on a Linux host with NVIDIA's kernel driver and NVIDIA's container
toolkit, one GPU.  Keep the driver up to date: it's the wall between the container and
the host.  580.196.11, 595.112.13 and 620.73.04 have the repairs of NVIDIA's bulletin of
December 7, 2026, and the container's log says so when the host's is older.

```sh
V=$(basename "$(curl -sLo /dev/null -w '%{url_effective}' https://github.com/jpr5/llm.asm/releases/latest)")   # newest release
export TIE_API_KEY=$(openssl rand -hex 32)                         # the bearer token; Docker passes nothing if it isn't set
docker run -d --name tie --gpus all -p 127.0.0.1:8080:8080 -e TIE_API_KEY ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-$V
```

The same command runs on each NVIDIA card of the table, but for the seven larger models,
which need a volume (below).  `TIE_API_KEY` is the bearer
token, which every request needs.  It answers on this machine only (`127.0.0.1`).  For others to reach
it, give it a certificate ([server/README.md](../server/README.md#tls)) and use `-p 8443:8080`: over
plain HTTP the token can be read on the way.  For another model, build the image:

`WEIGHTS=MODEL.gguf TIE_MODEL_NAME=NAME sh scripts/gpu/container.sh nvidia-linux
IMAGE` makes it, on x86-64 Linux with nasm, binutils, make, python3 and Docker;
`tie build ... --form container --gpu nvidia-linux` adds the licences and
the build manifest. One image serves an A10G, an L4, an L40S and, for some
files, a V100 or an RTX PRO 6000 Blackwell (below). It is
built FROM scratch: the Go server, `tie-gpu` and the model, no libcuda and no
other library.  It starts in fast mode; `-e TIE_EXACT=1` starts it in exact
mode, as for the CPU images and the no-OS images.  The server's
settings are the CPU images' (`server/README.md`).

**What `--gpus all` needs from the image:** nothing. The image has no file or
variable for NVIDIA's toolkit; the toolkit creates the directories it mounts
its libraries and tools into, and `tie-gpu` uses none of them. What it uses are
three device nodes, `/dev/nvidiactl`, `/dev/nvidia-uvm` and `/dev/nvidia0`
(`1`, ... on other GPUs), which any user may open. Without the toolkit
Docker refuses `--gpus`; the nodes by name do the same:

```sh
docker run -d --name tie --device /dev/nvidiactl --device /dev/nvidia-uvm \
  --device /dev/nvidia0 -p 127.0.0.1:8080:8080 -e TIE_API_KEY IMAGE
```

The image runs as user 65532 and needs no capability and no writable
file system (`--read-only --cap-drop ALL --security-opt no-new-privileges`).
The program is `gpu/bm/linux/family.asm`: upstream's `nvrm.o`, which speaks
the kernel driver's ioctls, under the GPU engine and worker described below.
It takes the first GPU, by PCI address, that the container may open, one
per container, and sizes the context by the memory the driver reports free.
Four requests at a time, each with a context of its own, where that has been tested with the model on the card
([which](../docs/GPU-OPS.md#several-requests-in-one-pass-tieops-slots)); else one.  The log says at the start how many, and why.  On an A10G, an L4
and an L40S `-e TIE_SLOTS=8` asks for more and `-e TIE_SLOTS=1` leaves the whole context to one.  A number that you set wins: each request
then has a shorter context if it has to be, down to 4,096 tokens; without one each has 8,192 at least.  On a Blackwell
card it's one unless you set a number; a Volta card takes one at a time whatever `TIE_SLOTS` says.  Up to 32 more requests [wait in line](../server/README.md#concurrency-timeouts-cancellation). On Kubernetes:
[docs/kubernetes.md](../docs/kubernetes.md), "NVIDIA GPUs".

Run on December 22, 2026 on an A10G (AWS g5.xlarge), NVIDIA's driver
610.43.02 (open kernel module), Docker 29.1.3, container toolkit 1.20.3,
Qwen3-4B Q4_K_M: with `--gpus all` in exact mode 13 of 13 answers were the CPU
server's (the requests of docs/GPU-OPS.md, "Exact mode over HTTP"), ready 2.8 s
after the engine started; one request each with the three nodes by name and
with the locked-down options above.  On December 23, the images of Qwen3-4B and
Qwen3.5-4B as the release's workflow builds them: fast mode by default, and
with `TIE_EXACT=1` the CPU server's answers, 5 of 5 each.  The published v0.8.4
images did the same on an L4 (g6.xlarge) and an L40S (g6e.xlarge), and their
receipts name the reference answers' tokens.  Not run: a host
with more than one GPU, another driver version (`nvrm.o` has the
structures of the 580, 595 and 610 series; with 620.70.10 Qwen3-4B gave the
CPU server's answers too, 8 of 8), MIG.  An A100 or T4
is not supported: the engine says so and does not start.  An H100 or H200 is
refused too: TIE's kernels for it are still under test, so the container has none.
You can build one that has them, for a test ([docs](../docs/GPU-OPS.md#the-sm90-build-hopper)).

### Images that download their model

These models are too large for one layer of a container registry.  So the image holds the
engine and the server, a few MB, and downloads the model at the first start:

| Image tag | The model file, from Hugging Face | Download | Exact mode on |
|---|---|---|---|
| `gpu-gpt-oss-20b-mxfp4-vVERSION` | ggml-org's MXFP4 | 12.1 GB | A10G, L4, L40S; RTX PRO 4500 from v0.9.1 on |
| `gpu-gemma-4-26b-a4b-it-ud-q4_k_m-vVERSION` | Unsloth's UD-Q4_K_M | 16.9 GB | A10G, L4, L40S |
| `gpu-qwen3.8-27b-q4_k_m-vVERSION` | LM Studio's Q4_K_M | 16.8 GB | L40S |
| `gpu-qwen4-35b-a3b-ud-iq4_xs-vVERSION` | Unsloth's UD-IQ4_XS, and its table | 20.5 GB and 11.5 GB | A10G, L4, L40S; RTX PRO 4500 from v0.9.3 on |
| `gpu-nemotron-3.5-lightning-30b-a3b-q4_0-vVERSION` | ggml-org's Q4_0 | 18.9 GB | A10G, L4, L40S |
| `gpu-muse-glimmer-1.5-30b-q4_k-vVERSION`, from v0.8.9 on | Meta's Q4_K | 15.7 GB | A10G, L4, L40S |
| `gpu-gemma-4-31b-it-q4_k_m-vVERSION`, from v0.8.9 on | Unsloth's Q4_K_M | 18.3 GB | L40S, the only card that runs it |

```sh
docker run -d --name tie --gpus all -p 127.0.0.1:8080:8080 -e TIE_API_KEY -v tie-models:/models \
  ghcr.io/jpr5/tie:gpu-gpt-oss-20b-mxfp4-$V
docker logs -f tie                                             # how far the download is
```

- **Keep the volume,** `-v tie-models:/models`.  The next start, and the next release, find the
  model there.  One volume can hold all seven.  Without it, every new container downloads again.
- **The image names one file:** its address, down to the revision, its size and its SHA-256.  The
  server refuses any other, and starts the engine only once the file is the right one.  A
  download that was cut off goes on where it stopped, also after a restart.
- When the disk is too small, the container says how much room is missing and stops, before it
  downloads anything.
- Until the model is there, `/healthz` answers 200 and everything else 503, with how far it is.
- It needs `https://huggingface.co` once.  Without a way there, put the file into the volume
  yourself, under the name that the log gives.
- A card that hasn't run the model refuses it, as with every image.
- Muse Glimmer comes with Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
  It applies to you, and to those you let use the model.  The weights are under Apache 2.0.
- Run on December 25, 2026 on an A10G, an L4 and an L40S (AWS g5.xlarge, g6.xlarge and g6e.xlarge, NVIDIA's
  driver 595.112.07, Docker 29.1.3, container toolkit 1.20.3), with `--gpus all` and one volume for the first five: each
  downloaded its model, one of them cut off on the way, and served in fast mode.  Started again from the volume with
  `TIE_EXACT=1`, read-only and without capabilities, each gave the CPU engine's recorded answers, 5 of 5.  Qwen3.8-27B
  has none recorded: on the L40S it gave the same tokens twice, each with a receipt, and on the A10G and L4 it stops
  in exact mode and says why.  Those were the images that the release's workflow builds, before a release had them.
- Run the same way on the same day: Muse Glimmer on all three cards and Gemma 4 31B on the L40S, as `tie build` makes the
  images.  In exact mode each gave the CPU engine's recorded answers, 5 of 5.

Qwen3.6-35B-A3B can be built the same way, and no release has it:
`tie build --row qwen3.6-35b-a3b-ud-q4_k_m --form container --gpu nvidia-linux`.

### Tesla V100

The same image has a second set of kernels, for NVIDIA's Volta
GPUs, and takes them when the driver says that the card is one.  Nothing is set
by hand.  The host needs NVIDIA's 580 driver, the last with Volta, in its
proprietary form (`nvidia-driver-580-server` on Ubuntu, not `-open`).  What a
V100 runs is less than what an A10G runs:

| File | On a V100 |
|---|---|
| Qwen3 Q4_K_M | fast and exact mode |
| Llama 3.x, Mistral Q4_K_M | fast mode |
| anything else (Qwen3.5, Qwen2.5, Granite, Phi-4-mini, Q8_0 files, mixtures of experts), or exact mode for Llama | the container stops and says why |

`tie build` prints which of these your file is.

Run on December 23, 2026 on a Tesla V100-SXM2-16GB (Google Cloud), NVIDIA's
driver 580.196.07, Docker 29.1.3, container toolkit 1.20.3, with `--gpus all`,
read-only and without capabilities, ready 3 to 4 s after the start.  In exact
mode every answer was the CPU server's: Qwen3-4B 12 of 12 in each of two starts,
Qwen3-8B 10 of 10, with prompts of up to 1,670 tokens and answers of up to 400.
A receipt from the V100 replayed on the CPU server image of the same version.
Qwen3-4B, Qwen3-8B and Llama-3.2-3B ran in fast mode.  The context is 32,768
tokens, for Qwen3-8B in exact mode 16,384.  Not run: Mistral, a 32 GB card, a
V100 on PCIe.

### RTX PRO 6000 Blackwell

The image has a third set of kernels, for NVIDIA's
Blackwell GPUs, and takes them when the driver says that the card is one.  Q4_K_M files of Qwen3, Qwen3.5 and Qwen3.5-35B-A3B start; what else the kernels
can't run stops with the reason.  On an RTX PRO 4500 Gemma 4 26B-A4B's UD-Q4_K_M file from Unsloth and Nemotron 3.5 Lightning's Q4_0 file start too,
in both modes ([speeds](../docs/GPU-OPS.md#mixtures-on-blackwell)), and gpt-oss-20b's MXFP4 file, Qwen3.6-35B-A3B's UD-Q4_K_M and Qwen4-35B-A3B's UD-IQ4_XS from Unsloth
([gpt-oss](../docs/GPU-OPS.md#gpt-oss-prompts-on-blackwell), [Qwen](../docs/GPU-OPS.md#experts-in-4-bits-on-blackwell), [Qwen4](../docs/GPU-OPS.md#qwen4-on-blackwell)).  Exact mode starts for Qwen3 and Qwen3.5, on an RTX PRO 4500 also for the 35B-A3Bs of Qwen3.5, 3.6 and Qwen4: 0.2 of
its arithmetic ran on an RTX PRO 6000, driver 610.43.02, and gave the CPU engines'
bytes ([what was compared](../docs/GPU-OPS.md#tie-exact02-on-the-cards)).  An RTX PRO 4500 gave Qwen3-4B's recorded answers.  For every
other file `TIE_EXACT=1` stops the container with the reason.  Give the card to one container
([why](../docs/GPU-OPS.md#the-sm120-build-blackwell)).

Run on December 23, 2026 on an RTX PRO 4500 Blackwell (AWS g7.2xlarge), NVIDIA's
driver 610.43.02, with the three device nodes by name, read-only and without
capabilities: Qwen3-4B, ready 4 s after the start, answered three requests in
fast mode.  On an RTX PRO 6000 the engine and the Go server ran without the
container.  On December 25 the engine and the
Go server ran Qwen3-4B on the RTX PRO 4500 in exact mode, also without the container.
On December 28 the container ran gpt-oss-20b, Qwen3.6-35B-A3B, Qwen3.5-35B-A3B and Qwen4-35B-A3B there, with `--gpus all`,
in fast mode and with its recorded answers in exact mode ([more](../docs/GPU-OPS.md#the-container-on-an-rtx-pro-4500)).
On December 29 it did so with Gemma 4 26B-A4B, and with Qwen4-35B-A3B in a context of 32,768 tokens ([more](../docs/GPU-OPS.md#qwen4-on-blackwell)).
Not run: the container on an RTX PRO 6000, Qwen3.5-4B in the container.  `make
test-gpu-blackwell` checks its start and its launches without a card.

### Tests without a card

`make test-gpu-volta` starts the container's own program as on
a V100, checks the refusals, and runs its launches on an emulator against the
CPU engine.  `make test-gpu-sm70` checks the exact kernels' values.

### AMD Radeon PRO V710

It has a container of its own, `scripts/gpu/container.sh amd-v710`, on TIE's own
driver: Qwen3-4B and 8B, Qwen3.5-4B, Ornith 1.5 9B and Qwen3.6-35B-A3B, in fast and exact mode
([docs/GPU-AMD.md](../docs/GPU-AMD.md#the-container)).

## The GPU container without NVIDIA's driver (platform linux-vfio)

For a VM of its own, where the GPU is TIE's alone and NVIDIA's kernel driver
is not wanted.

Every Linux form puts TIE's Go server (`server/`) in front: TLS through
Go's `crypto/tls`, the bearer token, limits, the queue and streaming are
the CPU images' own, and the GPU container is the CPU server image with
another engine behind it, without what only the CPU engines have
([server/README.md](../server/README.md#what-an-images-server-leaves-out)). The assembly HTTP API (`http.asm`, `api.asm`)
stays in the no-OS images, which have no OS for Go to run on.

The engine is `build/gpu/vfio/FAMILY/tie-gpu` (`scripts/gpu/vfio.sh
FAMILY`): the same GPU engine, family adapters, kernel packs and model
engine blobs as the bare-metal image, as one static Linux program that
drives the GPU itself through Linux VFIO and serves the Go server as its
engine worker, exactly as `asm-llm --worker` does: the worker protocol
([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Worker mode") on stdin and
stdout, started as `tie-gpu -m MODEL.gguf -c CTX -t N --fast --worker`.
The image sets `TIE_ENGINE_PATH=/tie-gpu`, `TIE_ENGINE_DEFAULT_MODE=fast` (the mode
when the user names none; `TIE_EXACT=1` or a mode flag in `TIE_ENGINE_ARGS` wins,
and `TIE_EXACT=1` beside `TIE_ENGINE_ARGS=--fast` stops the container with a line
that says so; where the engine has no fast mode for the model on this GPU and nobody
named a mode, the server starts it in exact mode and logs that, but not with `TIE_ATTEST=1`), `TIE_CTX_LEN=auto` (as long a context as fits, [how](../docs/GPU-OPS.md#the-context-by-itself);
a number asks for that many tokens), `TIE_SLOTS=auto` (above; one here), `TIE_WORKERS=1`.
Neither NVIDIA's kernel driver nor its libraries are on the host or in the
image.

`tie build --row ROW --form container --gpu FAMILY` (or a model of
your own: `tie build MODEL.gguf ... --gpu FAMILY --form container`)
makes the image with `scripts/gpu/container.sh`: FROM scratch, `/server`
(built from `server/` with the CPU images' Go version, and the build tag
`gpu`), `/tie-gpu`, `/model/model.gguf` with its check
file `model.gguf.crc` (`server/cmd/tie-crc`; the server checks the model at
every start), `/licenses` (with `BUILD.JSON`, whose `gpu` object names the
family, the program's sha256, the firmware pin and the front end). Nothing
GPU is built without `--gpu`.

It takes the GGUFs the disk takes (`tie build` checks them the same
way). The model is one file in the image, mapped whole: no parts and no FAT32
limit, and its check file covers all of it. A file larger than half the
host's memory is read as it is uploaded instead of ahead. A Qwen4 model's
second file (its PLE table) goes in with `tie build ... --ple FILE`:
`/model/ple.gguf`, `TIE_PLE_PATH`, the worker's `--ple`.

**The worker** (`gpu/vfio/worker.asm`) sits on the engine interface
(`engine_load` .. `engine_step`), as the platform's HTTP API does on the
no-OS image:

- READY is the CPU engine's for the same file, so the server renders the
  model's own chat template, whichever family it is of.
- The segments of a GENERATE (token ids, text, a CHAT turn), a SCORE or a
  POINT become ids through the front end, as in the CPU engine's worker. A raw
  prompt is served like any other.
- SCORE (`/v1/rerank`, `/v1/decide`) runs on every model that writes tokens,
  with the CPU engine's arithmetic over the logits. The GPU's cache has no way
  back to an earlier position, so each group reads the shared prefix again.
  POINT (`/v1/embeddings`) runs on an embedding model.
- TOKEN frames carry each token's id and bytes; PROMPT frames the prompt's ids
  when they are asked for (receipts).
- CANCEL and EOF are polled between tokens and between prompt chunks
  (`GR_POLL`); the fatal errors (version, length, truncated frame, any frame
  but CANCEL during a request) end the worker with status 5, as the CPU
  engines do. One request at a time (READY says one slot); every request
  starts from an empty cache.
- `-c N` below the model's context caps it.  A prompt longer than the context
  is ERROR 8 (the server's 400 `context_length_exceeded`); an answer ends when
  the context is full, as the CPU engine's does.  `max_tokens` may be above the
  context, up to the CPU engines' 8,192.
- `logprobs`, `logit_bias` and `response_format` are the CPU engine's: the
  same checks, limits, error codes and messages, one LOGPROBS frame before each
  TOKEN.
- Refused, never ignored, each with ERROR 5 and its reason, which the
  server answers as 400 "engine rejected the request: ... is not supported
  by the GPU engine": POINT on a model that is not an
  embedding model, everything but POINT on one, speculative
  decoding (SPEC), a GENERATE without RESET (continuing a cached
  conversation), and a temperature above 0 without a seed. In a stream
  the server has already sent its head, so the refusal arrives as an SSE
  error event, as for any engine refusal.
- The console (the driver's and the engine's log) goes to stderr, which
  the server logs line by line.

`gpu/vfio/worker_test.py TIE_GPU MODEL.gguf` tests the protocol on a GPU
(as root); `server/integration_worker_test.go` (`ASMLLM_WORKER`,
`ASMLLM_WORKER_MODEL`) runs the server's integration checks that need no
engine CLI against it.

`gpu/vfio/` is the platform under those objects, in place of
`x86/baremetal/platform`'s UEFI, memory, PCI, console and clock modules:

- `loader.asm` (the program's entry): the driver hands the GPU the
  addresses of its own data and bss (GMMU tables, instance blocks, GPFIFOs,
  push buffers, the booter's images), of the GSP firmware and of
  `plat_alloc`'s memory, as physical addresses. The loader takes one 1 GiB
  hugepage, reads its physical address from `/proc/self/pagemap`, moves it
  to VA == PA (`mremap`), puts the image's data there and its code and
  constants (read/execute, read-only) in ordinary pages just below, applies
  the image's relocations and calls `lv_entry`. `image.ld` links the image.
- `plat.asm`: `plat_alloc` from the rest of the hugepage; `plat_alloc_low`,
  stacks and `pt_set` from `mmap` / `mprotect`; one GPU through VFIO (on a
  host without an IOMMU only with `TIE_GPU_FULL_HOST_ACCESS=1`, below; with
  an IOMMU the hugepage is mapped for the GPU at IOVA == VA, a path not yet
  run), its BARs mapped at VA == their bus addresses
  as the no-OS identity map has them; `efi_open("GSP.DAT")` from
  `$TIE_FIRMWARE` (default `/firmware`); the console to stderr. Then
  `lv_main` (`worker.asm`) with the process's arguments.
- `pci_cfg.inc`: upstream's configuration accessors read and write VFIO's
  config region instead of ECAM or ports. `vfio.sh` assembles the family
  adapter with `gpu/vfio/` first on the include path, so neither
  `gsp.inc` nor upstream's driver changes.

The driver polls; it takes no interrupts. vfio-pci resets the GPU each
time the group is opened, so each start (and each restart of the worker by
the server) boots GSP-RM again, about 6 s.

**Firmware.** The image carries no NVIDIA firmware. The host runs
`scripts/gpu/firmware.sh fetch` (NVIDIA's package, checked against
`firmware.pins`) and mounts `build/gpu/firmware/VERSION` read-only at
`/firmware`; the program checks `gsp_ga10x.bin`'s length and CRC32 against
the pins it was built with, as the no-OS image checks `GSP.DAT`.

**The host**, once per boot (as root). On a host without an IOMMU (EC2 g5)
VFIO has to be told to work without one:

```sh
echo 1 > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages   # or hugepagesz=1G hugepages=1
modprobe vfio enable_unsafe_noiommu_mode=1     # only on a host without an IOMMU
modprobe vfio-pci
echo vfio-pci > /sys/bus/pci/devices/0000:00:1e.0/driver_override
echo 0000:00:1e.0 > /sys/bus/pci/drivers_probe   # -> /dev/vfio/noiommu-0 (with an IOMMU: /dev/vfio/N)
```

and then:

```sh
docker run -d --name tie -p 127.0.0.1:8080:8080 -e TIE_API_KEY -e TIE_GPU_FULL_HOST_ACCESS=1 \
  --device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \
  --cap-add SYS_RAWIO --cap-add SYS_ADMIN \
  -v /path/to/build/gpu/firmware/VERSION:/firmware:ro IMAGE
```

The server's settings are the CPU images' (`server/README.md`): `TIE_API_KEY`
or `TIE_API_KEY_FILE` for the bearer token, `TIE_TLS_CERT` and `TIE_TLS_KEY` (files
mounted into the container) for HTTPS, `TIE_LISTEN`, `TIE_QUEUE_SIZE` and the
rest. The image runs as root: without an IOMMU the VFIO group is root's
only.

`SYS_RAWIO` is what the kernel asks of anyone who opens a VFIO group that
has no IOMMU behind it; `SYS_ADMIN` lets the program read physical addresses
from `/proc/self/pagemap`. No other device, capability or ulimit is needed
(a hugetlb page is not locked memory, and without an IOMMU there is no DMA
mapping to make).
`TIE_GPU=0000:00:1e.0` picks a GPU when more than one is bound to vfio-pci.

**`TIE_GPU_FULL_HOST_ACCESS=1`: what it grants.** Without an IOMMU nothing
stands between the GPU and the host's memory: the GPU can read and write
all of it, and whoever controls the GPU's command streams controls what it
reads and writes. So on such a host the worker refuses to start (it says
why, and exits) unless `TIE_GPU_FULL_HOST_ACCESS=1` is in its environment.
Turn it on only on a VM dedicated to TIE. The kernel marks itself tainted
when such a device is opened. A container given the
group, `SYS_RAWIO` and `SYS_ADMIN` is therefore as trusted as root on the
host: a bug in `tie-gpu` or in the firmware, or a compromised image, can
reach any process's memory and the kernel's. The container boundary still
keeps the program's own files, network and processes apart, but it is no
security boundary for the host. On a host with an IOMMU, VFIO's type1 model
confines the GPU to the memory mapped for it (the hugepage) and the group
needs no `SYS_RAWIO`; the loader would not need `SYS_ADMIN` either, since
IOVA == VA does without physical addresses, but it still reads them today.
That path is written but not yet run.
