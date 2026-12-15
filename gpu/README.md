# gpu

Upstream's GPU engine lives in [`../00-engine`](../00-engine), exactly as
upstream has it, so upstream merges take its changes as they come. Nothing
in the CPU engine, the bare-metal platform, the server or the images uses it.

`upstream/` holds the files it builds against that are not its own:
upstream's `shared/` and `scripts/check_isa.py`, at the commit in
`upstream/COMMIT`. This repository's `shared/` belongs to the CPU engine and has
diverged from upstream's (the GPU engine does not link against it).

- `make gpu` (or `scripts/gpu/build.sh [TARGET]`, default `nvidia-ga10x`):
  the GPU engine's Linux binaries in `build/gpu/TARGET/`, built in a
  staging tree that pairs `00-engine` with `upstream/`.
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
GCP G2; or `null` for testing without a GPU).
`scripts/tie build MODEL.gguf ... --gpu FAMILY[,FAMILY]` (or `--row ROW
--form gpu --gpu FAMILY`) makes the product image: `scripts/gpu/image.sh`
puts that EFI, `LLM.CFG` (no token: `TIE_TOKEN` comes from the instance's
user data), the model with its `MODEL.CRC`, the licences with `BUILD.JSON`
(its `gpu` object: family, EFI sha256, firmware pin) and NVIDIA's firmware
on one GPT disk. Nothing GPU is built without `--gpu`, and a checkout
without the GPU paths refuses it. `bm.sh image FAMILY
GGUF OUT [LLM.CFG]` puts it on a GPT disk with `LLM.CFG`, the model as
`MODEL.GGUF` and, for NVIDIA families, the firmware and licence
(`firmware.sh install`). The layers, each behind one interface:

| layer | what | interface |
|---|---|---|
| platform | TIE's `x86/baremetal/platform`, the same objects as `make baremetal-x86`: UEFI entry, memory, page tables, PCI (ECAM or ports, and `pci_assign.asm`: memory BARs the firmware left unassigned, placed in the parent bridge's windows, as on EC2 g6 / g6e), console, clock, cores | `plat_*`, `pci_*`, `kputs`, ... (docs/BAREMETAL.md) |
| NIC | TIE's x86 drivers (ENA, netvsc, virtio-net, and gVNIC, ported from ARM: all four queue formats; built, not yet run against a device or its model) | `nic.asm` records |
| HTTP API | TIE's `http.asm` / `api.asm`: auth, limits, hardening | the engine interface |
| GPU engine | `gpu/bm/engine.asm`: TIE's engine interface (`engine_load` .. `engine_step`): chat template, request loop, streaming, cancel, timing, sampling (TIE's CPU sampler, `shared/math.asm` `sample_top_p`, on the logits copied out of VRAM; temperature 0 is the GPU's argmax) | `engine_*` (docs/BAREMETAL.md) |
| model engine + kernel pack | upstream's bare-metal Qwen3.5 engine (`00-engine/baremetal/qwen35`, the qwen35 host code and `kernels/<isa>/qwen35-moe`), linked as a relocatable blob (`gpu/bm/q35blob.ld`, upstream's `m3/m3_blob.py`) | upstream's `hal/llm_ops.inc` table (model side) and `bm_env` (its GPU calls) |
| GPU family adapter | `gpu/bm/<family>/family.asm` (`ga10x`, `ad10x`): upstream's `drivers/nvidia_ga10x` sources, unmodified (Ada through upstream's own `GPU_TARGET_AD10X`), with TIE's glue `gpu/bm/nvidia/gsp.inc` that gives them what upstream's loader gave (PCI record, BAR maps, firmware, frames, console); each family file holds only its name, ISA and the cloud SKUs upstream's tables lack (A10G 2237; L4 27b8, L40S 26b9), and, through the glue's optional `NV_BEFORE_PROBE` hook, any step of its own before the driver's probe (AD10x: the ERoT's grant of the EEPROM, as NVIDIA's driver asks for it on every AD10x; without it the L40S's VBIOS reads as zeros) | `gpu/bm/family.inc` (`GF_*`: preload, boot, alloc, dma_copy, submit, wait, fill_qmd, vram_free) |

Adding a family (Blackwell GB20x next) is a new `gpu/bm/<family>/`
and a row in `bm.sh`; adding a kernel pack or model engine is a new blob
behind the same family table. Cloud specifics stay out of `00-engine`
(the A10G's PCI ID is in the GA10x adapter's own table). The edits inside
it are the k_rmsnorm_256 fix below and a separate cloud patch: every PCI configuration access through one
accessor pair (`pci_cfg.inc`, ECAM or type-1 ports: EC2 x86 has no MCFG).

The adapter prefills in calls of at most 64 tokens (`engine=chunk=N`
changes it). Long prompts were nondeterministic on the A10G and the L4 (Qwen3.5-4B
Q4_K_M): a register race in upstream's sm86 `k_rmsnorm_256` generic loop,
fixed by the one other edit inside `00-engine` (2e212dc, a general engine fix
meant for upstream). With it, four runs of a 514-token prompt matched TIE's
CPU engine exactly on both GPUs, and on the L40S (AWS g6e.xlarge) once the
AD10x adapter asked the ERoT for the EEPROM; the 64-token default stays.

Requests run one at a time; the platform's API queues the rest (`queue=`).
Embeddings and rerank are refused (404, "the served engine does not compute
embeddings or rerank scores"), structured output too (400).

Not yet: dense Qwen3 (upstream's dense engine blob, `m3/bm_dense_main.asm`,
behind the same family table), more than one request at a time on the GPU,
embeddings / rerank, structured output, a `gpu` column in
`scripts/dist/models.tsv`.
