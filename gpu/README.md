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
(`nvidia-ga10x`, or `null` for testing without a GPU). `bm.sh image FAMILY
GGUF OUT [LLM.CFG]` puts it on a GPT disk with `LLM.CFG`, the model as
`MODEL.GGUF` and, for NVIDIA families, the firmware and licence
(`firmware.sh install`). The layers, each behind one interface:

| layer | what | interface |
|---|---|---|
| platform | TIE's `x86/baremetal/platform`, the same objects as `make baremetal-x86`: UEFI entry, memory, page tables, PCI (ECAM or ports), console, clock, cores | `plat_*`, `pci_*`, `kputs`, ... (docs/BAREMETAL.md) |
| NIC | TIE's x86 drivers (ENA, netvsc, virtio-net), unchanged; gVNIC exists on ARM only so far | `nic.asm` records |
| HTTP API | TIE's `http.asm` / `api.asm`: auth, limits, hardening | the engine interface |
| GPU engine | `gpu/bm/engine.asm`: TIE's engine interface (`engine_load` .. `engine_step`): chat template, request loop, streaming, cancel, timing | `engine_*` (docs/BAREMETAL.md) |
| model engine + kernel pack | upstream's bare-metal Qwen3.5 engine (`00-engine/baremetal/qwen35`, the qwen35 host code and `kernels/<isa>/qwen35-moe`), linked as a relocatable blob (`gpu/bm/q35blob.ld`, upstream's `m3/m3_blob.py`) | upstream's `hal/llm_ops.inc` table (model side) and `bm_env` (its GPU calls) |
| GPU family adapter | `gpu/bm/<family>/family.asm`: upstream's `drivers/<family>` sources, unmodified, with the glue that gives them what upstream's loader gave (PCI record, BAR maps, firmware, frames, console) | `gpu/bm/family.inc` (`GF_*`: preload, boot, alloc, dma_copy, submit, wait, fill_qmd, vram_free) |

Adding a family (Ada AD10x, Blackwell GB20x) is a new `gpu/bm/<family>/`
and a row in `bm.sh`; adding a kernel pack or model engine is a new blob
behind the same family table. Cloud specifics stay out of `00-engine`
(the A10G's PCI ID is in the GA10x adapter's own table). The one edit inside
it is a separate cloud patch: every PCI configuration access through one
accessor pair (`pci_cfg.inc`, ECAM or type-1 ports: EC2 x86 has no MCFG).

The adapter prefills in calls of at most 64 tokens (`engine=chunk=N`
changes it): upstream's sm86 qwen35 prefill gives wrong results for calls of
172 tokens or more on the A10G (Qwen3.5-4B Q4_K_M); 64-token calls match
TIE's CPU engine exactly.

Not yet: a `tie build --gpu` option, dense Qwen3 (upstream's dense engine
blob, `m3/bm_dense_main.asm`, behind the same family table), sampling (the
model side is greedy), more than one request at a time.
