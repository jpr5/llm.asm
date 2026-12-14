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

Not yet: a GPU image built by this project's own targets, or a `tie build`
option for one.
