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

Not yet: an image with the GPU engine, a `tie build` option for it, or a
run on a GPU by this project.
