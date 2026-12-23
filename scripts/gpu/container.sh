#!/bin/sh
# container.sh FAMILY TAG -- TIE's GPU container form (scripts/tie build
# --form container --gpu FAMILY): an image FROM scratch that drives the GPU
# itself, through VFIO, with no NVIDIA kernel driver on the host or in it,
# behind the same front end as the CPU images:
#   /server               TIE's Go server (server/), built as the CPU server
#                         image builds it (the same bytes): HTTP, TLS
#                         (TLS_CERT, TLS_KEY), the bearer token (API_KEY),
#                         limits, queue, streaming, the model check
#   /tie-gpu              its engine worker (ENGINE_PATH): TIE's GPU engine
#                         as a Linux program (scripts/gpu/vfio.sh)
#   /model/model.gguf     the model, and model.gguf.crc, its check file
#                         (server/cmd/tie-crc: one CRC32C per 64 KiB)
#   /licenses/*           LICENSES_DIR (scripts/dist/licenses.sh, BUILD.JSON)
# It carries no NVIDIA firmware: the host mounts the directory
# scripts/gpu/firmware.sh fetch leaves (build/gpu/firmware/VERSION, with
# gsp_ga10x.bin and NVIDIA's licence) read-only at /firmware, and the worker
# checks the file's length and CRC32 against gpu/firmware.pins as built.
# FAMILY nvidia-linux: the worker on NVIDIA's own kernel driver instead
# (gpu/bm/linux/family.asm), for any Docker or Kubernetes host with that
# driver and an A10G, L4 or L40S, or a V100 (fewer files: gpu/README.md): no
# firmware, no VFIO, no capability, and the image runs as user 65532. The rest
# of this comment is VFIO's.
# On a host without an IOMMU the GPU can read and write all of the host's
# memory; the worker drives it there only with TIE_GPU_FULL_HOST_ACCESS=1 in
# the container's environment: for a VM dedicated to TIE only (gpu/README.md).
#   WEIGHTS=FILE        the model, a GGUF (required)
#   PLE_WEIGHTS=FILE    a Qwen4 model's PLE table, its second GGUF: /model/ple.gguf
#   MODEL_NAME=NAME     the model id the API serves (default: the file's name)
#   LICENSES_DIR=DIR    licence texts and notice for /licenses (optional)
#   GPU_PROGRAM=FILE    a tie-gpu built already by vfio.sh FAMILY
#   HTTP_PORT (8080)    the port the server listens on (LISTEN)
#   OCI_OUT=FILE        also docker save the image there
# Needs docker with BuildKit; what vfio.sh needs when GPU_PROGRAM is not
# given.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "container.sh: $*" >&2; exit 1; }
[ $# -eq 2 ] || die "usage: container.sh FAMILY TAG (WEIGHTS=model.gguf)"
fam=$1 tag=$2
case $fam in nvidia-*|null) ;; *) die "FAMILY is a GPU family (nvidia-linux, nvidia-ga10x, nvidia-ad10x)" ;; esac
: "${WEIGHTS:?WEIGHTS=the model file (GGUF)}" "${HTTP_PORT:=8080}"
[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file"
case $WEIGHTS in *.gguf|*.GGUF) ;; *) die "the GPU engine reads GGUF files only" ;; esac
name=${MODEL_NAME:-$(basename "$WEIGHTS" .gguf)}
prog=${GPU_PROGRAM:-}
if [ -z "$prog" ]; then
	sh "$top/scripts/gpu/vfio.sh" "$fam"
	prog=$top/build/gpu/vfio/$fam/tie-gpu
fi
[ -x "$prog" ] || die "no program $prog (scripts/gpu/vfio.sh $fam)"
# the Go toolchain of the CPU images (Dockerfile), so /server is their binary
gover=$(sed -n 's/^ARG GO_VERSION=//p' "$top/Dockerfile")
[ -n "$gover" ] || die "no GO_VERSION in $top/Dockerfile"
ctx=$top/build/gpu/container/$fam
rm -rf "$ctx"
mkdir -p "$ctx/model" "$ctx/licenses"
cp "$prog" "$ctx/tie-gpu"
ln "$WEIGHTS" "$ctx/model/model.gguf" 2>/dev/null || cp "$WEIGHTS" "$ctx/model/model.gguf"
plecopy= pleenv=
if [ -n "${PLE_WEIGHTS:-}" ]; then
	[ -f "$PLE_WEIGHTS" ] || die "PLE_WEIGHTS=$PLE_WEIGHTS is not a file"
	ln "$PLE_WEIGHTS" "$ctx/model/ple.gguf" 2>/dev/null || cp "$PLE_WEIGHTS" "$ctx/model/ple.gguf"
	plecopy="COPY --chmod=0555 model/ple.gguf /model/ple.gguf" pleenv=" PLE_PATH=/model/ple.gguf"
fi
# the server's tracked files (an untracked .go file would change the binary)
if git -C "$top" rev-parse --git-dir > /dev/null 2>&1; then
	(cd "$top" && git ls-files -z server | xargs -0 tar -cf -) | tar -xf - -C "$ctx"
else
	cp -R "$top/server" "$ctx/server"
fi
if [ -n "${LICENSES_DIR:-}" ]; then cp -R "$LICENSES_DIR/." "$ctx/licenses/"; fi
sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}
if [ "$fam" = nvidia-linux ]; then
	form=gpu-container-linux
	who='# NVIDIA'"'"'s device nodes are open to every user
USER 65532:65532'
	fwenv=
else
	form=gpu-container
	who="# root: the VFIO group of a host without an IOMMU is root's only, and the worker reads the hugepage's physical address"
	fwenv=" TIE_FIRMWARE=/firmware"
fi
# the workflow run that builds it (gpu-container.yml): a tag it pushed is its own
runlabel=
[ -z "${RUN_URL:-}" ] || runlabel="LABEL io.github.jpr5.tie.build.run=\"$RUN_URL\""
cat > "$ctx/Dockerfile" <<EOF
# syntax=docker/dockerfile:1
# the front end: the Dockerfile's frontend stage (ATTEST=0), the same source
FROM --platform=\$BUILDPLATFORM golang:$gover-bookworm AS frontend
ARG TARGETOS
ARG TARGETARCH
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/ /src/server/
RUN GOOS="\$TARGETOS" GOARCH="\$TARGETARCH" go build -trimpath -tags "" -ldflags="-s -w" -o /out/server .

# the model's check file, as the Dockerfile's modelcheck stage writes it
FROM --platform=\$BUILDPLATFORM golang:$gover-bookworm AS modelcheck
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/go.mod server/go.sum /src/server/
COPY server/internal/modelcrc/ /src/server/internal/modelcrc/
COPY server/cmd/tie-crc/ /src/server/cmd/tie-crc/
COPY model/model.gguf /out/model.gguf
RUN go build -trimpath -o /tie-crc ./cmd/tie-crc && /tie-crc write /out/model.gguf && rm /out/model.gguf

FROM scratch
COPY --from=frontend /out/server /server
COPY tie-gpu /tie-gpu
COPY --chmod=0555 model/model.gguf /model/model.gguf
$plecopy
COPY --chmod=0555 --from=modelcheck /out/model.gguf.crc /model/model.gguf.crc
COPY licenses/ /licenses/
$who
ENV LISTEN=:$HTTP_PORT ENGINE_PATH=/tie-gpu ENGINE_DEFAULT_MODE=fast MODEL_PATH=/model/model.gguf \\
    MODEL_NAME=$name CTX_LEN=auto SLOTS=1 WORKERS=1$fwenv$pleenv
EXPOSE $HTTP_PORT
LABEL io.github.jpr5.tie.form="$form" io.github.jpr5.tie.gpu-family="$fam" \\
      io.github.jpr5.tie.program-sha256="$(sha "$prog")" io.github.jpr5.tie.model-sha256="$(sha "$WEIGHTS")"
$runlabel
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]
EOF
DOCKER_BUILDKIT=1 docker build -q --platform linux/amd64 -t "$tag" "$ctx" > /dev/null
if [ -n "${OCI_OUT:-}" ]; then docker save -o "$OCI_OUT" "$tag"; fi
echo "container: $tag ($fam, $name, image $(docker image inspect -f '{{.Id}}' "$tag"))"
if [ "$fam" = nvidia-linux ]; then
	echo "run it (gpu/README.md, \"The GPU container\"): docker run -d --name tie --gpus all -p $HTTP_PORT:$HTTP_PORT -e API_KEY $tag"
	exit 0
fi
cat <<EOF
run it on the GPU's host (gpu/README.md, "The GPU container"):
  docker run -d --name tie -p $HTTP_PORT:$HTTP_PORT -e API_KEY -e TIE_GPU_FULL_HOST_ACCESS=1 \\
    --device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \\
    --cap-add SYS_RAWIO --cap-add SYS_ADMIN \\
    -v $top/build/gpu/firmware/VERSION:/firmware:ro $tag
  HTTPS: add -v DIR:/tls:ro -e TLS_CERT=/tls/cert.pem -e TLS_KEY=/tls/key.pem
EOF
