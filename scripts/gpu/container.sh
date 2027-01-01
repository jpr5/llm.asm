#!/bin/sh
# container.sh FAMILY TAG -- TIE's GPU container form (tie build
# --form container --gpu FAMILY): an image FROM scratch that drives the GPU
# itself, through VFIO, with no NVIDIA kernel driver on the host or in it,
# behind the same front end as the CPU images:
#   /server               TIE's Go server (server/), from the CPU images' source
#                         and Go version: HTTP, TLS (TIE_TLS_CERT, TIE_TLS_KEY), the
#                         bearer token (TIE_API_KEY), limits, queue, streaming, the
#                         model check. Without what only the CPU engines have
#                         (-tags gpu: Kev and draft models), and in an image
#                         with its model without the download (nofetch)
#   /tie-gpu              its engine worker (TIE_ENGINE_PATH): TIE's GPU engine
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
# FAMILY nvidia-linux-arm64: the same for linux/arm64, a DGX Spark (gpu/arm64).
# FAMILY amd-v710: the Radeon PRO V710 of Azure's NVads V710 v5, on TIE's own
# driver (gpu/vfio/amd, docs/GPU-AMD.md), through VFIO too, but the GPU is given
# none of the host's memory. The image carries AMD's firmware in /firmware
# (scripts/gpu/firmware.sh fetch-amd: pinned, unchanged) with AMD's licence,
# which allows that, there and in /licenses.
# On a host without an IOMMU the GPU can read and write all of the host's
# memory; the worker drives it there only with TIE_GPU_FULL_HOST_ACCESS=1 in
# the container's environment: for a VM dedicated to TIE only (gpu/README.md).
#   WEIGHTS=FILE        the model, a GGUF (required, but for an image that downloads it)
#   TIE_MODEL_URL=URL TIE_MODEL_SHA256=HEX TIE_MODEL_SIZE=BYTES MODEL_FILE=NAME
#                       instead of WEIGHTS: an image without the model, which the server
#                       downloads into /models on first start, a volume, and checks
#                       (server/fetch.go), as the Dockerfile's server-fetch does for CPUs.
#                       TIE_PLE_URL, TIE_PLE_SHA256, TIE_PLE_SIZE, PLE_FILE: the PLE table too
#                       TIE_MTP_URL, TIE_MTP_SHA256, TIE_MTP_SIZE, MTP_FILE: the
#                       file with the model's guessing layer
#   PLE_WEIGHTS=FILE    a Qwen4 model's PLE table, its second GGUF: /model/ple.gguf
#   TIE_MODEL_NAME=NAME     the model id the API serves (default: the file's name)
#   LICENSES_DIR=DIR    licence texts and notice for /licenses (optional)
#   GPU_PROGRAM=FILE    a tie-gpu built already by vfio.sh FAMILY
#   STEERING=0          without the module that steers a model (docs/STEERING.md), in both programs
#   HTTP_PORT (8080)    the port the server listens on (TIE_LISTEN)
#   OCI_OUT=FILE        also docker save the image there
#   LABELS_FILE=FILE    more labels, one KEY=VALUE a line (tie build)
#   ATTESTED=FILE       push it to TAG with buildx's SBOM and provenance beside it,
#                       and write buildx's metadata (the digest) to FILE: for a
#                       release (gpu-container.yml), whose TAG is in a registry
#                       of the runner's own. Needs a buildx builder that can
# Needs docker with BuildKit; what vfio.sh needs when GPU_PROGRAM is not
# given.
set -eu
umask 022       # (the files go into the image as they are: nobody but their owner may write to them)
top=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "container.sh: $*" >&2; exit 1; }
[ $# -eq 2 ] || die "usage: container.sh FAMILY TAG (WEIGHTS=model.gguf)"
fam=$1 tag=$2
case $fam in nvidia-*|amd-v710|null) ;; *) die "FAMILY is a GPU family (nvidia-linux, nvidia-linux-arm64, nvidia-ga10x, nvidia-ad10x, amd-v710)" ;; esac
case $fam in *-arm64) platform=linux/arm64 ;; *) platform=linux/amd64 ;; esac
case $fam in nvidia-linux | nvidia-linux-arm64) driver=1 ;; *) driver= ;; esac         # NVIDIA's own, on the host
: "${HTTP_PORT:=8080}" "${TIE_MODEL_URL:=}" "${TIE_PLE_URL:=}" "${TIE_MTP_URL:=}"
if [ -n "$TIE_MODEL_URL" ]; then
	[ -z "${WEIGHTS:-}${PLE_WEIGHTS:-}" ] || die "WEIGHTS puts the model into the image, TIE_MODEL_URL leaves it out: one of the two"
	# (the others run as root without a capability, which can't write into a volume of the server's user)
	case $driver$fam in 1*|null) ;; *) die "only the nvidia-linux container downloads its model" ;; esac
	WEIGHTS=${MODEL_FILE:?MODEL_FILE=the name the model file gets in /models}
	for v in "$TIE_MODEL_URL" "${TIE_MODEL_SHA256:?the sha256 of the model file}" "${TIE_MODEL_SIZE:?its size in bytes}" "$MODEL_FILE" \
		${TIE_PLE_URL:+"$TIE_PLE_URL" "${TIE_PLE_SHA256:?the sha256 of the PLE table}" "${TIE_PLE_SIZE:?its size in bytes}" "${PLE_FILE:?its name in /models}"} \
		${TIE_MTP_URL:+"$TIE_MTP_URL" "${TIE_MTP_SHA256:?the sha256 of the guessing layer}" "${TIE_MTP_SIZE:?its size in bytes}" "${MTP_FILE:?its name in /models}"}; do
		case $v in *[!A-Za-z0-9:/._%+-]*) die "'$v' is no address, name, size or sha256 for an image" ;; esac
	done
	case $MODEL_FILE:${PLE_FILE:-}:${MTP_FILE:-} in */*) die "MODEL_FILE, PLE_FILE and MTP_FILE are names, without a folder" ;; esac
else
	: "${WEIGHTS:?WEIGHTS=the model file (GGUF)}"
	[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file"
fi
case $WEIGHTS in *.gguf|*.GGUF) ;; *) die "the GPU engine reads GGUF files only" ;; esac
case $WEIGHTS in -*) WEIGHTS=./$WEIGHTS ;; esac         # (or a tool below would take it for an option)
name=${TIE_MODEL_NAME:-$(basename "$WEIGHTS" .gguf)}
# These go into the Dockerfile as they are, and a file's name can come from anybody: a space or a new line in one would set
# more than the name
case $name in ""|*[!A-Za-z0-9:/._%+-]*) die "'$name' is no model name for an image: set TIE_MODEL_NAME (letters, digits and : / . _ % + -)" ;; esac
case $HTTP_PORT in ""|*[!0-9]*) die "HTTP_PORT=$HTTP_PORT is no port" ;; esac
case ${RUN_URL:-} in *[!A-Za-z0-9:/._%+-]*) die "RUN_URL=$RUN_URL is no address" ;; esac
prog=${GPU_PROGRAM:-}
if [ -z "$prog" ]; then
	sh "$top/scripts/gpu/vfio.sh" "$fam"
	prog=$top/build/gpu/vfio/$fam/tie-gpu
fi
[ -x "$prog" ] || die "no program $prog (scripts/gpu/vfio.sh $fam)"
# the Go toolchain of the CPU images (Dockerfile), and what this server leaves out (server/README.md)
goimage=$(sed -n 's/^ARG GO_IMAGE=//p' "$top/Dockerfile")
[ -n "$goimage" ] || die "no GO_IMAGE in $top/Dockerfile"
MODULES_OF=gpu; . "$top/scripts/modules.sh"
tags=gpu$MODULE_TAGS                                   # (their order is in the program, so it's the same wherever one is built)
[ -n "$TIE_MODEL_URL" ] || tags=$tags,nofetch
[ "$platform" != linux/arm64 ] || tags=$tags,nocvm     # (as in the Dockerfile: evidence that x86-64 machines alone give)
module_labels=
for m in $MODULE_LABELS; do module_labels="$module_labels io.github.jpr5.tie.${m%%=*}=\"${m#*=}\""; done
ctx=$top/build/gpu/container/$fam
rm -rf "$ctx"
mkdir -p "$ctx/model" "$ctx/licenses"
cp "$prog" "$ctx/tie-gpu"
[ -n "$TIE_MODEL_URL" ] || ln "$WEIGHTS" "$ctx/model/model.gguf" 2>/dev/null || cp "$WEIGHTS" "$ctx/model/model.gguf"
plecopy= pleenv=
if [ -n "${PLE_WEIGHTS:-}" ]; then
	[ -f "$PLE_WEIGHTS" ] || die "PLE_WEIGHTS=$PLE_WEIGHTS is not a file"
	ln "$PLE_WEIGHTS" "$ctx/model/ple.gguf" 2>/dev/null || cp "$PLE_WEIGHTS" "$ctx/model/ple.gguf"
	plecopy="COPY --chmod=0555 model/ple.gguf /model/ple.gguf" pleenv=" TIE_PLE_PATH=/model/ple.gguf"
fi
# the server's tracked files (an untracked .go file would change the binary)
if git -C "$top" rev-parse --git-dir > /dev/null 2>&1; then
	(cd "$top" && git ls-files -z server | xargs -0 tar -cf -) | tar -xf - -C "$ctx"
else
	cp -R "$top/server" "$ctx/server"
fi
if [ -n "${LICENSES_DIR:-}" ]; then cp -R "$LICENSES_DIR/." "$ctx/licenses/"; fi
sha() {
	# (the file on stdin: beside a name with a backslash both write the sum in another way)
	if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"; else shasum -a 256 < "$1"; fi | cut -d' ' -f1
}
fwcopy=
if [ "$fam" = amd-v710 ]; then
	# the pinned files, checked, and no other
	sh "$top/scripts/gpu/firmware.sh" fetch-amd
	amdfw=$(sh "$top/scripts/gpu/firmware.sh" dir-amd)
	mkdir -p "$ctx/firmware"
	for f in $(awk '$1 == "amd-file" { print $2 }' "$top/gpu/firmware.pins"); do cp "$amdfw/${f##*/}" "$ctx/firmware/"; done
	cp "$amdfw/LICENSE.amdgpu" "$ctx/licenses/AMD-FIRMWARE.TXT"
	sed "s|@AMD_COMMIT@|$(awk '$1 == "amd-commit" { print $2 }' "$top/gpu/firmware.pins")|" "$top/licenses/notices/amd-firmware.txt" >> "$ctx/licenses/NOTICE.TXT"
	fwcopy="COPY --chmod=0555 firmware/ /firmware/"         # (the directory too: root without a capability has to enter it)
fi
slots=1
if [ -n "$driver" ]; then
	slots=auto                                      # (as imagebuild/gpu.go: the engine knows its card and the model, slots.inc sl_ran)
	form=gpu-container-linux
	who='# NVIDIA'"'"'s device nodes are open to every user
USER 65532:65532'
	fwenv=
elif [ "$fam" = amd-v710 ]; then
	form=gpu-container-amd
	who="# root: the VFIO group of a machine without an IOMMU is root's only"
	fwenv=" TIE_FIRMWARE=/firmware TIE_AMDVF_BAR0=/bar0"
else
	form=gpu-container
	who="# root: the VFIO group of a host without an IOMMU is root's only, and the worker reads the hugepage's physical address"
	fwenv=" TIE_FIRMWARE=/firmware"
fi
# the workflow run that builds it (gpu-container.yml): a tag it pushed is its own
runlabel=
[ -z "${RUN_URL:-}" ] || runlabel="LABEL io.github.jpr5.tie.build.run=\"$RUN_URL\""
# the model: a layer with its check file, or where it is downloaded to and what from
if [ -z "$TIE_MODEL_URL" ]; then
	modelsha=$(sha "$WEIGHTS")
	stages="# the model's check file, as the Dockerfile's modelcheck stage writes it
FROM --platform=\$BUILDPLATFORM $goimage AS modelcheck
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/go.mod server/go.sum /src/server/
COPY server/internal/access/ /src/server/internal/access/
COPY server/internal/modelcrc/ /src/server/internal/modelcrc/
COPY server/internal/onefile/ /src/server/internal/onefile/
COPY server/internal/stdout/ /src/server/internal/stdout/
COPY server/cmd/tie-crc/ /src/server/cmd/tie-crc/
COPY model/model.gguf /out/model.gguf
RUN go build -trimpath -o /tie-crc ./cmd/tie-crc && /tie-crc write /out/model.gguf && rm /out/model.gguf

# always the same date, as in the Dockerfile's weights stage: the same model, the same layer
FROM --platform=\$BUILDPLATFORM $goimage AS model
RUN --mount=type=bind,source=model,target=/in install -D -m 0555 /in/model.gguf /image/model/model.gguf \\
 && touch -d @946684800 /image/model/model.gguf /image/model"
	modelcopy="COPY --from=model /image/ /
$plecopy"
	modelcrc="COPY --chmod=0555 --from=modelcheck /out/model.gguf.crc /model/model.gguf.crc"
	modelenv="TIE_MODEL_PATH=/model/model.gguf$pleenv"
	volume=
else
	modelsha=$TIE_MODEL_SHA256
	debian=$(sed -n 's/^ARG DEBIAN_IMAGE=//p' "$top/Dockerfile")
	[ -n "$debian" ] || die "no DEBIAN_IMAGE in $top/Dockerfile"
	stages="# what a download over HTTPS needs, as in the Dockerfile's fetchdir stage
FROM --platform=\$BUILDPLATFORM $debian AS fetchdir
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/* \\
 && mkdir -p /models /fetch-licenses \\
 && cp /usr/share/common-licenses/MPL-2.0 /fetch-licenses/MPL-2.0.TXT \\
 && cp /usr/share/doc/ca-certificates/copyright /fetch-licenses/CA-CERTIFICATES.TXT"
	modelcopy="COPY --from=fetchdir /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=fetchdir /fetch-licenses/ /licenses/
COPY --from=fetchdir --chown=65532:65532 /models /models"
	modelcrc=
	modelenv="TIE_MODEL_PATH=/models/$MODEL_FILE TIE_MODEL_URL=$TIE_MODEL_URL TIE_MODEL_SHA256=$TIE_MODEL_SHA256 TIE_MODEL_SIZE=$TIE_MODEL_SIZE"
	[ -z "$TIE_PLE_URL" ] || modelenv="$modelenv TIE_PLE_PATH=/models/$PLE_FILE TIE_PLE_URL=$TIE_PLE_URL TIE_PLE_SHA256=$TIE_PLE_SHA256 TIE_PLE_SIZE=$TIE_PLE_SIZE"
	[ -z "$TIE_MTP_URL" ] || modelenv="$modelenv TIE_MTP_PATH=/models/$MTP_FILE TIE_MTP_URL=$TIE_MTP_URL TIE_MTP_SHA256=$TIE_MTP_SHA256 TIE_MTP_SIZE=$TIE_MTP_SIZE"
	volume="VOLUME /models"
fi
cat > "$ctx/Dockerfile" <<EOF
# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# the front end: as the Dockerfile's frontend stages, the same source
FROM --platform=\$BUILDPLATFORM $goimage AS frontend
ARG TARGETOS
ARG TARGETARCH
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/ /src/server/
RUN GOOS="\$TARGETOS" GOARCH="\$TARGETARCH" go build -trimpath -tags "$tags" -ldflags="-s -w" -o /out/server .

$stages

FROM scratch
COPY --from=frontend /out/server /server
COPY tie-gpu /tie-gpu
$modelcopy
$fwcopy
$modelcrc
COPY licenses/ /licenses/
$who
ENV TIE_LISTEN=:$HTTP_PORT TIE_ENGINE_PATH=/tie-gpu TIE_ENGINE_DEFAULT_MODE=fast $modelenv \\
    TIE_MODEL_NAME=$name TIE_CTX_LEN=auto TIE_SLOTS=$slots TIE_WORKERS=1$fwenv
$volume
EXPOSE $HTTP_PORT
LABEL$module_labels io.github.jpr5.tie.form="$form" io.github.jpr5.tie.gpu-family="$fam" \\
      io.github.jpr5.tie.program-sha256="$(sha "$prog")" io.github.jpr5.tie.model-sha256="$modelsha"
$runlabel
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]
EOF
set --
if [ -n "${LABELS_FILE:-}" ]; then
	while IFS= read -r l; do set -- "$@" --label "$l"; done < "$LABELS_FILE"
fi
if [ -n "${ATTESTED:-}" ]; then
	docker buildx build --progress plain --platform $platform --provenance=mode=max --sbom=true "$@" \
		--metadata-file "$ATTESTED" --push -t "$tag" "$ctx"
	echo "container: $tag ($fam, $name)"
	exit 0
fi
DOCKER_BUILDKIT=1 docker build -q --platform $platform "$@" -t "$tag" "$ctx" > /dev/null
if [ -n "${OCI_OUT:-}" ]; then docker save -o "$OCI_OUT" "$tag"; fi
echo "container: $tag ($fam, $name, image $(docker image inspect -f '{{.Id}}' "$tag"))"
if [ -n "$driver" ]; then
	echo "run it (gpu/README.md, \"The GPU container\"): docker run -d --name tie --gpus all -p $HTTP_PORT:$HTTP_PORT -e TIE_API_KEY ${volume:+-v tie-models:/models }$tag"
	exit 0
fi
if [ "$fam" = amd-v710 ]; then
	cat <<EOF
run it on a V710 machine that scripts/gpu/v710-host.sh has prepared (docs/GPU-AMD.md, "The container"):
  docker run -d --name tie -p $HTTP_PORT:$HTTP_PORT -e TIE_API_KEY --read-only --cap-drop ALL --cap-add SYS_RAWIO \\
    --device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \\
    --mount type=bind,source=/sys/bus/pci/devices/0002:00:00.0/resource0_wc,target=/bar0 $tag
EOF
	exit 0
fi
cat <<EOF
run it on the GPU's host (gpu/README.md, "The GPU container"):
  docker run -d --name tie -p $HTTP_PORT:$HTTP_PORT -e TIE_API_KEY -e TIE_GPU_FULL_HOST_ACCESS=1 \\
    --device /dev/vfio/vfio --device /dev/vfio/noiommu-0 \\
    --cap-add SYS_RAWIO --cap-add SYS_ADMIN \\
    -v $top/build/gpu/firmware/VERSION:/firmware:ro $tag
  HTTPS: add -v DIR:/tls:ro -e TIE_TLS_CERT=/tls/cert.pem -e TIE_TLS_KEY=/tls/key.pem
EOF
