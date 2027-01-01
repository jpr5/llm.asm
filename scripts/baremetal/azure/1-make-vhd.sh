#!/bin/sh
# 1-make-vhd.sh [DISK.img] -- the disk image as a fixed-size VHD in out/disk.vhd.
# Run on the workstation; talks to nothing.
#
# Without an argument the image is built from the checked-out tree:
#   TIE_IMAGE_ENGINE=echo ./1-make-vhd.sh                    no model: platform and network only
#   TIE_MODEL=/path/x.asmbin ./1-make-vhd.sh           the inference engine with that model
# TIE_BUILD=make uses the local toolchain (docs/BAREMETAL.md, "Build and boot under
# QEMU"), TIE_BUILD=docker a linux/arm64 container with that toolchain; the default
# is docker on macOS and make elsewhere. TIE_ARCH=x64 builds the x86-64 image
# (make baremetal-image-x86; with docker in a linux/amd64 container, since
# the x86 engine's objects are built on an x86-64 host only).
#
# With an argument that image is used as it is; give its bearer token as
# TIE_API_KEY= (the api_key= of its LLM.CFG) for 5-http-test.sh.
# TIE_TOKEN_FROM=metadata leaves api_key= out of LLM.CFG; 3-launch.sh then passes
# the token as user data (TIE_API_KEY=...).
# TIE_CVM=1 builds the confidential VM image (make baremetal-image-x86-cvm), always
# with the token in the user data: that image measures LLM.CFG and does not
# start with api_key= in it. TIE_LICENSES_DIR=dir puts dir's files (BUILD.JSON: the
# measured build manifest) in \LICENSES; with TIE_BUILD=docker it must be inside
# the repository.
RIG_FRESH=1
. "$(dirname "$0")/config.sh"
if [ "$CVM" = 1 ]; then
	[ -z "${TOKEN_FROM:-}" ] || [ "$TOKEN_FROM" = metadata ] || { echo "CVM=1 takes the token from the user data only" >&2; exit 1; }
	TOKEN_FROM=metadata
fi
IMG=${1:-}

RUN=$(new_run)
put run "$RUN"
put https "$HTTPS"
put token-from "${TOKEN_FROM:-}"

if [ -n "$IMG" ]; then
	[ -f "$IMG" ] || { echo "no such image: $IMG" >&2; exit 1; }
	put token "${TOKEN:-}"
else
	TOKEN=$(head -c 1024 /dev/urandom | LC_ALL=C tr -dc 'a-z0-9' | head -c 24)
	put token "$TOKEN"
	# LLM.CFG of the image: server mode, every bring-up step on the console
	cat > "$OUT/llm.cfg" <<CFG
mode=server
model_path=MODEL.BIN
port=$HTTP_PORT
model_name=$MODEL_NAME
trace=1
CFG
	[ "${TOKEN_FROM:-}" = metadata ] || echo "api_key=$TOKEN" >> "$OUT/llm.cfg"
	CFG_REL=${OUT#"$REPO"/}/llm.cfg
	if [ "$ENGINE" = echo ]; then
		TAGDIR="echo"
	else
		[ -n "$MODEL" ] || { echo "MODEL=file.asmbin is needed (or ENGINE=echo)" >&2; exit 1; }
		model_link "$MODEL"
		TAGDIR=asmllm-dual
	fi
	if [ "$ARCH" = x64 ]; then
		[ "$ENGINE" = echo ] || TAGDIR=asmllm
		MK="baremetal-image-x86 BMX_ENGINE=$([ "$ENGINE" = echo ] && echo echo || echo asmllm) BMX_CFG=$CFG_REL"
		if [ "$CVM" = 1 ]; then
			TAGDIR=cvm-$TAGDIR
			MK="baremetal-image-x86-cvm ${MK#baremetal-image-x86 }"
		fi
		PKGS="make nasm binutils mtools dosfstools gdisk"
		PLATFORM=linux/amd64
	else
		MK="baremetal-image-a64 BM_ENGINE=$([ "$ENGINE" = echo ] && echo echo || echo asmllm) BM_CFG=$CFG_REL"
		[ "$ENGINE" = echo ] || MK="baremetal-image-a64 BM_CFG=$CFG_REL"
		PKGS="make binutils mtools dosfstools gdisk"
		PLATFORM=linux/arm64
	fi
	: "${BUILD:=$([ "$(uname -s)" = Darwin ] && echo docker || echo make)}"
	if [ "$BUILD" = docker ]; then
		set -- -v "$REPO:/src"
		if [ -n "${LICENSES_DIR:-}" ]; then
			L=$(cd "$LICENSES_DIR" && pwd)
			case $L in
			"$REPO"/*) set -- "$@" -e "LICENSES_DIR=/src/${L#"$REPO"/}" ;;
			*) echo "LICENSES_DIR must be inside $REPO with BUILD=docker" >&2; exit 1 ;;
			esac
		fi
		MARG=""
		if [ "$ENGINE" != echo ]; then
			set -- "$@" --mount "$(mount_of "$MODEL_FILE" /model.asmbin)"
			MARG="MODEL=/model.asmbin"
		fi
		docker run --rm --platform "$PLATFORM" "$@" -w /src "$DOCKER_IMAGE" sh -c \
		  "apt-get -qq update && apt-get -qq install -y $PKGS >/dev/null && make $MK $MARG"
	elif [ "$ENGINE" = echo ]; then
		make -C "$REPO" $MK
	else
		make -C "$REPO" $MK MODEL="${OUT#"$REPO"/}/model/model.asmbin"
	fi
	if [ "$ARCH" = x64 ]; then IMG="$REPO/build/x86/bm/$TAGDIR/disk.img"; else IMG="$REPO/build/a64/bm/$TAGDIR/disk.img"; fi
fi

python3 "$HERE/vhd.py" "$IMG" "$OUT/disk.vhd"
echo "run $RUN: $OUT/disk.vhd from $IMG (commit $(git -C "$REPO" rev-parse --short HEAD))"
