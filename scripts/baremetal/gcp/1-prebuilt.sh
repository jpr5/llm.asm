#!/bin/sh
# 1-prebuilt.sh [DISK.img] -- the run's image without a helper instance: a
# disk image is packed as Compute Engine imports one (pack.py), uploaded,
# and made an arm64 (TIE_ARCH=x86_64: an x86-64) UEFI image with the gVNIC
# feature. Needs python3.
#
# Without an argument the disk image is built from the checked-out tree:
#   TIE_IMAGE_ENGINE=echo ./1-prebuilt.sh                    no model: platform and network only
#   TIE_MODEL=/path/x.asmbin ./1-prebuilt.sh           the inference engine with that model
# TIE_BUILD=make uses the local toolchain (docs/BAREMETAL.md, "Build and boot under
# QEMU"), TIE_BUILD=docker a linux/arm64 container with that toolchain; the default
# is docker on macOS and make elsewhere. With a model, the Linux binary's
# answer to PROMPT / MAX_TOKENS is recorded as out/expected.txt for
# 5-http-test.sh (in the container it runs natively on an Arm host).
#   TIE_GVNIC=dqo-rda      gvnic= in the image's LLM.CFG (a queue format)
#   TIE_TOKEN_FROM=metadata  no api_key= in LLM.CFG; 3-launch.sh passes the token
#                      as the user-data attribute (TIE_API_KEY=...)
#
# With an argument that image is used as it is:
#   TIE_API_KEY=...          the api_key= of its LLM.CFG, for 5-http-test.sh
#   TIE_EXPECTED=file      the Linux binary's answer; without it 5-http-test.sh
#                      only asks for an answer
#   TIE_MODEL_NAME=id      the model id /v1/models should report (not checked if empty)
RIG_FRESH=1
. "$(dirname "$0")/config.sh"
IMG=${1:-}
plain MODEL_NAME "${MODEL_NAME:-}"
if [ -n "$(get image)" ]; then
	echo "run $RUN already has an image: ./6-cleanup.sh --keep-bucket, then this script, for a new one" >&2; exit 1
fi
if [ -z "$RUN" ]; then
	RUN=$(new_run)
	put run "$RUN"
	GS="gs://$BUCKET/$PREFIX/$RUN"
	NAME="llm-asm-bm-$RUN"
	LABELS="rig=llm-asm-baremetal,run=$RUN"
fi
put https "$HTTPS"
rm -f "$OUT/expected.txt"

if [ -n "$IMG" ]; then
	[ -f "$IMG" ] || { echo "no such image: $IMG" >&2; exit 1; }
	put token "${TOKEN:-}"
	put model-name "${MODEL_NAME:-}"
	if [ -n "${EXPECTED:-}" ]; then cp "$EXPECTED" "$OUT/expected.txt"; fi
else
	TOKEN=$(head -c 1024 /dev/urandom | LC_ALL=C tr -dc 'a-z0-9' | head -c 24)
	put token "$TOKEN"
	put token-from "${TOKEN_FROM:-}"
	if [ "$ENGINE" = echo ]; then
		put model-name "${MODEL_NAME:-echo}"
		TAGDIR="echo"
	else
		[ -n "$MODEL" ] || { echo "MODEL=file.asmbin is needed (or ENGINE=echo)" >&2; exit 1; }
		model_link "$MODEL"
		put model-name "${MODEL_NAME:-qwen3-0.6b}"
		TAGDIR=asmllm-dual
	fi
	# LLM.CFG of the image: server mode, every bring-up step on the console
	{
		echo "mode=server"
		echo "model_path=MODEL.BIN"
		echo "port=$HTTP_PORT"
		[ "${TOKEN_FROM:-}" = metadata ] || echo "api_key=$TOKEN"
		printf 'model_name=%s\n' "$(get model-name)"      # (some shells' echo makes a new line of \n)
		echo "trace=1"
		[ -n "$GVNIC" ] && echo "gvnic=$GVNIC"
		true
	} > "$OUT/llm.cfg"
	printf '%s' "$PROMPT" > "$OUT/prompt.txt"
	CFG_REL=${OUT#"$REPO"/}/llm.cfg
	OUT_REL=${OUT#"$REPO"/}
	M=$OUT_REL/model/model.asmbin
	PKGS="make binutils mtools dosfstools gdisk"
	: "${BUILD:=$([ "$(uname -s)" = Darwin ] && echo docker || echo make)}"
	if [ "$ARCH" = x86_64 ]; then
		# the x86 image; the Linux binary's answer is not recorded (it would
		# need an x86-64 host or emulator): 5-http-test.sh only asks for one
		# (with docker in a linux/amd64 container: the x86 engine's objects
		# are built on an x86-64 host only)
		PKGS="make nasm binutils mtools dosfstools gdisk"
		if [ "$ENGINE" = echo ]; then
			STEPS="make baremetal-image-x86 BMX_ENGINE=echo BMX_CFG=$CFG_REL"
		else
			STEPS="make baremetal-image-x86 BMX_ENGINE=asmllm BMX_CFG=$CFG_REL MODEL=$M"
			TAGDIR=asmllm
		fi
	elif [ "$ENGINE" = echo ]; then
		STEPS="make baremetal-image-a64 BM_ENGINE=echo BM_CFG=$CFG_REL"
	else
		STEPS="make baremetal-image-a64 BM_CFG=$CFG_REL MODEL=$M && make inference-a64 &&
		       build/a64/dual/asm-llm -m $M -p \"\$(cat $OUT_REL/prompt.txt)\" -n $MAX_TOKENS > $OUT_REL/expected.txt"
	fi
	if [ "$BUILD" = docker ]; then
		if [ "$ARCH" = x86_64 ]; then PLATFORM=linux/amd64; else PLATFORM=linux/arm64; fi
		set -- -v "$REPO:/src"
		# (the link leads nowhere in the container)
		[ "$ENGINE" = echo ] || set -- "$@" --mount "$(mount_of "$MODEL_FILE" /model.asmbin)"
		docker run --rm --platform "$PLATFORM" "$@" -w /src "$DOCKER_IMAGE" sh -c \
		  "apt-get -qq update && apt-get -qq install -y $PKGS >/dev/null && $(printf '%s' "$STEPS" | sed "s|$M|/model.asmbin|g")"
	else
		( cd "$REPO" && sh -c "$STEPS" )
	fi
	if [ "$ARCH" = x86_64 ]; then IMG="$REPO/build/x86/bm/$TAGDIR/disk.img"; else IMG="$REPO/build/a64/bm/$TAGDIR/disk.img"; fi
fi

python3 "$HERE/pack.py" "$IMG" "$OUT/image.tar.gz"
ensure_bucket
gcloud storage cp "$OUT/image.tar.gz" "$GS/image.tar.gz"
rm -f "$OUT/image.tar.gz"
make_image "$GS/image.tar.gz"
echo "image $NAME from $IMG (run $RUN, commit $(git -C "$REPO" rev-parse --short HEAD))"
