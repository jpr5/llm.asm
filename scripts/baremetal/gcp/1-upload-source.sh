#!/bin/sh
# 1-upload-source.sh -- pack the checked-out tree and the boot configuration
# for the helper instance of 2-make-image.sh, and put the model in the bucket.
# (That path needs instances with external addresses; 1-prebuilt.sh does
# not.) Run on the
# workstation. A second run keeps the run id and replaces the source, until
# 2-make-image.sh has made the image from it.
#   TIE_MODEL=/path/to/model.asmbin   needed until the model is in the bucket
RIG_FRESH=1
. "$(dirname "$0")/config.sh"

if [ -n "$(get image)" ]; then
	echo "run $RUN already has an image: ./6-cleanup.sh --keep-bucket, then this script, for a new one" >&2; exit 1
fi
if [ -z "$RUN" ]; then
	RUN=$(new_run)
	put run "$RUN"
	GS="gs://$BUCKET/$PREFIX/$RUN"
fi
[ -n "$(get token)" ] || put token "$(head -c 1024 /dev/urandom | LC_ALL=C tr -dc 'a-z0-9' | head -c 24)"
put https "$HTTPS"
put token-from "${TOKEN_FROM:-}"

ensure_bucket

# the model: once per bucket, under its checksum, which the helper holds against what it gets
MODEL_OBJECT=$(get model-object)
[ -n "$(get model-sha256)" ] || MODEL_OBJECT=""
if [ -n "$MODEL" ]; then
	[ -f "$MODEL" ] || { echo "MODEL=$MODEL: no such file" >&2; exit 1; }
	SUM=$(sha256_of "$MODEL")
	[ ${#SUM} -eq 64 ] || { echo "no checksum of $MODEL" >&2; exit 1; }
	MODEL_OBJECT="in/$SUM.asmbin"
	put model-object "$MODEL_OBJECT"
	put model-sha256 "$SUM"
	have=$(gcloud storage objects describe "gs://$BUCKET/$MODEL_OBJECT" --format='value(size)' 2>/dev/null || true)
	if [ "$have" = "$(wc -c < "$MODEL" | tr -d ' ')" ]; then
		echo "model already in the bucket: gs://$BUCKET/$MODEL_OBJECT"
	else
		gcloud storage cp "$MODEL" "gs://$BUCKET/$MODEL_OBJECT"
		put model-uploaded "$MODEL_OBJECT"
	fi
fi
if [ -z "$MODEL_OBJECT" ] || ! exists object "gs://$BUCKET/$MODEL_OBJECT"; then
	echo "no model in the bucket: MODEL=/path/to/model.asmbin $0" >&2; exit 1
fi

# LLM.CFG of the image: server mode, every bring-up step on the console
{
	echo "mode=server"
	echo "model_path=MODEL.BIN"
	echo "port=$HTTP_PORT"
	[ "${TOKEN_FROM:-}" = metadata ] || echo "api_key=$(get token)"
	echo "model_name=qwen3-0.6b"
	echo "trace=1"
	[ -n "$GVNIC" ] && echo "gvnic=$GVNIC"
	true
} > "$OUT/llm.cfg"

git -C "$REPO" archive --format=tar.gz HEAD > "$OUT/src.tgz"
gcloud storage cp "$OUT/src.tgz" "$GS/src.tgz"
gcloud storage cp "$OUT/llm.cfg" "$GS/llm.cfg"
gcloud storage rm "$GS/status" >/dev/null 2>&1 || true      # a new source: the image is built again
echo "run $RUN: source at $GS/ (commit $(git -C "$REPO" rev-parse --short HEAD)), model gs://$BUCKET/$MODEL_OBJECT"
