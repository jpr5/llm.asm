#!/bin/sh
# 1-upload-source.sh -- pack the checked-out tree and the boot configuration
# for the helper instance. Run on the workstation.
# TIE_TOKEN_FROM=metadata leaves api_key= out of LLM.CFG; 3-launch.sh then passes
# the token as user data (TIE_API_KEY=...).
. "$(dirname "$0")/config.sh"

RUN=$(new_run)
put run "$RUN"
TOKEN=$(head -c 1024 /dev/urandom | LC_ALL=C tr -dc 'a-z0-9' | head -c 24)
put token "$TOKEN"
put model-key "$MODEL_KEY"
put model-name "$MODEL_NAME"
put token-from "${TOKEN_FROM:-}"

# LLM.CFG of the image: server mode, every bring-up step on the console
cat > "$OUT/llm.cfg" <<CFG
mode=server
model_path=MODEL.BIN
port=$HTTP_PORT
model_name=$MODEL_NAME
trace=1
CFG
[ "${TOKEN_FROM:-}" = metadata ] || echo "api_key=$TOKEN" >> "$OUT/llm.cfg"

git -C "$REPO" archive --format=tar.gz HEAD > "$OUT/src.tgz"
aws s3 cp "$OUT/src.tgz" "$S3/$RUN/src.tgz"
aws s3 cp "$OUT/llm.cfg" "$S3/$RUN/llm.cfg"
echo "model s3://$BUCKET/$MODEL_KEY, reported as $MODEL_NAME"
echo "run $RUN: source at $S3/$RUN/ (commit $(git -C "$REPO" rev-parse --short HEAD))"
