#!/bin/bash
# userdata.sh -- user data of the load-test instance (arm64 Amazon Linux
# 2023, 8+ CPUs). 1-run.sh fills in the settings, each one as a quoted word
# (../baremetal/rig.py fill). Needs S3
# read/write on the bucket (instance profile). Builds the engine from the
# uploaded source, takes the prebuilt server and loadgen binaries, runs
# run.sh, uploads the output and writes `done` or `failed` to <run>/status.
# Halts itself MAX_HOURS hours after boot and 10 minutes after finishing.
set -uxo pipefail
export HOME=/root
RUN=@RUN@ BUCKET=@BUCKET@ LPREFIX=@LPREFIX@ MODEL_PREFIX=@MODEL_PREFIX@ MODEL_KEY=@MODEL@ MAX_HOURS=@MAX_HOURS@ TYPE=@TYPE@ SCRIPT=@SCRIPT@
S3="s3://$BUCKET/$LPREFIX/$RUN"
W=/var/tmp/load
mkdir -p $W && cd $W
exec > >(tee $W/instance.log) 2>&1
shutdown -h +$((MAX_HOURS * 60)) || true
UPLOADER=""
finish() {
	[ -z "$UPLOADER" ] || kill "$UPLOADER" 2>/dev/null || true
	aws s3 cp --recursive --only-show-errors $W/out "$S3/out" || true
	aws s3 cp --only-show-errors $W/instance.log "$S3/instance.log" || true
	echo "$1" | aws s3 cp - "$S3/status" || true
	shutdown -c || true
	shutdown -h +10 || true
}
trap 'finish failed' ERR
set -e
( while sleep 60; do aws s3 cp --only-show-errors $W/instance.log "$S3/instance.log" || true; done ) &
UPLOADER=$!
dnf install -y tar gzip binutils make gcc procps-ng util-linux
aws s3 cp --only-show-errors "$S3/src.tgz" src.tgz
mkdir -p src && tar -xzf src.tgz -C src
aws s3 cp --only-show-errors --recursive "$S3/bin" bin
chmod +x bin/*
make -C src inference-a64-fast > engine-build.log 2>&1
aws s3 cp --only-show-errors "s3://$BUCKET/$MODEL_PREFIX/$MODEL_KEY" model.gguf
OLD=""; [ -x bin/server-old ] && OLD=$W/bin/server-old
WORK=$W MODEL=$W/model.gguf ENGINE=$W/src/build/a64/fast/asm-llm SERVER_NEW=$W/bin/server SERVER_OLD=$OLD \
	LOADGEN=$W/bin/loadgen STEP=@STEP@ SOAK=@SOAK@ WORKER_SETS=@WORKER_SETS@ META="$TYPE" bash "src/scripts/load/$SCRIPT"
trap - ERR
finish done
