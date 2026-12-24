#!/bin/sh
# receipt-cfg.sh MODEL.CRC MODEL_SHA256 VERSION REVISION -- the lines of LLM.CFG
# a no-OS image's replay receipts take from it (docs/RECEIPTS.md, "The model's
# fingerprint"), on stdout: the model's sha256, tied to its check file by that
# file's own CRC (its bytes 28..31, little-endian), and the engine's version
# and commit. An empty VERSION or REVISION: no line, the receipt says "unknown".
# KEY=ple: the lines of a Qwen4 model's second file instead, its sha256 and CRC alone.
# Used by raw-image.sh and scripts/gpu/image.sh.
set -eu
[ $# -eq 4 ] || { echo "usage: receipt-cfg.sh MODEL.CRC MODEL_SHA256 VERSION REVISION" >&2; exit 2; }
sha=$2 version=$3 revision=$4
# shellcheck disable=SC2046
set -- $(od -An -tx1 -j28 -N4 "$1")
[ $# -eq 4 ] || { echo "receipt-cfg.sh: not a model check file" >&2; exit 1; }
printf '%s_sha256=%s\n%s_crc=%s\n' "${KEY:-model}" "$sha" "${KEY:-model}" "$4$3$2$1"
[ -z "$version" ] || printf 'engine_version=%s\n' "$version"
[ -z "$revision" ] || printf 'engine_commit=%s\n' "$revision"
