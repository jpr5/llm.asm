#!/bin/sh
# refresh.sh COMMIT -- set gpu/upstream to what the GPU engine reads of upstream's
# shared/, and scripts/check_isa.py, at COMMIT, the upstream commit a merge brought
# in, and record COMMIT in gpu/upstream/COMMIT. Run it after each upstream merge,
# beside the merge's 00-engine, so the GPU engine always builds against the shared
# code of its own upstream commit. A file that the build then misses goes into the
# list below.
set -eu
c=${1:?usage: scripts/gpu/refresh.sh COMMIT}
top=$(git rev-parse --show-toplevel)
cd "$top"
git cat-file -e "$c^{commit}" 2>/dev/null || { echo "refresh.sh: no commit $c here (fetch upstream first)" >&2; exit 1; }
rm -rf gpu/upstream
mkdir -p gpu/upstream/scripts
# shellcheck disable=SC2046
git archive "$c" $(for f in constants.inc f16_sse2.inc isa.inc math.asm pretok.asm sse2_compat.inc syscalls.asm tokenizer.asm unicode.inc; do echo "shared/$f"; done) | tar -x -C gpu/upstream
git show "$c:scripts/check_isa.py" > gpu/upstream/scripts/check_isa.py
git rev-parse "$c" > gpu/upstream/COMMIT
if ! git diff --quiet "$c" -- 00-engine; then
	echo "refresh.sh: 00-engine here is not upstream's at $c; merge that commit first" >&2
	exit 1
fi
echo "gpu/upstream: upstream's shared/ at $(git rev-parse --short "$c")"
