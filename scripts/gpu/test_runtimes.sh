#!/bin/sh
# test_runtimes.sh -- runtimes.sh takes a runtime that another job assembled only if it is what this checkout would assemble
# itself: the smallest one (sm70), packed, taken again with the same bytes, and refused after a change of a source, of its stamp,
# cut short, under another's name and where a link stands in its place. In a copy of what it reads: nothing in build/ is touched.
# Needs what ops_sm70.sh needs
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
mkdir "$t/x"
(cd "$top" && tar -cf - 00-engine gpu/bm gpu/arm64 gpu/upstream shared scripts/gpu scripts/nasm_split.py scripts/modules.sh server/internal/modules/modules.tsv) | tar -xf - -C "$t/x"
cd "$t/x"
bad=0
R=scripts/gpu/runtimes.sh O=build/gpu/ops_sm70
sum() { (cd build/gpu && find ops_sm70 ops_sm70-src -type f | LC_ALL=C sort | xargs sha256sum) | sha256sum; }
sh $R pack ops_sm70 "$t/good.tgz" > /dev/null
was=$(sum)
gone() { rm -rf $O $O-src; }
is() { # taken|refused FILE WHAT [NAME]
	gone
	sh $R take "${4:-ops_sm70}" "$2" > "$t/out" 2>&1 || :
	got=refused; [ ! -e $O ] && [ ! -e $O-src ] && [ ! -e build/gpu/ops ] || got=taken
	if [ "$got" = "$1" ] && [ -z "$(ls -A build/gpu | grep take)" ]; then echo "ok   $3: $got"; else echo "FAIL $3: $got: $(cat "$t/out")"; bad=1; fi
}
is taken "$t/good.tgz" "what was packed here"
[ "$(sum)" = "$was" ] && echo "ok   byte for byte" || { echo "FAIL other bytes"; bad=1; }
sh $R make ops_sm70 > "$t/out"; [ ! -s "$t/out" ] && echo "ok   and it isn't assembled again" || { echo "FAIL it is assembled again"; bad=1; }
echo '; another' >> gpu/bm/blob_shim.asm; is refused "$t/good.tgz" "another source"; sed -i '$d' gpu/bm/blob_shim.asm
is taken "$t/good.tgz" "that source as before"
head -c 100000 "$t/good.tgz" > "$t/short.tgz"; is refused "$t/short.tgz" "a file cut short"
is refused "$t/good.tgz" "under another's name" ops
other() { # COMMAND: the same archive after it
	rm -rf "$t/o"; mkdir "$t/o"; tar -xzf "$t/good.tgz" -C "$t/o"; (cd "$t/o" && eval "$1"); tar -czf "$t/other.tgz" -C "$t/o" .
}
other 'echo 0 > ops_sm70/stamp'; is refused "$t/other.tgz" "another stamp"
other 'rm ops_sm70/stamp'; is refused "$t/other.tgz" "no stamp"
other 'rm -r ops_sm70-src'; is refused "$t/other.tgz" "half of it"
other 'mv ops_sm70 kept; ln -s kept ops_sm70'; is refused "$t/other.tgz" "a link in its place"
PATH="$t/bin:$PATH"; mkdir "$t/bin"; printf '#!/bin/sh\necho "NASM version 0"\n' > "$t/bin/nasm"; chmod +x "$t/bin/nasm"; is refused "$t/good.tgz" "another nasm"
[ $bad = 0 ] && echo "test_runtimes: ok" || { echo "test_runtimes: FAIL"; exit 1; }
