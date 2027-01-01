#!/bin/sh
# check_tree.sh -- fail if the tree tracks a built executable or a file over
# 2 MiB, or has a line twice where git keeps both sides of a merge
# (.gitattributes). Run by CI and before a push.
rc=0
python3 - <<'EOF' || rc=1
import os, subprocess, sys
files = [f for f in subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True, check=True).stdout.split("\0") if f]
if not files:
    sys.exit("check_tree.sh: git names no files")
bad = 0
for f in files:
    if not os.path.isfile(f):
        continue
    size = os.path.getsize(f)
    if size > 2 << 20:
        bad = 1
        print("too large (%d bytes): %s" % (size, f))
    with open(f, "rb") as g:
        head = g.read(4)
    if head in (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe") or head[:2] == b"MZ":
        bad = 1
        print("executable: " + f)
sys.exit(bad)
EOF
twice=$(awk -F'|' 'FNR == 1 || (FILENAME ~ /[.]md$/ && !/^\|/) { split("", seen) }	# a table of its own
	FILENAME ~ /[.]md$/ ? /^\| `/ && seen[$2]++ : !/^#/ && seen[$0]++ { print FILENAME ":" FNR ": twice: " substr($0, 1, 80) }' \
	docs/TESTING.md scripts/image_parts*_all.tsv)
[ -z "$twice" ] || { echo "$twice"; rc=1; }
exit $rc
