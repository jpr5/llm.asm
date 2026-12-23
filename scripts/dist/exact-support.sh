#!/bin/sh
# exact-support.sh list | check [vVERSION] -- the exact versions with support,
# from exact-support.tsv beside this file.
#   list    one line for each release the file names, tab separated:
#           RELEASE, its exact version, the last day of support, "supported"
#           or "ended". prune-amis.sh, prune-azure.sh and prune-gcp.sh keep the
#           images of all of them.
#   check   the file against server/exact.version: once that is N, every exact
#           version from 1 to N-1 has a line. With vVERSION, a release about
#           to be made: if its exact version has a line, the line names this
#           release, or its images would go with the next prune.
#
#   EXACT_SUPPORT   the files to read (default: the one beside this script). The
#                   release workflow gives the tag's and main's: an old
#                   branch's copy does not know of later versions. What either
#                   names counts.
#   TODAY           YYYY-MM-DD (default: today, UTC), for the tests
#
# A file that is missing, or a line that is not as the file's header says, is
# an error (exit status 1): then nothing may be deleted.
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] && [ $# -le 2 ] || die "usage: exact-support.sh list | check [vVERSION]"
WHAT=$1 TAG=${2:-}
case $WHAT:$TAG in list:|check:|check:v[0-9]*) ;; *) die "usage: exact-support.sh list | check [vVERSION]" ;; esac
: "${EXACT_SUPPORT:=$DIST/exact-support.tsv}" "${TODAY:=$(date -u +%Y-%m-%d)}"
need_tool python3
NOW=$(cat "$REPO/server/exact.version") || die "cannot read server/exact.version"
# shellcheck disable=SC2086
python3 - "$WHAT" "$TAG" "$NOW" "$TODAY" $EXACT_SUPPORT <<'PY'
import datetime, re, sys
what, tag, now, today = sys.argv[1:5]
files = sys.argv[5:]


def stop(msg):
    sys.exit("exact-support.sh: " + msg)


def day(s, where):
    try:
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", s):
            raise ValueError
        return datetime.date(*map(int, s.split("-")))
    except ValueError:
        stop("%s: '%s' is not a date YYYY-MM-DD" % (where, s))


today = day(today, "TODAY")
lines = []          # (exact version, [releases], last day)
for path in files:
    seen = set()
    try:
        text = open(path, encoding="utf-8").read()
    except (OSError, UnicodeDecodeError) as e:
        stop("cannot read %s: %s" % (path, e))
    for n, l in enumerate(text.split("\n"), 1):
        if not l.strip() or l.startswith("#"):
            continue
        where = "%s line %d" % (path, n)
        f = l.split("\t")
        if len(f) != 4:
            stop("%s: %d fields, not 4 with a tab between them" % (where, len(f)))
        version, branch, last, ends = f
        if not re.fullmatch(r"[1-9][0-9]*", version):
            stop("%s: exact version '%s' is not a whole number from 1" % (where, version))
        if version in seen:
            stop("%s: exact version %s has a line already" % (where, version))
        seen.add(version)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", branch):
            stop("%s: '%s' is not a branch name" % (where, branch))
        ends = day(ends, where)
        if last == "-":
            if ends >= today:
                stop("%s: exact version %s has support until %s: name its last release" % (where, version, ends))
            releases = []
        else:
            releases = last.split(",")
            for r in releases:
                if not re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", r):
                    stop("%s: '%s' is not a release X.Y.Z" % (where, r))
        lines.append((int(version), releases, ends))

if what == "list":
    for version, releases, ends in lines:
        for r in releases:
            print("%s\t%d\t%s\t%s" % (r, version, ends, "supported" if ends >= today else "ended"))
    sys.exit(0)

if re.fullmatch(r"0\.[1-9][0-9]*", now.strip()):
    cur = 0          # before exact version 1 nothing is kept
elif re.fullmatch(r"[1-9][0-9]*", now.strip()):
    cur = int(now)
else:
    stop("server/exact.version: '%s' is neither 0.N nor a whole number from 1" % now.strip())
have = {v for v, _, _ in lines}
missing = [str(v) for v in range(1, cur) if v not in have]
if missing:
    stop("server/exact.version is %d, and exact-support.tsv has no line for exact version %s" % (cur, ", ".join(missing)))
if tag and cur in have:
    named = {r for v, rs, _ in lines for r in rs if v == cur}
    if tag[1:] not in named:
        stop("%s is a release of exact version %d, whose line in exact-support.tsv names %s: add %s there first, on main"
             % (tag, cur, ", ".join(sorted(named)) or "none", tag[1:]))
print("exact version %s; %d with support" % (now.strip(), sum(1 for _, r, e in lines if r and e >= today)))
PY
