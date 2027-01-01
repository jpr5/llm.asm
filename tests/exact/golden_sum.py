#!/usr/bin/env python3
"""golden_sum.py -- sha256 of every golden file (tests/exact/golden.sha256).

  golden_sum.py --check tests/exact/golden.sha256 build/exact/golden
  golden_sum.py --write tests/exact/golden.sha256 build/exact/golden
  golden_sum.py --released v1.2.3       (when a release is made)

The goldens are generated, not stored; this file pins their bytes, so a
change of the reference, of the generator or of the compiler that builds them
shows up, and another family (GPU) can tell it has the same files. Its lines
model/* are models_test.py's.

The list grows at its end. Records of what it did not cover before are new
lines there and leave the version as it is: tests/exact/versions then has
several lines of that version, each the sha256 of the list as far as it went.
A line that changes or goes away takes a new version.

What a release had stays: tests/exact/released has a line for each release (golden_sum.py --released NAME adds it), and everything that this
list and tests/exact/versions had then has to be there still, unchanged, in its order and in front of whatever came later.
"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sums(d):
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith((".bin", ".exp", ".idx")):
            with open(os.path.join(d, f), "rb") as fh:
                out.append("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), f))
    return "".join(out)


def read(path):
    """The list as {file: sha256}, in its order."""
    with open(path) as f:
        return {n: h for h, n in (l.split() for l in f if l.strip())}


def prefixes(text):
    """The sha256 of the list's first 1, 2, ... lines."""
    h, out = hashlib.sha256(), []
    for l in text.splitlines(True):
        h.update(l.encode())
        out.append(h.copy().hexdigest())
    return out


def parse_version(v):
    """"0.N" -> (0, N), "N" -> (N, 0), N a whole number from 1 without leading
    zeros; None for anything else. The part after the dot is a count, not a
    decimal: 0.10 comes after 0.9."""
    m = re.fullmatch(r"(0\.)?([1-9][0-9]*)", v)
    return None if not m else (0, int(m.group(2))) if m.group(1) else (int(m.group(2)), 0)


def table_error(now, rows, golden, grown=()):
    """rows: (version, sha256 of the golden list) of tests/exact/versions; now:
    server/exact.version; golden: the golden list's sha256; grown: those of its
    beginnings (prefixes()). Why they do not go together, or ""."""
    if not rows:
        return "tests/exact/versions is empty"
    prev = (0, 0)
    for v, _ in rows:
        cur = parse_version(v)
        if cur is None:
            return "%r is not a version: 0.N before the final release, N from it on, N a whole number from 1" % v
        if cur == prev:                 # records added under the same version
            continue
        # the next pre-release count, or the next whole number
        if cur not in (((0, prev[1] + 1), (1, 0)) if prev[0] == 0 else ((prev[0] + 1, 0),)) or (cur == (1, 0) and prev == (0, 0)):
            return "version %s does not follow the one before it in tests/exact/versions: numbers go up by one" % v
        prev = cur
    if now != rows[-1][0]:
        return "server/exact.version says %s, tests/exact/versions ends at %s" % (now, rows[-1][0])
    if golden != rows[-1][1]:
        return ("the goldens are not those of exact version %s: raise server/exact.version and add its line "
                "to tests/exact/versions (docs/EXACT.md, \"Version\")" % now)
    at = [grown.index(h) if h in grown else -1 for v, h in rows if v == now]
    if len(at) > 1 and (at[0] < 0 or any(b <= a for a, b in zip(at, at[1:]))):
        return ("goldens that exact version %s had are changed or gone: only lines added at the end of the list keep "
                "the version; raise server/exact.version (docs/EXACT.md, \"Version\")" % now)
    return ""


def table_sum(rows):
    return hashlib.sha256("".join("%s %s\n" % r for r in rows).encode()).hexdigest()


def released_error(released, rows, grown):
    """released: (release, sha256 of the golden list, table_sum() of versions' lines) of tests/exact/released. Why the list or the table no
    longer begins with what a release had, or "". A list of an earlier version of the contract isn't there any more: only its sum is."""
    tables = [table_sum(rows[:n]) for n in range(len(rows) + 1)]
    for name, golden, table in released:
        if table not in tables:
            return "a line that tests/exact/versions had in %s is changed, gone or behind a later one" % name
        version, last = rows[tables.index(table) - 1]
        if golden != last:
            return "tests/exact/released: the golden list of %s isn't the one that versions had last" % name
        if version == rows[-1][0] and golden not in grown:
            return "a line that the golden list had in %s is changed, gone or behind a later one: new lines stand at its end" % name
    return ""


def table_of(name, fields):
    with open(os.path.join(HERE, name)) as f:
        rows = [tuple(l.split()) for l in f if l.strip() and not l.startswith("#")]
    if any(len(r) != len(fields.split(", ")) for r in rows):
        sys.exit("tests/exact/%s: a line is %s" % (name, fields))
    return rows


def version_error(ref):
    """The golden list `ref` is the one tests/exact/versions records for the
    version in server/exact.version, or why not."""
    with open(os.path.join(HERE, "../../server/exact.version")) as f:
        now = f.read().strip()
    rows = table_of("versions", "a version, a sha256")
    with open(ref) as f:
        grown = prefixes(f.read())
    return table_error(now, rows, grown[-1] if grown else "", grown) or released_error(table_of("released", "a release, the list's sha256, the table's"), rows, grown)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--released":
        rows = table_of("versions", "a version, a sha256")
        with open(os.path.join(HERE, "released"), "a") as f:
            f.write("%s %s %s\n" % (sys.argv[2], rows[-1][1], table_sum(rows)))
        err = version_error(os.path.join(HERE, "golden.sha256"))
        print(err or "tests/exact/released has a line for " + sys.argv[2])
        return 1 if err else 0
    if len(sys.argv) != 4 or sys.argv[1] not in ("--check", "--write"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    mode, ref, d = sys.argv[1:]
    cur = {n: h for h, n in (l.split() for l in sums(d).splitlines())}
    want = read(ref) if os.path.exists(ref) else {}
    kept = {n: h for n, h in want.items() if n not in cur and n.startswith("model/")}
    if mode == "--write":               # in the list's order, new files at its end
        with open(ref, "w") as f:
            for n in [n for n in want if n in cur or n in kept] + [n for n in cur if n not in want]:
                f.write("%s  %s\n" % (cur.get(n) or kept[n], n))
        print("wrote %s (%d files)" % (ref, len(cur)))
        return 0
    if cur == {n: h for n, h in want.items() if n not in kept}:
        err = version_error(ref)
        if err:
            print("exact version: " + err, file=sys.stderr)
            return 1
        print("goldens: %d files as recorded in %s" % (len(cur), ref))
        return 0
    for n in sorted(set(want) - set(kept) | set(cur)):
        if want.get(n) != cur.get(n):
            print("  %s: recorded %s, now %s" % (n, want.get(n), cur.get(n)))
    print("goldens differ from %s: the reference, the generator or the compiler changed them "
          "(if intended: golden_sum.py --write)" % ref)
    return 1


if __name__ == "__main__":
    sys.exit(main())
