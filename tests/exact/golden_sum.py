#!/usr/bin/env python3
"""golden_sum.py -- sha256 of every golden file (tests/exact/golden.sha256).

  golden_sum.py --check tests/exact/golden.sha256 build/exact/golden
  golden_sum.py --write tests/exact/golden.sha256 build/exact/golden

The goldens are generated, not stored; this file pins their bytes, so a
change of the reference, of the generator or of the compiler that builds them
shows up, and another family (GPU) can tell it has the same files.
"""
import hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sums(d):
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith((".bin", ".exp", ".idx")):
            with open(os.path.join(d, f), "rb") as fh:
                out.append("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), f))
    return "".join(out)


def version_error(ref):
    """The golden list `ref` is the one tests/exact/versions records for the
    version in server/exact.version, or why not."""
    with open(os.path.join(HERE, "../../server/exact.version")) as f:
        now = f.read().strip()
    with open(os.path.join(HERE, "versions")) as f:
        rows = [l.split() for l in f if l.strip() and not l.startswith("#")]
    if [r[0] for r in rows] != [str(i + 1) for i in range(len(rows))] or rows[-1][0] != now:
        return "server/exact.version says %s, tests/exact/versions ends at %s" % (now, rows[-1][0])
    with open(ref, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != rows[-1][1]:
            return ("the goldens are not those of exact version %s: raise server/exact.version and add its line "
                    "to tests/exact/versions (docs/EXACT.md, \"Version\")" % now)
    return ""


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("--check", "--write"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    mode, ref, d = sys.argv[1:]
    cur = sums(d)
    if mode == "--write":
        with open(ref, "w") as f:
            f.write(cur)
        print("wrote %s (%d files)" % (ref, cur.count("\n")))
        return 0
    with open(ref) as f:
        want = f.read()
    if cur == want:
        err = version_error(ref)
        if err:
            print("exact version: " + err, file=sys.stderr)
            return 1
        print("goldens: %d files as recorded in %s" % (cur.count("\n"), ref))
        return 0
    a, b = set(want.splitlines()), set(cur.splitlines())
    for line in sorted(a - b):
        print("  recorded: " + line)
    for line in sorted(b - a):
        print("  now:      " + line)
    print("goldens differ from %s: the reference, the generator or the compiler changed them "
          "(if intended: golden_sum.py --write)" % ref)
    return 1


if __name__ == "__main__":
    sys.exit(main())
