#!/usr/bin/env python3
"""golden_sum.py -- sha256 of every golden file (tests/exact/golden.sha256).

  golden_sum.py --check tests/exact/golden.sha256 build/exact/golden
  golden_sum.py --write tests/exact/golden.sha256 build/exact/golden

The goldens are generated, not stored; this file pins their bytes, so a
change of the reference, of the generator or of the compiler that builds them
shows up, and another family (GPU) can tell it has the same files.
"""
import hashlib, os, sys


def sums(d):
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith((".bin", ".exp", ".idx")):
            with open(os.path.join(d, f), "rb") as fh:
                out.append("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), f))
    return "".join(out)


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
