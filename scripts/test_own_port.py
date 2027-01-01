#!/usr/bin/env python3
"""test_own_port.py -- no two tests get the same port from own_port.py, at the same time, and a port comes back when its test ends."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_port  # noqa: E402

N = 900                                         # (a process may have 1,024 files open, and a loan is one)
CODE = "import sys; sys.path.insert(0, %r)\nimport own_port\n%%s\nprint(*[own_port.free_port() for _ in range(%d)], flush=True); sys.stdin.read()" % (HERE, N)


def two(change=""):
    """what two processes get that ask at the same time, both still there"""
    ps = [subprocess.Popen([sys.executable, "-c", CODE % change], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    got = [list(map(int, p.stdout.readline().split())) for p in ps]
    for p in ps:
        p.communicate()
    return got


def main():
    if not sys.platform.startswith("linux"):
        print("skip  test_own_port: ports are lent on Linux alone")
        return 0
    bad = 0
    for again in range(6):                      # (six times 1,800 are more than there are: they come back)
        a, b = two()
        bad += not (len(set(a)) == len(set(b)) == N and not set(a) & set(b) and not (set(a) | set(b)) & set(own_port.FROM))
    a, b = two("own_port.lend = lambda *a: True")
    bad += not set(a) & set(b)                  # (without the loan two get the same: else this test shows nothing)
    print("test_own_port: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
