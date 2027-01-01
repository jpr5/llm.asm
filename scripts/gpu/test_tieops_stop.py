#!/usr/bin/env python3
"""test_tieops_stop.py TIEOPS MODEL.gguf -- an operation without a kernel, the n-th since the program began, ends tieops with exit status
1, a line that says so, no token and no logits, for every n: while it loads (the decode graphs), in the prompt and in a token after it.  TIEOPS: built with -DOPS_FAIL on the tracing driver
(scripts/gpu/test_early_end.sh).  No GPU.

And a prompt with a row that is not finite at the last layer (runtime/ops/finite.inc; the kernel's answer is planted): no token, and
neither its rows nor those that it had taken from the prompt before it are there for the next one."""
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

LINE = "ops: no kernel for an op"
LATE = "tieops: that pass did not run"


def run(prog, model, n):
    """-> exit status, stdout, stderr, the logits' bytes, how many operations were left of n"""
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/ids", "w") as f:
            f.write(",".join(str(300 + 7 * i) for i in range(20)))
        with open(d + "/n", "w+b") as f:
            f.write(struct.pack("<I", n))
            f.flush()
            r = subprocess.run(["sh", "-c", 'exec "$@" 9<>n', "sh", prog, model, "ids", "ids", "2"], cwd=d, capture_output=True, text=True, errors="replace",
                               env=dict(os.environ, TIE_FAST="t", TIE_MAX_SEQ="256", TIE_DUMP_LOGITS="logits"))
            left = struct.unpack("<I", os.pread(f.fileno(), 4, 0))[0]
        p = d + "/logits"
        return r.returncode, r.stdout, r.stderr, os.path.getsize(p) if os.path.exists(p) else 0, left


def again(prog, model, lost):
    """one prompt four times, all of one owner; the lost-th chunk has a row that isn't finite -> [(how many ids were kept, the token)] or None"""
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/a", "w") as f:
            f.write(",".join(str(300 + 7 * i) for i in range(200)))
        with open(d + "/n", "wb") as f:
            f.write(struct.pack("<II", 0, lost))
        r = subprocess.run(["sh", "-c", 'exec "$@" 9<>n', "sh", prog, model, "again"] + ["a", "1"] * 4, cwd=d, capture_output=True, text=True, errors="replace",
                           env=dict(os.environ, TIE_EXACT="t", TIE_MAX_SEQ="1024"))
    got = re.findall(r"AGAIN (\d+) of \d+: (\d+)", r.stdout)
    if len(got) != 4:
        print("FAIL again: exit %d, %s, %s" % (r.returncode, r.stdout[-200:], r.stderr[-300:]))
        return None
    return [(int(k), int(t)) for k, t in got]


def lost_rows(prog, model):
    """a lost row in each chunk of the four in turn: that prompt has no token, those before it are as without, and the next one keeps nothing"""
    none, lost = again(prog, model, 0), (1 << 32) - 1
    if not none or any(t == lost for _, t in none) or not none[1][0] + none[2][0]:
        print("FAIL without a lost row: %s" % none)
        return 1
    bad, taken, n = 0, 0, 0
    while True:
        n += 1
        got = again(prog, model, n)
        at = [i for i, (_, t) in enumerate(got or []) if t == lost]
        if got == none:                             # behind the last chunk
            break
        i = at[0] if at else 0
        ok = len(at) == 1 and got[:i] == none[:i] and got[i][0] == none[i][0] and (i == 3 or got[i + 1][0] == 0 and got[i + 1][1] != lost)
        taken += ok and got[i][0] > 0 and i < 3
        if not ok:
            bad += 1
            print("FAIL a lost row in chunk %d, kept ids and tokens: %s, without %s" % (n, got, none))
        if n > 40:
            break
    ok = n > 4 and taken > 0
    print("%s a lost row in each of %d chunks: %d wrong; in %d the prompt had taken rows from the one before it" % ("ok  " if ok and not bad else "FAIL", n - 1, bad, taken))
    return bad + (not ok)


def main():
    prog, model = map(os.path.abspath, sys.argv[1:3])
    many = 1 << 30
    rc, out, err, whole, left = run(prog, model, many)
    ops = many - left
    if rc or LINE in err or not whole or not ops:
        print("FAIL without a fault: exit %d, %d bytes of logits, %d operations\n%s" % (rc, whole, ops, err[-400:]))
        return 1
    bad = late = 0
    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        for n, (rc, out, err, size, _) in zip(range(1, ops + 1), pool.map(lambda n: run(prog, model, n), range(1, ops + 1))):
            late += LATE in err                     # (after it had loaded)
            if rc != 1 or LINE not in err or out or size:
                bad += 1
                if bad < 6:
                    print("FAIL operation %d of %d has no kernel: exit %d, %d of %d bytes of logits, %d of ids; it said so: %s" % (n, ops, rc, size, whole, len(out), LINE in err))
    if not 0 < late < ops:
        bad += 1
        print("FAIL %d of %d operations behind the loading" % (late, ops))
    print("test_tieops_stop: %d operations, each without a kernel once, %d of them in a prompt or a token: %s" % (ops, late, "%d FAILED" % bad if bad else "ok"))
    bad += lost_rows(prog, model)
    return 1 if bad else 0


sys.exit(main())
