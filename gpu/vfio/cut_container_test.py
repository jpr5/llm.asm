#!/usr/bin/env python3
"""cut_container_test.py WHOLE CUT MODEL.gguf

The NVIDIA container's engine for one model against the one with every model's code: the programs WHOLE/gpuCARD and
CUT/gpuCARD (scripts/gpu/trace/link.sh; elfCARD: that card's runtime) for each card, as the Go server's worker, in fast mode, exact mode and with the rows
that no card has run (TIE_FAST=t).  They start or refuse alike, on an A10G and a Blackwell card in the same words, their frames are the same bytes, and so are
their launches: every kernel by name, its grid, registers and arguments.  scripts/gpu/test_cut_container.sh runs it."""
import itertools
import os
import re
import struct
import subprocess
import sys
import tempfile

import volta_test as v


def frames(gpu, model, mode, ids, cwd, env):
    p = subprocess.Popen([gpu, "-m", model, "-c", "1024", "-t", "1", mode, "--worker"], cwd=cwd, env=dict(os.environ, **env),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    f = struct.pack("<IIffQII", v.RESET | v.SEED, 3, 0.0, 1.0, 1, 1, 0) + struct.pack("<II%dI" % len(ids), 1, len(ids), *ids)
    try:
        out, err = p.communicate(struct.pack("<IBBH", len(f), 1, v.GEN, 0) + f, timeout=300)
    except BrokenPipeError:
        out, err = p.stdout.read(), p.stderr.read()
        p.wait()
    out, at = bytearray(out), 0
    while at + 8 <= len(out):                       # (DONE's two times)
        n = struct.unpack_from("<I", out, at)[0]
        if out[at + 5] == v.DONE:
            out[at + 24:at + 40] = bytes(16)
        at += 8 + n
    # (what it says but for times and the addresses and sizes of its own code)
    said = [x for x in err.decode(errors="replace").split("\n") if not re.search(r"0x|\b[0-9A-Fa-f]{16}\b|\bms\b|bytes|MiB", x)]
    return p.returncode, bytes(out), said


def main():
    whole, cut, model = map(os.path.abspath, sys.argv[1:4])
    bad = n = 0
    for card in ("86", "70", "120"):
        started = 0
        with tempfile.TemporaryDirectory() as td:
            for mode, env in (("--fast", {}), ("--exact", {}), ("--fast", {"TIE_FAST": "t"})):
                for k in (1, 40, 600):
                    ids, got = [30 + 37 * i % 400 for i in range(k)], []
                    for i, d in enumerate((whole, cut)):
                        w = os.path.join(td, str(i))
                        os.makedirs(w, exist_ok=True)
                        if os.path.exists(os.path.join(w, "trace.bin")):
                            os.unlink(os.path.join(w, "trace.bin"))
                        got.append(frames(os.path.join(d, "gpu" + card), model, mode, ids, w, env))
                    what = "gpu%s %s %s, %d tokens" % (card, mode, env or "", k)
                    if card == "70" and got[0][0] == got[1][0] == v.REFUSED and all("gpu engine: not starting: " in "\n".join(g[2]) for g in got):
                        break                       # (a program without the V100's runtime has one reason for every model)
                    if got[0] != got[1]:
                        bad += 1
                        lines = [(x, y) for x, y in itertools.zip_longest(got[0][2], got[1][2]) if x != y]
                        print("FAIL  %s: status %d and %d, frames %s; %s" % (what, got[0][0], got[1][0], "the same" if got[0][1] == got[1][1] else "%r and %r" % (got[0][1][-200:], got[1][1][-200:]), lines[:3]))
                        continue
                    if got[0][0]:
                        break                       # neither starts, and both say why
                    r = subprocess.run([sys.executable, "-B", os.path.join(v.ROOT, "scripts", "gpu", "trace", "cmp.py"), os.path.join(whole, "elf" + card), os.path.join(td, "0", "trace.bin"),
                                        os.path.join(cut, "elf" + card), os.path.join(td, "1", "trace.bin"), "--alike"], capture_output=True, text=True, timeout=600)
                    m = re.search(r"launches: old (\d+), new (\d+)", r.stdout)
                    if m and m[1] == m[2] == "0" and k == 600 and started:
                        continue                    # (longer than this file's context: refused, in the same words)
                    if not m or m[1] != m[2] or m[1] == "0" or "launch differences: 0 " not in r.stdout:
                        bad += 1
                        print("FAIL  %s: %s" % (what, (r.stdout + r.stderr)[-400:]))
                    else:
                        started, n = started + 1, n + int(m[1])
        print("ok    gpu%s: %s" % (card, "%d runs the same" % started if started else "refused by both") if not bad else "      gpu%s: %d wrong so far" % (card, bad), flush=True)
    print("cut_container_test: %s" % ("%d FAILED" % bad if bad else "ok, %d launches the same" % n))
    return 1 if bad or not n else 0


if __name__ == "__main__":
    sys.exit(main())
