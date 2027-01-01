#!/usr/bin/env python3
"""test_mamba_gate.py DIR TIE_GPU TIEOPS_58 -- which Mamba-2 files the GPU engine starts with, and where, without a
GPU: TIE_GPU is tie-gpu linked against the tracing NVRM as on an A10G (80 SMs), TIEOPS_58 tieops with TRACE_SMS=58,
here turned into an L4's by the pack's Ada word (scripts/gpu/test_mamba_server.sh). DIR has its small files.

Nemotron 3 Nano 4B's and Nemotron 3.5 Lightning's (Q4_0 experts) kernels have run on an A10G and an L4: those files
start there in both modes, and with 58 SMs of the A10G's kind, which no card has, in fast mode alone. The file with
Q5_0 experts and Granite's start in neither mode, but for a test (TIE_FAST=t, TIE_EXACT=t).
Then its prompts of every length up to 70 tokens and a few more, with a generated token: every op has a kernel.
And a long answer to a prompt of one token, whose decode graph is recorded a second time on the way: no launch gets a 0 where its
kernel gets an address elsewhere.
"""
import bisect
import os
import struct
import subprocess
import sys


def ada(prog, out):
    """a copy of prog whose pack takes the GPU for an Ada one (kh_isa = 2)"""
    va = [int(x.split()[0], 16) for x in subprocess.run(["nm", prog], capture_output=True, text=True, check=True).stdout.splitlines() if x.split()[-1] == "kh_isa"]
    assert len(va) == 1, "kh_isa: %d symbols" % len(va)
    b = bytearray(open(prog, "rb").read())
    off, n = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
    put = 0
    for i in range(n):
        t, _, o, v, _, fs = struct.unpack_from("<IIQQQQ", b, off + 56 * i)
        if t == 1 and v <= va[0] < v + fs:
            struct.pack_into("<I", b, o + va[0] - v, 2)
            put += 1
    assert put == 1
    open(out, "wb").write(b)
    os.chmod(out, 0o755)


def without_address(trace):
    """a trace of trace_nvrm.asm: how many launches, and which have a 0 in an argument that is an address in another launch of the kernel"""
    b = open(trace, "rb").read()
    at, blocks, runs = 0, [], []
    while at < len(b):
        kind, x, y = b[at:at + 1], *struct.unpack_from("<QQ", b, at + 8)
        if kind == b"L":
            code = struct.unpack_from("<Q", b, at + 16 + 48 * 4)[0] & (1 << 49) - 1
            runs.append((code, struct.unpack_from("<64I", b, at + 16 + 256 + 0x160)))
            at += 16 + 1024
            continue
        if kind == b"A":
            blocks.append((x, x + y))
        at += 32 + (4 * x if kind == b"S" else 0)
    blocks.sort()
    starts = [x for x, _ in blocks]

    def address(v):
        i = bisect.bisect_right(starts, v) - 1
        return i >= 0 and v < blocks[i][1]
    words = [(code, [a[i] | a[i + 1] << 32 for i in range(63)]) for code, a in runs]
    known = {(code, i) for code, w in words for i, v in enumerate(w) if v >> 32 and address(v)}
    return len(runs), [(n, hex(code), hex(0x160 + 4 * i)) for n, (code, w) in enumerate(words) for i, v in enumerate(w) if not v and (code, i) in known]


def main():
    d, a10, sm58 = [os.path.abspath(x) for x in sys.argv[1:4]]
    l4 = os.path.join(d, "tieops-l4")
    ada(sm58, l4)
    open(os.path.join(d, "gate.ids"), "w").write("30,37,44")
    no_card = "no card has run this model's GPU kernels"
    fast, exact, t_fast, t_exact = {}, {"TIE_EXACT": "1"}, {"TIE_FAST": "t"}, {"TIE_EXACT": "t"}
    cases = []
    for m in ("synth-nm-g4", "synth-nl-g4"):
        cases += [(m, "A10G", fast, ""), (m, "A10G", exact, ""), (m, "none", exact, "no pack row"), (m, "none", fast, ""), (m, "L4", fast, ""), (m, "L4", exact, "")]
    for m in ("synth-nl-g5", "synth-gh-g4", "synth-gh-g6"):
        cases += [(m, "A10G", fast, no_card), (m, "A10G", exact, no_card), (m, "L4", fast, "no pack row"), (m, "L4", exact, "no pack row"),
                  (m, "L4", t_fast, ""), (m, "L4", t_exact, "")]
    bad = 0
    for m, gpu, env, why in cases:
        base = {k: v for k, v in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}
        f = os.path.join(d, m + ".gguf")
        cmd, no = ([a10, "-m", f, "-c", "auto", "-t", "1", "--worker"], 78) if gpu == "A10G" else ([l4 if gpu == "L4" else sm58, f, "ids", "gate.ids", "1"], 1)
        r = subprocess.run(cmd, cwd=d, env=dict(base, **env), stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
        err = r.stderr.decode(errors="replace").rstrip("\n")
        ok = r.returncode == no and why in err if why else r.returncode == 0
        bad += not ok
        print("%s  %s, %s, %s: %s%s" % ("ok  " if ok else "FAIL", m, gpu, " ".join("%s=%s" % x for x in env.items()) or "fast mode",
                                       "refused" if why else "starts", "" if ok else "  %d: %s" % (r.returncode, err[-300:])), flush=True)
    for m, what, env in [(m, *w) for m in ("synth-nm-g4", "synth-nl-g4") for w in (("fast mode", fast), ("TIE_EXACT=1", exact))]:
        less = []
        for n in list(range(1, 71)) + [100, 127, 128, 129, 256, 511, 512, 513, 530]:
            open(os.path.join(d, "gate.ids"), "w").write(",".join(str(30 + i * 7 % 900) for i in range(n)))
            r = subprocess.run([l4, os.path.join(d, m + ".gguf"), "ids", "gate.ids", "2"], cwd=d, env=dict(base, TIE_MAX_SEQ="1024", **env), stdin=subprocess.DEVNULL, capture_output=True)
            if r.returncode or b"no kernel" in r.stderr:
                less.append(n)
        bad += bool(less)
        print("%s  %s, L4, %s: prompts of 1 to 530 tokens%s" % ("FAIL" if less else "ok  ", m, what, ", no kernel at %s" % less if less else ""), flush=True)
    open(os.path.join(d, "gate.ids"), "w").write("30")
    r = subprocess.run([l4, os.path.join(d, "synth-nm-v8.gguf"), "ids", "gate.ids", "300"], cwd=d, env=dict(base, TIE_FAST="t", TIE_MAX_SEQ="1024"), stdin=subprocess.DEVNULL, capture_output=True)
    n, none = without_address(os.path.join(d, "trace.bin"))
    ok = r.returncode == 0 and n > 300 and not none
    bad += not ok
    print("%s  synth-nm-v8, L4, fast mode: a prompt of one token, 300 generated: %d launches, %d of them without an address%s" %
          ("ok  " if ok else "FAIL", n, len(none), "" if ok else "  %d: %s %s" % (r.returncode, none[:4], r.stderr[-200:])), flush=True)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
