#!/usr/bin/env python3
"""context_test.py ENGINE [--args "ENGINE ARGUMENTS"] [CASE ...] -- exact mode behind 66,100 tokens.

A prompt of 66,100 tokens and four written ones, by the worker, on four small files of tests/exact/models_test.py, one for each of
the attention kernels of tie-metal's exact mode, which keep two numbers for each 512 positions.  Until December 30, 2026 they had room for 65,536
positions, and -c was cut to that.  WANT has the hashes of the TOKEN and LOGPROBS frames (the 20 likeliest tokens, float64) that the ARM64
CPU engine sends for the same requests, on a Graviton (--args "--kv f32 -t 12"); the reference in Python would take hours.

numpy; make test-metal-context (a Mac's GPU: 100 s, most of it Qwen3.5's file)."""
import argparse
import hashlib
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/exact", "aarch64/tests", "scripts")]
import models_test  # noqa: E402
import worker_test as W  # noqa: E402

N, CTX = 66100, 66240
WANT = {"load-q4km": "38033a5db128039a", "llama-f32": "7b3644c7ab71ef88", "gpt-oss": "f0a8ee54ad6f0158", "qwen35-256": "3c155b21f02831cb"}


def model(name):
    """the case's file, with a model's context of 1,048,576"""
    b = models_test.CASES[name]["build"]()
    at = re.search(rb"[\w-]+\.context_length", b).end()
    assert struct.unpack_from("<I", b, at)[0] == 4                  # a u32
    return b[:at + 4] + struct.pack("<I", 1 << 20) + b[at + 8:]


def answer(cmd):
    """-> its context, the answer's frames, how it ended"""
    p, out = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE), b""

    def read():
        h = p.stdout.read(8)
        if len(h) < 8:
            return None, p.stderr.read()[-200:]
        n, _, kind, _ = struct.unpack("<IBBH", h)
        return kind, p.stdout.read(n)
    kind, b = read()
    if kind != W.T_READY:
        return 0, out, b
    ctx = struct.unpack_from("<I", b, 8)[0]
    p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens([40 + (7 * i + 3 * i * i) % 200 for i in range(N)])], max_tokens=4, top_n=20)))
    p.stdin.flush()
    while True:
        kind, b = read()
        if kind not in (W.T_TOKEN, W.T_LOGPROBS):
            break
        out += bytes([kind]) + b
    p.stdin.close()
    p.wait()
    return ctx, out, "" if kind == W.T_DONE else b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("cases", nargs="*", default=list(WANT))
    ap.add_argument("--args", default="")
    a, bad = ap.parse_args(), 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in a.cases:
            path = os.path.join(tmp, "m.gguf")
            with open(path, "wb") as f:
                f.write(model(name))
            ctx, out, end = answer([a.engine, "-m", path, "-c", str(CTX), "--exact", "--worker"] + shlex.split(a.args))
            ok = ctx == CTX and not end and hashlib.sha256(out).hexdigest()[:16] == WANT[name]
            bad += not ok
            print("%s %s: context %d, %d bytes%s" % ("ok  " if ok else "FAIL", name, ctx, len(out), "" if ok else " %s %r" % (hashlib.sha256(out).hexdigest()[:16], end)), flush=True)
    print("context_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
