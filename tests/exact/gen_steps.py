#!/usr/bin/env python3
"""gen_steps.py -- what an engine computes at every generated token.

--dump-logits writes the logits a prompt ends in, whatever -n says, and the
text shows other arithmetic only once it flips a token. A build can so read
other rows while generating than another one and pass both (Granite 4.0-H's
Q6_K attention matrices did, docs/EXACT.md). steps() asks the engine's worker
(aarch64/DESIGN.md, "Worker mode") for a greedy answer with log-probabilities: at every
step the chosen token's, a binary64 over all logits, and the 20 likeliest
tokens with theirs.

  gen_steps.py --model FILE [--model ...] --bin NAME=CMD [--bin ...] [--n 6] [--flags "--exact"]
      the steps of each binary, as hashes: of the first (the prompt's logits)
      and of the later ones; exit 1 when two binaries differ
"""
import argparse
import hashlib
import shlex
import struct
import subprocess
import sys

READY, TOKEN, DONE, ERROR, LOGPROBS = 0x81, 0x82, 0x83, 0x84, 0x86
RESET, SEED, WANT_LOGPROBS = 1, 4, 8


def steps(cmd, model, ids, n, flags=()):
    """The LOGPROBS frames of n greedy tokens after the prompt `ids`, a list of
    bytes (fewer at an end of turn); an error text if the engine has none."""
    p = subprocess.Popen(list(cmd) + ["-m", model] + list(flags) + ["--worker"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def frame():
        h = p.stdout.read(8)
        if len(h) < 8:
            return 0, b""
        size, _, kind, _ = struct.unpack("<IBBH", h)
        return kind, p.stdout.read(size)
    out, err = [], ""
    try:
        if frame()[0] != READY:
            return "no READY: " + p.stderr.read().decode(errors="replace")[-300:]
        body = struct.pack("<IIffQII", RESET | SEED | WANT_LOGPROBS, n, 0.0, 1.0, 1, 1, 20)
        body += struct.pack("<II", 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids)
        p.stdin.write(struct.pack("<IBBH", len(body), 1, 1, 0) + body)
        p.stdin.flush()
        while True:
            kind, b = frame()
            if kind == LOGPROBS:
                out.append(b)
            elif kind == DONE:
                break
            elif kind != TOKEN:
                err = "ERROR %r" % b if kind == ERROR else "the engine stopped: " + p.stderr.read().decode(errors="replace")[-300:]
                break
    finally:
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        p.stdout.close()
        p.wait()
        p.stderr.close()
    return err or out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--flags", default="--exact")
    a = ap.parse_args()
    ids = [1000 + (i * i * 37 + 11 * i) % 2900 for i in range(37)]
    bad = 0
    for m in a.model:
        seen = {}
        for b in a.bin:
            name, cmd = b.split("=", 1)
            s = steps(shlex.split(cmd), m, ids, a.n, shlex.split(a.flags))
            seen[name] = s if isinstance(s, str) else "stopped at once" if len(s) < 2 else "prompt %s generated %s (%d)" % (
                *(hashlib.sha256(b"".join(x)).hexdigest()[:8] for x in (s[:1], s[1:])), len(s) - 1)
        same = len(set(seen.values())) == 1 and "generated" in list(seen.values())[0]
        bad += not same
        print("%s %s: %s" % ("ok  " if same else "DIFF", m, "; ".join("%s %s" % kv for kv in seen.items())))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
