#!/usr/bin/env python3
"""ask_test.py -- ask.py without a GPU (make test-spark-ask): the questions are the
recorded ones, and the job's verdicts, with the engine reading a file of
Qwen3-4B's shape (its weights zeros) against the model of the driver and the GPU.
The model runs no kernel: it only writes the tokens it is told to.  Needs what
gpu/arm64/tests/engine_test.py needs, and 3 GB of disk while it runs."""
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import ask
import hello_test as t

sys.path.insert(0, os.path.join(ask.ROOT, "gpu", "arm64", "tests"))
import engine_test as e     # noqa: E402

VOCAB = 151936


def main():
    model, questions = ask.recorded()                   # (it stops when an id differs from the record's)
    with open(os.path.join(ask.ROOT, "tests", "exact", "answers", "requests.json")) as f:
        chat = json.load(f)["chat"]
    t.check("%d questions, each prompt's ids the recorded ones" % len(questions), len(questions) == 4 and all(q["name"] in chat for q in questions))
    d = tempfile.mkdtemp()
    program, image = e.build(os.path.join(d, "b"))
    file = os.path.join(d, "Qwen3-4B-Q4_K_M.gguf")
    subprocess.run([sys.executable, os.path.join(ask.ROOT, "00-engine", "tools", "trace", "synth_gguf.py"), "qwen3-4b", file], check=True,
                   stdout=subprocess.DEVNULL)
    last = next(a for a, n in e.kernel_names().items() if n == "k_x_argmax_p2")

    def gpu(tokens, **kw):
        left = list(tokens)

        def work(m, l):
            if l["at"] == last:
                m.wr(struct.unpack_from("<Q", l["const"], 0x168)[0] + 8, struct.pack("<I", left.pop(0)))
        return e.Gpu(image, work, **kw)
    # the model's scores are zeros: every token as likely as the next.  The record's sums are of the real ones
    flat = struct.pack("<d", math.log(struct.unpack("<f", struct.pack("<f", 1 / VOCAB))[0]))
    keep = ask.recorded, ask.build, ask.checksum
    real = [dict(q) for q in questions]
    zeros = [dict(q, lnp=hashlib.sha256(flat * q["n"]).hexdigest()) for q in questions]
    size = dict(model, bytes=os.path.getsize(file))
    ask.build, ask.checksum = lambda folder: program, lambda path: model["sha256"]
    tokens = [x for q in questions * ask.ROUNDS for x in q["want"]]
    free = ask.available

    def job(machines, q=zeros, facts=size, busy=0, gib=110.0):
        ask.recorded, ask.available = lambda: (facts, q), lambda: gib
        return t.job(program, machines, ask, [file], busy)

    rc, out, log, left = job([gpu(tokens)])
    print(out)
    t.check("every token right, twice", rc == 0 and out.count(": right") == 8 and "RIGHT: every token" in out and "Paris" in out and
            "tokens/s" in out and "GiB taken" in out and not left, out)
    t.check("no path in the summary", d not in out + log and "[" not in out, out)
    rc, out, log, left = job([gpu(tokens)], real)
    t.check("the right tokens by other probabilities: said", rc == 1 and "THE RIGHT TOKENS, but other" in out and out.count("other probabilities than") == 8, out)
    other = list(tokens)
    other[9] = 77
    rc, out, log, left = job([gpu(other)])
    t.check("a wrong token: where, and which", rc == 1 and "turns: 58 tokens read, 4 written: WRONG from token 2 on: 77, not 18" in out and
            "OTHER TOKENS" in out, out)
    for what, kw, at in (("refuses the launches", {"code": 0xA5}, "2 given, 1 ended"), ("stops in the middle", {"runs": 1000}, "given")):
        rc, out, log, left = job([gpu(tokens, **kw), gpu(tokens)])
        t.check("a GPU that %s: said, and nothing again" % what, rc == 1 and "the GPU did not answer in time" in out and "Xid 13" in out and at in out and
                "NOT RUN TO THE END" in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], facts=model)
    t.check("another file: refused before the GPU is opened", rc == 1 and "NOT RUN: another file" in out and model["sha256"] in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], gib=12.0)
    t.check("too little memory: nothing is started", rc == 1 and "too little free memory" in out and len(left) == 1, out)
    rc, out, log, left = job([gpu(tokens)], busy=1)
    t.check("another program on the GPU: nothing is started", rc == 2 and "Stop it first" in out and len(left) == 1, out)
    ask.recorded, ask.build, ask.checksum = keep
    ask.available = free
    subprocess.run(["rm", "-r", d], check=True)
    print("ask_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
