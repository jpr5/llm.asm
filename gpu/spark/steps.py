#!/usr/bin/env python3
"""steps.py -- the GPU's part of two models on a DGX Spark, step by step, with
every byte checked.

    python3 gpu/spark/steps.py

It plays the tapes in gpu/spark/tapes: what TIE's engine starts on the GPU in
exact mode for a small Qwen3 and a small Qwen3.5 with random weights, while
they read a prompt of 1 and one of 33 tokens and write one more.  After each
step the bytes in memory are compared with the right ones, which were computed
without a GPU (tape.py).  Each tape is played up to 100 times, a minute at
most.

Like hello.py it needs no root, installs nothing, changes no setting, uses no
network, stops before it opens anything when less than 8 GiB is free (it takes
about 200 MB) and is over within 10 minutes (usually 2).  The programs are built
in ~/tie-spark/build; the log goes to ~/tie-spark/logs.  The summary holds
nothing private.

Exit status: 0 every byte is right, 1 not, 2 this can't run here.
"""
import glob
import lzma
import os
import sys

import job
from look import say

LIMIT = 130         # seconds for one run (the program ends itself after 100)
ROUNDS = 100


def play(folder, tapes=os.path.join(job.HERE, "tapes")):
    program = job.built("steps", folder)
    if not program:
        return 1
    model, worst = "", 0
    for path in sorted(glob.glob(os.path.join(tapes, "*.xz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        tape = os.path.join(folder, name + ".tape")
        with lzma.open(path) as f, open(tape, "wb") as o:
            o.write(f.read())
        say("%s:" % name)
        cmd = [program, tape, str(ROUNDS)]
        if model:
            status, _ = job.attempt(cmd + [model], LIMIT)
        else:
            status, model = job.tries(cmd, LIMIT)
        os.remove(tape)
        if status != 0:
            worst = status
            if status != 2:                     # wrong bytes in one say nothing about the other; the rest does
                break
    return worst


JOB = ("TIE on a DGX Spark, job 3: two small models, step by step", "j3-steps",
       "Plays two small models on a DGX Spark's GPU and compares every byte.", play,
       {0: "RIGHT: every byte as it has to be", 2: "OTHER BYTES than the right ones", 3: "NOT RUN: too little free memory",
        4: "NOT RUN: a tape is damaged"})

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
