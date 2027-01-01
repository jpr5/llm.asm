#!/usr/bin/env python3
"""steps.py -- the GPU's part of two models on a DGX Spark, step by step, with
every byte checked.

    python3 gpu/spark/steps.py

It plays the tapes in gpu/spark/tapes: what TIE's engine starts on the GPU in
exact mode for a small Qwen3 and a small Qwen3.5 with random weights, and for the
Qwen3 with the kernels under test (-new), while
they read a prompt of 1 and one of 33 tokens (-new: one of 520, too) and write one more.  After each
step the bytes in memory are compared with the right ones, which were computed
without a GPU (tape.py).  Each tape is played up to 100 times, a minute at
most, with its memory in the GPU's L2 cache as the engine has it, then once more
so without: in every round the CPU writes what the GPU reads and reads what the
GPU wrote, so old bytes in a cache would show.  The first failure ends the job,
nothing is tried again.

Like hello.py it needs no root, installs nothing, changes no setting, uses no
network, stops before it opens anything when less than 8 GiB is free (it takes
up to 400 MB) and is over within 5 minutes (usually 2).  The programs are built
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
HOW = ((3, "pages of 2 MiB, in the GPU's L2 cache"), (0, "pages of 64 KiB, not in the GPU's L2 cache"))


def play(folder, tapes=os.path.join(job.HERE, "tapes")):
    program = job.built("steps", folder)
    if not program:
        return 1
    paths = sorted(glob.glob(os.path.join(tapes, "*.xz")))
    if not paths:
        say("no tape in " + tapes)
        return 4
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        tape = os.path.join(folder, name + ".tape")
        with lzma.open(path) as f, open(tape, "wb") as o:
            o.write(f.read())
        try:
            for how, words in HOW:
                say("%s, %s:" % (name, words))
                status = job.attempt([program, tape, str(ROUNDS), "-", "10", str(how)], LIMIT)
                if status != 0:                 # the first failure is the last run
                    return status
        finally:
            os.remove(tape)
    return 0


JOB = ("TIE on a DGX Spark, job 3: two small models, step by step", "j3-steps",
       "Plays two small models on a DGX Spark's GPU and compares every byte.", play,
       {0: "RIGHT: every byte as it has to be", 2: "OTHER BYTES than the right ones", 3: "NOT RUN: too little free memory",
        4: "NOT RUN: a tape is damaged, or there is none"})

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
