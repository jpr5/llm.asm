#!/usr/bin/env python3
"""hello.py -- one tiny program on a DGX Spark's GPU: 256 numbers, checked.

    python3 gpu/spark/hello.py

It builds gpu/spark/hello.s with the system's as and ld in ~/tie-spark/build
and runs it: 100 launches of one kernel through NVIDIA's kernel driver, without
CUDA.  It needs no root, installs nothing, changes no setting and uses no
network.  It takes 25 MB of memory, stops before it opens anything when less
than 8 GiB is free, and is over within 3 minutes (a few seconds when all is
well).  The driver takes back all it gave when the program ends.  The log goes
to ~/tie-spark/logs (--logs DIR: elsewhere).

What it prints is meant to be passed on: like look.py, it has no host name,
user name, address, serial number or UUID in it.

Exit status: 0 every number is right, 1 not, 2 this can't run here.
"""
import sys

import job
from look import say

LIMIT = 40          # seconds for one run (the program ends itself after 30)


def play(folder):
    program = job.built("hello", folder)
    if not program:
        return 1
    status, model = job.tries([program], LIMIT)
    if status == 0:                             # a new client finds the GPU as good as before
        say("a second time:")
        status, _ = job.attempt([program, model], LIMIT)
    return status


JOB = ("TIE on a DGX Spark, job 2: one kernel, 256 numbers", "j2-hello",
       "Runs one tiny program on a DGX Spark's GPU and checks 256 numbers.", play,
       {0: "RIGHT: this GPU runs our code", 2: "WRONG NUMBERS", 3: "NOT RUN: too little free memory"})

if __name__ == "__main__":
    sys.exit(job.main(*JOB))
