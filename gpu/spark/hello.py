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
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import look
from look import note, say

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["sys.s", "say.s", "nvrm.s", "sm120.s", "hello.s"]
LIMIT = 40          # seconds for one run (the program ends itself after 30)
XID = {13: "the GPU's graphics engine refused something", 31: "the GPU read or wrote where nothing is mapped",
       32: "the GPU could not read the commands", 43: "the GPU stopped this queue", 69: "the GPU refused a command of its compute class"}


def build(sources, out, tool=""):
    """as and ld (TOOLas, TOOLld) -> None, or what they said"""
    d = os.path.dirname(out)
    os.makedirs(d, exist_ok=True)
    objects = []
    for s in sources:
        o = os.path.join(d, os.path.splitext(os.path.basename(s))[0] + ".o")
        cmds = [[tool + "as", "-I", HERE, "-o", o, os.path.join(HERE, s)]]
        objects.append(o)
        if s == sources[-1]:
            cmds.append([tool + "ld", "-o", out] + objects)
        for c in cmds:
            p = subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
            if p.returncode:
                return p.stdout.decode("utf-8", "replace").strip() or "%s ended with status %d" % (c[0], p.returncode)
    return None


def run(cmd):
    """-> status (None: it had to be stopped), its lines.  A program that is stuck in the driver is not waited for."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    end = time.time() + LIMIT
    while p.poll() is None and time.time() < end:       # (its output is a few kB: less than a pipe holds)
        time.sleep(0.02)
    if p.poll() is None:
        p.kill()
        os.set_blocking(p.stdout.fileno(), False)
        text = p.stdout.read() or b""
        status = None
    else:
        text, status = p.stdout.read(), p.returncode
    return status, text.decode("utf-8", "replace").splitlines()


def attempt(program, model=""):
    """One run -> (status, was it the kernel that failed?)"""
    status, lines = run([program] + ([model] if model else []))
    steps = [l[2:] for l in lines if l.startswith("# ")]
    for l in lines:
        m = re.match(r"error: Xid (\d+)", l)
        if m:
            l += ": " + XID.get(int(m.group(1)), "see NVIDIA's list of Xid errors")
        (note if l.startswith("#") or (status == 0 and re.match("queue:|error:|free:", l)) else say)(l.lstrip("# "))
    if status is None or status < 0:
        say("stopped: no end in %s seconds, at: %s" % (LIMIT if status is None else 30, steps[-1] if steps else "the start"))
    note("status %s" % status)
    return status, bool(steps) and steps[-1] == "the kernel"


def main():
    ap = argparse.ArgumentParser(description="Runs one tiny program on a DGX Spark's GPU and checks 256 numbers.")
    ap.add_argument("--logs", default=os.path.expanduser("~/tie-spark/logs"), help="where the log goes")
    ap.add_argument("--build", default=os.path.expanduser("~/tie-spark/build"), help="where the program is built")
    a = ap.parse_args()
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        print("hello.py is for Linux on ARM64 (a DGX Spark); this is %s on %s." % (platform.system(), platform.machine()))
        return 2
    t0 = time.time()
    say("TIE on a DGX Spark, job 2: one kernel, 256 numbers")
    missing = [t for t in ("as", "ld") if not shutil.which(t)] + [n for n in ("/dev/nvidiactl",) if not look.exists(n)]
    if missing:
        say("can't run here: there is no " + " and no ".join(missing))
        return 2
    look.driver()
    ml = look.apart("nvml")
    if ml.get("programs"):
        say("in use", "%d program(s) compute on the GPU now" % ml["programs"][0])
    program = os.path.join(a.build, "hello")
    bad = build(SOURCES, program)
    if bad:
        say("the program could not be built:")
        for l in bad.splitlines()[:20]:
            say("  " + l)
        return finish(a, 1, t0)
    status, kernel = attempt(program)
    if status == 1 and kernel:                  # the GPU refused the kernel: is it the shader model's number?
        for model in ("a5", "a4"):
            if any("launched as 0x%s" % model in l for l in look.LOG):
                continue
            say("again, launched as 0x%s:" % model)
            status, kernel = attempt(program, model)
            if status != 1:
                break
    if status == 0:                             # a new client finds the GPU as good as before
        model = re.findall(r"launched as 0x(\w+)", "\n".join(look.LOG))[-1]
        say("a second time:")
        status, _ = attempt(program, model)
    return finish(a, status, t0)


def finish(a, status, t0):
    say("")
    say({0: "RIGHT: this GPU runs our code", 2: "WRONG NUMBERS", 3: "NOT RUN: too little free memory"}.get(status, "NOT RUN TO THE END")
        + ", %.1f seconds" % (time.time() - t0))
    try:
        os.makedirs(a.logs, exist_ok=True)
        path = os.path.join(a.logs, "j2-hello-%s.txt" % time.strftime("%Y%m%d-%H%M%S"))
        with open(path, "w") as f:
            f.write("\n".join(look.LOG) + "\n")
        print("log: " + look.clean(path))
    except OSError as e:
        print("no log written: " + look.clean(e))
    return 0 if status == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
