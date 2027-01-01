#!/usr/bin/env python3
"""plain_test.py -- a CPU engine without the module that steers (make STEERING=0, what tie build takes without --steering) against the
one with it and nothing to steer with.

  plain_test.py --bin ASM-LLM --plain ASM-LLM [--bin35 .. --plain35 ..] [--objects DIR ..] [--only GLOB] [--run RUNNER]  (make test-steer-plain)

  1. on a small file of every family, exact and fast mode, one slot and four: READY and every answer are the same bytes
  2. --steer, and a request that picks a file: refused, and the next request is right
  3. DIR's objects have nothing that reads, checks or applies a steering file"""
import argparse
import fnmatch
import os
import random
import re
import subprocess
import sys
import tempfile

import choice_test as ct
import families_test as ft
import keep_test as kt
import steer_test as st

STUBS = {"steer_load", "steer_ask", "msg_steer_none", "opt_steer", "flg_steer"}


def one(a, name, t):
    c = ct.mt.CASES[name]
    path = os.path.join(t, name + ".gguf")
    files = c["build"]()
    for end, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        open(path + end, "wb").write(b)
    exes = [a.bin35, a.plain35] if c["q35"] and a.bin35 else [a.bin, a.plain]
    reqs = ct.requests(path, random.Random(name))
    for mode in ("--exact", "--fast"):
        for slots in (1, 4):
            said = []
            for exe in exes:
                w = kt.Keeper(ct.Cfg(exe, a.run.split(), mode + (" --ple " + path + ".ple" if os.path.exists(path + ".ple") else ""), t), path, slots=slots)
                said.append([w.features, w.slots] + [ct.seen(ct.alone(w, r)) for r in reqs])
                if exe == exes[1] and mode == "--exact" and slots == 1:
                    ct.ask(w, 0, *ct.steered(*reqs[0], ct.block(1, [1.0])))
                    r = w.answers([0])[0]
                    st.check("%s: a request that picks a file: refused" % name, not r["done"] and r["stop"] == ct.E_FIELD, r)
                    st.check("%s: and the next one is right" % name, ct.seen(ct.alone(w, reqs[2])) == said[1][4])
                w.stop()
            st.check("%s %s, --slots %d: the same bytes without the module, %d answers" % (name, mode, slots, len(reqs)), said[0] == said[1] and all(x[1] for x in said[0][2:]))
    r = subprocess.run([*a.run.split(), exes[1], "-m", path, "--tokens", "40", "-n", "1", "--steer", path, *(["--ple", path + ".ple"] if os.path.exists(path + ".ple") else [])], capture_output=True, text=True)
    st.check("%s: --steer: refused" % name, r.returncode == 78 and r.stderr.endswith("error: --steer: this engine was built without steering (tie build --steering, make STEERING=1)\n"), r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("bin", "plain", "bin35", "plain35"):
        ap.add_argument("--" + x, type=os.path.abspath, required=x in ("bin", "plain"))
    ap.add_argument("--objects", nargs="*", default=[])
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--only", default="*")
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    for d in a.objects:
        for o in ("main.o", "transformer.o"):
            out = subprocess.run([a.nm, os.path.join(d, o)], capture_output=True, text=True, check=True).stdout
            names = {l.split()[-1] for l in out.splitlines() if l.split()[-2] not in "aA"}
            left = sorted(n for n in names if re.search("steer", n, re.I) and "." not in n and n not in STUBS)
            st.check("%s/%s has no code of the module" % (d, o), len(names) > 50 and not left, left)
    with tempfile.TemporaryDirectory() as t:
        ft.ref.load(build_dir=t)
        for name in ct.CASES:
            if fnmatch.fnmatch(name, a.only):
                one(a, name, t)
    print("plain_test: %s" % ("FAIL, %d" % st.bad if st.bad else "ok"))
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
