#!/usr/bin/env python3
"""test_cut.py [--card l4|l40s|a10g|sm120] [MODEL.gguf ...] -- the op runtime cut to one model (scripts/gpu/cut.py) is the whole one for it

After scripts/gpu/ops.sh (sm120: ops_sm120.sh) with OPS_PARTS=1.  For each model, a small generated file of every family
if none is given: the runtime with what that file can reach, and the whole one, both on the tracing driver
(scripts/gpu/trace), read prompts of several lengths and write tokens, in fast and in exact mode.  They have to say the
same and start the same launches: every kernel, by name, its grid, registers and arguments.  Where a kernel is the
same bytes (check: it is taken from the whole one's object) and gets the same launch, a card gives the same answer.
A real file's header over zeros does as well as the file (--short: with as few layers as have each kind of tensor; a second
file, Qwen4's, is MODEL.gguf.ple beside it).  A model that no card of this kind has run doesn't start; it is
compared with the rows under test on both sides (TIE_FAST=t, TIE_EXACT=t; CUT_TEST_ROWS), marked "t".

Then what has to fail does: a runtime without a kernel that the file needs does not pass for the whole one, and a
finished file that has too much is found."""
import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import cut  # noqa: E402

SMS = {"a10g": 80, "l4": 58, "l40s": 142, "sm120": 82}


def sh(*a, **k):
    return subprocess.run(a, cwd=TOP, check=True, **k)


def said(r):
    return r.returncode, r.stdout, [x for x in r.stderr.decode("utf-8", "replace").split("\n") if not re.search(r" ms$| us;|0x", x)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", default="l4", choices=sorted(SMS))
    ap.add_argument("--prompts", default="1,3,20,40,200,600")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("models", nargs="*", type=os.path.abspath)
    a = ap.parse_args()
    ops = os.path.join(TOP, "build", "gpu", "ops_sm120" if a.card == "sm120" else "ops")
    bad = 0
    with tempfile.TemporaryDirectory() as t:
        if not a.models:
            sh(sys.executable, "tests/exact/gpu/gen_fam_gguf.py", "--out", t, stdout=subprocess.DEVNULL)
            a.models = [os.path.join(t, x) for x in sorted(os.listdir(t)) if x.endswith(".gguf")]
        if a.short:
            for i, model in enumerate(a.models):
                a.models[i] = os.path.join(t, os.path.basename(model))
                cut.shorten(cut.Gguf(model), a.models[i])
                if os.path.exists(model + ".ple"):
                    os.symlink(os.path.realpath(model + ".ple"), a.models[i] + ".ple")
        whole, front = os.path.join(t, "whole"), os.path.join(t, "nvrm.o")
        env = dict(os.environ, TRACE_SMS=str(SMS[a.card]), CARD=a.card if a.card != "sm120" else "a10g")
        sh("sh", "scripts/gpu/trace/link120.sh" if a.card == "sm120" else "scripts/gpu/trace/link.sh", "ops", whole, env=env, stdout=subprocess.DEVNULL)
        sh("nasm", "-f", "elf64", "-Igpu/bm/", "-DTRACE_SMS=%d" % SMS[a.card], *(["-DSASS_SM120"] if a.card == "sm120" else []), "scripts/gpu/trace/trace_nvrm.asm", "-o", front)
        for n in a.prompts.split(","):
            with open(os.path.join(t, "ids" + n), "w") as f:
                f.write(",".join(str(30 + 37 * i % 1900) for i in range(int(n))))
        for model in a.models:
            name = os.path.basename(model)[:-5]
            text, launches, ran, wrong, started = "", 0, 0, [], set()
            for test in "", "t":
                out = os.path.join(t, "cut-" + name)
                e = dict(os.environ, TIE_MAX_SEQ="2048", CUT_TEST_ROWS=test, TIE_FAST=test)
                if os.path.exists(model + ".ple"):
                    e["TIE_PLE_PATH"] = model + ".ple"
                r = subprocess.run([sys.executable, os.path.join(HERE, "cut.py"), "link", ops, model, out, "--with", front], env=e, capture_output=True, text=True)
                if r.returncode:
                    wrong.append((r.stderr or r.stdout).strip().split("\n")[-1])
                    break
                mine = os.path.join(out, "tieops")
                if a.card in ("l4", "l40s"):
                    sh(sys.executable, "scripts/gpu/trace/as_ada.py", mine, mine)
                for exact in "0", "1":
                    if test and exact in started:
                        continue
                    for n in a.prompts.split(","):
                        got = []
                        for i, prog in enumerate((whole, mine)):
                            d = os.path.join(t, "run%d" % i)
                            os.makedirs(d, exist_ok=True)
                            e["TIE_EXACT"] = "t" if test and exact == "1" else exact
                            got.append(said(subprocess.run([prog, model, "ids", os.path.join(t, "ids" + n), "4"], cwd=d, env=e, capture_output=True, timeout=900)))
                        if got[0] != got[1]:
                            wrong.append("exact=%s%s, %s ids: it says %r, not %r" % (exact, test, n, got[1][2][-2:], got[0][2][-2:]))
                            continue
                        if got[0][0]:
                            break                           # neither starts, for the same reason
                        c = subprocess.run([sys.executable, "scripts/gpu/trace/cmp.py", whole, os.path.join(t, "run0", "trace.bin"), mine, os.path.join(t, "run1", "trace.bin"), "--all", "--same"],
                                           cwd=TOP, capture_output=True, text=True)
                        m = re.search(r"launches: old (\d+), new (\d+)", c.stdout)
                        if c.returncode or not m or m[1] != m[2] or "launch differences: 0 " not in c.stdout:
                            wrong.append("exact=%s%s, %s ids: %s" % (exact, test, n, (c.stdout + c.stderr).strip()[-300:]))
                        else:
                            launches += int(m[1])
                            ran += 1
                            started.add(exact)
                rows = re.search(r"(\d+) of (\d+) rows", r.stdout)
                text += " %s%s rows," % (rows[1], test and " t")
                if started == {"0", "1"}:
                    break
            print("%s  %-28s%s %d runs, %d launches the same%s" % ("FAIL" if wrong else "ok  ", name, text, ran, launches, "".join("\n      " + w for w in wrong[:3])), flush=True)
            bad += bool(wrong)

        # what has to fail
        model = a.models[0]
        real, out = cut.modes, os.path.join(t, "plant")
        cut.modes = lambda m: (0, real(m)[1])           # no exact row
        cut.link(ops, model, out, None)
        cut.modes = real
        r = subprocess.run([sys.executable, os.path.join(HERE, "cut.py"), "starts", ops, out, model, str(SMS[a.card])], capture_output=True, text=True)
        if r.returncode != 1 or "is not the whole one" not in r.stderr:
            bad += 1
            print("FAIL  a runtime without exact mode's rows passed for the whole one: %d %s" % (r.returncode, r.stderr[-200:]))
        cut.link(ops, model, out, None)
        both = os.path.join(t, "both")
        with open(both, "wb") as f:                     # an engine for this model, with every model's beside it
            for d in out, ops:
                f.write(open(os.path.join(d, "tops.blob"), "rb").read())
        for f, ok in (os.path.join(out, "tops.blob"), True), (both, False):
            r = subprocess.run([sys.executable, os.path.join(HERE, "cut.py"), "check", ops, out, f], capture_output=True, text=True)
            if (r.returncode == 0) != ok or not ok and " went, and " not in r.stderr:
                bad += 1
                print("FAIL  check of %s: %d %s" % (f, r.returncode, r.stderr[-300:]))
    print("test_cut: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
