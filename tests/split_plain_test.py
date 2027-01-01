#!/usr/bin/env python3
"""split_plain_test.py -- a CPU engine without the module that runs one model over several machines (what make builds without SPLITTING=1)
against the one with it.

  split_plain_test.py --plain ASM-LLM --bin ASM-LLM [--objects DIR ..] [--run RUNNER]  (make test-split-plain)

  1. nothing of the module is in DIR's objects or in the program's strings, but for the line of 3; the other engine has all of it
  2. every logit of a prompt and what is written are the same bytes from both, in exact and in fast mode
  3. --split and its options end the start with a line that says how to build an engine that has them
"""
import argparse
import os
import platform
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests")]
import split_test as S  # noqa: E402

LINE = b"error: --split: this engine was built without splitting (tie build --splitting, make SPLITTING=1)\n"
OURS = re.compile(r"^(sp_[a-z]\w*|g_ld_part|g_gg_part|gg_own\w*|gg_span|gg_mx_mine|gg_stack|gg_adv_own|moe_hf|moe_bqh_range|moe_pj\w*h_range|gmx_hf|gmj_gub|gmx_j_h|opt_split|msg_err_split\w*|g_map_must|map_msg|go_split_ok)$")


def names(path, nm):
    """what an object defines"""
    out = subprocess.run([nm, path], capture_output=True, text=True, check=True).stdout
    return {l.split()[-1] for l in out.splitlines() if l.split()[-2] not in "aAU"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", type=os.path.abspath, required=True)
    ap.add_argument("--bin", type=os.path.abspath, required=True)
    ap.add_argument("--objects", nargs="*", default=[])
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--run", default="")
    a, bad = ap.parse_args(), []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])
    for d in a.objects:
        objects = sorted(f for f in os.listdir(d) if f in ("main.o", "threads.o", "transformer.o", "gguf.o", "loader.o"))
        check(len(objects) >= 4, "%s has the engine's objects: %s" % (d, objects))
        for o in objects:
            n = names(os.path.join(d, o), a.nm)
            left = sorted(x for x in n if OURS.match(x))
            check(len(n) > 10 and not left, "%s has no code of the module %s" % (os.path.join(d, o), left))
    there = {}
    for name, path in (("without", a.plain), ("with", a.bin)):
        with open(path, "rb") as f:
            there[name] = [s for s in re.findall(rb"[\x20-\x7e]{6,}", f.read()) if b"--split" in s or b"machine " in s and b"every machine" not in s]
    check([s + b"\n" for s in there["without"] if s != b"--split"] == [LINE], "the engine's strings have the one line alone: %s" % there["without"])
    check(len(there["with"]) > 10, "the engine with the module has %d of them" % len(there["with"]))
    with tempfile.TemporaryDirectory(prefix="split-plain-") as tmp:
        run = a.run.split()
        for kind in filter(S.runs, ("q8_0", "q4_k", "gpt-oss", "deepseek", "gemma4 26b", "gemma4 26b q4_k", "qwen3.6", "qwen3.6 q4_k", "qwen4")):
            path = os.path.join(tmp, kind + ".gguf")
            S.small(kind, path)
            table = S.table(path)
            for mode in ("--exact", "--fast"):
                got = []
                for exe in (S.engine(a.plain, kind), S.engine(a.bin, kind)):
                    out = os.path.join(tmp, "logits")
                    r = subprocess.run(run + [exe, "-m", path, *table, "--tokens", ",".join(map(str, S.IDS)), mode, "-c", "1024", "-t", "3", "-n", "0", "--dump-all-logits", out], capture_output=True)
                    w = subprocess.run(run + [exe, "-m", path, *table, "--tokens", ",".join(map(str, S.IDS)), mode, "-c", "1024", "-t", "3", "-n", "24"], capture_output=True)
                    with open(out, "rb") as f:
                        got.append((r.returncode, w.returncode, w.stdout, f.read()))
                    os.remove(out)
                check(got[0] == got[1] and got[0][:2] == (0, 0) and len(got[0][3]) > 1000, "%s %s: the same bytes without the module, %d of logits" % (kind, mode, len(got[0][3])))
        path = os.path.join(tmp, "q8_0.gguf")
        for more in (["--split", "1/2:3"], ["--split-wait", "3"], ["--split-unencrypted"], ["--split-secret", path], ["--split-model", "5" * 64]):
            r = subprocess.run(run + [a.plain, "-m", path, "--tokens", "40", "-n", "1", *more], capture_output=True, stdin=subprocess.DEVNULL)
            check(r.returncode == 78 and r.stderr == LINE and not r.stdout, "%s: refused (%d %s)" % (more[0], r.returncode, r.stderr[-120:]))
        for more in (["--spl"], ["--splat"], ["--sp"]):
            r = subprocess.run(run + [a.plain, "-m", path, "--tokens", "40", "-n", "1", *more], capture_output=True, stdin=subprocess.DEVNULL)
            check(r.returncode != 0 and b"unknown option" in r.stderr, "%s: an unknown option (%d %s)" % (more[0], r.returncode, r.stderr[-80:]))
    print("split_plain_test: %s, %s" % (platform.machine(), "%d failed" % len(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
