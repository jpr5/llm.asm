#!/usr/bin/env python3
"""families.py -- several kept prompts (aarch64/tests/keep_many_test.py) on a small model of every family that the loaders know.

  families.py --bin ENGINE [--bin35 ENGINE] [--run RUNNER] [--all] [--jobs N] [--modes "--exact --fast"]   (make test-keep-many-x86, -a64)

The families are the MR_FAMILY lines of shared/model_rules.inc, the models tests/exact/models_test.py's: one for each family, the one with
the most types of weights ("-mix") where there is one; --all: every model.  A family without a model there, or none that this test takes, is
a failure unless it stands in NOT with the reason.  test-together and test-carry run on all of those models, so a family that has one is in
them, too.  python3 and numpy."""
import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(TOP, "tests", "exact")]
import models_test as mt  # noqa: E402

NOT = {"phi3": "a chat that grows past the short factors' 256 tokens is read whole again, on purpose (longrope.inc), and this test counts what is kept; "
               "its answers with kept prompts: test-together"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--run", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    ap.add_argument("--rounds", default="60")
    ap.add_argument("--modes", default="--exact --fast")
    a = ap.parse_args()
    want = re.findall(r'^MR_FAMILY \w+, +\d+, "([^"]+)"', open(os.path.join(TOP, "shared", "model_rules.inc")).read(), re.M)
    bad = [] if len(want) > 10 else ["model_rules.inc has %d families" % len(want)]
    with tempfile.TemporaryDirectory() as d, cf.ThreadPoolExecutor(a.jobs) as pool:
        def make(name):
            files = mt.CASES[name]["build"]()
            path = os.path.join(d, name + ".gguf")
            for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
                with open(path + tail, "wb") as f:
                    f.write(b)
            return bytes(mt.ref.ga.GGUF(path).kv["general.architecture"]).decode(), name, path

        by = {}
        for arch, name, path in pool.map(make, [n for n in mt.CASES if not n.startswith("ask-")]):
            by.setdefault(arch, []).append((name, path))
        todo = []
        for arch in want:
            if arch in NOT:
                print("not   %-16s %s" % (arch, NOT[arch]))
            elif arch not in by:
                bad.append("%s: no model of models_test.py is one" % arch)
            else:
                todo += by[arch] if a.all else ([x for x in by[arch] if x[0].endswith("-mix")] or by[arch])[:1]
        bad += ["%s: a model of a family that model_rules.inc doesn't name" % x for x in sorted(set(by) - set(want))]

        def run(x):
            exe = a.bin35 if mt.CASES[x[0]]["q35"] and a.bin35 else a.bin
            r = subprocess.run([sys.executable, os.path.join(TOP, "aarch64", "tests", "keep_many_test.py"), "--bin", os.path.abspath(exe), "--run", a.run, "--modes", a.modes,
                                "--rounds", a.rounds, "--model", x[1]], capture_output=True, text=True)
            return x[0], r.returncode == 0 and "keep_many: all passed" in r.stdout, r.stdout + r.stderr

        for name, ok, said in pool.map(run, todo):
            print("%s  %s" % ("ok  " if ok else "FAIL", name), flush=True)
            if not ok:
                bad.append(name)
                print("\n".join(x[:300] for x in said.splitlines() if not x.startswith("ok "))[-3000:])
    for x in bad:
        print("FAIL", x)
    print("families: %s" % ("%d FAILED" % len(bad) if bad else "ok, %d families, %d models" % (len(want) - len(NOT), len(todo))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
