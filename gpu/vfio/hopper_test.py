#!/usr/bin/env python3
"""hopper_test.py

The GPU container's engine on a Hopper GPU (H100, H200), without one: build/tie-gpu90, which is tie-gpu of
HOPPER=1 scripts/gpu/vfio.sh nvidia-linux linked against the tracing NVRM (scripts/gpu/trace/link.sh gpu90). The driver
code for Ampere, Ada and Blackwell answers as on such a GPU, none of its compute classes, and the driver calls
it a GH100.

  switched off  without TIE_HOPPER=t the engine doesn't start, and says why
  pack          with it the sm90 kernels are loaded, and the program says so
  launches      a prompt's launches are tieops' (scripts/gpu/trace/link120.sh ops90, build/tieops90), one by
                one, with their arguments, in fast and exact mode
  refused       a mixture of experts, in either mode: no card of this kind has run one

hopper_test.py --shipped PROGRAM: only that one, linked from the tie-gpu that we ship (without HOPPER=1). It has no
kernels for such a GPU, says so with TIE_HOPPER=t as without it, and doesn't start.

make test-gpu-hopper builds what it needs. Models: small ones with random weights
(tests/exact/gpu/gen_fam_gguf.py). Needs nasm, python3 with numpy.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import volta_test as v  # noqa: E402
sys.path.insert(0, os.path.join(v.ROOT, "scripts", "gpu"))
from longer import longer  # noqa: E402

v.OPS, v.ELF = os.path.join(v.B, "tieops90"), v.linked("cut90")
GPU = os.path.join(v.B, "tie-gpu90")
bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)


def shipped(gpu):
    model = os.path.join(v.B, "gguf", "synth-g4-mix.gguf")
    os.environ.pop("TIE_HOPPER", None)
    for env in ({}, {"TIE_HOPPER": "t"}):
        r = subprocess.run([gpu, "-m", model, "-c", "auto", "-t", "1", "--exact", "--worker"], stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, errors="replace", timeout=120, env=dict(os.environ, **env))
        check("the program that we ship, %s: does not start, and says why" % (env or "without the switch"),
              r.returncode != 0 and "TIE's kernels for it are not in this program" in r.stderr and "kernel pack" not in r.stderr, "%d" % r.returncode)
    print("hopper_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


def starts(gpu):
    """a build that takes the card without the switch, as somebody would run it: an answer, by the sm90 pack"""
    os.environ.pop("TIE_HOPPER", None)
    model = os.path.join(v.B, "gguf", "synth-g4-mix.gguf")
    with tempfile.TemporaryDirectory() as td:
        for mode in ("--fast", "--exact"):
            rc, types, log = v.run(gpu, model, mode, [i % 500 for i in v.ids_of(9)], td)
            check("the build that needs no switch, %s: answers" % mode, rc == 0 and types[:1] == [v.READY] and types[-1:] == [v.DONE]
                  and "kernel pack sm90" in log and "TIE_HOPPER=t: trying" not in log, "" if rc == 0 else "%d: %s" % (rc, log[-300:]))
    print("hopper_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


def main():
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng
        qwen3 = os.path.join(v.B, "gguf", "synth-g4-mix.gguf")
        q35, moe = os.path.join(td, "q35.gguf"), os.path.join(td, "moe35.gguf")
        for path, blob in ((q35, v.gen_fam_gguf.build_q35(rng(7))), (moe, v.gen_fam_gguf.build_moe(rng(7), False))):
            with open(path, "wb") as f:
                f.write(blob)
        longer(q35, 65536)

        def start(path, mode, **env):
            r = subprocess.run([GPU, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, errors="replace", timeout=120, env=dict(os.environ, **env))
            return r.returncode, r.stderr
        os.environ.pop("TIE_HOPPER", None)
        for env in ({}, {"TIE_HOPPER": "1"}):
            rc, said = start(qwen3, "--exact", **env)
            check("%s: does not start" % (env or "without the switch"), rc != 0 and "TIE_HOPPER=t starts them for a test" in said and "kernel pack" not in said, "%d" % rc)
        os.environ["TIE_HOPPER"] = "t"
        rc, said = start(moe, "--exact")
        check("Qwen3.5-35B-A3B's kind, exact mode: does not start", rc == v.REFUSED and "exact mode" in said.rstrip().split("\n")[-1], "%d: %s" % (rc, said.rstrip().split("\n")[-1]))
        # (ctx: what the engine makes of the worker's -c 1024 for the file; exact mode's arguments hold it)
        for name, path, ctx, lengths in (("Qwen3", qwen3, "1024", (1, 9, 70, 500)), ("Qwen3.5", q35, "2048", (1, 9, 70, 513))):
            for mode, n in [(m, n) for m in ("fast", "exact") for n in lengths]:
                d = os.path.join(td, "%s-%s-%d" % (name, mode, n))
                os.mkdir(d)
                ids = [i % 500 for i in v.ids_of(n)]
                rc, types, log = v.run(GPU, path, "--" + mode, ids, d)
                check("%s, %s mode, %d tokens: the sm90 pack" % (name, mode, n), rc == 0 and types[:1] == [v.READY] and types[-1:] == [v.DONE]
                      and "kernel pack sm90" in log and "Hopper: kernels sm90" in log and ("exact mode" in log) == (mode == "exact"), "" if rc == 0 else "%d: %s" % (rc, log[-400:]))
                mine, trace = os.path.join(d, "trace.bin"), os.path.join(d, "gpu.bin")
                if rc or not os.path.exists(mine):
                    continue
                os.rename(mine, trace)
                with open(os.path.join(d, "ids"), "w") as f:
                    f.write(",".join(map(str, ids)))
                r = subprocess.run([v.OPS, path, "ids", os.path.join(d, "ids"), "1"], cwd=d, capture_output=True, text=True, errors="replace",
                                   env=dict(os.environ, TIE_MAX_SEQ=ctx, TIE_EXACT=str(int(mode == "exact"))))
                if r.returncode:
                    check("tieops", False, r.stderr[-300:])
                    continue
                check("    its launches are tieops'", *v.compare(trace, mine))
    print("hopper_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(shipped(os.path.abspath(sys.argv[2])) if sys.argv[1:2] == ["--shipped"] else starts(os.path.abspath(sys.argv[2])) if sys.argv[1:2] == ["--starts"] else main())
