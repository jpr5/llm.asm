#!/usr/bin/env python3
"""writes_test.py -- a run whose output is cut short or missing says so and doesn't end with 0.

  writes_test.py [--bin CMD [--run "PREFIX"]] [--tieops TIEOPS]

Everything that the CPU engines write for whoever started them (the text, --dump-logits, --dump-all-logits, --dump-experts, --embed) goes
once each to a full disk (/dev/full), to a path that can't be opened, and to a file that may only become 1,000 bytes long, so that the
system takes a part of a write and refuses the rest. Each has to end with 1 and a line that says that something is missing; the same
run with room ends with 0, without the line, and its files have all their bytes. --tieops: the GPU engine's command line, without a GPU
(scripts/gpu/trace), with TIE_DUMP_LOGITS and TIE_DUMP_STEPS.
"""
import argparse
import os
import resource
import signal
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../aarch64/tests")]
import gptoss_test  # noqa: E402
import models_test as M  # noqa: E402

LINE = "cut short or missing"
NEEDS = 1000


def limited():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)       # (a write past the limit fails with EFBIG and doesn't end the engine)
    resource.setrlimit(resource.RLIMIT_FSIZE, (NEEDS, NEEDS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin"); ap.add_argument("--run", default=""); ap.add_argument("--tieops")
    a = ap.parse_args()
    cmd = a.run.split() + ([os.path.abspath(a.bin)] if a.bin else [])
    bad = 0

    def one(what, args, out=subprocess.PIPE, pre=None, want=1, size=None, **env):
        nonlocal bad
        r = subprocess.run((cmd if not env else []) + args, env=dict(os.environ, **env), cwd=d, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.PIPE, preexec_fn=pre, timeout=300)
        said = r.stderr.decode(errors="replace")
        ok = r.returncode == want and ((LINE in said or "error: " in said) if want else LINE not in said) and (size is None or size())
        bad += not ok
        print("%s %s: status %d%s" % ("ok  " if ok else "FAIL", what, r.returncode, "" if ok else ", %r" % said[-300:]), flush=True)

    with tempfile.TemporaryDirectory() as d:
        dense, experts = os.path.join(d, "dense.gguf"), os.path.join(d, "experts.gguf")
        open(dense, "wb").write(M.qwen3(shape=(256, 512, 2, 2, 1, 128)))
        open(experts, "wb").write(gptoss_test.build(M.rng(7), dim=256, layers=2))
        base = ["--exact", "-t", "2", "-c", "512", "--tokens", "40,41,42"]
        flags = [("--dump-logits", dense, 4), ("--dump-all-logits", dense, 4), ("--embed", dense, 4), ("--dump-experts", experts, 0)]
        full = open("/dev/full", "wb")
        if a.tieops:
            ids, to = os.path.join(d, "ids"), os.path.join(d, "out")
            with open(ids, "w") as f:
                f.write("40,41,42")
            args = [os.path.abspath(a.tieops), dense, "ids", ids, "3"]
            env = dict(TIE_EXACT="t", TIE_MAX_SEQ="512")
            one("GPU: text", args, want=0, **env)
            one("GPU: text, disk full", args, out=full, **env)
            for name in "TIE_DUMP_LOGITS", "TIE_DUMP_STEPS":
                one("GPU: " + name, args, want=0, size=lambda: os.path.getsize(to) > NEEDS, **{name: to}, **env)
                one("GPU: " + name + ", disk full", args, **{name: "/dev/full"}, **env)
                one("GPU: " + name + ", no such folder", args, **{name: os.path.join(d, "none/out")}, **env)
        if not a.bin:
            flags = []
        if a.bin:
            one("text", ["-m", dense, "-n", "8"] + base, want=0)
            one("text, disk full", ["-m", dense, "-n", "8"] + base, out=full)
        for flag, model, least in flags:
            to = os.path.join(d, "out")
            args = lambda p: ["-m", model, "-n", "2", flag, p] + base       # noqa: E731, B023
            one(flag, args(to), want=0, size=lambda: os.path.getsize(to) > least * NEEDS // 4)      # noqa: B023
            one(flag + ", disk full", args("/dev/full"))
            one(flag + ", no such folder", args(os.path.join(d, "none/out")))
            if least:
                os.remove(to)
                one(flag + ", room for a part", args(to), pre=limited, size=lambda: os.path.getsize(to) == NEEDS)       # noqa: B023
    print("writes_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
