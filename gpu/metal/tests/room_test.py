#!/usr/bin/env python3
"""room_test.py TIE_METAL [--only PROGRAM] [--jobs N] -- the context that tie-metal takes by itself (-c auto) fits beside the model.

TIE_METAL: scripts/metal/build.sh trace, for any Mac: it plans and allocates as the engine does, and no launch runs.  TIE_FREE_MB there is
what the Mac's GPU takes at once (the engine asks Metal).  One file for each graph program, with a context of 1,048,576 tokens of its own:
  - with room for all of it, -c auto takes 65,536 tokens, and still does with the room that this start took, and a little more;
  - with less, all that is allocated fits beside the file, or the context is the shortest, 8,192; and little is left unused;
  - a context that somebody asks for is never cut: more than the Mac gives one buffer is refused, with both figures.
Needs numpy."""
import argparse
import concurrent.futures as cf
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts", "gpu"))
import test_odd_memory as T  # noqa: E402

PROGRAMS = "qwen3 qwen2 llama phi3 granite gptoss qwen3moe qwen35 qwen35moe qwen4 muse gemma4 nemotronh nemotronmoe".split()
AUTO, LEAST, MIB = 65536, 8192, 1 << 20
SPARE = 450             # MiB that the reckoning may say too much


def start(tie, d, ctx, mode, room):
    """-> status, the context, MiB allocated, what it said"""
    log = tempfile.mktemp(dir=d)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
    env.update(TIE_GUARD_LOG=log, **({"TIE_FREE_MB": str(room)} if room else {}))
    cmd = [tie, "-m", d + "/m.gguf", "-c", ctx, mode, "--ids", "1,2,3", "-n", "1", "--any-weights"] + (["--ple", d + "/m.gguf.ple"] if os.path.exists(d + "/m.gguf.ple") else [])
    p = subprocess.run(cmd, env=env, capture_output=True, timeout=300)
    b, at, took = open(log, "rb").read() if os.path.exists(log) else b"", 0, 0
    while at + 8 <= len(b):
        kind, n = struct.unpack_from("<II", b, at)
        if kind == ord("A"):
            took += struct.unpack_from("<Q", b, at + 16)[0]
        at += 8 + n
    text = p.stderr.decode("utf-8", "replace")
    return p.returncode, int((re.findall(r" ctx (\d+) ", text) or [0])[0]), took / MIB, text.strip().replace("\n", " | ")[-300:]


def program(tie, name, mode, words):
    out = []

    def check(what, ok, more=""):
        out.append((ok, "%s %s, %s: %s%s" % ("ok  " if ok else "FAIL", name, mode, what, "" if ok else ": " + str(more))))
    f, base = T.S.Family(name), T.CASES[name][0]
    keys = T.known(f, dict(base, context_length=1 << 20))
    with tempfile.TemporaryDirectory() as d:
        if T.write(f, keys, d + "/m.gguf", words, mode == "--exact") is None:
            return [(False, "FAIL %s: the program's own check doesn't take the file" % name)]
        size = os.path.getsize(d + "/m.gguf") / MIB
        rc, ctx, all_, said = start(tie, d, "auto", mode, 0)
        check("room for all: %d tokens, %d MiB beside the file" % (ctx, all_), rc == 0 and ctx == AUTO, said)
        if rc or ctx != AUTO:
            return out
        rc, ctx, took, said = start(tie, d, "auto", mode, int(size + all_ + SPARE))
        check("as much as that and %d MiB: %d tokens" % (SPARE, ctx), rc == 0 and ctx == AUTO, said)
        least = start(tie, d, str(LEAST), mode, 0)[2]
        for part in (0.02, 0.3, 0.6, 0.9, 1):
            left = int(least + (all_ - least) * part) + 1
            rc, ctx, took, said = start(tie, d, "auto", mode, int(size) + 1 + left)
            fits = took <= left + 1
            check("%d MiB beside the file: %d tokens take %d" % (left, ctx, took), rc == 0 and (fits or ctx == LEAST), "MORE than there is: " + said)
            check("... and it isn't cut for nothing", ctx >= min(AUTO, LEAST) and (ctx == AUTO or left - took <= SPARE), "%d MiB left" % (left - took))
        few = max(int(all_ * 3 / 4) - 64, 1)
        rc, ctx, took, said = start(tie, d, str(AUTO), mode, few)
        check("-c %d with %d MiB at most is refused" % (AUTO, few * 4 // 3), rc and " MiB beside the model, the most that this Mac gives is %d MiB" % (few * MIB * 4 // 3 // MIB) in said, said)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tie", type=os.path.abspath)
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    words, bad, n = T.tokens(), 0, 0
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for lines in pool.map(lambda x: program(a.tie, x[0], x[1], words), [(p, m) for p in PROGRAMS if a.only in ("", p) for m in ("--fast", "--exact")]):
            for ok, line in lines:
                n, bad = n + 1, bad + (not ok)
                print(line, flush=True)
    print("room_test: %d checks, %d FAILED" % (n, bad))
    sys.exit(bad > 0 or n == 0)


if __name__ == "__main__":
    main()
