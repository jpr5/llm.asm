#!/usr/bin/env python3
"""qwen4_same.py -- Qwen4 (qwen4exp) in exact mode: every engine, thread count and prompt path gives the same bytes.

  qwen4_same.py --bin "ENGINE [ARGS]" [--bin ...] [--dir DIR]

Generates gen_qwen4_gguf.py's files and compares, for prompts of 1, 6, 40 and 150 tokens (the
longer ones go through the indexer's selection), the logits after the prompt: 1, 3 and 8 threads
with the prompt in chunks, 3 threads with one token at a time.  ENGINE may start with a runner
(qemu-aarch64 ...).
"""
import argparse
import glob
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = (("1", []), ("3", []), ("8", []), ("3", ["--no-batch"]))


def run(engine, model, ple, ids, threads, flags, out):
    """-> the md5 of the logits, or the error line."""
    r = subprocess.run(engine + ["-m", model, "--ple", ple, "-c", "256", "-t", threads, "--tokens", ids, "-n", "1", "--exact",
                                 "--dump-logits", out] + flags, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    if r.returncode or not os.path.exists(out):
        return "rc %d: %s" % (r.returncode, r.stderr.decode(errors="replace").strip()[-120:])
    with open(out, "rb") as f:
        logits = hashlib.md5(f.read()).hexdigest()[:16]
    os.remove(out)
    return logits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--dir", default="", help="keep the generated files here (default: a temporary directory)")
    a = ap.parse_args()
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        d = a.dir or tmp
        if not glob.glob(os.path.join(d, "synth-q*.gguf")):
            subprocess.run([sys.executable, os.path.join(HERE, "gen_qwen4_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        ple = os.path.join(d, "synth-ple-iq4nl.gguf")
        for model in sorted(glob.glob(os.path.join(d, "synth-q*.gguf"))):
            for n in (1, 6, 40, 150):
                ids = ",".join(str((i * 7919 + 13) % 3000 + 5) for i in range(n))
                got = {}
                for b in a.bin:
                    for t, flags in RUNS:
                        h = run(shlex.split(b), model, ple, ids, t, flags, os.path.join(tmp, "logits"))
                        got.setdefault(h, []).append(" ".join([b, "-t", t] + flags))
                ok = len(got) == 1 and not next(iter(got)).startswith("rc")
                fails += not ok
                print("%s %s, %d tokens: %s" % ("ok  " if ok else "FAIL", os.path.basename(model), n,
                                                "the same bytes in %d runs" % (len(a.bin) * len(RUNS)) if ok else got), flush=True)
    print("qwen4_same: %s" % ("ok" if not fails else "%d FAILED" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
