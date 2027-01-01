#!/usr/bin/env python3
"""behind_test.py -- every kind of request behind every kind that was answered, refused at any step of its reading or cancelled, on every small model
there is: it gets what it gets as the first request of an engine of its own.

  behind_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB[,GLOB]] [--runs "1 exact,4 fast,.."] [--parts N] [--whole GLOB] [--jobs N]
                                                                                                        (make test-behind)
The pairs are those of gpu/vfio/frames_fuzz.py --behind, which has the requests and compares.  The models are those of models_test.py.  Each model has one of N pieces
of the pairs in each run (slots and mode), another one for each model, so that all of them are looked at over the models; --whole: those that have every piece.
Prints what each run had.  python3 and numpy."""
import argparse
import concurrent.futures as cf
import fnmatch
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import models_test as mt  # noqa: E402

FUZZ = os.path.join(HERE, "..", "..", "gpu", "vfio", "frames_fuzz.py")


def one(a, name, folder, path, slots, mode, piece):
    c = mt.CASES[name]
    more = ["--kv", mt.KV[c["kv"]]]
    r = subprocess.run([sys.executable, FUZZ, a.bin35 if c["q35"] and a.bin35 else a.bin, path, "--slots", slots, "--mode", mode, "--behind", piece] + [y for x in more for y in ("--more", x)],
                       cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = r.stdout.strip().split("\n")
    text = " ".join(x[len("frames_fuzz: "):] for x in lines[-2:-1])
    if r.returncode:
        text = "status %d\n    " % r.returncode + "\n    ".join(x[:900] for x in lines[-8:])
    return "%s %-22s %-6s %s slot%s, %s: %s" % ("FAIL" if r.returncode else "ok  ", name, mode, slots, "" if slots == "1" else "s", piece, text), r.returncode != 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--only", default="*")
    ap.add_argument("--runs", default="1 exact,4 fast")
    ap.add_argument("--parts", type=int, default=60)
    ap.add_argument("--whole", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    names = [n for n in mt.CASES if any(fnmatch.fnmatch(n, g) for g in a.only.split(","))]
    bad, jobs = 0, []
    with tempfile.TemporaryDirectory() as folder, cf.ThreadPoolExecutor(a.jobs) as pool:
        for i, name in enumerate(names):
            path, files = os.path.join(folder, name + ".gguf"), mt.CASES[name]["build"]()
            for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
                with open(path + tail, "wb") as f:
                    f.write(b)
            for k, run in enumerate(a.runs.split(",")):
                for p in range(a.parts) if a.whole and fnmatch.fnmatch(name, a.whole) else [(i * 7 + k * 31) % a.parts]:
                    jobs.append(pool.submit(one, a, name, folder, path, *run.split(), "%d/%d" % (p + 1, a.parts)))
        for f in cf.as_completed(jobs):
            text, b = f.result()
            bad += b
            print(text, flush=True)
    print("behind_test: %s, %d models" % ("FAIL, %d" % bad if bad or not names else "ok", len(names)))
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main())
