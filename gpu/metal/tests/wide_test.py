#!/usr/bin/env python3
"""wide_test.py [--metal build/metal/tie-metal] [--cpu ENGINE] -- exact logits
of small Qwen3.5 files whose attention rows are wider than their DeltaNet
rows (Qwen3.5-27B's and 122B-A10B's shapes), against the CPU engine's.

The files are scripts/gpu/trace/test_act_bounds.py's (qwen35, qwen35moe),
written from fixed seeds; the prompts 7 and 40 made-up ids. A row's stride on
Metal is its activation's width, so a buffer sized from one kind of layer
gives wrong values here at any prompt length. SUMS holds the md5s of the
files and of the logits the x86-64 CPU engine writes (--exact --dump-logits);
--cpu ENGINE (build/asm-llm-qwen35 on Linux) checks them again. macOS on
Apple silicon, python3 with numpy: make test-metal-wide."""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "trace"))
import test_act_bounds  # noqa: E402

SUMS = {"qwen35": ("255b0aea11619371bff6006ed3aa021f",
                   {7: "f925dcbfbb7e041cf36053ad5630390d", 40: "4d76125b302611b2bbf087f0dadd199e"}),
        "qwen35moe": ("19be5e8a1ec334f11fa7e8535447e7ba",
                      {7: "45802afd4090fc9aa99e7c201a10946f", 40: "86492186caf5e44a8852754785d86978"})}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", default=os.path.join(ROOT, "build", "metal", "tie-metal"))
    ap.add_argument("--cpu", help="the CPU engine, in place of tie-metal")
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for name in test_act_bounds.files(d):
            model, out = os.path.join(d, name + ".gguf"), os.path.join(d, "logits")
            want_file, want = SUMS[name]
            if md5(model) != want_file:
                print("FAIL %s: this numpy writes another file than the sums are for" % name)
                ok = False
                continue
            for n, w in want.items():
                ids = ",".join(str((i * 7919 + 1013) % 150000 + 300) for i in range(n))
                cmd = [a.cpu, "-m", model, "--tokens", ids] if a.cpu else [a.metal, "-m", model, "-c", "512", "--ids", ids]
                if os.path.exists(out):
                    os.remove(out)
                r = subprocess.run(cmd + ["--exact", "-n", "1", "--dump-logits", out], capture_output=True, text=True)
                good = md5(out) == w
                ok &= good
                print("%s %s, %d ids: exact logits %s%s" % ("PASS" if good else "FAIL", name, n, md5(out)[:8],
                      "" if good else ", not %s %s" % (w[:8], r.stderr.strip()[-160:])))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
