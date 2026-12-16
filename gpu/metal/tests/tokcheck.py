#!/usr/bin/env python3
"""Prompt token ids of tie-metal (--tokenize: the CPU engine's tokenizer,
assembled for Mach-O) against TIE's CPU engine (linux/arm64 container,
--print-tokens) for compare.py's prompts and some harder text.

    tokcheck.py --metal build/metal/tie-metal --cpu DIR/asm-llm -m MODEL.gguf
"""
import argparse, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare

EXTRA = ["Héllo wörld — naïve café; 12345678 apples, 3.14159!", "日本語のテキストと中文混合 🙂🚀 emoji",
         "def f(x):\n    return x**2  # tabs\tand  double  spaces\n\n\n", "   leading spaces and trailing   ",
         "URL: https://example.com/a?b=c&d=e, email a.b@c.de, 'quotes' \"dq\" don't we'll I'M",
         "Ünïcödé Σίσυφος Ελληνικά, русский текст, עברית, العربية"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("-m", "--model", required=True)
    a = ap.parse_args()
    prompts = compare.PROMPTS + [compare.LONG * 4, compare.LONG * 15] + EXTRA
    ok = 0
    for p in prompts:
        cpu, _ = compare.cpu_run(a.cpu, a.model, p, 1, 4096)
        r = subprocess.run([a.metal, "-m", a.model, "--tokenize", p], capture_output=True, text=True)
        tm = [int(x) for x in r.stdout.strip().split(",") if x]
        ok += tm == cpu
        print("%5d ids | %s | %r" % (len(cpu), "same" if tm == cpu else "DIFFER", p[:40]))
    print("same ids for %d of %d prompts" % (ok, len(prompts)))
    sys.exit(0 if ok == len(prompts) else 1)


if __name__ == "__main__":
    main()
