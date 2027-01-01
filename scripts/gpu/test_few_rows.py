#!/usr/bin/env python3
"""test_few_rows.py TIEOPS MODEL: fast mode, one request with 1, 3 and 5 guesses in every pass (TIE_GUESS, gpu/bm/runtime/ops/slots_guess.inc): no matrix of
such a pass takes a prompt's tile of 128 tokens, which needs as long for two as for 128, nor is one read once a token where a kernel for a few is there.

No GPU, and nothing is computed: TIEOPS is tieops on the tracing driver with TRACE_DATA=1 (scripts/gpu/trace/link.sh, link120.sh: with CODE, the tieops that has
the kernels in the emulator's form), and the launches' names say it (scripts/gpu/xemu/replay.py --names).  The same answers come out either way, so no test of answers sees such a mistake.
MODEL: a dense Qwen3.5 file whose matrices are the file's own blocks (tests/exact/gpu/gen_fam_gguf.py synth-q35-27b.gguf)."""
import collections
import os
import re
import subprocess
import sys
import tempfile

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TILE = re.compile(r"_(imma|glu|hmma)_(\d+x)?128$|_kq_fixup_")


def main():
    tie, model = map(os.path.abspath, sys.argv[1:3])
    bad = 0
    for guesses in (1, 3, 5):
        with tempfile.TemporaryDirectory() as d:
            with open(d + "/ids", "w") as f:
                f.write(",".join(str(300 + i) for i in range(4 + 2 * (guesses + 1))))
            r = subprocess.run([tie, model, "slots", "0", "4", "ids"], cwd=d, capture_output=True, text=True,
                               env=dict(os.environ, TIE_FAST="t", TIE_FAMILY="1", TIE_GUESS=str(guesses), TIE_MAX_SEQ="256", TIE_PIECE="0"))
            if r.returncode or not os.path.exists(d + "/trace.bin"):
                sys.exit("test_few_rows: %d guesses: tieops: %s" % (guesses, r.stderr[-600:]))
            # (the prompt's choice is the first, then a pass has one for each row: the launches up to the last of the first pass)
            out = subprocess.run([sys.executable, TOP + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--names", "--stop-at-argmax", str(guesses + 2)] +
                                 (["--code", os.environ["CODE"]] if "CODE" in os.environ else []),
                                 capture_output=True, text=True)
            names = [x.split()[0] for x in out.stdout.split("\n") if re.match(r"(q35_)?k_\w+ \d+ \d+ \d+", x)]
        if out.returncode:
            sys.exit("test_few_rows: %d guesses: %s" % (guesses, (out.stdout + out.stderr)[-600:]))
        first = names.index("k_x_argmax_p1") if "k_x_argmax_p1" in names else len(names)
        seen = collections.Counter(names[first + 1:])
        tiles = {n: c for n, c in seen.items() if TILE.search(n)}
        few = {n: c for n, c in seen.items() if re.match(r"k_f[248]_|k_x_g[248f]", n)}
        ok = few and not tiles
        bad += not ok
        print("%s  %d rows: %s%s" % ("ok  " if ok else "FAIL", guesses + 1, ", ".join("%s %d" % x for x in sorted(few.items())) or "no kernel for a few rows",
                                     "; tiles of 128: " + ", ".join("%s %d" % x for x in sorted(tiles.items())) if tiles else ""), flush=True)
    print("test_few_rows: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
