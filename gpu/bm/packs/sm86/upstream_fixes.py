#!/usr/bin/env python3
"""upstream_fixes.py SRC: fixes to upstream's kernels that the op runtime runs,
applied by scripts/gpu/ops.sh to its staging copy (build/gpu/ops-src) of
00-engine; the repository's 00-engine stays upstream's. Each fix names the
text it replaces and fails the build when that text is not there exactly as
many times as it expects (upstream moved on: look again).

Scoreboards: a variable-latency instruction sets its write scoreboard a cycle
after it issues, so an instruction that waits on that scoreboard must not
issue in the very next cycle (the setter's stall count at least 2), or the
wait can pass before the scoreboard is set and the reader takes the register
before the result is there."""
import os
import sys

PREFILL = "00-engine/kernels/sm86/dense/kernels_prefill_sm86.asm"

FIXES = [
    # HMMA_QUANT_BLK (the Q8_0 epilogue of k_causal_gqa_hmma_batch[_f16],
    # Qwen3 prompt chunks of more than 32 tokens): the IMAX after the fourth
    # F2I waits on its scoreboard 4 one cycle after it; when the wait misses,
    # IMAX / I2IP read R7 (R11) before F2I wrote it, one int8 in eight of the
    # attention output comes out wrong, and the answer changes run to run.
    (PREFILL, "    S_F2I_S32_RN        R7,  R7,  CTRL_WR(4, 1)\n",
     "    S_F2I_S32_RN        R7,  R7,  CTRL_WR(4, 2)\n", 1),
    (PREFILL, "    S_F2I_S32_RN        R11, R11, CTRL_WR(4, 1)\n",
     "    S_F2I_S32_RN        R11, R11, CTRL_WR(4, 2)\n", 1),
    # the FP16 epilogue of k_causal_gqa_hmma_batch[_f16]_outf16: the second
    # tile's packs overwrite R40..R55 waiting on the last STG's read
    # scoreboard one cycle after that STG
    (PREFILL, "(R48+_j), CTRL_RD(5,1), PRED_P6\n", "(R48+_j), CTRL_RD(5,1+(_j==7)), PRED_P6\n", 1),
]


def main():
    src = sys.argv[1]
    for path, old, new, count in FIXES:
        p = os.path.join(src, path)
        with open(p) as f:
            text = f.read()
        n = text.count(old)
        if n != count:
            sys.exit("upstream_fixes: %s: %d of %r, expected %d" % (path, n, old, count))
        with open(p, "w") as f:
            f.write(text.replace(old, new))


if __name__ == "__main__":
    main()
