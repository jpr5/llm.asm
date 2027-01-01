#!/usr/bin/env python3
"""test_xregs.py -- every exact row's register count (gpu/bm/kernels/sm86/exact_rows.inc,
heads_rows.inc, qwen35_rows.inc, gemma_rows.inc, gptoss_rows.inc, newx_rows.inc, gemvn_rows.inc, q5r_rows.inc, nemotron_rows.inc, mamba_rows.inc, nmoe_rows.inc, muse_rows.inc, ink_rows.inc and qwen4_rows.inc with their fast rows) and every launch an exact row adds (exact*_args.inc's QNEW) covers its kernel
with the two top registers free: the highest register a
kernel names is at most count - 3. An A10G and an L4 stopped warps with "Out
Of Range Register" (Xid 13) when k_x_mv_q4k (count 64) used R63 and
k_x_attn_t (count 128) used R127; R(count - 3) has run (k_x_mm_q4k at 176). k_x_moe_sum, launched with 40,
read its operand's address from R38:R39: exact mode's experts never finished on
either GPU."""
import glob
import os
import re
import sys

import xtest
import xemu

SRC = '%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n%include "exact_attn.inc"\n%include "exact_attnb.inc"\n%include "exact_attnd.inc"\n%include "exact_attnp.inc"\n%include "exact_cv.inc"\n%include "exact_tail.inc"\n' \
      '%include "exact_cv5.inc"\n%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_q35.inc"\n%include "exact_delta35.inc"\n%include "exact_attn35b.inc"\n%include "exact_q4.inc"\n' \
      '%include "exact_rope.inc"\n%include "exact_heads.inc"\n%include "heads_fast.inc"\n%include "heads_long.inc"\n%include "heads_long256.inc"\n%include "q4_attn.inc"\n%include "heads_wide.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_q5r.inc"\n%include "exact_gptoss.inc"\n%include "exact_gemms.inc"\n%include "exact_gemmw.inc"\n%include "exact_gemml.inc"\n%include "exact_gemmf.inc"\n%include "exact_gemmn.inc"\n%include "gemma_tile.inc"\n' \
      '%include "gemma_kernels.inc"\n%include "gemma_attn.inc"\n%include "gemma_attnb.inc"\n%include "gemma_fast.inc"\n%include "gemma_wide.inc"\n%include "gemma_long.inc"\n%include "gemma_moe.inc"\n%include "gemma_mix.inc"\n%include "gemma_route.inc"\n%include "muse_kernels.inc"\n%include "exact_attn35q.inc"\n%include "exact_attnc.inc"\n%include "exact_q4i.inc"\n%include "exact_dot4.inc"\n%include "exact_elem.inc"\n%include "gate120.inc"\n' \
      '%include "exact_mamba.inc"\n%include "exact_scanp.inc"\n%include "exact_nmoe.inc"\n%include "exact_ink.inc"\n%include "ink_fast.inc"\n%include "exact_gemvn.inc"\n'


def main():
    k = xtest.kernels(SRC)
    rows, carve, wide = {}, [], []
    d = os.path.join(xtest.ROOT, "gpu", "bm", "kernels", "sm86")
    for line in open(os.path.join(d, "exact_rows.inc")).readlines() + open(os.path.join(d, "exact_q35_rows.inc")).readlines() \
            + open(os.path.join(d, "exact_q4_rows.inc")).readlines() \
            + sum((open(os.path.join(d, x)).readlines() for x in ("qwen35_rows.inc", "heads_rows.inc", "gemma_rows.inc", "gptoss_rows.inc", "newx_rows.inc", "gemvn_rows.inc", "q5r_rows.inc", "new120_rows.inc", "nemotron_rows.inc", "mamba_rows.inc", "nmoe_rows.inc", "muse_rows.inc", "ink_rows.inc", "qwen4_rows.inc")), []):
        if re.match(r"\s*(%1|[XBEMT]?ROWF?)\s+OP_", line):
            f = [x.strip() for x in line.split(";")[0].split(None, 1)[1].split(",")]
            if f[10].startswith(("k_x_", "k_h_", "k_g_", "k_q4_attn_")):
                rows[f[10]] = min(rows.get(f[10], 1 << 16), int(f[11]))
                # a graph of one token gives a launch 32 KiB of shared memory unless its row names a carveout: more never starts
                if f[3] != "MANY" and int(f[12], 0) > 0x8000 and f[17] == "0":
                    carve.append(f[10])
                if (int(f[11]) + 7 & ~7) * int(f[13]) > 65536:              # an SM's registers: such a launch ends the channel
                    wide.append(f[10])
    for path in sorted(glob.glob(os.path.join(xtest.ROOT, "gpu", "bm", "kernels", "sm86", "*_args.inc"))):
        for line in open(path):
            m = re.match(r"(?:\.?\w+:)?\s*QNEW\s+(k_(?:[xhg]|gm)_\w+)\s*,\s*(\d+)\s*,\s*\w+\s*,\s*(\d+)?", line)
            if m:
                rows[m[1]] = min(rows.get(m[1], 1 << 16), int(m[2]))
                if (int(m[2]) + 7 & ~7) * int(m[3] or 0) > 65536:
                    wide.append(m[1])
    xgv = dict(re.findall(r"^%define (XGV_\w+)\s+(\w+)", open(os.path.join(d, "tie_rows.inc")).read(), re.M))
    for n in ("XGV_Q80", "XGV_MX"):     # the experts' GEMVs, by name in tie_rows.inc
        rows[xgv[n]] = min(rows.get(xgv[n], 1 << 16), int(xgv["XGV_REGS"]))
    rows["k_x_argmax_p2"] = 24          # a_argmax's second launch (ops_pack.asm)
    starts = sorted((o, n) for n, o in k.syms.items() if "." not in n)
    ok = not carve and not wide
    for name in carve:
        print("FAIL %-16s more than 32 KiB of shared memory without a carveout" % name)
    for name in wide:
        print("FAIL %-16s more registers than an SM has" % name)
    for name, count in sorted(rows.items()):
        a = k.syms[name]
        b = min([o for o, n in starts if o > a] + [max(k.code) + 16])
        top = -1
        for pc in range(a, b, 16):
            ins = k.code.get(pc)
            if ins is None or ins.name == "?":
                continue
            d, s, _, _ = xemu.Cta.regs_of(None, ins)
            for r in xemu.Cta.expand(d + s):
                top = max(top, r)
        good = top <= count - 3
        ok &= good
        print("%s %-16s count %3d, highest R%d" % ("PASS" if good else "FAIL", name, count, top))
    print("xregs:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
