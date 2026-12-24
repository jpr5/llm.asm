#!/usr/bin/env python3
"""flash_tiles.py DIR OUT -- upstream's k_flash256_half_4w (DIR/kernels_sm120_prefill.asm, DIR: kernels/sm86/qwen35-moe of a
staging tree, after kv_group.py) as an include file for the sm86 pack (gpu/bm/kernels/sm86/kq128_code.inc).  Upstream builds
this prompt attention for Blackwell alone, but writes it in instructions that Ampere and Ada have too: four warps of a CTA
share each tile of keys and values through shared memory, and load the next one while they compute.  A few of its stalls
get the cycle that SM86's code has everywhere else: six from an integer result to its reader, two from an instruction that
sets a scoreboard to one that waits for it."""
import re
import sys

STALLS = (("S_IMAD_I 201, R2, 64, RZ, CTRL_ALU(2)", "S_IMAD_I 201, R2, 64, RZ, CTRL_ALU(3)"),
          ("S_SHL_I R34, R0, 4, CTRL_ALU(4)", "S_SHL_I R34, R0, 4, CTRL_ALU(5)"),
          ("S_IMAD_R R32, 192, R7, R33, CTRL_ALU(5)", "S_IMAD_R R32, 192, R7, R33, CTRL_ALU(6)"),
          ("S_IMAD_I R32, R32, 2, R34, CTRL_ALU(5)", "S_IMAD_I R32, R32, 2, R34, CTRL_ALU(6)"),
          ("S_SHF_R_U32_I R34, R0, 3, CTRL_ALU(4)", "S_SHF_R_U32_I R34, R0, 3, CTRL_ALU(5)"),
          ("S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)", "S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 2)"),
          ("S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)", "S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 2)"))


def main():
    src, out = sys.argv[1:3]
    with open(src + "/kernels_sm120_prefill.asm", encoding="utf-8") as f:
        text = f.read()
    m = re.findall(r"^KERNEL k_flash256_half_4w\n(.*?)^    FINISH\n", text, re.S | re.M)
    if len(m) != 1 or "gqa" in m[0] or ".kh4:" in m[0] or "%ifdef SASS" in m[0]:
        sys.exit("flash_tiles.py: upstream's kernel has changed, or kv_group.py did not run")
    body = m[0]
    for a, b in STALLS:
        if body.count(a) != 1:
            sys.exit("flash_tiles.py: upstream's kernel has changed: " + a)
        body = body.replace(a, b)
    with open(out, "w", encoding="utf-8") as f:
        f.write("; k_flash256_half_4w, from upstream's kernels_sm120_prefill.asm (scripts/gpu/flash_tiles.py)\n"
                + "".join("%%ifndef %s\n%%define %s %s\n%%endif\n" % (n, n, v) for n, v in (("F32_ONE", "0x3f800000"), ("F32_NEG_LOG2E", "0xbfb8aa3b"), ("F32_LOG2E", "0x3fb8aa3b")))
                + "global k_flash256_half_4w\nalign 256\nk_flash256_half_4w:\n" + body + "    S_EXIT PRED_PT, CTRL_ALU(5)\n    S_END_KERNEL\n")


main()
