#!/usr/bin/env python3
"""mioscan.py OBJ [N]: every SHFL or memory op (LDG, STG, LDS, STS, ...) that
reads a register a fixed-latency instruction wrote fewer than N issue cycles
before it (default 6), in straight-line order through the stall counts. A
V100 read the old value there where the ALUs' own dependents were on time:
k_x_mv_q4k's fold SHFL four cycles after the FADD it reads
(kernels/sm70/exact_ext.inc XG8_FOLD_STALL); xemu's audit allows it. An
instruction whose registers xemu doesn't know counts as such a one. With
XEMU_ARCH=sm70 for Volta code (scripts/gpu/check_sm70.sh)."""
import sys

import elfimg
import sassdec
import xemu


def main():
    code, syms = elfimg.load(sys.argv[1])
    need = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t = sassdec.MacroTable(xemu.MACRO_FILES)
    rsyms = sorted((o, n) for n, o in syms.items())

    def sym_of(pc):
        best = "?"
        for o, n in rsyms:
            if o <= pc:
                best = "%s+%#x" % (n, pc - o)
            else:
                break
        return best
    cta = xemu.Cta.__new__(xemu.Cta)
    hist = []                           # (issue cycle, name, registers written, variable latency)
    cyc = 0
    n = 0
    for ins in t.decode_image(code, 0):
        if ins.name == "?":
            hist = []
            continue
        try:
            d, s, _, _ = cta.regs_of(ins)
        except Exception as e:
            print("%05x %s (%s): its registers aren't known: %r" % (ins.pc, sym_of(ins.pc), ins.name, e))
            n += 1
            d, s = [], []
        if ins.name.startswith("S_SHFL") or ins.name.startswith(xemu.MEM_PREFIX):
            for r in cta.expand(s):
                for c, name, regs, var in reversed(hist):
                    if r in regs:
                        if not var and cyc - c < need:
                            print("%05x %s (%s) reads R%d %d cycles after %s" % (
                                ins.pc, sym_of(ins.pc), ins.name, r, cyc - c, name))
                            n += 1
                        break
        hist.append((cyc, ins.name, set(cta.expand(d)), ins.name.startswith(xemu.VAR_PREFIX)))
        hist = hist[-12:]
        cyc += max(sassdec.ctrl_fields(ins.ctrl)[0], 1)
    print("%d" % n)


if __name__ == "__main__":
    main()
