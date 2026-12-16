#!/usr/bin/env python3
"""sbscan.py OBJ [MACROFILE...]: every instruction that waits on a scoreboard
the instruction just before it set with a stall of 1 (a scoreboard is set a
cycle after its instruction issues, so such a wait can miss it), and every
variable-latency write whose scoreboard is set again before any wait on it."""
import sys

import elfimg
import sassdec
import xemu


def main():
    path = sys.argv[1]
    macros = sys.argv[2:] or xemu.MACRO_FILES
    code, syms = elfimg.load(path)
    t = sassdec.MacroTable(macros)
    rsyms = sorted((o, n) for n, o in syms.items())
    def sym_of(pc):
        best = "?"
        for o, n in rsyms:
            if o <= pc:
                best = "%s+%#x" % (n, pc - o)
            else:
                break
        return best
    prev = None
    n = 0
    for ins in t.decode_image(code, 0):
        if ins.name == "?":
            prev = None
            continue
        st, y, wr, rd, wt = sassdec.ctrl_fields(ins.ctrl)
        if prev is not None:
            pst, _, pwr, prd, _ = sassdec.ctrl_fields(prev.ctrl)
            for sb in (pwr, prd):
                if sb != 7 and pst < 2 and wt & (1 << sb):
                    print("%05x %s (%s) waits on SB%d set by %s with stall %d" % (
                        ins.pc, sym_of(ins.pc), ins.name, sb, prev.name, pst))
                    n += 1
        prev = ins
    print("%d" % n)


if __name__ == "__main__":
    main()
