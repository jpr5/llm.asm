#!/usr/bin/env python3
"""xdis.py OBJ|BIN START END [MACROFILE...]: decoded instructions (macro name,
args, stall/yield/wr/rd/wait) of an ELF object's .rodata or a raw image."""
import sys

import elfimg
import sassdec
import xemu


def main():
    path, a, b = sys.argv[1], int(sys.argv[2], 0), int(sys.argv[3], 0)
    macros = sys.argv[4:] or xemu.MACRO_FILES
    if path.endswith(".o"):
        code, syms = elfimg.load(path)
    else:
        code, syms = open(path, "rb").read(), {}
    t = sassdec.MacroTable(macros)
    rsyms = {}
    for n, o in syms.items():
        rsyms.setdefault(o, []).append(n)
    for ins in t.decode_image(code[a:b], a):
        for n in rsyms.get(ins.pc, []):
            print("%s:" % n)
        st, y, wr, rd, wt = sassdec.ctrl_fields(ins.ctrl)
        pr = "" if ins.pred == 7 else ("@!P%d " % (ins.pred & 7) if ins.pred & 8 else "@P%d " % ins.pred)
        args = ins.args[1:] if ins.args else []
        print("  %05x %s%-22s %-40s st=%d wr=%s rd=%s wait=%s" % (ins.pc, pr, ins.name, args[:6], st,
              wr if wr != 7 else "-", rd if rd != 7 else "-", bin(wt) if wt else "-"))


if __name__ == "__main__":
    main()
