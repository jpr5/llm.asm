#!/usr/bin/env python3
"""Check the gfx11 kernels' machine code against llvm-mc, byte for byte.

Each source (a kernel .inc, or tests/isa_selftest.inc, which uses every
instruction macro) is assembled by NASM with -DISA_LIST; every
instruction's record is rendered as LLVM assembly, llvm-mc assembles the
whole list for each target (gfx1100: RX 7900; gfx1101: the Radeon PRO
V710), and each instruction's bytes must equal NASM's at the record's
offset. llvm-mc is the checker only: the build never runs it.

Unused fields are exempt, as in upstream's verify_isa.sh: src2 (bits 18-26 of
the second dword) of a VOP3 instruction with fewer than three sources,
which the hardware ignores and LLVM releases fill differently (LLVM 23:
inline 0, what isa.inc writes; LLVM 18: 0). So is src1 (bits 9-17) of a
VOP1 instruction in the VOP3 encoding (opcodes 0x180-0x1ff), for the same
reason (LLVM 18, Ubuntu 24.04's: 0 in both).

usage: isa_check.py [--mcpu gfx1100,gfx1101] [--llvm-mc PATH] FILE...
       (no FILE: the self-test and every kernels/gfx11/k_*.inc)
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isarec  # noqa: E402

ENC = re.compile(r"encoding:\s*\[([^\]]*)\]")


def find_llvm_mc(given):
    for c in [given, os.environ.get("LLVM_MC"), "llvm-mc", "/opt/homebrew/opt/llvm/bin/llvm-mc",
              "/usr/local/opt/llvm/bin/llvm-mc"] + sorted(glob.glob("/usr/bin/llvm-mc-*"), reverse=True):
        if c and (os.path.isfile(c) or shutil.which(c)):
            return shutil.which(c) or c
    sys.exit("isa_check: llvm-mc not found (LLVM_MC=...)")


def llvm_encode(mc, mcpu, lines):
    src = "\n".join(lines) + "\n"
    p = subprocess.run([mc, "-triple", "amdgcn-amd-amdhsa", "-mcpu=" + mcpu,
                        "-mattr=+wavefrontsize32,-real-true16", "-show-encoding"],
                       input=src, capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr
    out = []
    for ln in p.stdout.splitlines():
        m = ENC.search(ln)
        if m:
            out.append(bytes(int(b, 16) for b in m.group(1).split(",")))
    return out, p.stderr


def vop3_unused_exempt(name, got, ref):
    if len(got) != len(ref) or len(got) < 8:
        return False
    w0 = int.from_bytes(got[0:4], "little")
    if (w0 >> 26) != 0x35:                      # VOP3 / VOP3B / VOP3 DPP
        return False
    mask = 0x1ff << 18                          # src2
    if 0x180 <= ((w0 >> 16) & 0x3ff) <= 0x1ff:   # a VOP1 opcode: src1 unused too
        mask |= 0x1ff << 9
    a = bytearray(got)
    b = bytearray(ref)
    for x in (a, b):
        w = int.from_bytes(x[4:8], "little") & ~mask
        x[4:8] = w.to_bytes(4, "little")
    return a == b


def check(path, mc, mcpus, verbose, isa=isarec):
    """-> how many instructions of the file aren't what llvm-mc makes of their text (isa: the chip's assemble and render)"""
    code, (recs, syms) = isa.assemble(path)
    lines = [isa.render(r) for r in recs]
    if not recs:
        print("[FAIL] %s: no instruction in it" % path)
        return 1
    fails = 0
    for mcpu in mcpus:
        encs, err = llvm_encode(mc, mcpu, lines)
        if encs is None or len(encs) != len(lines):
            # find the offending lines one by one
            before = fails
            for r, ln in zip(recs, lines):
                e, err1 = llvm_encode(mc, mcpu, [ln])
                if e is None or len(e) != 1:
                    print("[FAIL] %s %s: llvm-mc rejects '%s': %s" % (path, mcpu, ln, err1.strip().splitlines()[0] if err1.strip() else "?"))
                    fails += 1
            if fails == before:
                print("[FAIL] %s %s: %s encodings for %d instructions" % (path, mcpu, "no" if encs is None else len(encs), len(lines)))
                fails += 1
            continue
        exempt = 0
        starts = {r.pc for r in recs}
        ends = dict(zip([r.pc for r in recs], sorted(starts | set(syms.values()))[1:]))
        for r, ln, ref in zip(recs, lines, encs):
            got = code[r.pc:r.pc + len(ref)]
            end = ends.get(r.pc, len(code))
            if 0 < end - r.pc < len(ref) or any(code[r.pc + len(ref):end]) and end in starts:       # (behind a kernel's last one: a descriptor's or a table's bytes)
                print("[FAIL] %s %s @%04x: %s\n   %d bytes, and llvm's has %d" % (os.path.basename(path), mcpu, r.pc, ln, end - r.pc, len(ref)))
                fails += 1
                continue
            if got == ref:
                continue
            if vop3_unused_exempt(r.name, got, ref):
                exempt += 1
                continue
            print("[FAIL] %s %s @%04x: %s\n   nasm %s\n   llvm %s" % (os.path.basename(path), mcpu, r.pc, ln, got.hex(), ref.hex()))
            fails += 1
        nbytes = sum(len(e) for e in encs)
        if not fails:
            print("[PASS] %s: %d instructions, %d bytes == llvm-mc -mcpu=%s%s" % (
                os.path.relpath(path), len(recs), nbytes, mcpu,
                " (%d VOP3 unused source fields exempt)" % exempt if exempt else ""))
        if verbose:
            for r, ln in zip(recs, lines):
                print("  %04x  %s" % (r.pc, ln))
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--mcpu", default="gfx1100,gfx1101")
    ap.add_argument("--llvm-mc")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    mc = find_llvm_mc(a.llvm_mc)
    files = a.files or ([os.path.join(isarec.HERE, "isa_selftest.inc")]
                        + sorted(glob.glob(os.path.join(isarec.GFX11, "k_*.inc"))))
    fails = 0
    for f in files:
        fails += check(f, mc, a.mcpu.split(","), a.v)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
