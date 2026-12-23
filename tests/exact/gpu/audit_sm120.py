#!/usr/bin/env python3
"""audit_sm120.py OBJ -- the pack's own code image in a Blackwell build
(build/gpu/ops_sm120/ops_pack.o: exact_*.inc, moe_kernels.inc,
qwen4_kernels.inc, kq128.inc) under upstream's SM120 checks
(00-engine/kernels/sm86/dense: audit_sass.py --sm120, check_sm120.py):

  every instruction disassembles as SM120 (nvdisasm on PATH, CUDA 12.8 up)
  a decoupled reader's source registers (binary64's too) are not
    overwritten before a wait on its scoreboard
  fixed-latency results and predicates are not read early
  no wait on a scoreboard set the cycle before, no stall of 0 or above 11
    without yield, no scoreboard set again under a pending conversion

upstream's own packs are the packs of those two tools; this one adds the
binary64 forms and NASM's padding. Exit status 1 on any finding.
  --only RE / --skip RE: kernels by name; --text: the disassembly alone"""
import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "00-engine", "kernels", "sm86", "dense"))
import audit_sass as A  # noqa: E402
import check_sm120 as C  # noqa: E402

PAD = b"\x90" * 16
NOP = (0x7918).to_bytes(8, "little") + (0x000fc20000000000).to_bytes(8, "little")
WIDE = {"DMUL": (2, 2), "DADD": (2, 2), "DFMA": (2, 2, 2)}
A.LATE_READER = re.compile(A.LATE_READER.pattern.replace("(?:STG|", "(?:DMUL|DADD|DFMA|STG|", 1))
base_decode = A.decode


def decode(text):
    """audit_sass.decode with binary64's register pairs"""
    m = re.fullmatch(r"(?:@!?P[0-6T] )?((?:DMUL|DADD|DFMA|FRND|F2F)(?:\.\S*)?) +(.*)", text)
    if not m:
        return base_decode(text)
    op, ops, fam = m[1], A.split_operands(m[2]), m[1].split(".")[0]
    if not all(re.fullmatch(r"-?(?:R\d+|RZ)", o) for o in ops):
        raise ValueError("%s: unrecognised operand in %s" % (op, ops))
    if fam in WIDE:
        nd, ns = 2, WIDE[fam]
    elif op == "FRND.F64":
        nd, ns = 2, (2,)
    elif op in ("F2F.F32.F64", "F2F.F64.F32"):
        nd, ns = (1, (2,)) if op == "F2F.F32.F64" else (2, (1,))
    else:
        raise ValueError("%s: unsupported opcode" % op)
    if len(ops) != 1 + len(ns):
        raise ValueError("%s: %d operands" % (op, len(ops)))
    return op, A.registers(ops[0], nd), sum((A.registers(o, n) for o, n in zip(ops[1:], ns)), []), set()


A.decode = C.decode = decode


class Pack(C.Pack):
    def __init__(self, obj):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rodata.bin"
            A.output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
            raw = path.read_bytes()
            syms = A.output("nm", "-n", "--defined-only", obj)
            entries = [(int(a, 16), n) for a, n in re.findall(r"^([\da-fA-F]+) [Rr] (k_\w+)$", syms, re.M)]
            if not entries:
                raise ValueError("no kernels in %s" % obj)
            self.raw = b"".join(NOP if raw[i:i + 16] == PAD or i < entries[0][0] else raw[i:i + 16]
                                for i in range(0, len(raw), 16))   # (tables come before the first kernel)
            path.write_bytes(self.raw)
            text = A.output("nvdisasm", "-b", "SM120", path)
        self.ins = {pc: re.sub(r"\s+", " ", op) for pc, op in A.parse_disassembly(text).items()}
        missing = sorted(set(range(0, len(self.raw), 16)) - set(self.ins))
        if missing:
            raise ValueError("%d words do not disassemble: %s" % (len(missing), [hex(x) for x in missing[:8]]))
        ends = [a for a, _ in entries[1:]] + [len(self.raw)]
        self.kernels = {n: (a, b) for (a, n), b in zip(entries, ends) if b > a}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("obj")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="^$")
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args()
    p = Pack(a.obj)
    p.kernels = {n: r for n, r in p.kernels.items() if re.search(a.only, n) and not re.search(a.skip, n)}
    if a.text:
        for n, (s, e) in p.kernels.items():
            print(n + ":")
            for pc in range(s, e, 16):
                print("  %05x  %-60s %s" % (pc, p.ins[pc], p.control(pc)))
        return 0
    bad = 0
    slots = 0
    for n, (s, e) in p.kernels.items():
        out = []
        slots += (e - s) // 16
        for pc in range(s, e, 16):
            if "?" in p.ins[pc] or "INVALID" in p.ins[pc]:
                out.append("%#x %s: not an SM120 form" % (pc, p.ins[pc]))
            st, ny = p.control(pc)[:2]
            if ny and (st == 0 or st > 11):
                out.append("%#x %s: stall %d without yield" % (pc, p.ins[pc], st))
        for w, r, reg in A.check_late_reads(p.ins, p.raw, s, e):
            out.append("late read: R%d, read by %#x %s, overwritten at %#x %s" % (reg, w, p.ins[w], r, p.ins[r]))
        for w, r, b in A.check_early_waits(p.ins, p.raw, s, e):
            out.append("%#x %s waits on scoreboard %d set the cycle before" % (r, p.ins[r], b))
        for pc, b in A.check_scoreboards(p.ins, p.raw, s, e):
            out.append("%#x %s sets scoreboard %d again" % (pc, p.ins[pc], b))
        whole, p.kernels = p.kernels, {n: (s, e)}
        out += ["latency: " + x for x in C.check_latency(p)]
        p.kernels = whole
        for x in out:
            print("%s: %s" % (n, x))
        bad += len(out)
        print("%s %-26s %4d instructions, %d findings" % ("FAIL" if out else "PASS", n, (e - s) // 16, len(out)))
    print("audit_sm120: %d kernels, %d instructions, %d findings" % (len(p.kernels), slots, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
