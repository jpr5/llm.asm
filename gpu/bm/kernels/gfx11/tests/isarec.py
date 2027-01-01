"""The gfx11 kernels' instruction records (isa.inc, -DISA_LIST): assemble a
kernel source with NASM, read back its code bytes and its records, and
render each record as LLVM assembly (isa_check.py) or as an operand list
(emu.py).

A record: u32 code offset, the mnemonic (NUL-terminated), items until a 0
byte. Item kinds (isa.inc "records"): 1 VGPR, 2 scalar, 3 source, 4
integer, 5 text, 6 offset:, 7 branch target, 8 neg_lo mask, 9 DPP control,
10 offset0:, 11 offset1:. Every item but 5 carries u8 width, u8 modifiers
(bit 0 neg, bit 1 abs), u64 value.
"""
import glob
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GFX11 = os.path.dirname(HERE)
NASM = os.environ.get("NASM", "nasm")

SCALAR_NAMES = {106: "vcc_lo", 107: "vcc_hi", 124: "null", 125: "m0", 126: "exec_lo",
                127: "exec_hi", 253: "scc"}
FLOATS = {240: "0.5", 241: "-0.5", 242: "1.0", 243: "-1.0", 244: "2.0", 245: "-2.0",
          246: "4.0", 247: "-4.0", 248: "0.15915494"}
SEPARATE = {5, 6, 8, 9, 10, 11}


class Item:
    __slots__ = ("kind", "width", "mods", "value", "text")

    def __init__(self, kind, width=0, mods=0, value=0, text=None):
        self.kind, self.width, self.mods, self.value, self.text = kind, width, mods, value, text

    def __repr__(self):
        return "Item(%d,%d,%d,%#x,%r)" % (self.kind, self.width, self.mods, self.value, self.text)


class Insn:
    __slots__ = ("pc", "name", "items", "size")

    def __init__(self, pc, name, items):
        self.pc, self.name, self.items, self.size = pc, name, items, 0

    def __repr__(self):
        return "%04x %s" % (self.pc, render(self))


def written(pack):
    """the pack's files that its tools write (.gitignore)"""
    for t in sorted(glob.glob(os.path.join(pack, "tools", "*.py"))):
        subprocess.run([sys.executable, t], check=True, stdout=subprocess.DEVNULL)


written(GFX11)


def assemble(src, defines=(), incdirs=()):
    """NASM src (a file that %includes isa.inc and kernels) -> (code, records,
    symbols): the .text bytes, the records, {label: offset} of the labels
    the source lists in .lst via KSYM"""
    with tempfile.TemporaryDirectory() as tmp:
        wrap = os.path.join(tmp, "w.asm")
        out = os.path.join(tmp, "w.bin")
        with open(wrap, "w") as f:
            f.write("bits 64\nsection .text\n__text_start:\n%%include \"isa.inc\"\n%%include \"kmath.inc\"\n"
                    "%%include \"%s\"\n__text_end:\n"
                    "section .lst follows=.text align=16\n"
                    "    dq __text_end - __text_start, 0x5453494C31314647\n" % os.path.abspath(src))
        cmd = [NASM, "-f", "bin", "-DISA_LIST", "-I" + GFX11 + "/", "-I" + os.path.dirname(os.path.abspath(src)) + "/"]
        for d in incdirs:
            cmd.append("-I" + d + "/")
        for d in defines:
            cmd.append("-D" + d)
        cmd += ["-o", out, wrap]
        subprocess.run(cmd, check=True)
        data = open(out, "rb").read()
    tlen, magic = struct.unpack_from("<QQ", data, len(data) - 16)
    assert magic == 0x5453494C31314647, "no record trailer"
    code = data[:tlen]
    lst_start = (tlen + 15) & ~15
    lst = data[lst_start:len(data) - 16]
    return code, parse(lst)


def parse(lst):
    recs, syms = [], {}
    i = 0
    n = len(lst)
    while i < n:
        if lst[i:i + 4] == b"\0\0\0\0" and i + 4 >= n:
            break
        pc = struct.unpack_from("<I", lst, i)[0]
        i += 4
        j = lst.index(b"\0", i)
        name = lst[i:j].decode()
        i = j + 1
        if name.startswith("@sym "):
            syms[name[5:]] = pc
            assert lst[i] == 0
            i += 1
            continue
        items = []
        while lst[i] != 0:
            kind = lst[i]
            if kind == 5:
                j = lst.index(b"\0", i + 1)
                items.append(Item(5, text=lst[i + 1:j].decode()))
                i = j + 1
            else:
                w, m = lst[i + 1], lst[i + 2]
                v = struct.unpack_from("<Q", lst, i + 3)[0]
                items.append(Item(kind, w, m, v))
                i += 11
        i += 1
        recs.append(Insn(pc, name, items))
    recs.sort(key=lambda r: r.pc)
    return recs, syms


def signed(v, bits=64):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def reg(prefix, n, w):
    return "%s%d" % (prefix, n) if w <= 1 else "%s[%d:%d]" % (prefix, n, n + w - 1)


def scalar(v, w):
    if v <= 105:
        return reg("s", v, w)
    if w == 2 and v in (106, 126):
        return "vcc" if v == 106 else "exec"
    return SCALAR_NAMES[v]


def source(v, w):
    if (v >> 32) & 1:
        return "0x%08x" % (v & 0xffffffff)
    v &= 0x1ff
    if v >= 256:
        return reg("v", v - 256, w)
    if v <= 127 or v == 253:
        return scalar(v, w)
    if 128 <= v <= 192:
        return str(v - 128)
    if 193 <= v <= 208:
        return str(192 - v)
    return FLOATS[v]


def withmods(s, m):
    if m & 2:
        s = "|%s|" % s
    if m & 1:
        s = "-" + s
    return s


def dpp(ctrl, flags):
    if ctrl < 0x100:
        s = "quad_perm:[%d,%d,%d,%d]" % (ctrl & 3, (ctrl >> 2) & 3, (ctrl >> 4) & 3, (ctrl >> 6) & 3)
    else:
        base = ctrl & 0x1f0
        n = ctrl & 0xf
        s = {0x100: "row_shl:%d", 0x110: "row_shr:%d", 0x120: "row_ror:%d", 0x150: "row_share:%d",
             0x160: "row_xmask:%d"}.get(base)
        if s:
            s = s % n
        elif ctrl == 0x140:
            s = "row_mirror"
        elif ctrl == 0x141:
            s = "row_half_mirror"
        else:
            raise ValueError("DPP control %#x" % ctrl)
    s += " row_mask:0xf bank_mask:0xf"
    if flags & 1:
        s += " bound_ctrl:1"
    if flags & 2:
        s += " fi:1"
    return s


def render_dual(r):
    """v_dual's record: text opX, its operands, text opY, its operands"""
    halves, cur = [], None
    for it in r.items:
        if it.kind == 5:
            cur = ["v_dual_" + it.text, []]
            halves.append(cur)
        elif it.kind == 1:
            cur[1].append(reg("v", it.value - 256, 1))
        else:
            cur[1].append(source(it.value, 1))
    return " :: ".join("%s %s" % (n, ", ".join(o)) for n, o in halves)


def render(r):
    if r.name == "v_dual":
        return render_dual(r)
    ops, mods = [], []
    for it in r.items:
        k = it.kind
        if k == 1:
            ops.append(withmods(reg("v", it.value - 256, it.width), it.mods))
        elif k == 2:
            ops.append(scalar(it.value, it.width))
        elif k == 3:
            ops.append(withmods(source(it.value, it.width), it.mods))
        elif k == 4:
            ops.append(str(signed(it.value)) if r.name in ("s_waitcnt", "s_nop", "s_sleep")
                       else "0x%x" % (it.value & 0xffffffff))
        elif k == 5:
            mods.append(it.text)
        elif k == 6:
            if it.value:
                mods.append("offset:%d" % signed(it.value))
        elif k == 7:
            ops.append(str((it.value - (r.pc + 4)) // 4))
        elif k == 8:
            if it.value:
                mods.append("neg_lo:[%d,%d,%d]" % (it.value & 1, (it.value >> 1) & 1, (it.value >> 2) & 1))
        elif k == 9:
            mods.append(dpp(it.value, it.mods))
        elif k == 10:
            if it.value:
                mods.append("offset0:%d" % it.value)
        elif k == 11:
            if it.value:
                mods.append("offset1:%d" % it.value)
    s = r.name
    if ops:
        s += " " + ", ".join(ops)
    if mods:
        s += " " + " ".join(mods)
    return s


def sizes(recs, code_len):
    """each record's size: the distance to the next record, capped by what
    LLVM says (isa_check fills Insn.size from llvm-mc)"""
    for a, b in zip(recs, recs[1:] + [None]):
        a.size = (b.pc if b else code_len) - a.pc
