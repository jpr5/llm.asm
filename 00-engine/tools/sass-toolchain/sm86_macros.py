"""sm86_macros.py - decode SM86 SASS words back to the NASM macros that wrote them.

The SM86 kernels are written with the macros in kernels/sm86/dense/
sass_sm86.inc, q4k/sass_q4k_ext.inc and the kernel files' own. This module
reads those macro definitions (the SM86 branch of each), derives for every
one-instruction macro its fixed bits and how each argument lands in the
128-bit word, and decodes assembled bytes into (macro, args) records.
sm86_emu.py runs each record by the macro's meaning.

    tab = MacroTable([path, ...])
    for ins in tab.decode_image(code_bytes): ...   # ins.name, ins.args, ins.ctrl, ins.pred

    python3 sm86_macros.py OBJ START END [MACROFILE...]   # list decoded instructions
"""
import re
import struct
import sys

M64 = (1 << 64) - 1
CTRL_MASK = ((1 << 23) - 1) << 41


class Macro:
    def __init__(self, name, nmin, nmax, defaults, body):
        self.name, self.nmin, self.nmax, self.defaults, self.body = name, nmin, nmax, defaults, body


def _strip(line):
    i = line.find(";")
    return (line if i < 0 else line[:i]).rstrip()


def read_macros(paths, defined=()):
    """{name: Macro} from NASM files: %macro bodies in the branches active with
    the given %define'd names (SASS_SM120 etc. undefined)."""
    out = {}
    for path in paths:
        stack = []
        cur = None
        with open(path) as fh:
            text = fh.read().splitlines()
        for raw in text:
            line = _strip(raw).strip()
            if not line:
                continue
            m = re.match(r"%(ifdef|ifndef|ifmacro|ifnmacro)\s+(\w+)", line)
            if m:
                if m[1] in ("ifdef", "ifndef"):
                    stack.append((m[2] in defined) == (m[1] == "ifdef"))
                else:                   # %ifnmacro guards: the definition applies
                    stack.append(m[1] == "ifnmacro")
                continue
            if line.startswith("%if ") or line.startswith("%if("):
                stack.append(False)
                continue
            if line.startswith("%elif"):
                stack[-1] = False
                continue
            if line.startswith("%else"):
                stack[-1] = not stack[-1]
                continue
            if line.startswith("%endif"):
                stack.pop()
                continue
            active = all(stack)
            m = re.match(r"%macro\s+(\w+)\s+(\d+)(?:-(\d+))?\s*(.*)", line)
            if m:
                if active:
                    nmin = int(m[2])
                    nmax = int(m[3]) if m[3] else nmin
                    defs = [d.strip() for d in m[4].split(",")] if m[4].strip() else []
                    cur = Macro(m[1], nmin, nmax, defs, [])
                else:
                    cur = None
                continue
            if line.startswith("%endmacro"):
                if cur is not None:
                    out[cur.name] = cur
                cur = None
                continue
            if cur is not None and active:
                cur.body.append(line)
    return out


DEFINES = {"S_URZ": 0x3f, "BAR_SYNC_DEFER": 0}


def _cbuf0_enc(off):
    return ((off >> 2) & 0x3fff) << 40


def _pyexpr(e):
    e = re.sub(r"%(\d+)", r"A[\1]", e)
    e = e.replace("$", "PC")
    e = re.sub(r"\bCBUF0_ENC\b", "_cbuf0_enc", e)
    return e


class Template:
    """One instruction macro: base words and per-argument bit maps."""

    def __init__(self, mac):
        self.mac = mac
        self.name = mac.name
        dqs = [l for l in mac.body if l.startswith("dq")]
        if len(dqs) != 2 or len(mac.body) != 2:
            raise ValueError("not a one-instruction macro")
        self.exprs = [compile(_pyexpr(l[2:].strip()), mac.name, "eval") for l in dqs]
        self.nargs = mac.nmax
        self.argmaps = {}
        self.ctrl_arg = None
        self.pred_arg = None
        base = self.words([0] * (self.nargs + 1))
        used = 0
        for k in range(1, self.nargs + 1):
            mp = []
            for i in range(64):
                A = [0] * (self.nargs + 1)
                A[k] = 1 << i
                w = self.words(A) ^ base
                if w == 0:
                    continue
                if w & (w - 1):
                    raise ValueError("%s: arg %d bit %d not linear" % (self.name, k, i))
                mp.append((i, w.bit_length() - 1))
            if len(mp) == 64 and all(j == 64 + i for i, j in mp):
                self.ctrl_arg = k
                mp = [(i, j) for i, j in mp if i >= 41]
            if len(mp) == 4 and all(j == 12 + i for i, j in mp):
                self.pred_arg = k
            self.argmaps[k] = mp
            for _, j in mp:
                used |= 1 << j
        self.fixed_mask = ((1 << 128) - 1) ^ used
        self.fixed = base & self.fixed_mask
        self.nfixed = bin(self.fixed_mask).count("1")

    def words(self, A):
        env = {"A": A, "PC": 0, "_cbuf0_enc": _cbuf0_enc}
        env.update(DEFINES)
        lo = eval(self.exprs[0], env) & M64
        hi = eval(self.exprs[1], env) & M64
        return lo | (hi << 64)

    def matches(self, w):
        return (w & self.fixed_mask) == self.fixed

    def extract(self, w):
        args = [None] * (self.nargs + 1)
        for k, mp in self.argmaps.items():
            v = 0
            for i, j in mp:
                v |= ((w >> j) & 1) << i
            args[k] = v
        return args


class Insn:
    __slots__ = ("pc", "name", "args", "ctrl", "pred", "word", "target", "alts")

    def __repr__(self):
        return "%04x %s %s" % (self.pc, self.name, self.args)


def ctrl_fields(c):
    """(stall, yield bit, wr, rd, wait mask) from a control value (bits 41..63)."""
    return ((c >> 41) & 15, (c >> 45) & 1, (c >> 46) & 7, (c >> 49) & 7, (c >> 52) & 63)


class MacroTable:
    SPECIAL = {"S_BRA", "S_END_KERNEL", "S_SHL_I"}

    def __init__(self, paths):
        macs = read_macros(paths)
        self.templates = []
        self.skipped = []
        for name, mac in macs.items():
            if name in self.SPECIAL:
                continue
            try:
                self.templates.append(Template(mac))
            except Exception as e:
                self.skipped.append((name, str(e)))
        self.templates.sort(key=lambda t: -t.nfixed)

    def decode(self, w, pc):
        lo, hi = w & M64, w >> 64
        ins = Insn()
        ins.pc, ins.word, ins.target, ins.alts = pc, w, None, ()
        if (lo & 0xfff) == 0x947 and (hi & 0x1FFFFFC0000) == 0x3800000:
            rel = (lo >> 32) | ((hi & 0x3ffff) << 32)
            if rel >> 49:
                rel -= 1 << 50
            ins.name = "S_BRA"
            ins.pred = (lo >> 12) & 15
            ins.ctrl = hi & CTRL_MASK
            ins.target = pc + 16 + rel
            ins.args = [None, ins.target, ins.pred, ins.ctrl]
            return ins
        cands = [t for t in self.templates if t.matches(w)]
        if not cands:
            ins.name, ins.args, ins.ctrl, ins.pred = "?", None, hi & CTRL_MASK, (lo >> 12) & 15
            return ins
        best = cands[0]
        ins.alts = tuple(t.name for t in cands[1:] if t.nfixed == best.nfixed)
        ins.name = best.name
        ins.args = best.extract(w)
        ins.ctrl = ins.args[best.ctrl_arg] if best.ctrl_arg else hi & CTRL_MASK
        ins.pred = ins.args[best.pred_arg] if best.pred_arg else 7
        return ins

    def decode_image(self, data, base=0):
        return [self.decode(int.from_bytes(data[o:o + 16], "little"), base + o)
                for o in range(0, len(data) - 15, 16)]


def load_object(path, section=".rodata"):
    """(bytes of a section, {symbol: offset in it}) from a NASM elf64 object."""
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:4] != b"\x7fELF" or b[4] != 2:
        raise ValueError("%s: not an ELF64 object" % path)
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3a)
    secs = []
    for i in range(shnum):
        name, typ, _, _, off, size, link, _, _, _ = struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize)
        secs.append(dict(name=name, type=typ, off=off, size=size, link=link))

    def string(tab, o):
        s = b[tab["off"] + o:]
        return s[:s.index(b"\0")].decode()
    for s in secs:
        s["sname"] = string(secs[shstrndx], s["name"])
    idx = next(i for i, s in enumerate(secs) if s["sname"] == section)
    data = b[secs[idx]["off"]:secs[idx]["off"] + secs[idx]["size"]]
    syms = {}
    for s in secs:
        if s["type"] != 2:              # SHT_SYMTAB
            continue
        for j in range(s["size"] // 24):
            st_name, _, _, st_shndx, st_value, _ = struct.unpack_from("<IBBHQQ", b, s["off"] + j * 24)
            if st_shndx == idx and st_name:
                syms[string(secs[s["link"]], st_name)] = st_value
    return data, syms


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: sm86_macros.py OBJ START END [MACROFILE...]")
    import sm86_emu
    path, a, b = sys.argv[1], int(sys.argv[2], 0), int(sys.argv[3], 0)
    code, syms = load_object(path)
    t = MacroTable(sys.argv[4:] or sm86_emu.MACRO_FILES)
    labels = {}
    for n, o in syms.items():
        labels.setdefault(o, []).append(n)
    for ins in t.decode_image(code[a:b], a):
        for n in labels.get(ins.pc, []):
            print("%s:" % n)
        st, _, wr, rd, wt = ctrl_fields(ins.ctrl)
        pr = "" if ins.pred == 7 else ("@!P%d " % (ins.pred & 7) if ins.pred & 8 else "@P%d " % ins.pred)
        args = ins.args[1:] if ins.args else []
        print("  %05x %s%-22s %-40s st=%d wr=%s rd=%s wait=%s" % (
            ins.pc, pr, ins.name, args[:6], st, wr if wr != 7 else "-", rd if rd != 7 else "-", bin(wt) if wt else "-"))


if __name__ == "__main__":
    main()
