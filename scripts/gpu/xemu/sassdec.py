"""sassdec.py -- decode sm86 SASS words back to the NASM macros that wrote them.

The kernels are written with upstream's macro assembler (00-engine/kernels/sm86/
dense/sass_sm86.inc and q4k/sass_q4k_ext.inc) and the pack's own macro files.
This module reads those macro definitions (the SM86 branch of each), derives
for every one-instruction macro its fixed bits and how each argument lands in
the 128-bit word, and decodes assembled bytes into (macro, args) records. The
emulator (xemu.py) then runs each record by the macro's meaning, so what it
checks is the bytes that go to the GPU, read back through the macros'
documented encodings.

    tab = MacroTable([path, ...])
    for ins in tab.decode_image(code_bytes): ...   # ins.name, ins.args, ins.ctrl, ins.pred
"""
import re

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
        for raw in open(path):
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


def runs(mp):
    """[(argument bit, word bit, mask)] of a bit map's runs of neighbouring bits"""
    out = []
    for i, j in mp:
        if out and i - out[-1][0] == j - out[-1][1] == out[-1][2]:
            out[-1][2] += 1
        else:
            out.append([i, j, 1])
    return [(i, j, (1 << n) - 1) for i, j, n in out]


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
        self.runs = {}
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
            self.runs[k] = runs(mp)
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
        for k, rs in self.runs.items():
            v = 0
            for i, j, m in rs:
                v |= (w >> j & m) << i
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

    def __init__(self, paths, defined=()):
        macs = read_macros(paths, defined)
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
        self.by_op = {}             # a word's low 12 bits (the opcode) -> the templates that fit them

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
        op = lo & 0xfff
        fit = self.by_op.get(op)
        if fit is None:
            fit = self.by_op[op] = [t for t in self.templates if not (op ^ t.fixed) & t.fixed_mask & 0xfff]
        cands = [t for t in fit if t.matches(w)]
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
