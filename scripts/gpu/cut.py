#!/usr/bin/env python3
"""cut.py -- the op runtime with what one model can reach, and nothing else (scripts/gpu/bm.sh with a MODEL).

  cut.py parts OPS                      after scripts/gpu/ops*.sh with OPS_PARTS=1: OPS/parts, its objects with a section
                                        for each function, kernel and row of the pack
  cut.py link OPS MODEL.gguf OUT        OUT/tops.elf, tops.blob, tieops (the Linux program), and cut.tsv: what stayed and
           [--with "OBJECT ..."]        what went, by symbol.  --with: these objects ahead of the others in tieops
           and OUT/front, which of the two front ends (gpu/bm/front.asm) reads the file: base or q35
                                        "all" for MODEL.gguf: every row and program, without what none of them reaches
  cut.py starts OPS OUT MODEL.gguf SMS ...  both runtimes take the model's header and record its graphs, in both modes, with
                                        host memory in the place of a card with so many SMs (the engine knows by them
                                        which card has run what): they have to say the same, so a kernel
                                        that is missing stops the build.  Exit status 3: the op runtime doesn't serve
                                        this file at all, and an image for it needs what every image had
  cut.py check OPS OUT FILE OBJECT ...  FILE, a finished boot file, has what stayed, and no kernel, graph program or
                                        function that went.  OBJECT: the engine's own, which have some of the same
                                        sources (the front end's tokenizer), q35.elf, the second model engine,
                                        and a container's runtimes for other cards (tops.elf), where the file
                                        has them: what is theirs may be there

MODEL.gguf may be row:NAME, a row of scripts/dist/models.tsv: the header of its pinned file as tests/real-headers.json.xz has
it (scripts/record_real_headers.py), for a build that has no model at hand (the containers').
--tests (link, starts): with the rows under test, which TIE_FAST=t and TIE_EXACT=t start in a container.
--any (starts): a card of this kind may refuse the file, as long as both runtimes say the same; exit status 4: it does.

Nobody says what a model needs: it follows from the file.
  The program   its general.architecture names it (gpu/bm/runtime/ops/families), and a program's "requires".
  The rows      a row of the kernel pack is for an operation, a weight type, a numerics family and a mode.  One whose
                operation the program doesn't have, or whose type is none that the file's matrices have or are made
                into, or that is of the other family, or a test's (no card has run it), is never chosen, whatever
                a request says: those four are compared before anything else (graph.asm, select).
  The rest      is the linker's work (--gc-sections): a kernel stays when a row that stays names it, or code that
                such a row calls; a function when something that stays calls it.
A kernel that is missing is then an undefined symbol, and the build stops: never a request.
The functions of prog.asm that only other models' files reach are in DORMANT below, each with its reason.
"""
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(os.path.dirname(HERE))
OPSDIR = os.path.join(TOP, "gpu", "bm", "runtime", "ops")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(OPSDIR, "tests"))
import nasm_split  # noqa: E402
import opdump  # noqa: E402

IMAGES = {"pack_code_start": "pack_code_end", "kq128_start": "kq128_end"}   # the pack's own kernels (ops_pack.asm)
TABLES = {"pack_table": ("tab", 5), "pack_layouts": ("lay", 2)}             # and its tables: lines of data for each row
OP_QUANT, OP_LAST_ROW, OP_COPY, OP_FINITE = 9, 8, 37, 48                                   # what the runtime itself asks for
NONE, ANY = 0xffffffff, 0xfffffffe                                          # ops.inc WT_*
TESTS = ANYWAY = False                                                      # --tests, --any


def die(s):
    sys.exit("cut.py: " + s)


def run(*a, **k):
    r = subprocess.run(a, **k)
    if r.returncode:
        die("this failed: " + " ".join(a[:12]))
    return r


# ---- ELF ----------------------------------------------------------------------------------------------------------
class Elf:
    def __init__(self, path):
        b = self.b = open(path, "rb").read()
        off, = struct.unpack_from("<Q", b, 40)
        size, n, names = struct.unpack_from("<3H", b, 58)
        self.secs = [list(struct.unpack_from("<IIQQQQIIQQ", b, off + i * size)) for i in range(n)]
        if n == 0:                      # (65,280 sections or more: the count is in the first one)
            n = struct.unpack_from("<Q", b, off + 32)[0]
            names = struct.unpack_from("<I", b, off + 40)[0]
            self.secs = [list(struct.unpack_from("<IIQQQQIIQQ", b, off + i * size)) for i in range(n)]
        str0 = self.secs[names if names != 0xffff else self.secs[0][6]][4]
        for s in self.secs:
            s.append(self.str(str0 + s[0]))
        self.syms = []                  # name, value, section, kind, global
        for s in self.secs:
            if s[1] == 2:
                strs = self.secs[s[6]][4]
                for i in range(s[5] // 24):
                    nm, info, _, sec, val, _ = struct.unpack_from("<IBBHQQ", b, s[4] + i * 24)
                    self.syms.append((self.str(strs + nm), val, sec, info & 15, info >> 4))

    def str(self, o):
        return self.b[o:self.b.index(b"\0", o)].decode()

    def index(self, name):
        return next((i for i, s in enumerate(self.secs) if s[10] == name), None)

    def bytes(self, i):
        s = self.secs[i]
        return b"" if s[1] == 8 else self.b[s[4]:s[4] + s[5]]

    def relocs(self, i):
        """(offset, symbol's index, type, addend) of a section"""
        for s in self.secs:
            if s[1] == 4 and s[7] == i:
                for o in range(s[4], s[4] + s[5], 24):
                    at, info, add = struct.unpack_from("<QQq", self.b, o)
                    yield at, info >> 32, info & 0xffffffff, add


def top_label(n):
    return n and "." not in n and "@" not in n


# ---- the parts ----------------------------------------------------------------------------------------------------
def kernels(tag, path, out, nasm, bounds=None):
    """an object's kernels, a section each, and its data"""
    e = Elf(path)
    ro = e.index(".rodata")
    code = e.bytes(ro)
    at = {}
    for n, v, s, kind, _ in e.syms:
        if s == ro and top_label(n) and kind != 3:
            at.setdefault(v, []).append(n)
    ranges = bounds(at) if bounds else [(0, len(code))]
    img = os.path.join(out, tag + ".bin")
    with open(img, "wb") as f:
        f.write(code)
    text = ["bits 64\n"]
    places = []
    blackwell = "ops_sm" in path + out and tag not in ("ma", "mam")     # (upstream's multi-arch kernels are SM86 code in every build)
    for lo, hi in ranges:
        # a kernel starts at 128 bytes; a name elsewhere is a place in the one before it
        starts = sorted(a for a in at if lo <= a < hi and a % 128 == 0 and any(re.search(r"(^|_)k_|^kh?_", n) for n in at[a]))
        if not starts or starts[0] != lo and code[lo:starts[0]].strip(b"\x90\0"):
            starts = [lo] + starts
        for a, z in zip(starts, starts[1:] + [hi]):
            inside = sorted(x for x in at if a <= x < z)
            name = next((n for n in at.get(a, []) if re.search(r"(^|_)k_", n)), (at.get(a) or ["%s_%x" % (tag, a)])[0])
            text.append("section .sass.%s progbits alloc noexec nowrite align=%d\n" % (name, 256 if a % 256 == 0 else 128))
            p = a
            for x in inside:
                if x > p:
                    text.append(' incbin "%s", %d, %d\n' % (img, p, x - p))
                    p = x
                text += ["global %s\n%s:\n" % (n, n) for n in at[x]]
            if z > p:
                text.append(' incbin "%s", %d, %d\n' % (img, p, z - p))
            if z == hi and not bounds:          # (the image's end: Blackwell's q_new refuses a kernel between two such names)
                text += ["global %s\n%s:\n" % (n, n) for n in at.get(z, [])]
            places.append((a, z, name))
            for pc in range(a, z - 15, 16):         # its branches stay in it: it can stand without its neighbours
                w = int.from_bytes(code[pc:pc + 16], "little")
                if w & 0xfff == 0x947:              # BRA, as load_barriers.py reads it
                    if blackwell:
                        rel, top = (w >> 16 & 255) << 2 | (w >> 34 & 0x3fffffff) << 10 | (w >> 64 & 0x3ffff) << 40, 58
                    else:
                        rel, top = w >> 32 & 0xffffffff | (w >> 64 & 0x3ffff) << 32, 50
                    to = pc + 16 + (rel - (1 << top) if rel >> top - 1 else rel)
                    if not a <= to < z:
                        die("%s: %s branches out of itself, to %#x" % (path, name, to))
    if not bounds and e.index(".data") is not None:
        d = e.index(".data")
        data = e.bytes(d)
        rel = {}
        for o, s, t, add in e.relocs(d):
            if t != 1:
                die("%s: a relocation of type %d in its data" % (path, t))
            n, v, sec, kind, _ = e.syms[s]
            v += add
            if sec != ro:
                die("%s: its data points out of its kernels" % path)
            k = next(((a, n) for a, z, n in places if a <= v < z), None)
            rel[o] = "%s + %d" % (k[1], v - k[0])
        names = sorted((v, n) for n, v, s, kind, _ in e.syms if s == d and top_label(n) and kind != 3)
        for i, (v, n) in enumerate(names):
            end = names[i + 1][0] if i + 1 < len(names) else len(data)
            text.append("section .data.%s progbits alloc noexec write align=8\nglobal %s\n%s:\n" % (n, n, n))
            p = v
            while p < end:
                if p in rel:
                    text.append(" dq %s\n" % rel[p])
                    p += 8
                else:
                    text.append(" db %d\n" % data[p])
                    p += 1
    src = os.path.join(out, tag + ".asm")
    with open(src, "w") as f:
        f.writelines(text)
    run(nasm, "-Werror", "-f", "elf64", "-o", os.path.join(out, tag + ".o"), src)
    os.unlink(src)
    os.unlink(img)


def pack(ops, out, nasm):
    """the pack: its kernels from the object that was built and patched, its code and rows from its source"""
    e = Elf(os.path.join(ops, "ops_pack.o"))
    val = {n: v for n, v, s, _, _ in e.syms if s == e.index(".rodata") and top_label(n)}

    def bounds(at):
        return [(val[a], val[z]) for a, z in IMAGES.items() if a in val]
    kernels("pack_kernels", os.path.join(ops, "ops_pack.o"), out, nasm, bounds)
    mine = {n for n, v in val.items() for a, z in bounds(None) if a <= v <= z}
    text, sec, end, table, count = [], ".text", None, None, 0
    label = re.compile(r"([A-Za-z_]\w*):\s*(.*)")
    with open(os.path.join(ops, "ops_pack.i"), encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            if line[0] == "[":
                m = nasm_split.SECTION.match(line)
                if m:
                    sec = m.group(1) or "absolute"
                    text.append(line)
                    continue
            if end and sec == ".rodata":            # a code image: pack_kernels.o has it
                if line.startswith(end + ":"):
                    end = None
                continue
            m = label.match(line) if line[0] not in " %[\t\n" else None
            if m and m.group(1) in IMAGES and sec == ".rodata":
                end = IMAGES[m.group(1)]
                continue
            if m and m.group(1) in TABLES:
                table = TABLES[m.group(1)] + (m.group(1),)
                count = 0
                text += ["[section .%s.00000 progbits alloc noexec write align=8]\n" % table[0], line]
                continue
            if table and m and m.group(1) == table[2] + "_end":
                text += ["[section .%s.99999 progbits alloc noexec write align=1]\n" % table[0], line, "[section .data]\n"]
                table = None
                continue
            if table and re.match(r"\s*d[dq]\s", line):
                if count % table[1] == 0:
                    text.append("[section .%s.%05d progbits alloc noexec write align=1]\n" % (table[0], count // table[1] + 1))
                count += 1
            if m and m.group(1) == "pack_images":
                text += [line, " dq cut_code_start, cut_code_end\n"]
                sec = "images"
                continue
            if sec == "images":
                if not (m and m.group(1) == "pack_images_end"):
                    continue
                sec = ".data"
            m = re.match(r"\s*\[(?:global|extern)\s+([^\]]*)\]", line)
            if m and set(re.split(r"[\s,]+", m.group(1).strip())) <= mine:
                continue
            text.append(line)
    if end or table or sec == "images":
        die("ops_pack.i ends inside one of the pack's images or tables")
    text, _ = nasm_split.split(text)
    used = set(re.findall(r"[A-Za-z_]\w*", "".join(x for x in text if x[0] != "%")))
    here = {m.group(1) for m in map(label.match, text) if m}
    text.insert(0, "".join("[extern %s]\n" % n for n in sorted((mine | {"cut_code_start", "cut_code_end"}) & used - here)))
    src = os.path.join(out, "pack_code.i")
    with open(src, "w", encoding="utf-8", errors="surrogateescape") as f:
        f.writelines(text)
    run(nasm, "-Werror", "-f", "elf64", "-o", os.path.join(out, "pack_code.o"), src)


def parts(ops):
    out = os.path.join(ops, "parts")
    nasm = "nasm"
    with open(os.path.join(out, "objects")) as f:       # TAG OBJECT: upstream's kernels, as ops*.sh built and patched them
        for line in f:
            tag, path = line.split()
            kernels(tag, path, out, nasm)
    pack(ops, out, nasm)


# ---- the model ----------------------------------------------------------------------------------------------------
class Gguf:
    """a GGUF's header: its numbers and strings, its lists' lengths, and its tensors' types"""
    SIZES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.lists = {}                         # the short ones: [their type, their numbers]
        self.raw = {}                           # each key's type, and its bytes in the file
        self.f = open(path, "rb")
        if self.f.read(4) != b"GGUF" or self.num("<I") not in (2, 3):
            die("%s is not a GGUF file of version 2 or 3" % path)
        nt, nk = self.num("<Q"), self.num("<Q")
        self.meta = {}
        for _ in range(nk):
            at = self.f.tell()
            self.key = k = self.text()
            t = self.num("<I")
            self.meta[k] = self.value(t)
            end = self.f.tell()
            self.f.seek(at)
            self.raw[k] = t, self.f.read(end - at)
        self.tensors = {}
        for _ in range(nt):
            n = self.text()
            dims = [self.num("<Q") for _ in range(self.num("<I"))]
            self.tensors[n] = (self.num("<I"), dims)
            self.num("<Q")

    def num(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def text(self):
        return self.f.read(self.num("<Q")).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.text()
        if t == 9:
            t, n = self.num("<I"), self.num("<Q")
            if t in self.SIZES and n <= 4096:
                self.lists[self.key] = [t, [self.num(self.SIZES[t]) for _ in range(n)]]
            elif t in self.SIZES:
                self.f.seek(n * struct.calcsize(self.SIZES[t]), 1)
            else:
                for _ in range(n):
                    self.value(t)
            return [n]
        return self.num(self.SIZES[t])


def holds(expr, g):
    """a program's "requires", as opdump.py writes it, over the file's keys (prog.asm eval: a key that isn't there makes it 0)"""
    arch = g.meta["general.architecture"]

    def key(k):
        v = g.meta.get(k.replace("@", arch + ".", 1))
        return 0 if isinstance(v, (str, list)) else v
    e = re.sub(r"meta\(([^()]*)\)", lambda m: "need(%r)" % m[1], expr)
    e = re.sub(r"meta_or\(([^(),]*), (\d+)\)", lambda m: "either(%r, %s)" % (m[1], m[2]), e)
    if re.search(r"[^\w\s().,'&|=!<>@+*-]", e):
        die("a program's requirement that cut.py does not read: " + expr)
    e = re.sub(r"!(?!=)", " not ", e.replace("&&", " and ").replace("||", " or "))

    def need(k):
        v = key(k)
        if v is None:
            raise KeyError(k)
        return int(v)

    def either(k, d):
        v = key(k)
        return d if v is None else int(v)
    try:
        return bool(eval(e, {"__builtins__": {}}, {"need": need, "either": either}))
    except KeyError:
        return False


def programs(tmp):
    """(name, its source, opdump's reading of it) in the order the runtime looks through them"""
    src = open(os.path.join(OPSDIR, "families", "programs.asm")).read()
    for n in re.findall(r"^\s*dq prog_(\w+)", src, re.M):
        o = os.path.join(tmp, n + ".opb")
        run("nasm", "-f", "bin", "-I" + OPSDIR + "/", "-I" + OPSDIR + "/families/", "-o", o, os.path.join(OPSDIR, "families", n + ".asm"))
        yield n, opdump.Prog(open(o, "rb").read())
        os.unlink(o)


def model_file(model, out):
    """(the file, its second one or None): row:NAME's from the record of real headers, written into out"""
    if not model.startswith("row:"):
        return model, os.environ.get("PLE") or None
    import json
    import lzma
    import test_real_headers as real
    row = model[4:]
    record = [f for f in json.loads(lzma.open(real.RECORD).read()) if row in f["rows"]]
    pins = os.path.join(TOP, "scripts", "dist", "pins", row + ".tsv")
    with open(pins) as f:
        want = {tuple(x.split("\t")[:3]) for x in f if x.strip() and x[0] != "#" and "\tmtp" not in x}     # (not the guessing layer)
    if want != {(f["repo"], f["rev"], f["file"]) for f in record}:
        die("tests/real-headers.json.xz does not have the file that %s pins: scripts/record_real_headers.py records it" % os.path.relpath(pins, TOP))
    os.makedirs(out, exist_ok=True)
    res = []
    for f in sorted(record, key=lambda f: f["arch"] == "-"):
        res.append(os.path.join(out, "header%d.gguf" % len(res)))
        real.write(res[-1], f)
    return res[0], res[1] if len(res) > 1 else None


class Values:
    """a program's expressions, as opdump.py writes them, over the file: a number, or None where it goes by the layer or by
    what is only known when the engine runs (the context, the card's memory)"""
    OPS = {"||": lambda x, y: int(bool(x or y)), "&&": lambda x, y: int(bool(x and y)), "==": lambda x, y: int(x == y), "!=": lambda x, y: int(x != y),
           "<=": lambda x, y: int(x <= y), ">=": lambda x, y: int(x >= y), "<": lambda x, y: int(x < y), ">": lambda x, y: int(x > y),
           "<<": lambda x, y: x << y, ">>": lambda x, y: x >> y, "+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y,
           "/": lambda x, y: x // y, "%": lambda x, y: x % y}
    TOKEN = re.compile(r"\s*(meta(?:max|sum|_or)?\((@?[\w.\-@/]+)|\d+\.?\d*(?:e[+-]?\d+)?|[A-Za-z_]\w*|\|\||&&|[=!<>]=|<<|>>|[<>+*/%-]\.?|[?:!(),|])")

    def __init__(self, m):
        self.m, self.done = m, {}

    def of(self, text):
        if text not in self.done:
            t, i = [], 0
            while i < len(text):
                r = self.TOKEN.match(text, i)
                if not r:
                    return None
                t.append((r[1], r[2]))
                i = r.end()
            self.t, self.i = t, 0
            try:
                self.done[text] = self.term()
            except (IndexError, ZeroDivisionError, TypeError, ValueError):
                self.done[text] = None
        return self.done[text]

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def args(self):
        res = []
        while True:
            res.append(self.term())
            if self.next()[0] == ")":
                return res

    def term(self):
        x, key = self.next()
        if x == "(":                            # (x op y) or (x ? y : z)
            a = self.term()
            op = self.next()[0]
            b = self.term()
            if op == "?":
                self.next()
                c = self.term()
                self.next()
                return None if a is None else b if a else c
            self.next()
            if op not in self.OPS:
                return None                     # (floats: no kernel is chosen by one)
            if op == "&&" and 0 in (a, b):
                return 0
            return None if a is None or b is None else self.OPS[op](a, b)
        if x == "!":
            a = self.term()
            return None if a is None else int(not a)
        if key:                                 # meta(@key), meta_or(@key, x)
            v = self.m.g.meta.get(key.replace("@", self.m.arch + ".", 1))
            v = None if isinstance(v, (str, list, float)) else v
            if x.startswith("meta_or"):
                self.next()
                d = self.term()
                self.next()
                return d if key.replace("@", self.m.arch + ".", 1) not in self.m.g.meta else v
            self.next()
            return v if x.startswith("meta(") else None
        if x[0].isdigit():
            return int(x) if x.isdigit() else None
        if re.match(r"s\d+$", x):
            save = self.t, self.i
            v = self.of(self.m.p.exprs[self.m.p.scalars[int(x[1:])][0]])
            self.t, self.i = save
            return v
        if self.i < len(self.t) and self.t[self.i][0] == "(":
            self.next()
            if x in ("has", "rows", "cols"):    # of a tensor, or of another in its place
                t = []
                while True:
                    n = self.next()[0]
                    if n == ")":
                        break
                    if n != "|":
                        t.append(self.m.dims(int(n[1:])))
                if x == "has":
                    return None if None in t else int(any(t))
                t = next((d for d in t if d != []), None)
                return t[x == "rows"] if t and len(t) > 1 else None
            if x in ("count", "serves", "ends"):
                while self.next()[0] != ")":
                    pass
                return None
            a = self.args()
            return None if None in a or x not in ("min", "max", "u32") else {"min": min, "max": max, "u32": max}[x](a)
        return None                             # L, B, WTS, MAXSEQ, EXACT, CHUNK, DRAFT, V


class Model:
    def __init__(self, path, tmp):
        g = self.g = Gguf(path)
        self.arch = g.meta.get("general.architecture")
        self.program = None
        for n, p in programs(tmp):
            if self.arch in [p.strings[a] for (a,) in p.arch]:
                req = p.h.get("req", opdump.NONE)
                if req == opdump.NONE or holds(p.exprs[req], g):
                    self.program, self.p = n, p
                    break
        if not self.program:
            die("no graph program serves %s (general.architecture %r)" % (path, self.arch))
        self.family = self.p.h["family"]
        self.values = Values(self)
        codes = {v: k for k, v in opdump.OPS.items()}
        self.calls = []                 # (the operation's code, its fields as text)
        lines = self.p.code["forward"] + self.p.code["head"]
        for l in lines:
            w = re.match(r"\s*(\w+)\b ?(.*)", l)
            if w[1] in codes:
                self.calls.append((codes[w[1]], dict(re.findall(r"(\w+)=(.*?)(?= \w+=|$)", w[2]))))
        asked = {codes[n] for n in re.findall(r"serves\((\w+)\)", "\n".join(lines + self.p.exprs))}
        self.ops = {o for o, _ in self.calls} | asked | {OP_QUANT, OP_LAST_ROW, OP_COPY, OP_FINITE}
        self.types = {t for t, _ in g.tensors.values()}
        self.stacks = any(len(d) > 2 for _, d in g.tensors.values())    # of experts
        for t in range(len(self.p.tensors)):
            self.types |= self.type_of(t)       # (stand-ins: recode.inc)
        self.read = {}                  # an operation -> the types of the matrices that it reads
        for o, f in self.calls:
            for k in ("w", "w1", "w2"):
                ts = [int(t) for t in re.findall(r"t(\d+)", f.get(k, ""))]
                got = set().union(*map(self.type_of, ts))
                if ts and not got and not all(self.p.tensors[t][2] for t in ts):
                    got = {None}        # not in this file: Qwen4's table is in another, of any type
                self.read.setdefault(o, set()).update(got)
        self.read[OP_QUANT] = self.types

    def dims(self, t):
        """the shape of a program's tensor: [] when the file hasn't it, None when it is one a layer"""
        name = self.p.strings[self.p.tensors[t][0]]
        return None if "%d" in name else self.g.tensors.get(name, (0, []))[1]

    def tensors(self, t):
        """(type, shape) of a program's tensor in every layer that has it"""
        name = re.escape(self.p.strings[self.p.tensors[t][0]]).replace("%d", r"\d+")
        return [x for n, x in self.g.tensors.items() if re.fullmatch(name, n)]

    def type_of(self, t):
        """the types that the file has a program's tensor in, over all layers"""
        got = {ty for ty, _ in self.tensors(t)}
        return got | set().union(*(self.stand_ins(t, ty) for ty in got))

    def stand_ins(self, t, ty):
        """the types that recode.inc's stand_in puts in place of ty for a program's tensor, in either mode"""
        mask, test = self.p.tmask[t][0], self.p.tt[t][0]
        if not mask:
            return set()
        takes = {C["WT_MXFP4"] if b == 31 else C["WT_NVFP4"] if b == 5 else b for b in range(32) if (mask & ~test) >> b & 1}
        if ty in takes:
            return set()
        if ty in (C["WT_F16"], C["WT_BF16"]) and C["WT_F32"] in takes or takes == {C["WT_F32"]}:
            return {C["WT_F32"]}
        if ty == C["WT_BF16"] and C["WT_F16"] in takes:
            return {C["WT_F16"]}
        six = {C["WT_Q6_K"]} if ty in (C["WT_Q3_K"], C["WT_IQ3_S"]) else set()
        return (six | {C["WT_Q8_0"]}) & takes

    def field(self, name, ops=None):
        """a field's values over the calls that have it; None among them: not known here"""
        return {self.values.of(f[name]) for o, f in self.calls if name in f and (ops is None or o in ops)}

    def width(self, *w):
        """heads of one of these widths (or nobody knows)"""
        return bool(self.field("hdim") & (set(w) | {None}))

    def group(self, n):
        """an attention of n query heads a KV head"""
        for o, f in self.calls:
            if o == C["OP_ATTENTION"]:
                nh, nkv = self.values.of(f.get("nh", "")), self.values.of(f.get("nkv", ""))
                if not nh or not nkv or nh == n * nkv:
                    return True
        return False

    def flag(self, *names):
        """an attention with one of these flags"""
        v = self.field("flags", {C["OP_ROPE_KV"], C["OP_ATTENTION"]})
        return None in v or any(x & C["ATF_" + n] for x in v for n in names)

    def widths(self):
        """the K of every call: what it says, or a row of its matrix"""
        res = set()
        for o, f in self.calls:
            if o == C["OP_ARGMAX"]:
                continue
            ks = {self.values.of(f["k"])} if "k" in f else set()
            for t in (t for w in ("w", "w1", "w2") for t in re.findall(r"t(\d+)", f.get(w, ""))):
                ks |= {d[0] for _, d in self.tensors(int(t))}
            res |= ks or {None}
        return res

    def downs(self):
        """the types of the experts' down matrices"""
        return set().union(*(self.type_of(int(t)) for o, f in self.calls if o == C["OP_MOE_GLU"] for t in re.findall(r"t(\d+)", f.get("w2", ""))))

    def rest(self, m, *r):
        """a call over K values with K % m in r"""
        return any(k is None or k % m in r for k in self.widths())


# What a predicate of the pack asks of the file first of all (gpu/bm/kernels/sm86/*_args.inc; a name's _n, _na, _nf: the same
# on a GPU that has run it): a row whose predicate says no to every call of this model goes too.
ASKS = {}
for names, ask in (
        ("p_gm_att1_256 p_gm_att_256 p_gm_attb_256 p_gm_attf_256 p_gm_rope_256", lambda m: m.width(256)),
        ("p_gm_att1_512_16 p_gm_att1_512_8 p_gm_att_512 p_gm_attb_512 p_gm_attf_512 p_gm_rope_512", lambda m: m.width(512)),
        ("p_h_att p_h_att_2 p_h_att_4 p_h_att_b p_h_att_bw p_h_att_c p_h_att_cw p_h_att_d p_h_att_k128 p_h_att_o p_h_att_t p_h_pair p_h_rope p_hl_pair_64",
         lambda m: m.width(64)),
        ("p_h_pair_b p_go_pair p_h_rope_b p_hl_pair_64b", lambda m: m.width(64) and m.flag("BIAS")),
        ("p_h_rope_p", lambda m: m.width(64) and m.flag("PAIRS")),
        ("p_attn_pair_bias p_rope_bias p_x_rope_b p_hl_pair_b", lambda m: m.width(128) and m.flag("BIAS")),
        ("p_x_rope_p p_mu_rope", lambda m: m.width(128) and m.flag("PAIRS")),
        ("p_x_rope_r", lambda m: bool(m.field("rot") & {96, None})),
        ("p_gm_q8e p_gm_gr p_gm_k64 p_gm_few64 p_kh_dng p_kh_gemm", lambda m: m.arch.startswith("gemm")),
        ("p_gm_embed", lambda m: m.arch.startswith(("gemm", "muse"))),
        ("p_nh p_nh80 p_nh_few p_nh_gr p_nh_gs p_nh_k64 p_nh_norm_q p_nh_norm_qf p_nh_norm_qs p_nh_x_mm p_nh_x_mv",
         lambda m: m.arch.startswith(("nemotron", "graniteh"))),
        ("p_h_k128", lambda m: m.rest(256, 128)),
        ("p_h_k64 p_go_norm_q p_h_mm64", lambda m: m.rest(128, 64)),
        ("p_h_mm", lambda m: m.rest(256, 128)),
        ("p_h_gs_h", lambda m: m.rest(128, 64)),
        ("p_mu_att p_mu_att1 p_mu_attq", lambda m: m.width(128) and (bool(m.field("window")) or m.group(16))),
        ("p_xmg8 p_xmg8_few", lambda m: C["WT_Q8_0"] in m.downs()),
        ("p_mu_norm_q", lambda m: bool(m.widths() & {6656, None}))):
    ASKS.update(dict.fromkeys(names.split(), ask))


# Functions of prog.asm that are called behind a test which this model's files never pass: their names, when they are
# needed, and what the test asks.  A call to one ends in tie_absent.
DORMANT = (
    ("dr_record_go dr_chunk_go dr_step dr_note_state", lambda m: m.arch in ("qwen4exp", "qwen35", "qwen35moe"), "drafting: dr_on, which dr_ask sets for Qwen4 and Qwen3.5 alone"),
)


def constants():
    """ops.inc's numbers, by name"""
    res = {}
    for f in (os.path.join(OPSDIR, "ops.inc"),):
        for n, v in re.findall(r"^%define\s+((?:WT|OP|PM|ATF|LAY)_\w+)\s+(0x[0-9a-f]+|\d+)\b", open(f).read(), re.M):
            res[n] = int(v, 0)
    return res


C = constants()


# ---- the link -----------------------------------------------------------------------------------------------------
SCRIPT = """ENTRY(%(entry)s)
SECTIONS
{
    . = 0x400000;
    .text : { *(.text.entry) *(.text .text.*) }
    . = ALIGN(4096);
    __tie_text_end = .;
    .rodata : {
        *(.rodata .rodata.*)
        . = ALIGN(256);
        cut_code_start = .;
        *(.sass.*)
        . = ALIGN(256);
        cut_code_end = .;
    }
    . = ALIGN(64);
    .data : {
%(rows)s
        . = ALIGN(8);
        *(.data .data.*)
    }
    . = ALIGN(64);
    __bss_start = .;
    .bss : { *(.bss .bss.*) *(COMMON) }
    . = ALIGN(4096);
    __bss_end = .;
    /DISCARD/ : { *(.tab.*) *(.lay.*) *(.comment) *(.note.*) *(.eh_frame*) }
}
"""


def modes(m):
    """the bits of ops_mode that an image can come to, exact mode's and fast mode's"""
    slow, fast = C["PM_EXACT"] | C["PM_XATT"], C["PM_FAST"] | C["PM_R8"]
    if m.arch.startswith("gemm"):       # prog.asm gm_mode
        slow |= C["PM_GMX"]
        fast |= C["PM_GMF"] | C["PM_GMQ"]
    if TESTS or os.environ.get("CUT_TEST_ROWS"):        # the rows under test too (TIE_EXACT=t, TIE_FAST=t): in a container, and scripts/gpu/test_cut.py
        slow, fast = slow | C["PM_XTEST"], fast | C["PM_FTEST"]
    return slow, fast


def rows(obj, m):
    """the pack's rows and layouts that this model can take: their sections, how many there are, and the operations (a bit
    each) for which fast mode has rows under test that stay out"""
    e = Elf(obj)
    keep, lay, n = [], [], {"tab": [0, 0], "lay": [0, 0]}
    made = set()                        # what the weights are made into when they are loaded (PL_AS)
    texts = {}
    for name, v, s, kind, _ in e.syms:
        if top_label(name) and kind != 3:
            texts.setdefault((s, v), name)
    parts = [(i, s[10]) for i, s in enumerate(e.secs) if re.match(r"\.(tab|lay)\.\d{5}$", s[10])]
    for i, name in parts:
        kind = name[1:4]
        if name[5:] in ("00000", "99999"):
            keep.append(name)
            continue
        n[kind][1] += 1
        d = e.bytes(i)
        if len(d) != (96 if kind == "tab" else 32):
            die("%s of the pack has %d bytes: not a row" % (name, len(d)))
        if kind == "lay":
            wt, _, _, _, _, to = struct.unpack_from("<6I", d)
            stack = wt & C["WT_EXPERTS"]        # (BF16's stands for a matrix that a program permutes, too)
            if not m or wt & ~C["WT_EXPERTS"] in m.types and (m.stacks or not stack or wt == stack | C["WT_BF16"]):
                made |= {to} if to or stack else set()
                lay.append(name)
                n[kind][0] += 1
    slow = fast = off = 0
    if m:
        slow, fast = modes(m)
    for i, name in parts:
        if name[1:4] != "tab" or name[5:] in ("00000", "99999"):
            continue
        d = e.bytes(i)
        if not m:
            keep.append(name)
            n["tab"][0] += 1
            continue
        op, wt, _, _, mode, _ = struct.unpack_from("<6I", d)
        fuse, _, _, fam = struct.unpack_from("<4I", d, 72)
        # (exact mode reads a matrix as Q8_0 rows too: prog.asm wsel.  In fast mode a pass over several requests takes
        # exact rows, with the matrices as fast mode has them)
        types = m.read.get(op, set()) | made | (set() if not mode & slow else {C["WT_Q8_0"]})
        if op not in m.ops or fuse and fuse not in m.ops or fam not in (0, m.family) or not mode & (slow | fast | C["PM_FTEST"]):
            continue
        if wt not in types and wt not in (NONE, ANY) and None not in types:
            continue
        pred = next((e.syms[s] for o, s, _, _ in e.relocs(i) if o == 64), None)
        if pred:
            add = next(a for o, _, _, a in e.relocs(i) if o == 64)
            pred = pred[0] if top_label(pred[0]) and pred[3] != 3 else texts.get((pred[2], pred[1] + add), "")
            ask = ASKS.get(re.sub(r"_n[afbw]?$", "", pred))
            if ask and not ask(m):
                continue
        if not mode & (slow | fast):
            off |= 1 << op
            continue
        keep.append(name)
        n["tab"][0] += 1
    if not any(name[1:4] == "tab" and name in keep and e.bytes(i)[:4] == struct.pack("<I", OP_FINITE) for i, name in parts):
        die("no row of the pack looks whether a prompt's rows are finite (finite.inc goes on without a word)")
    return sorted(keep + lay), n, off


def link(ops, model, out, front):
    p = os.path.join(ops, "parts")
    os.makedirs(out, exist_ok=True)
    m = Model(model_file(model, out)[0], out) if model != "all" else None
    keep, n, off = rows(os.path.join(p, "pack_code.o"), m)
    objs = []
    with open(os.path.join(p, "sources")) as f:         # NAME nasm's options and source, as ops*.sh gave them
        for line in f:
            name, args = line.split(None, 1)
            args = args.split()
            o = os.path.join(out, name + ".o")
            if name == "programs" and m:
                args.append("-DPROGRAM=" + m.program)
            gone = []
            if name == "prog":
                args.append("-DCUT_FTEST=%d" % off)
            if name == "prog" and m and ("-DOPS_DRAFT" in args or "-DOPS_MTP" in args):
                with open(os.path.join(out, "cut"), "w") as c:
                    for names, needs, why in DORMANT:
                        if not needs(m):
                            c.writelines("%s  %s\n" % (n, why) for n in names.split())
                gone = ["--cut", os.path.join(out, "cut")]
                args.append("-DCUT")
            run(sys.executable, os.path.join(TOP, "scripts", "nasm_split.py"), *gone, "nasm", *args, "-o", o)
            objs.append(o)
            if name == "tok":           # the image's engine makes ids of text itself (gpu/bm/front.asm)
                o = os.path.join(out, "tok_bm.o")
                run(sys.executable, os.path.join(TOP, "scripts", "nasm_split.py"), "nasm", *args, "-DTOK_NO_TEXT=%d" % (m.p.h["tokenizer"] if m else 2), "-o", o)
                objs.append(o)
    objs += [os.path.join(p, x) for x in sorted(os.listdir(p)) if x.endswith(".o")]
    lines = ["        KEEP(*(%s))" % s for s in keep]
    lines.insert(next(i for i, s in enumerate(keep) if s.startswith(".tab.")), "        . = ALIGN(8);")
    ld = ["ld", "-static", "-nostdlib", "--gc-sections", "-z", "noexecstack", "--no-warn-rwx-segments"]
    linux = [o for o in objs if os.path.basename(o) not in ("blob_shim.o", "tokenizer_bm.o", "tok_bm.o")]
    blob = [o for o in objs if os.path.basename(o) != "tok.o"]
    with open(os.path.join(out, "blob.ld"), "w") as f:
        f.write(SCRIPT % {"entry": "ops_entry", "rows": "\n".join(lines)})
    elf = os.path.join(out, "tops.elf")
    roots = [x for s in open(os.path.join(p, "roots")).read().split() for x in ("-u", s)]
    run(*ld, "-q", *roots, "-T", os.path.join(out, "blob.ld"), "-o", elf, *blob)
    run(sys.executable, os.path.join(TOP, "00-engine", "baremetal", "m3", "m3_blob.py"), elf, os.path.join(out, "tops.blob"))
    with open(os.path.join(out, "linux.ld"), "w") as f:
        f.write(SCRIPT % {"entry": "_start", "rows": "\n".join(lines)})
    front = (front or "") + " " + open(os.path.join(p, "linux")).read()
    run(*ld, "-z", "muldefs", "-T", os.path.join(out, "linux.ld"), "-o", os.path.join(out, "tieops"), *front.split(), *linux)
    whole = Elf(os.path.join(ops, "tops.elf"))
    with open(os.path.join(out, "front"), "w") as f:
        f.write(("base q35" if not m else ["base", "q35"][m.p.h["tokenizer"] - 1]) + "\n")
    report(whole, Elf(elf), os.path.join(out, "cut.tsv"), m, n)
    for o in objs:
        if os.path.dirname(o) == out:
            os.unlink(o)


# ---- does it start? -----------------------------------------------------------------------------------------------
# a tensor's bytes, for so many values (ggml's block sizes)
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 7: (32, 24), 8: (32, 34), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18),
          21: (256, 110), 23: (256, 136), 30: (1, 2), 39: (32, 17), 40: (64, 36)}


def shorten(g, path):
    """the file with as few layers as have each kind of tensor once, and its last ones for drafting: zeros for weights.  Where a
    layer's number says what it is (every fourth one an attention layer), groups of so many stay together"""
    arch = g.meta["general.architecture"]
    total = g.meta.get(arch + ".block_count") or 0
    last = g.meta.get(arch + ".nextn_predict_layers") or 0
    each = max([2] + [v for k, v in g.meta.items() if isinstance(v, int) and re.search(r"(interval|pattern)$", k)])
    of, seen, keep = {}, set(), []
    for n, (t, d) in g.tensors.items():
        r = re.match(r"blk\.(\d+)\.(.*)", n)
        if r:
            of.setdefault(int(r[1]), set()).add((r[2], t, tuple(d), int(r[1]) % each))
    for l in range(0, total - last, each):
        group = range(l, min(l + each, total - last))
        new = set().union(*(of.get(i, set()) for i in group))
        if not new <= seen:
            seen |= new
            keep += group
    keep += range(total - last, total)
    kv = b""
    for k, (t, raw) in g.raw.items():
        if k == arch + ".block_count":
            raw = raw[:-struct.calcsize(g.SIZES[t])] + struct.pack(g.SIZES[t], len(keep))
        elif k in g.lists and len(g.lists[k][1]) == total and not k.startswith("tokenizer."):
            it, v = g.lists[k]
            raw = struct.pack("<Q", len(k.encode())) + k.encode() + struct.pack("<IIQ", 9, it, len(keep)) + b"".join(struct.pack(g.SIZES[it], v[l]) for l in keep)
        kv += raw
    infos, off, count = b"", 0, 0
    for n, (t, d) in g.tensors.items():
        r = re.match(r"blk\.(\d+)\.(.*)", n)
        if r and int(r[1]) not in keep:
            continue
        s = ("blk.%d.%s" % (keep.index(int(r[1])), r[2]) if r else n).encode()
        infos += struct.pack("<Q", len(s)) + s + struct.pack("<I%dQIQ" % len(d), len(d), *d, t, off)
        size = d[0] // BLOCKS[t][0] * BLOCKS[t][1]
        for x in d[1:]:
            size *= x
        off, count = off + (size + 31) // 32 * 32, count + 1
    head = b"GGUF" + struct.pack("<IQQ", 3, count, len(g.raw)) + kv + infos
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        f.truncate(f.tell() + off)
    return len(keep)


ADA = "58", "142"                           # an L4's SMs, an L40S's


def starts(ops, out, model, *sms):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace"))
    from as_ada import as_ada
    model, ple = model_file(model, out)
    m = Model(model, out)
    small, ids = os.path.join(out, "small.gguf"), os.path.join(out, "ids")
    n = shorten(m.g, small)
    with open(ids, "w") as f:
        f.write(",".join(str((300 + i) % m.g.meta.get("tokenizer.ggml.tokens", [900])[0]) for i in range(600)))
    ready = 0
    modes_ = ("0", "1", "t") if TESTS else ("0", "1")            # (t: both modes with the rows under test, one after the other)
    ways = [(e, "2048", s) for e in modes_ for s in sms or ("0",)] + [(e, "32768", (sms or ("0",))[0]) for e in modes_]
    ways += [("fast t", c, s) for e, c, s in ways if e == "t"]
    for exact, ctx, n_sms in ways:
        env = dict(os.environ, TIE_EXACT=exact.replace("fast t", "0"), TIE_MAX_SEQ=ctx, TIE_FAST="t" * (exact == "fast t"))
        if n_sms != "0":
            env["TIE_SMS"] = n_sms
        if ple:                             # Qwen4's second file (scripts/gpu/image.sh)
            env["TIE_PLE_PATH"] = os.path.abspath(ple)
        said = []
        for d in ops, out:
            prog = os.path.join(d, "tieops")
            if n_sms in ADA:                # the pack asks for the card's family too, not only for its SMs
                as_ada(prog, os.path.join(out, "tieops-ada"))
                prog = os.path.join(out, "tieops-ada")
            r = subprocess.run([prog, small, "nullids", ids, "3"], env=env, capture_output=True, timeout=900)
            said.append((r.returncode, [x for x in r.stderr.decode("utf-8", "replace").split("\n") if x.startswith("ops: ")]))
        if said[0] != said[1]:
            die("the runtime for %s alone is not the whole one, exact mode %s, context %s, %s SMs: it says %r, not %r" % (m.program, exact, ctx, n_sms, said[1], said[0]))
        ready += "ops: ready" in said[0][1]     # (a context too small for the prompt comes after it)
    os.unlink(small)
    if any(w[2] in ADA for w in ways):
        os.unlink(os.path.join(out, "tieops-ada"))
    print("cut: tried with the header, and the weights of %d of %s layers as zeros" % (n, m.g.meta.get(m.arch + ".block_count")))
    os.unlink(ids)
    if not ready and ANYWAY:
        print("cut: no card of this kind starts this file, and both say so: %s" % (said[0][1] or ["?"])[-1])
        sys.exit(4)
    if not ready and not m.arch.startswith("qwen35"):       # (the second engine reads no other)
        die("the op runtime does not start with this file, in neither mode: %s" % (said[0][1] or ["?"])[-1])
    if not ready:
        print("cut: the op runtime does not start with this file: %s" % (said[0][1] or ["?"])[-1])
        sys.exit(3)
    print("cut: it starts, %d of %d ways, and says what the whole one says" % (ready, len(ways)))


# ---- what went ----------------------------------------------------------------------------------------------------
def symbols(e):
    """name -> (section, address, bytes up to the next name)"""
    res, by = {}, {}
    for n, v, s, kind, _ in e.syms:
        if top_label(n) and 0 < s < 0xff00 and kind != 3:
            by.setdefault(s, {}).setdefault(v, []).append(n)
    for s, at in by.items():
        a = sorted(at) + [e.secs[s][3] + e.secs[s][5]]
        for v, z in zip(a, a[1:]):
            for i, n in enumerate(at[v]):
                res[n] = (e.secs[s][10], v, z - v if i == 0 else 0)
    return res


def report(whole, cut, path, m, n):
    import zlib
    a, b = symbols(whole), symbols(cut)
    tot = {}
    with open(path, "w") as f:
        name = "%s (%s)" % (m.program, m.arch) if m else "every model"
        f.write("# %s: rows %d of %d, layouts %d of %d\n" % (name, *n["tab"], *n["lay"]))
        f.write("# symbol\tsection\tbytes\tstays\tCRC-32 of what went\n")
        for s, (sec, v, z) in sorted(a.items(), key=lambda x: (x[1][0], -x[1][2])):
            stays = s in b
            t = tot.setdefault(sec, [0, 0])
            t[0] += z
            t[1] += min(z, b[s][2]) if stays else 0
            crc = "-"
            if not stays and sec != ".bss" and z >= 128:
                o = v - whole.secs[whole.index(sec)][3]
                crc = "%08x" % zlib.crc32(whole.bytes(whole.index(sec))[o:o + z])
            f.write("%s\t%s\t%d\t%s\t%s\n" % (s, sec, z, "yes" if stays else "no", crc))
    print("cut: %s: %d of %d rows of the pack" % (name, *n["tab"]))
    for sec, (x, y) in sorted(tot.items()):
        if sec != ".bss":
            print("cut:   %-8s %9d bytes, %9d stay" % (sec, x, y))


WINDOW = {".text": 48, ".rodata": 64}       # bytes: some twelve instructions, or four of a kernel's


def windows(b, n):
    return {b[i:i + n] for i in range(len(b) - n + 1)}


def check(ops, out, path, *objects):
    """the finished file: what stayed is in it, and nothing of what went"""
    whole, cut = Elf(os.path.join(ops, "tops.elf")), Elf(os.path.join(out, "tops.elf"))
    a, b = symbols(whole), symbols(cut)
    own = {sec: b"".join(e.bytes(i) + bytes(64) for e in map(Elf, objects) for i, s in enumerate(e.secs) if s[10].startswith(sec)) for sec in WINDOW}
    names = {n for o in objects for n in symbols(Elf(o))}
    f, blob = open(path, "rb").read(), open(os.path.join(out, "tops.blob"), "rb").read()
    if blob not in f:
        die("%s does not have the runtime that was linked for it" % path)
    bad, same, n, size = [], [], 0, 0
    for sec, w in WINDOW.items():
        have, kept = windows(f, w), windows(blob, w) | windows(own[sec], w)
        i = whole.index(sec)
        body = whole.bytes(i)
        for s, (at, v, z) in a.items():
            if at != sec or z < w or s in names:
                continue
            code = body[v - whole.secs[i][3]:][:z]
            if s in b:
                if re.search(r"(^|_)k_", s) and code not in blob:
                    bad.append(s + " is not what it was")
                continue
            mine = {x for x in windows(code, w) - kept if len(set(x)) > 2}      # (kernels begin and end alike, and some are another's bytes)
            n, size = n + 1, size + z
            if not mine:
                same.append(s)
            elif mine & have:
                bad.append("%s went, and %d of its %d pieces are in it" % (s, len(mine & have), len(mine)))
    engines = [m.start() for m in re.finditer(b"BMDENSE1", f) if f[m.start() + 40:m.start() + 48] == struct.pack("<Q", 0x400000)]   # (m3_blob.py's header)
    if len(engines) != 1 + sum(o.endswith(("q35.elf", "tops.elf")) for o in objects) or f.index(blob) not in engines:
        bad.append("it has %d model engines, not the ones it should have" % len(engines))
    n_prog = sum(s.startswith("prog_") and at[0] == ".rodata" for x in [b] + [symbols(Elf(o)) for o in objects if o.endswith("tops.elf")] for s, at in x.items())
    if f.count(opdump.MAGIC) != n_prog:
        bad.append("it has %d graph programs, not %d" % (f.count(opdump.MAGIC), n_prog))
    if bad:
        die("%s: %s" % (path, "; ".join(bad[:20])))
    print("cut: %s: %d kernels, programs and functions that went (%d bytes) are not in it" % (os.path.basename(path), n, size))
    if same:
        print("cut:   without a piece of their own, only what one that stays has too: " + " ".join(sorted(same)))


def main(a):
    global TESTS, ANYWAY
    TESTS, ANYWAY = "--tests" in a, "--any" in a
    a = [x for x in a if x not in ("--tests", "--any")]
    if a[:1] == ["parts"] and len(a) == 2:
        parts(a[1])
    elif a[:1] == ["link"] and len(a) in (4, 6):
        if len(a) == 6 and a[4] != "--with":
            sys.exit(__doc__)
        link(a[1], a[2], a[3], a[5] if len(a) == 6 else None)
    elif a[:1] == ["starts"] and len(a) >= 4:
        starts(*a[1:])
    elif a[:1] == ["check"] and len(a) >= 4:
        check(*a[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
