#!/usr/bin/env python3
"""test_packregs.py [TIEOPS ...] -- every row of each NVIDIA pack as it was built, and of the ARM64 engine's
(gpu/arm64/rows120.s), and every launch that is written out beside them: what a row's writer adds (QNEW, or q_new and
ops_qmd with the numbers in registers; in the ARM64 engine QNEW, FNEW, TAKE and ops_qmd) and those of gpu/spark/gemm.py.
Does a card start it, and has it the registers its kernel names?  A card stops such a launch with Xid 13.  (The encoders
refuse it, too: qmd3.asm and enc.s, ops_qmd.  Before a launch is counted here, planted ones have to be found.)

The launch: an SM has 65,536 registers for the threads of a group, a thread's in eights.  A Blackwell card adds two of
its own to what a launch asks for: with 512 threads an RTX PRO 4500 started 126 registers and not 127 (gpt-oss's
attention for a written token asked for 128).

The kernel: up to Ada the two top registers of what a launch asks for are the card's, so the highest that a kernel may
name is count - 3 (test_xregs.py); Blackwell's two come on top, and k_h_attn_1bw has run there with R125 of 126.

TIEOPS: build/gpu/ops/tieops, build/gpu/ops_sm120/tieops and build/gpu/ops_sm70/tieops (scripts/gpu/ops*.sh) if none is
given.  Hopper's, build/gpu/ops_sm90/tieops, has Blackwell's limits: make test-gpu-hopper gives it.

Each pack's kernels are read in its own machine code, a V100's (sm70) by a run of this file for that pack alone.  Blackwell's were read in their sm86 form
until December 29, 2026.  Some have other steps there: the attention for a written token goes through four positions at a time, up to R91, and only one of
its two rows asked for 96 registers.  Qwen2.5, whose q, k and v have biases, took the other, and an RTX PRO 4500 stopped at its first written token
(Xid 13, Out Of Range Register).  That row is planted here."""
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
SM86 = os.path.join(ROOT, "build", "gpu", "ops", "tieops")
PE_SIZE, PE_KERNEL, PE_REGS, PE_FAM, OP_FINITE = 96, 24, 32, 84, 48        # ops.inc


class Program:
    """a built tieops: its symbols, and bytes by address"""

    def __init__(self, path):
        self.b = open(path, "rb").read()
        self.syms = {}
        for line in subprocess.run(["nm", path], capture_output=True, text=True, check=True).stdout.split("\n"):
            p = line.split()
            if len(p) == 3:
                self.syms[p[2]] = int(p[0], 16)
        off, = struct.unpack_from("<Q", self.b, 32)
        size, n = struct.unpack_from("<HH", self.b, 54)
        self.segs = [struct.unpack_from("<6Q", self.b, off + i * size + 8)[:5] for i in range(n)
                     if struct.unpack_from("<I", self.b, off + i * size)[0] == 1]        # PT_LOAD: offset, va, pa, bytes, memory
        self.starts = sorted({a for s, a in self.syms.items() if "." not in s})

    def at(self, va):
        return next(o + va - v for o, v, _, n, _ in self.segs if v <= va < v + n)

    def name(self):
        o = self.at(self.syms["pack_name"])
        return self.b[o:self.b.index(b"\0", o)].decode()

    def rows(self):
        """(the kernel's names, registers, threads) of each row"""
        names = {}
        for s, a in self.syms.items():
            names.setdefault(a, []).append(s)
        for r in range(self.at(self.syms["pack_table"]), self.at(self.syms["pack_table_end"]), PE_SIZE):
            k, regs, _, threads = struct.unpack_from("<Q3I", self.b, r + PE_KERNEL)
            yield names.get(k, []), regs, threads

    def looks(self):
        """has it a row for a look at a prompt's rows (runtime/ops/finite.inc) that every file takes, in both modes?  The runtime goes on
        without a word where a pack has none"""
        for r in range(self.at(self.syms["pack_table"]), self.at(self.syms["pack_table_end"]), PE_SIZE):
            op, _, _, _, mode = struct.unpack_from("<5I", self.b, r)
            if op == OP_FINITE and mode & 3 == 3 and struct.unpack_from("<I", self.b, r + PE_FAM)[0] == 0:
                return True
        return False

    def body(self, sym):
        a = self.syms[sym]
        b = min([x for x in self.starts if x > a] + [a + (1 << 20)])
        o = self.at(a)
        return self.b[o:o + b - a]


class Arm:
    """the ARM64 engine's kernels (pack120.xz), as Program's symbols and bodies"""

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "gpu", "arm64"))
        import gen
        with tempfile.TemporaryDirectory() as d:
            gen.unpack(d)
            self.image = open(os.path.join(d, "kernels120.bin"), "rb").read()
        self.syms = {k: int(a, 0) for k, a in re.findall(r"\bKO_(\w+), (0x\w+|\d+)", open(os.path.join(ROOT, "gpu", "arm64", "kernels120.inc")).read())}

    def body(self, sym):
        a = self.syms[sym]
        return self.image[a:min([x for x in self.syms.values() if x > a] + [len(self.image)])]


def blackwell(w):
    """An instruction that Blackwell has in a form of its own (sass_sm86.inc, SASS_SM120): the registers that it names, as (first, how many); None: not one"""
    op, d, a = w & 0xFFF, w >> 16 & 255, w >> 24 & 255
    if op == 0xB1D:                     # BAR.SYNC
        return []
    if op == 0xB82:                     # LDC, which stands for a MOV from the constant bank
        return [(d, 1)]
    if op == 0x981:                     # LDG: the address, and 1, 2 or 4 registers
        return [(a, 2), (d, {5: 2, 6: 4}.get(w >> 73 & 7, 1))]
    return None


def highest(xemu, table, code):
    """-> (the highest register that the code names, its instructions that no macro of ours fits)"""
    top, odd = -1, 0
    for pc in range(0, len(code) - 15, 16):
        w = int.from_bytes(code[pc:pc + 16], "little")
        if not w or code[pc:pc + 16] == b"\x90" * 16:          # (what fills up to the next kernel)
            continue
        ins = table.decode(w, pc)
        if ins.name == "?":
            named = blackwell(w)
            if named is None:
                odd += 1
            else:
                top = max([top] + list(xemu.Cta.expand(named)))
            continue
        try:
            d, s, _, _ = xemu.Cta.regs_of(None, ins)
        except Exception:
            odd += 1
            continue
        top = max([top] + list(xemu.Cta.expand(d + s)))
    return top, odd


def fits(pack, regs, threads):
    own = 2 if pack.startswith(("sm12", "sm90")) else 0
    return ((regs + own + 7) & ~7) * threads <= 65536


def spare(pack):                        # the registers at the top of a launch's that its kernel may not name
    return 0 if pack.startswith(("sm12", "sm90")) else 2


def launches():
    """the launches that rows' writers add: (file and line, kernel, registers, threads)"""
    d = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86")
    defs = dict(re.findall(r"^%define (\w+)\s+(\w+)", open(os.path.join(d, "tie_rows.inc")).read(), re.M))
    for path in sorted(glob.glob(os.path.join(d, "*.inc")) + [os.path.join(d, "ops_pack.asm")]):
        for i, line in enumerate(open(path), 1):
            m = re.match(r"(?:\.?\w+:)?\s*QNEW\s+(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)", line)
            if m:
                k, regs, _, threads = (defs.get(x, x) for x in m.groups())
                if regs.isdigit() and threads.isdigit():
                    yield "%s:%d" % (os.path.basename(path), i), k, int(regs), int(threads)
                else:
                    yield "%s:%d" % (os.path.basename(path), i), k, None, None


CALL86 = re.compile(r"^\s*call\s+(q_new|ops_qmd_x|ops_qmd|q_retarget)\b")
# launches whose numbers come from elsewhere: q_new's and q_retarget's own calls, mg_first's (its callers' 64 or 40 registers
# for 128 threads) and q_sgu80's second product (sm86 alone, a tile's 128 to 248 for 256).  The encoder checks them as they
# are recorded.  file: how many
FROM86 = {"ops_pack.asm": 1, "qwen35_args.inc": 1, "moe_args.inc": 1, "kq128_args.inc": 1}


def written(path, sm120):
    """A source file's launches with the numbers in registers, as one build has them: (line, kernels, registers, threads);
    None for a number that isn't written there"""
    on, regs, threads, names, macro = [], None, None, [], False
    for i, line in enumerate(open(path), 1):
        t = line.split(";")[0].rstrip()
        m = re.match(r"\s*%(ifdef|ifndef|if\w*|elif\w*|else|endif|macro|endmacro)\b\s*(\w*)", t)
        if m:
            w, x = m.groups()
            if w in ("macro", "endmacro"):
                macro = w == "macro"
            elif w == "endif":
                on.pop()
            elif w == "else":
                on[-1] = {True: False, False: True, None: None}[on[-1]]
            elif w.startswith("elif"):
                on[-1] = None
            else:                       # (another condition than the build's: both ways)
                on.append(((w == "ifdef") == sm120) if x == "SASS_SM120" and w in ("ifdef", "ifndef") else None)
            continue
        if macro or False in on:
            continue
        m = CALL86.match(t)
        if m:
            yield i, names, regs, threads
            regs, threads, names = None, None, []
            continue
        if re.match(r"\s*(call|ret)\b", t):
            regs, threads, names = None, None, []
        m = re.match(r"(?:\.?\w+:)?\s*mov\s+(edx|r8d)\s*,\s*(\w+)", t)
        if m:
            n = int(m[2], 0) if re.match(r"\d", m[2]) else None
            regs, threads = (n, threads) if m[1] == "edx" else (regs, n)
        m = re.match(r"(?:\.?\w+:)?\s*lea\s+rsi\s*,\s*\[rel (\w+)\]", t)
        if m:
            names = names + [m[1]]


def arm_written():
    """The ARM64 engine's launches that are written out: (file and line, kernel, registers, threads)"""
    d = os.path.join(ROOT, "gpu", "arm64")
    kb = dict(re.findall(r"\bKB_(\w+), (\d+)", open(os.path.join(d, "kernels120.inc")).read()))
    for path in sorted(glob.glob(os.path.join(d, "*.s"))):
        if os.path.basename(path) in ("enc.s", "rows120.s"):        # (what the others call, and the rows)
            continue
        text = re.sub(r"\.macro.*?\.endm", lambda m: "\n" * m[0].count("\n"), open(path).read(), flags=re.S)
        names, regs, threads, few = [], None, None, []
        for i, line in enumerate(text.split("\n"), 1):
            at, t = "%s:%d" % (os.path.basename(path), i), line.split("//")[0]
            m = re.search(r"\b(FNEW|TAKE)\s+(\S+), (\d+), \w+, (\d+)", t)
            if m:
                yield at, m[2], int(m[3]), int(m[4])
            m = re.search(r"\bQNEW\s+(\w+), \d+, (\d+)", t)
            if m:
                yield at, m[1], int(m[2]), int(kb[m[1]])
            m = re.search(r"\bFEW\s+(\w+), (\w+)", t)
            few += m.groups() if m else ()
            m = re.search(r"\bIMM\s+w1, KO_(\w+)", t)
            names = [m[1]] if m else few if re.search(r"\bmov\s+w1, w10\b", t) else names
            m = re.search(r"\bmov\s+(w2|w4), #(\d+)", t)
            if m:
                regs, threads = (int(m[2]), threads) if m[1] == "w2" else (regs, int(m[2]))
            if re.search(r"\bbl\s+ops_qmd\b", t) and os.path.basename(path) != "rec.s":
                for n in names or ["?"]:
                    yield at, n, regs, threads
            if re.search(r"\b(bl|ret)\b", t):
                names, regs, threads = [], None, None


def gemm_launches():
    """What gpu/spark/gemm.py starts by itself, all types and ways: (kernel, registers, threads)"""
    import random
    sys.path[:0] = [os.path.join(ROOT, "gpu", "spark")]
    import gemm
    import pace
    seen, launch = set(), gemm.Plan.launch

    def note(p, kernel, regs, shared, threads, *more, **kw):
        seen.add((kernel, regs, threads))
        return launch(p, kernel, regs, shared, threads, *more, **kw)
    gemm.Plan.launch = note
    for kind in sorted({s[0] for s in gemm.SIZES}):
        gemm.plan({v: a for a, v in pace.kernels().items()}, kind, 256, 512, 130, 1, random.Random(1))
    gemm.Plan.launch = launch
    return sorted(seen)


def planted():
    """-> how many of the launches that a card refused, or started, are taken for the other"""
    cases = (("sm120", 128, 512, False), ("sm120", 127, 512, False), ("sm120", 126, 512, True), ("sm86", 128, 512, True), ("sm86", 129, 512, False),
             ("sm90", 127, 512, False), ("sm90", 126, 512, True),
             ("sm70", 128, 512, True), ("sm70", 136, 512, False))
    return sum(fits(p, r, t) != ok for p, r, t, ok in cases)


ASK = """#include <stdio.h>
extern unsigned ops_short;
extern void enc_begin(void *graph, int kind, int dynamic);
extern void *enc_slot(int);
char image[4096], graph[4096];                                   /* a kernel of this image is one that the pack has */
__asm__(".data; .balign 8; .globl pack_images, pack_images_end; pack_images: .quad image, image + 4096; pack_images_end: .quad 0; .text");
static int ask(void *slot, unsigned regs, unsigned threads)      /* ops_qmd_x; r10d: how much is fetched ahead -> 1: it took the launch */
{
    register unsigned long r8 __asm__("r8") = threads, r9 __asm__("r9") = 9, r10 __asm__("r10") = 4096;
    void *di = slot, *si = image + 64;
    unsigned long dx = regs, cx = 0x400, ax;
    __asm__ volatile("call ops_qmd_x" : "=a"(ax), "+D"(di), "+S"(si), "+d"(dx), "+c"(cx), "+r"(r8), "+r"(r9), "+r"(r10) : : "r11", "memory", "cc");
    return !ax;
}
int main(void)
{
    void *slot;
    unsigned a[][2] = {{126, 512}, {127, 512}, {128, 512}, {129, 512}, {250, 256}, {56, 512}}, i;
    enc_begin(graph, 0, 0);
    slot = enc_slot(1);
    for (i = 0; i < 6; i++) {
        ops_short = 0;
        if (ask(slot, a[i][0], a[i][1]) != !ops_short)          /* (a launch that it doesn't take says why, the others say nothing) */
            printf("unsaid ");
        printf("%u ", ops_short);
    }
    return 0;
}
"""


def encoder(path):
    """The x86-64 encoder that this pack was linked with, asked for launches at the limit -> the ones it refuses are the right ones"""
    o = os.path.join(os.path.dirname(path), "qmd3.o")
    if not os.path.exists(o):
        return True
    sm120 = "ops_sm120" in o or "ops_sm90" in o
    with tempfile.TemporaryDirectory() as d:
        c, rest, x = (os.path.join(d, n) for n in ("ask.c", "rest.c", "ask"))
        undefined = subprocess.run(["nm", "-u", o], capture_output=True, text=True, check=True).stdout.split()[1::2]
        open(c, "w").write(ASK)
        open(rest, "w").write("".join(("int %s(void) { return 0; }\n" if s.startswith("fam_") else "char %s[4096];\n") % s for s in undefined if not s.startswith("pack_images")))
        subprocess.run(["gcc", "-w", "-O1", "-mno-red-zone", "-no-pie", "-z", "noexecstack", "-o", x, c, rest, o], check=True)
        said = subprocess.run([x], capture_output=True, text=True).stdout.split()
    want = ["0", "14", "14", "14", "0", "0"] if sm120 else ["0", "0", "0", "14", "0", "0"]
    if said != want:
        print("FAIL %s: the encoder says %s, not %s" % (o, said, want))
    return said == want


def end(bad, checked, odd, tops, unread):
    if "-v" in os.environ.get("PACKREGS", ""):
        for n, x in sorted(odd.items()):
            print("  %s: %d instructions not read" % (n, x))
    print("packregs: %d launches, %d kernels read; not read: %s" % (checked, len(tops), ", ".join(sorted(unread)) or "none"))
    for n, x in sorted(odd.items()):
        if n.startswith("sm120 "):
            print("FAIL %s: %d instructions that nobody reads here" % (n, x))
            bad += 1
    bad += len(unread)
    print("packregs:", "FAIL" if bad else "ok")
    return 1 if bad else 0


def main():
    paths = sys.argv[1:] or [SM86] + [os.path.join(ROOT, "build", "gpu", x, "tieops") for x in ("ops_sm120", "ops_sm70")]
    volta = [x for x in paths if Program(x).name() == "sm70"]
    alone = os.environ.get("XEMU_ARCH") == "sm70"
    bad = checked = 0
    if volta and not alone:
        bad += subprocess.run([sys.executable, os.path.abspath(__file__)] + volta, env=dict(os.environ, XEMU_ARCH="sm70")).returncode != 0
        paths = [x for x in paths if x not in volta]
    import xemu
    import sassdec
    table = sassdec.MacroTable(xemu.MACRO_FILES)
    own_code = sassdec.MacroTable(xemu.MACRO_FILES, ("SASS_SM120",))
    ref = Program(volta[0] if alone else SM86)
    odd, unread, tops = {}, set(), {}

    def top(names, own, pack):
        new = pack.startswith("sm120")      # (Blackwell's: in its own machine code)
        for q in (own, bw) if new else (ref, own):
            for n in names:
                if q and n in q.syms:
                    if (q, n) not in tops:
                        tops[q, n], x = highest(xemu, own_code if new else table, q.body(n))
                        if x:
                            odd[pack[:5] + " " + n] = x
                    return tops[q, n]
        return None

    absent = set(re.findall(r"^%define SM86ONLY_(\w+)", open(os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "sm120_absent.inc")).read(), re.M))

    def look(pack, what, names, regs, threads, own=None):
        nonlocal bad, checked
        if pack == "sm120" and bw and not any(n in bw.syms and n not in absent for n in names):     # (an older card's alone: its launch fails there)
            return
        checked += 1
        if not fits(pack, regs, threads):
            print("FAIL %s, %s: %d threads of %d registers: a card doesn't start it" % (pack, what, threads, regs))
            bad += 1
        t = top(names, own, pack)
        if t is None:
            unread.add(what)
        elif t > regs - 1 - spare(pack):
            print("FAIL %s, %s: asks for %d registers, names R%d" % (pack, what, regs, t))
            bad += 1

    def loose(pack, path):
        """a source file's launches with the numbers in registers"""
        n = far = 0
        for i, names, regs, threads in written(path, pack == "sm120"):
            n += 1
            where = "%s:%d" % (os.path.basename(path), i)
            if threads is None or regs is None and not fits(pack, 253, threads):
                far += 1
            elif regs is not None:
                for k in names:
                    look(pack, "%s (%s)" % (k, where), [k], regs, threads, bw)
                if not names:
                    look_fit(pack, where, regs, threads)
        if far > FROM86.get(os.path.basename(path), 0):
            print("FAIL %s, %s: %d launches whose numbers can't be read" % (pack, os.path.basename(path), far))
            bad_.append(path)
        return n

    def look_fit(pack, what, regs, threads):
        nonlocal checked
        checked += 1
        if not fits(pack, regs, threads):
            print("FAIL %s, %s: %d threads of %d registers: a card doesn't start it" % (pack, what, threads, regs))
            bad_.append(what)

    bad_ = []
    if planted():
        print("FAIL a planted launch isn't found")
        bad += 1
    bw = None
    for path in paths:
        p = Program(path)
        bad += not encoder(path)
        bw = p if p.name() in ("sm120", "sm90") else bw
        pack, n = p.name(), 0
        if pack == "sm120":              # (the row that Qwen2.5 took on December 29, 2026: 48 registers)
            t = top(["k_fused_qk_rope_gqa_bias_f16"], p, pack)
            if t is None or t < 48:
                print("FAIL a row with too few registers for Blackwell's own form of its kernel isn't found: R%s" % t)
                bad += 1
        for names, regs, threads in p.rows():
            if not names or any(x.startswith("pack_absent") for x in names):
                continue
            n += 1
            what = next((x for x in names if x.startswith(("k_", "q35_k", "ma_k"))), names[0])
            look(pack, what, names, regs, threads, p)
        print("%s: %d rows" % (pack, n))
        bad += not n
        if not p.looks():
            print("FAIL %s: no row that looks whether a prompt's rows are finite" % pack)
            bad += 1
    n = 0
    for where, k, regs, threads in () if alone else launches():
        n += 1
        if regs is None:
            print("FAIL %s: %s's numbers can't be read" % (where, k))
            bad += 1
            continue
        for pack in ("sm120",) if where.startswith("read120_") or k.startswith(("k_fx_", "k_fg_")) else ("sm86", "sm120"):       # (the Blackwell build's alone)
            look(pack, "%s (%s)" % (k, where), [k], regs, threads, bw)
    d = os.path.join(ROOT, "gpu", "bm", "kernels")
    if alone:
        loose("sm70", os.path.join(d, "sm70", "ops_pack.asm"))
        return end(bad + len(bad_), checked, odd, tops, unread)
    for path in sorted(glob.glob(os.path.join(d, "sm86", "*.inc")) + [os.path.join(d, "sm86", "ops_pack.asm")]):
        n += max(loose(pack, path) for pack in ("sm86", "sm120"))
    bad += len(bad_)
    print("%d launches that rows' writers add" % n)
    arm = re.findall(r"\.quad\s+KO_(\w+)\s*\n\s*\.word\s+(\d+), \w+, (\d+),", open(os.path.join(ROOT, "gpu", "arm64", "rows120.s")).read())
    own = Arm()
    for k, regs, threads in arm:
        look("sm120, the ARM64 engine", k, [k, "q35_" + k], int(regs), int(threads), own)
    inc = open(os.path.join(ROOT, "gpu", "arm64", "kernels120.inc")).read()
    regs, threads = (dict(re.findall(r"\b%s_(\w+), (\d+)" % x, inc)) for x in ("KR", "KB"))     # what its writers start themselves
    regs = {k: n for k, n in regs.items() if k in own.syms or "q35_" + k in own.syms}           # (the others are not in its image)
    for k in regs:
        look("sm120, the ARM64 engine's own launch", k, [k, "q35_" + k], int(regs[k]), int(threads[k]), own)
    out = list(arm_written())
    for where, k, r, t in out:
        if r is None or t is None or k == "?":
            print("FAIL %s: a launch's numbers can't be read" % where)
            bad += 1
        else:
            look("sm120, the ARM64 engine", "%s (%s)" % (k, where), [k, "q35_" + k], r, t, own)
    more = gemm_launches()
    for k, r, t in more:
        look("sm120, gpu/spark/gemm.py", k, [k, "q35_" + k], r, t, own)
    print("the ARM64 engine: %d rows, %d kernels that its writers start, %d launches written out, %d kinds in gemm.py" % (len(arm), len(regs), len(out), len(more)))
    bad += not arm or not regs or not out or not more
    return end(bad, checked, odd, tops, unread)


if __name__ == "__main__":
    sys.exit(main())
