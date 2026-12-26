#!/usr/bin/env python3
"""test_fmnmx_imm.py -- no FMNMX (FMAX / FMIN) of the sm86 pack reads a
register less than 5 cycles after the immediate MOV that wrote it, and nothing
reads an FMNMX's result less than 6 cycles after it.

A GA102 needs 5 issue cycles between the two, the distance the SM120 build
already keeps (00-engine/PORTING_SM120.md 3.2): at 4 the FMNMX sometimes read
what the register held before. upstream's k_ple_gate_bcast clamped with
max(|s|, 1e-6) 4 cycles after the MOV of the 1e-6, and Qwen4's logits with a
PLE table differed from one fresh run to the next.

An AD104 read registers' old values 4 to 5 cycles after the FMNMX that wrote
them (kq128.inc). Upstream's prompt attention, norms and quantizers read some
5 cycles after; scripts/gpu/fmnmx_stalls.py adds the cycle when they are built,
and is held here to have left none, and to have changed stall counts alone.

The images are the ones scripts/gpu/ops.sh links, in their sm86 build:
upstream's dense, qwen35-moe (q35_*) and multi-arch (ma_*) kernels and the
pack's own (gpu/bm/kernels/sm86/ops_pack.asm). Every path from each immediate
MOV is walked (fall-through and branch targets), each instruction issuing
`stall` cycles after the one before, until the register is written again.
A site fails the test if the pack can launch its kernel: the kernel is the
pack's own, or the pack names it.

  test_fmnmx_imm.py [--all]     (--all: the sites in the other kernels too;
                                 needs nasm, make, awk, python3)
Exit status 1 on any site in a kernel the pack launches."""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "00-engine", "tools", "sass-toolchain"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu"))
import elfimg  # noqa: E402
import fmnmx_stalls  # noqa: E402
from codec import decode  # noqa: E402
from hazards import operands  # noqa: E402

NEED = 5                        # cycles from an immediate MOV to an FMNMX reading it
IMM_MOV = 0xff000424            # isa.py: IMAD.MOV.U32 Rd, RZ, RZ, imm32 (S_MOV_I)


def undefined(path):
    """Names an ELF64 relocatable object refers to and does not define."""
    b = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", b, 0x3a)
    secs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    out = set()
    for s in secs:
        if s[1] != 2:                   # SHT_SYMTAB
            continue
        stroff = secs[s[6]][4]
        for j in range(s[5] // 24):
            name, _, _, shndx = struct.unpack_from("<IBBH", b, s[4] + j * 24)
            if shndx == 0 and name:
                e = b.index(b"\0", stroff + name)
                out.add(b[stroff + name:e].decode())
    return out


def build(tmp):
    """The four upstream kernel objects and the pack's, as scripts/gpu/ops.sh
    builds them -> [(object, symbol prefix in the pack)], the pack's object"""
    sm86 = os.path.join(tmp, "00-engine", "kernels", "sm86")
    shutil.copytree(os.path.join(ROOT, "00-engine", "kernels", "sm86"), sm86,
                    ignore=shutil.ignore_patterns("build"))
    tool = lambda name, *args: subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", name)] + list(args), check=True,
                                              stdout=subprocess.DEVNULL)
    tool("kv_group.py", os.path.join(sm86, "qwen35-moe"))
    tool("kq_tail.py", os.path.join(sm86, "dense"))
    objs = []
    for sub, names, prefix in (("dense", ["kernels_sm86.o"], ""), ("qwen35-moe", ["kernels.o"], "q35_"),
                               ("multi-arch", ["kernels_sm86.o", "kernels_moe.o"], "ma_")):
        d = os.path.join(sm86, sub)
        subprocess.run(["make", "-s", "-C", d] + ["build/" + n for n in names], check=True)
        for n in names:
            path = os.path.join(d, "build", n)
            shutil.copy(path, path + ".up")
            fmnmx_stalls.fix(path)
            objs.append((path, prefix))
    pack = os.path.join(tmp, "ops_pack.o")
    tool("kq_macros.py", os.path.join(sm86, "dense"), os.path.join(tmp, "kq_macros.inc"))
    tool("flash_tiles.py", os.path.join(sm86, "qwen35-moe"), os.path.join(tmp, "flash4w.inc"))
    inc = [tmp, os.path.join(ROOT, "gpu", "bm", "runtime", "ops"), os.path.join(ROOT, "gpu", "bm", "kernels", "sm86"),
           os.path.join(sm86, "dense"), os.path.join(sm86, "qwen35-moe"), os.path.join(ROOT, "gpu", "upstream", "shared")]
    subprocess.run(["nasm", "-Werror", "-f", "elf64"] + ["-I" + i + "/" for i in inc] +
                   ["-o", pack, os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "ops_pack.asm")], check=True)
    return objs, pack


def scan(obj):
    """-> [(kernel, MOV's offset in it, FMNMX's, register, cycles)] of an
    object's SASS image"""
    data, syms = elfimg.load(obj)
    starts = sorted((a, n) for n, a in syms.items() if n.startswith("k_") and "." not in n)
    if not starts:
        return [], set()
    code = {}
    for pc in range(starts[0][0], len(data) - 15, 16):
        try:
            code[pc] = decode(int.from_bytes(data[pc:pc + 16], "little"), pc, "SM86")
        except ValueError:
            pass                        # tables and padding: no path goes through them

    def kernel(pc):
        best = None
        for a, n in starts:
            if a > pc:
                break
            best = (a, n)
        return best

    found = []
    for pc, mov in sorted(code.items()):
        if mov.form.name != "IMAD.MOV.U32" or mov.form.base & 0xffffffff != IMM_MOV or mov.values["D"] == 255:
            continue
        bit = 1 << mov.values["D"]
        todo = [(pc + 16, max(mov.control.stall, 1))]
        seen = set()
        while todo:
            at, dist = todo.pop()
            ins = code.get(at)
            if ins is None or dist >= NEED or (at, dist) in seen:
                continue
            seen.add((at, dist))
            e = operands(ins)
            if ins.form.name == "FMNMX" and e.reads & bit and ins.guard != 15:
                base, name = kernel(pc)
                found.append((name, pc - base, at - base, mov.values["D"], dist))
            if e.writes & bit and ins.guard == 7:
                continue                # written again in every lane
            nxt = dist + max(ins.control.stall, 1)
            if ins.form.name == "BRA" and ins.guard != 15:
                todo.append((ins.branch_target(), nxt))
            if ins.form.name in ("BRA", "EXIT") and ins.guard == 7:
                continue
            todo.append((at + 16, nxt))
    return sorted(set(found)), {n for _, n in starts}


def results(obj):
    """-> one line for each result read early, and for each change fix() made
    but to a stall count (bits 105..108)"""
    data, syms = elfimg.load(obj)
    code, starts = fmnmx_stalls.code_of(data, syms)

    def where(pc):
        a, n = max(x for x in starts if x[0] <= pc)
        return "%s+%#x" % (n, pc - a)
    out = ["%s reads an FMNMX's result (%s) %d cycles after it (needs %d)" % (where(at), where(pc), dist, fmnmx_stalls.NEED)
           for pc, at, _, dist in fmnmx_stalls.early(code)]
    raised = 0
    if os.path.exists(obj + ".up"):
        up = open(obj + ".up", "rb").read()
        new = open(obj, "rb").read()
        base = fmnmx_stalls.rodata_at(up)
        if len(up) != len(new) or up[:base] != new[:base] or up[base + len(data):] != new[base + len(data):]:
            out.append("%s: changed outside its kernels" % obj)
        old = up[base:base + len(data)]
        for pc in range(0, len(data) - 15, 16):
            if old[pc:pc + 16] != data[pc:pc + 16]:
                a, b = (int.from_bytes(x[pc:pc + 16], "little") for x in (old, data))
                raised += 1
                if (a ^ b) & ~(15 << 105) or not a >> 105 & 15 < b >> 105 & 15 <= fmnmx_stalls.MAX_STALL:
                    out.append("%s: more than a stall count changed" % where(pc))
    return out, raised


def main():
    show_all = "--all" in sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        objs, pack = build(tmp)
        named = undefined(pack)
        sites = []
        total = raised = 0
        late = []
        for obj, prefix in objs + [(pack, None)]:
            lines, n = results(obj)
            late += lines
            raised += n
            found, kernels = scan(obj)
            total += len(kernels)
            for name, mov, rd, reg, dist in found:
                launched = prefix is None or prefix + name in named
                sites.append((launched, (prefix or "") + name, mov, rd, reg, dist))
    bad = [s for s in sites if s[0]]
    for launched, name, mov, rd, reg, dist in sorted(sites, key=lambda s: (not s[0],) + s[1:]):
        if launched or show_all:
            print("%s %s: FMNMX at +%#x reads R%d %d cycles after its immediate MOV at +%#x (needs %d)"
                  % ("FAIL" if launched else "note (not launched by the pack)", name, rd, reg, dist, mov, NEED))
    for line in late:
        print("FAIL " + line)
    print("%s test_fmnmx_imm: %d kernels, %d sites in kernels the pack launches, %d in others; %d results read early, "
          "%d stalls raised at the build" % ("FAIL" if bad or late else "PASS", total, len(bad), len(sites) - len(bad),
                                             len(late), raised))
    return 1 if bad or late else 0


if __name__ == "__main__":
    sys.exit(main())
