#!/usr/bin/env python3
"""The packs' kernels under LLVM's own hazard recognizer (GCNHazardRecognizer).

RDNA leaves some hazards to software: an instruction pair the hardware runs
wrongly unless a wait stands between. LLVM's post-RA-hazard-rec pass knows
them for each chip. This gives it the kernels as we wrote them: each
instruction's record (isa.inc) is rendered as assembly, llvm-mc turns it into
LLVM's own instruction, llc reads the list as machine IR, and whatever the
pass adds is a wait we lack. Loads' waits (s_waitcnt) are another pass's: the
emulator audits those (emu.py), and waits.py on the ways that no case takes.

usage: hazards.py [--llvm DIR] [-v] [gfx11 gfx10 gfx12]
  --llvm DIR: llc's and llvm-mc's directory, LLVM 20 or newer (older ones
  don't know gfx12's scalar register hazard); also LLVM_BIN=
"""
import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.dirname(os.path.dirname(HERE))
CHIPS = {"gfx11": "gfx1101", "gfx10": "gfx1030", "gfx12": "gfx1201"}
WAVE32 = "+wavefrontsize32,-wavefrontsize64"
ADDED = re.compile(r"^\s+(S_NOP|S_WAITCNT_DEPCTR|S_WAIT\w*|S_VMEM\w*|\$\w+ = S_MOV_B32|V_MOV_B32\w*|V_NOP\w*|S_WAITCNT_\w+)\b")


def load(chip):
    """the chip's assemble, render and kernel sources"""
    d = os.path.join(KERNELS, chip, "tests")
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(chip + "_isa_check", os.path.join(d, "isa_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rec = {"gfx11": "isarec", "gfx10": "isarec10", "gfx12": "isarec12"}[chip]
    rec = importlib.import_module(rec)
    return rec.assemble, rec.render, os.path.join(KERNELS, chip, "kernels.inc")


class Llvm:
    def __init__(self, bindir, mcpu):
        self.mc, self.llc, self.mcpu = (os.path.join(bindir, "llvm-mc"), os.path.join(bindir, "llc"), mcpu)
        self.implicit = {}                              # opcode -> its implicit operands
        self.regs = {}
        self.registers()

    def insts(self, lines):
        """assembly -> [(opcode, [operands])], an operand ('r', number) or ('i', value)"""
        p = subprocess.run([self.mc, "-triple", "amdgcn-amd-amdhsa", "-mcpu=" + self.mcpu,
                            "-mattr=+wavefrontsize32,-real-true16", "-show-inst"],
                           input="\n".join(lines) + "\n", capture_output=True, text=True)
        if p.returncode:
            sys.exit("llvm-mc: " + p.stderr[:600])
        out = []
        for ln in p.stdout.splitlines():
            m = re.search(r"<MCInst #\d+ (\w+)", ln)
            if m:
                out.append((m.group(1), []))
            m = re.search(r"<MCOperand (Reg|Imm|Expr):(.*?)>+\s*$", ln)
            if m:
                k, x = m.group(1)[0].lower(), m.group(2).strip("()")
                if out[-1][0].startswith("S_MOVK") and k == "i":
                    x = str((int(x) + 0x8000) % 0x10000 - 0x8000)
                out[-1][1].append((k, x))
        return out

    def registers(self):
        """LLVM's register numbers -> machine IR names"""
        want, lines = [], []

        def add(name, n, w, ln):
            want.append("_".join("%s%d" % (name, n + i) for i in range(w)))
            lines.append(ln)
        g10 = self.mcpu.startswith("gfx10")
        for n in range(256):
            add("vgpr", n, 1, "v_mov_b32_e32 v%d, 0" % n)
            for w, a, b in ((2, "b64", "dwordx2"), (3, "b96", "dwordx3"), (4, "b128", "dwordx4")):
                if n + w <= 256:
                    add("vgpr", n, w, "global_load_%s v[%d:%d], v0, s[0:1]" % (b if g10 else a, n, n + w - 1))
            if n + 8 <= 256 and not g10:
                add("vgpr", n, 8, "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]" % (
                    n, n + 7, (n + 8) % 240, (n + 8) % 240 + 3, (n + 16) % 240, (n + 16) % 240 + 3, n, n + 7)
                    if self.mcpu.startswith("gfx11") else "v_mov_b32_e32 v0, 0")
                if not self.mcpu.startswith("gfx11"):
                    want.pop()
                    lines.pop()
        for n in range(106):
            add("sgpr", n, 1, "s_mov_b32 s%d, 0" % n)
            if n % 2 == 0 and n + 2 <= 106:
                add("sgpr", n, 2, "s_mov_b64 s[%d:%d], 0" % (n, n + 1))
            for w, a, b in ((4, "b128", "dwordx4"), (8, "b256", "dwordx8"), (16, "b512", "dwordx16")):
                if n % 4 == 0 and n + w <= 106:
                    add("sgpr", n, w, "s_load_%s s[%d:%d], s[0:1], 0" % (b if g10 else a, n, n + w - 1))
        for r, name in (("vcc_lo", "vcc_lo"), ("vcc_hi", "vcc_hi"), ("exec_lo", "exec_lo"), ("exec_hi", "exec_hi"),
                        ("m0", "m0"), ("null", "sgpr_null")) + tuple(("ttmp%d" % i, "ttmp%d" % i) for i in range(16)):
            want.append(name)
            lines.append("s_cmp_eq_u32 %s, 0" % r)
        want += ["vcc", "exec"]
        lines += ["s_cmp_eq_u64 vcc, 0", "s_cmp_eq_u64 exec, 0"]
        want.append("src_scc")
        lines.append("s_cmp_eq_u32 src_scc, 0" if not g10 else "s_cmp_eq_u32 scc, 0")
        for name, (_, ops) in zip(want, self.insts(lines)):
            self.regs[int(ops[0][1])] = "$" + name
        self.regs[0] = "$noreg"

    def run_llc(self, mir):
        return subprocess.run([self.llc, "-march=amdgcn", "-mcpu=" + self.mcpu, "-mattr=" + WAVE32,
                               "-run-pass=post-RA-hazard-rec", "-x", "mir", "-o", "-", "-"],
                              input=mir, capture_output=True, text=True)

    def names(self, real):
        """the pseudo instruction code generation has for llvm-mc's real one"""
        base = re.sub(r"_(gfx\w+|vi|ci|si)$", "", real)
        base = re.sub(r"_(gfx\d+)$", "", base)
        cand = [base]
        n = base
        for a, b in (("_B512", "_DWORDX16"), ("_B256", "_DWORDX8"), ("_B128", "_DWORDX4"), ("_B96", "_DWORDX3"),
                     ("_B64", "_DWORDX2"), ("_B32", "_DWORD")):
            if a in n and n.startswith("S_LOAD"):
                cand.append(n.replace(a, b))
        cand += [c.replace("_NUM_F32", "_F32") for c in cand if "_NUM_F32" in c]
        cand += [c + "_e64" for c in cand] + [c[:-4] for c in cand if c.endswith("_e64")]
        cand.append(real)
        return cand

    def text(self, op, ops, imp, target=None):
        """one machine IR instruction: the definitions first (llc says how many)"""
        nd = self.defs[op]
        o = []
        for i, (k, v) in enumerate(ops):
            if target is not None and k != "r":
                o.append("%%bb.%d" % target)
            elif k == "r":
                o.append(self.regs[int(v)])
            else:
                o.append(v)
        for t in self.tied.get(op, ()):
            o[t[1]] = o[t[0]]
        return "    %s%s %s" % (", ".join(o[:nd]) + " = " if nd else "", op, ", ".join(o[nd:] + imp))

    defs, tied = {}, {}

    def learn(self, real, ops, branch):
        """how machine IR writes this instruction: name, definitions, implicit
        operands, found by asking llc"""
        if real in self.implicit:
            return self.implicit[real]
        errs = []
        for name in self.names(real):
            for nd in (1, 0, 2):
                imp = []
                for _ in range(8):
                    self.defs[name] = nd
                    try:
                        ln = self.text(name, ops, imp, 1 if branch else None)
                    except KeyError as e:
                        sys.exit("%s: no name for register %s" % (real, e))
                    p = self.run_llc("---\nname: t\nbody: |\n  bb.0:\n%s\n  bb.1:\n    S_ENDPGM 0\n...\n" % ln)
                    if p.returncode == 0:
                        self.implicit[real] = (name, imp)
                        return name, imp
                    m = re.search(r"missing implicit register operand '([^']+)'", p.stderr)
                    if not m:
                        errs.append(ln.strip() + ": " + next((x for x in p.stderr.splitlines() if x), "?"))
                        break
                    imp = imp + [m.group(1)]
        sys.exit("machine IR for %s:\n%s" % (real, "\n".join(errs)))

    def hazards(self, recs, render, start, end):
        """the waits LLVM adds to the kernel in [start, end): [(record, wait)]"""
        rs = [r for r in recs if start <= r.pc < end]
        insts = self.insts([render(r) for r in rs])
        if len(insts) != len(rs):
            # a record that renders as several instructions, or none
            insts, keep = [], []
            for r in rs:
                for x in self.insts([render(r)]):
                    insts.append(x)
                    keep.append(r)
            rs = keep
        pcs = {}
        for i, r in enumerate(rs):
            pcs.setdefault(r.pc, i)
        heads, target = {0}, {}
        for i, (r, (op, ops)) in enumerate(zip(rs, insts)):
            if op.startswith(("S_BRANCH", "S_CBRANCH")):
                target[i] = pcs[r.items[0].value]
                heads |= {target[i], i + 1}
        blocks = {h: n for n, h in enumerate(sorted(heads))}
        out = ["---", "name: k", "body: |"]
        want = []
        for i, (op, ops) in enumerate(insts):
            if i in blocks:
                out.append("  bb.%d:" % blocks[i])
            br = op.startswith(("S_BRANCH", "S_CBRANCH"))
            name, imp = self.learn(op, ops, br)
            out.append(self.text(name, ops, imp, blocks.get(target.get(i))))
            want.append(name)
        if len(insts) in blocks:
            out.append("  bb.%d:\n    S_ENDPGM 0" % blocks[len(insts)])
            want.append("S_ENDPGM")
        out += ["...", ""]
        p = self.run_llc("\n".join(out))
        if p.returncode:
            sys.exit("llc: " + p.stderr[:800])
        got, body = [], False
        for ln in p.stdout.splitlines():
            if ln.startswith("body:"):
                body = True
            elif body and re.match(r"^\s{4}\S", ln) and not re.match(r"^\s+(liveins|successors|;|bb\.)", ln):
                m = re.match(r"^\s+(?:[^=]*= )?(?:nofpexcept |frame-\w+ )*([A-Z]\w+)", ln)
                got.append((m.group(1), ln.strip()))
        found, i = [], 0
        for op, ln in got:
            if i < len(want) and op == want[i]:
                i += 1
                continue
            found.append((rs[min(i, len(rs) - 1)], ln))
        if i != len(want):
            sys.exit("lost track of llc's output at %s" % want[i])
        return found


def find(given):
    for c in (given, os.environ.get("LLVM_BIN"), "/usr/lib/llvm-20/bin", "/usr/lib/llvm-21/bin",
              "/opt/homebrew/opt/llvm/bin"):
        if c and os.path.exists(os.path.join(c, "llc")):
            return c
    p = shutil.which("llc")
    if p:
        return os.path.dirname(os.path.realpath(p))
    sys.exit("hazards: llc not found (LLVM_BIN=...)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chips", nargs="*", default=list(CHIPS))
    ap.add_argument("--llvm")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    d = find(a.llvm)
    v = subprocess.run([os.path.join(d, "llc"), "--version"], capture_output=True, text=True).stdout
    v = re.search(r"version (\d+)", v)
    if not v or int(v.group(1)) < 20:
        sys.exit("hazards: %s is older than LLVM 20" % d)
    bad = 0
    for chip in a.chips:
        assemble, render, src = load(chip)
        code, (recs, syms) = assemble(src)
        ll = Llvm(d, CHIPS[chip])
        # a kernel: from its code (a KD's second symbol) to the next descriptor
        kds = sorted(p for n, p in syms.items() if n.endswith("_kd"))
        n = 0
        for name, kd in sorted(((n, p) for n, p in syms.items() if n.endswith("_kd")), key=lambda x: x[1]):
            end = min([p for p in kds if p > kd], default=len(code))
            got = ll.hazards(recs, render, kd, end)
            n += 1
            if got:
                bad += 1
                print("[FAIL] %s %s: LLVM adds %d waits" % (chip, name, len(got)))
                for r, ln in got[:None if a.v else 4]:
                    print("    %s   before %04x %s" % (ln, r.pc - kd, render(r)))
        bad += not n
        print("%s: %d kernels under LLVM %s's hazard recognizer for %s" % (chip, n, v.group(1), CHIPS[chip]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
