#!/usr/bin/env python3
"""audit_exact.py -- the exact rows' kernels (gpu/bm/kernels/sm86/exact_*.inc)
under upstream's SM86 emulator audit (00-engine/tools/sass-toolchain/
sm86_emu.py, #507), the rules upstream's #508 fixed the dense kernels by:

  static: every fixed-latency result (a MOV from c[0x0]: 6 cycles; IMAD.WIDE,
    I2F, IDP4A: 5; other ALU: 4; INT_LAT if given) and every predicate (13
    cycles to a guard or select) against its first reader on every path from
    its producer (fall-through and branch targets), over the whole image
  dynamic: test_xmath, test_xrows, test_xattn, test_xheads, test_xmoe, test_xk64, test_xgptoss, test_xmamba, test_xnmoe, test_xink, test_x35, test_xelem, test_x4, test_x4i and test_xsteer's cases, plus k_x_copy, (--only: test_xgemma,
    test_gemma_fast and test_xmuse's too), run on
    sm86_emu with every hazard collected (memory-op sources: a scoreboard wait,
    no window), each case still checked byte for byte against the reference

  audit_exact.py [--int-lat N] [--jobs N] [--static-only | --only test_x35,.. | --part NAME]
--jobs: a launch's CTAs shared among N processes (default: the computer's cores), each on its own copy of the memory, as the
CTAs of a launch are apart on a card; hazards, advisories and coverage are those of all of them.  A launch with an atomic runs in one.
--part: a share of the dynamic cases (PARTS below; gpu.yml runs each in a job of its own), after the static pass.
Exit status 1 on any hazard site or a failed case."""
import argparse
import bisect
import hashlib
import os
import pickle
import sys
import tempfile
import time
import traceback

import numpy as np

import xtest
import cover
import xemu

sys.path.insert(0, os.path.join(xtest.ROOT, "00-engine", "tools", "sass-toolchain"))
import sm86_emu as emu  # noqa: E402
from sm86_macros import ctrl_fields  # noqa: E402

SRC = ('%include "exact_kernels.inc"\n%include "exact_gemm.inc"\n'
       '%include "exact_attn.inc"\n%include "exact_attnb.inc"\n%include "exact_attnd.inc"\n%include "exact_attnp.inc"\n%include "exact_cv.inc"\n%include "exact_cv5.inc"\n%include "exact_rope.inc"\n'
       '%include "exact_scale.inc"\n%include "exact_tail.inc"\n%include "exact_moe.inc"\n%include "exact_gemmg.inc"\n%include "exact_gemvg.inc"\n%include "exact_q35.inc"\n%include "exact_delta35.inc"\n%include "exact_attn35b.inc"\n%include "exact_q4.inc"\n'
       '%include "exact_heads.inc"\n%include "heads_fast.inc"\n%include "heads_long.inc"\n%include "heads_long256.inc"\n%include "q4_attn.inc"\n%include "heads_wide.inc"\n%include "exact_gemmt.inc"\n%include "exact_gemvt.inc"\n%include "exact_gemvr.inc"\n%include "exact_q5r.inc"\n%include "exact_gptoss.inc"\n%include "exact_gemms.inc"\n%include "exact_gemmw.inc"\n%include "exact_gemml.inc"\n%include "exact_elem.inc"\n%include "exact_gemmn.inc"\n%include "gemma_tile.inc"\n'
       '%include "gemma_kernels.inc"\n%include "gemma_attn.inc"\n%include "gemma_attnb.inc"\n%include "gemma_fast.inc"\n%include "gemma_wide.inc"\n%include "gemma_long.inc"\n%include "gemma_moe.inc"\n%include "gemma_mix.inc"\n%include "gemma_route.inc"\n%include "muse_kernels.inc"\n%include "exact_attn35q.inc"\n%include "exact_attnc.inc"\n%include "exact_dot4.inc"\n'
       '%include "exact_mamba.inc"\n%include "exact_scanp.inc"\n%include "exact_nmoe.inc"\n%include "exact_ink.inc"\n%include "ink_fast.inc"\n')
MACROS = emu.MACRO_FILES + [os.path.join(xtest.ROOT, "gpu", "bm", "kernels", "sm86", "exact_ext.inc"),
                            os.path.join(emu.DENSE, "..", "qwen35-moe", "sass_qwen35_ext.inc")]
MADE = []
# test_xattn takes longer than all the others together: its heads of 64 (the groups named *_h64) are a share
# of their own, and so are test_xheads's groups of the wide attention (attnq*). A module of the whole run that is
# in none, or in two, stops every run
PARTS = {"attn": ["test_xattn"], "attn64": [], "q35": ["test_x35", "test_xelem"],
         "experts": ["test_xmoe", "test_xgptoss", "test_xnmoe", "test_xink"],
         "heads": ["test_xheads", "test_xk64"], "wide": [],
         "rest": ["test_xrows", "test_xmath", "test_xmamba", "test_x4", "test_x4i", "test_xsteer"]}


def extend(cta):
    """The register forms upstream's emulator does not have (exact_ext.inc), as xemu runs them."""
    known = cta.regs_of
    mine = {"S_PRMT_R": 3, "S_IMIN_U32_R": 2, "S_IMAX_S32_R": 2, "S_SHF_R_U32_R": 2}

    def regs_of(self, ins):
        if ins.name in mine and not hasattr(cta, "_up" + ins.name):
            return [(ins.args[1], 1)], [(ins.args[2 + i], 1) for i in range(mine[ins.name])], None, None
        if ins.name == "S_ATOMG_INC_GPU":
            return [(ins.args[1], 1)], [(ins.args[2], 2), (ins.args[3], 1)], None, None
        return known(self, ins)
    cta.xS_ATOMG_INC_GPU = cta.xS_ATOMG_E_INC_STRONG_GPU
    for n in mine:
        if hasattr(cta, "x" + n):
            setattr(cta, "_up" + n, True)
        else:
            setattr(cta, "x" + n, getattr(xemu.Cta, "x" + n))
    cta.regs_of = regs_of
    s2r = cta.xS_S2R

    def xS_S2R(self, w, a, g):
        if a[2] == 0x03:                 # SR_VIRTID: SM 0
            return self.setr(w, a[1], np.zeros(emu.WARP, np.uint32), g)
        return s2r(self, w, a, g)
    cta.xS_S2R = xS_S2R


extend(emu.Cta)


def kernels(src, defines=()):
    code, syms = xemu.assemble(src, defines, extra_inc=[xtest.HERE + "/"])
    k = emu.Kernels(code, syms, MACROS, collect=True)
    k.of, k.raw, k.cover = (src, tuple(defines)), code, cover.on(code)
    MADE.append(k)
    return k


class Kept:
    """What a share of the cases came to in an earlier run (scripts/gpu/xemu/memo.py), while these are as they were: the bytes
    of each kernel that it ran, in the image it was in; the Python that it is made of; the files that it opened."""

    def __init__(self, *settings):
        import memo
        self.memo, self.images, self.launched, self.opened, self.odd = memo, {}, set(), set(), False
        self.settings = settings
        if memo.on():
            sys.addaudithook(self.hook)

    def hook(self, event, args):
        if event == "open" and isinstance(args[0], str):
            p = os.path.realpath(args[0])
            if p.startswith(xtest.ROOT + os.sep) and not p.startswith(xtest.BUILD) and not p.endswith((".py", ".pyc")):
                self.opened.add(os.path.relpath(p, xtest.ROOT))
        elif event == "subprocess.Popen" and os.path.basename(str(args[0])) not in ("nasm", "cc", "nm"):
            self.odd = True                 # (another program: what it reads isn't known)

    def shas(self, src, defines, code=None, syms=None):
        """{name: hash} of an image's kernels"""
        if (src, defines) not in self.images:
            if code is None:
                code, syms = xemu.assemble(src, defines, extra_inc=[xtest.HERE + "/"])
            own = sorted((o, n) for n, o in syms.items() if "." not in n)
            ends = sorted({o for o, _ in own} | {len(code)})
            self.images[src, defines] = {n: hashlib.sha256(code[o:next((e for e in ends if e > o), len(code))]).hexdigest() for o, n in own}
        return self.images[src, defines]

    def files(self, names):
        out = {}
        for f in names:
            try:
                with open(os.path.join(xtest.ROOT, f), "rb") as g:
                    out[f] = hashlib.sha256(g.read()).hexdigest()
            except OSError:
                out[f] = None
        return out

    def key(self, mod, names):
        ref = os.path.join(xtest.ROOT, "tests", "exact", "ref")
        import replay
        m = self.memo.sources(mod.__file__, xtest.__file__, replay.__file__, emu.__file__)
        m.update(self.files([os.path.relpath(__file__, xtest.ROOT)] + [os.path.relpath(f, xtest.ROOT) for f in MACROS] +
                            sorted(os.path.relpath(os.path.join(d, f), xtest.ROOT) for d, _, fs in os.walk(ref) for f in fs if f.endswith((".c", ".h")))))
        return self.memo.key("audit 1", mod.__name__, list(names), self.settings, sorted(m.items()))

    def get(self, mod, names):
        v = self.memo.get(self.key(mod, names)) if self.memo.on() and not os.environ.get("KERNEL_COVER") else None
        if v and all(self.shas(*of).get(n) == h for of, n, h in v["kernels"]) and self.files(v["files"]) == v["files"]:
            return v
        return None

    def put(self, mod, names, v):
        if self.memo.on() and not self.odd:
            # (and what they branch to: every kernel of those images that an instruction ran of)
            of = {(k, n) for k, n in self.launched} | {(k, n) for k in {k for k, _ in self.launched} for n in {n for n, _ in v["ran"]} if n in k.syms}
            v["kernels"] = [(k.of, n, self.shas(*k.of, k.raw, k.syms).get(n)) for k, n in of]
            v["files"] = self.files(sorted(self.opened))
            if all(h for _, _, h in v["kernels"]):
                self.memo.put(self.key(mod, names), v)


KEPT = None


def static(k):
    """[(pc, line)] of every fixed-latency register or predicate read sooner
    than its producer's latency on some path."""
    out = []
    for pc in sorted(k.code):
        ins = k.code[pc]
        if ins.name in ("?", "S_END_KERNEL") or ins.name.startswith(emu.VAR_PREFIX) or "MMA" in ins.name:
            continue
        d, _, pd, _ = emu.Cta.regs_of(None, ins)
        regs = set(emu.Cta.expand(d))
        lat = emu.latency(ins.name)
        jobs = [(r, lat, False) for r in regs]
        if pd is not None and pd != 7:
            jobs.append((pd, emu.LAT_PRED, True))
        for r, need, is_p in jobs:
            for (rpc, dist, how) in walk(k, pc, r, need, is_p):
                out.append((rpc, "%s at %#x (%s %s): %s%d read %d cycles after %s at %#x %s(needs %d)" % (
                    k.sym_of(rpc), rpc, k.code[rpc].name, k.code[rpc].args[1:-1], "P" if is_p else "R", r,
                    dist, ins.name, pc, how, need)))
    return out


def static_ctrl(k):
    """[(pc, line)]: a stall above 11 without the yield form, a 2- or
    4-register operand off its alignment, a wait on a scoreboard the
    instruction just before set with stall 1 (straight-line only)."""
    out = []
    for pc in sorted(k.code):
        ins = k.code[pc]
        if ins.name in ("?", "S_END_KERNEL"):
            continue
        stall, yld, wr, rd, wait = ctrl_fields(ins.ctrl)
        msg = []
        if stall > 11 and yld:
            msg.append("stall %d without yield" % stall)
        d, s, _, _ = emu.Cta.regs_of(None, ins)
        for r, n in d + s:
            if r is not None and not emu._rz(r) and n > 1 and r % n:
                msg.append("R%d: a %d-register operand off its alignment" % (r, n))
        prev = k.code.get(pc - 16)
        if prev is not None and prev.name != "?" and wait:
            pst, _, pwr, prd, _ = ctrl_fields(prev.ctrl)
            for sb in (pwr, prd):
                if sb != 7 and wait >> sb & 1 and max(pst, 1) < 2:
                    msg.append("waits on scoreboard %d set 1 cycle before (%s at %#x)" % (sb, prev.name, pc - 16))
        for m in msg:
            out.append((pc, "%s at %#x (%s): %s" % (k.sym_of(pc), pc, ins.name, m)))
    return out


def walk(k, start, r, need, is_p):
    """Readers of r (a register, or a predicate) within `need` cycles of the
    instruction at start, on every path."""
    found = []
    seen = set()
    todo = [(start + 16, ctrl_fields(k.code[start].ctrl)[0] or 1, "")]
    if k.code[start].name == "S_BRA" or k.code[start].name == "S_EXIT":
        return found
    while todo:
        pc, dist, how = todo.pop()
        if dist >= need or (pc, dist) in seen:
            continue
        seen.add((pc, dist))
        ins = k.code.get(pc)
        if ins is None or ins.name in ("?", "S_END_KERNEL"):
            continue
        dsts, srcs, pd, ps = emu.Cta.regs_of(None, ins)
        if is_p:
            reads = (ins.pred & 7) == r or (ps is not None and (ps & 7) == r)
        else:
            reads = r in emu.Cta.expand(srcs)
        if reads:
            found.append((pc, dist, how))
        stall = max(ctrl_fields(ins.ctrl)[0], 1)
        if not is_p and r in emu.Cta.expand(dsts) and ins.pred == 7:
            continue                    # overwritten in every lane
        if ins.name == "S_EXIT" and ins.pred == 7:
            continue
        if ins.name == "S_BRA":
            todo.append((ins.target, dist + stall, how + "via %#x " % pc))
            if ins.pred == 7:
                continue
        todo.append((pc + 16, dist + stall, how))
    return found


def top(k, pc):
    """The kernel (a top-level symbol) an image offset is in."""
    if "_top" not in k.__dict__:
        k._top = [(o, n) for o, n in k.rsyms if "." not in n]
        k._tops = [o for o, _ in k._top]
    i = bisect.bisect_right(k._tops, pc)
    return k._top[i - 1][1] if i else None


def say(k, name):
    """what a launch has reached, for scripts/gpu/xemu/ways.py (KERNEL_COVER)"""
    if k.cover:
        k.cover.said(k.syms[name])


def share(jobs, ran, atomics):
    """emu.Kernels.launch in `jobs` processes.  ran: the coverage set, atomics: a list that an atomic's exec adds to"""
    import replay
    whole, takes = emu.Kernels.launch, {}

    def launch(self, name, grid, block, params, mem, shmem=0x400, regs=255, ctas=None, audit=True):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        order = ctas if ctas is not None else [(x, y, z) for z in range(gz) for y in range(gy) for x in range(gx)]

        def run(part):
            return whole(self, name, grid, block, params, mem, shmem, regs, part, audit)

        def alone():
            t = time.monotonic()
            st = run(order)
            say(self, name)
            takes[name] = (time.monotonic() - t) / max(len(order), 1)
            return st
        n = min(jobs, len(order))
        # (a process costs about as much as a small launch; a kernel's first one is taken for a large one)
        KEPT.launched.add((self, name))
        if n < 2 or takes.get(name, 9) * len(order) < 0.5:
            return alone()
        sys.stdout.flush()
        kids, got, t = [], [], time.monotonic()
        for i in range(n):
            part = order[len(order) * i // n:len(order) * (i + 1) // n]
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r)
                hz, adv, was, err, s1, t = dict(self.hazards), dict(self.advisories), set(ran), None, None, time.monotonic()
                del atomics[:]
                with replay.Own(mem) as own:
                    try:
                        s1 = run(part)
                        if not atomics:         # (else all of it runs again)
                            say(self, name)
                    except BaseException as e:
                        err = "%s: %s" % (type(e).__name__, e)
                with os.fdopen(w, "wb") as p:
                    pickle.dump((s1, own.changed(), bool(atomics), ran - was, [x for x in self.hazards.items() if x[0] not in hz],
                                 [x for x in self.advisories.items() if x[0] not in adv], err, (time.monotonic() - t) / len(part)), p, 5)
                os._exit(0)
            os.close(w)
            kids.append((pid, r))
        for pid, r in kids:
            with os.fdopen(r, "rb") as p:
                b = p.read()
            os.waitpid(pid, 0)
            got.append(pickle.loads(b) if b else (None, [], False, (), (), (), "a process of the audit ended early", 0))
        if any(g[2] for g in got):              # an atomic: all of it again, in one (this memory is as it was)
            return alone()
        takes[name] = max(g[7] for g in got)
        st = {"insns": 0, "cycles": 0}
        for s1, changed, _, seen, hz, adv, err, _ in got:
            if err:
                raise RuntimeError(err)
            replay.Own.put(mem, changed)
            ran.update(seen)
            for k, v in hz:
                self.hazards.setdefault(k, v)
            for k, v in adv:
                self.advisories.setdefault(k, v)
            st = {"insns": st["insns"] + s1["insns"], "cycles": max(st["cycles"], s1["cycles"])}
        return st
    emu.Kernels.launch = launch


def side_by_side(jobs, todo, one, ran, made):
    """one(*item) for each item, `jobs` of them at a time, each in a process of its own; its words come out whole, and its
    kernels' hazards and advisories and the coverage are added to ours.  -> whether every one returned 0"""
    ok, going, left = True, {}, []
    if jobs < 2:
        return all([one(*x) == 0 for x in todo])
    for x in todo:
        v = KEPT.get(*x)
        if not v:
            left.append(x)
            continue
        sys.stdout.write(v["words"])
        print("(kept from an earlier run: %s %s, the same kernels and the same test)" % (x[0].__name__, " ".join(x[1])))
        ran.update(v["ran"])
        made[0].hazards.update(v["hz"])
        made[0].advisories.update(v["adv"])
    # (the images that a module's groups share are made once, ahead of the processes)
    for mod in dict.fromkeys(m for m, _ in left):
        if hasattr(mod, "kern"):
            mod.kern()
    xtest.ref()
    while left or going:
        while left and len(going) < jobs:
            x = left.pop(0)
            sys.stdout.flush()
            out, back = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile()
            began, pid = time.monotonic(), os.fork()
            if pid == 0:
                rc = 1
                KEPT.launched.clear()
                ran.clear()                     # (this process's copy: what this share runs itself)
                try:
                    os.dup2(out.fileno(), 1)
                    os.dup2(out.fileno(), 2)
                    rc = one(*x)
                    # (by its whole line: two images can have the same words at the same place)
                    hz = {(pc, line): line for k in made for (pc, _), line in k.hazards.items()}
                    adv = {(pc, line): line for k in made for (pc, _), line in k.advisories.items()}
                    pickle.dump((rc, hz, adv, ran), back, 5)
                    back.flush()
                    if rc == 0:
                        sys.stdout.flush()
                        out.seek(0)
                        KEPT.put(*x, {"words": out.read(), "hz": hz, "adv": adv, "ran": ran})
                except BaseException:
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(0)
            going[pid] = x, out, back, began
        pid, st = os.wait()
        x, out, back, began = going.pop(pid)
        out.seek(0)
        sys.stdout.write(out.read())
        if time.monotonic() - began > 60:
            print("(%s %s took %.0f s)" % (x[0].__name__, " ".join(x[1]), time.monotonic() - began))
        back.seek(0)
        b = back.read()
        if not b:
            print("FAIL %s %s: its process ended early" % (x[0].__name__, " ".join(x[1])))
            ok = False
            continue
        rc, hz, adv, seen = pickle.loads(b)
        ok &= rc == 0
        ran.update(seen)
        made[0].hazards.update(hz)
        made[0].advisories.update(adv)
    return ok


def k_x_copy(k):
    ok = True
    for n in (1, 255, 256, 700):
        mem = xemu.Memory()
        src = np.random.default_rng(n).standard_normal(n).astype(np.float32)
        S, D = mem.put(src), mem.zeros(n * 4 + 64, 0xAB)
        p = xemu.Params().q(0x160, D).q(0x168, S).d(0x170, n)
        k.launch("k_x_copy", ((n + 255) // 256, 1, 1), 256, p.bytes(), mem)
        got = mem.get(D, np.uint32, n + 16)
        good = (got[:n] == src.view(np.uint32)).all() and (got[n:] == 0xABABABAB).all()
        print("%s x_copy n=%d" % ("PASS" if good else "FAIL", n))
        ok &= bool(good)
    return ok


def k_x_fin(k):
    """groups of four: the largest finite numbers, the smallest and both zeros are none; an infinity or a NaN in each place is; nothing behind n is looked at;
    and it says that it ran"""
    ok = True
    for n, at, value in [(1, None, 0), (700, None, 0)] + [(700, 4 * g + g % 4, v) for g, v in ((0, np.inf), (255, -np.inf), (257, np.nan), (699, np.nan), (430, np.inf))] + [(256, 4 * 256, np.nan)]:
        mem = xemu.Memory()
        x = np.random.default_rng(n).standard_normal(4 * n + 8).astype(np.float32)
        x[:4] = 3.4028235e38, -3.4028235e38, 1e-45, -0.0
        if at is not None:
            x[at] = value
        S, D = mem.put(x), mem.zeros(16, 0xAB)
        p = xemu.Params().q(0x160, S).q(0x168, D + 4).d(0x170, n).q(0x178, D + 12)
        k.launch("k_x_fin", ((n + 255) // 256, 1, 1), 256, p.bytes(), mem)
        got = mem.get(D, np.uint32, 4)
        want = 0xABABABAB if at is None or at >= 4 * n else at // 4 + 1
        good = got[1] == want and got[3] == 1 and (got[[0, 2]] == 0xABABABAB).all()
        print("%s x_fin n=%d, %s at %s: %#x" % ("PASS" if good else "FAIL", n, value if at is not None else "nothing", at, got[1]))
        ok &= bool(good)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--int-lat", type=int, help="latency of every integer-pipe result (sm86_emu.INT_LAT)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for the CTAs of a launch")
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--only", default="", help="these test modules alone (comma-separated); MODULE:1/3 is the first, fourth .. of its groups")
    ap.add_argument("--part", choices=sorted(PARTS), help="this share of the test modules alone")
    a = ap.parse_args()
    global KEPT
    KEPT = Kept(a.int_lat)
    emu.MEM_READ_WINDOW = None
    emu.INT_LAT = a.int_lat
    ok = True

    k = kernels(SRC)
    # NASM's align pads the image with 0x90 bytes between kernels: not code
    unknown = sorted(pc for pc in k.unknown if k.code[pc].word != int("90" * 16, 16))
    if unknown:
        print("FAIL %d instructions sm86_emu does not decode: %s" % (len(unknown), [hex(x) for x in unknown[:8]]))
        ok = False
    movs = [pc for pc, i in k.code.items() if i.name == "S_MOV_C0"]
    st = static(k)
    sc = static_ctrl(k)
    for _, line in sorted(set(st + sc)):
        print("STATIC", line)
    print("static: %d instructions, %d MOVs from c[0x0], %d early reads, %d control/alignment faults"
          % (len(k.code), len(movs), len(st), len(sc)))
    ok &= not st and not sc
    if a.static_only:
        return 0 if ok else 1

    # coverage: (kernel, offset in it) of every instruction run, whichever image
    ran, atomics = set(), []
    step = emu.Cta.exec

    def exec_(self, w, ins, g, mask):
        kn = top(self.k, ins.pc)
        ran.add((kn, ins.pc - self.k.syms[kn]))
        if self.k.cover and g.any():
            self.k.cover.ran.add(ins.pc)
        if "ATOM" in ins.name:
            atomics.append(ins.name)
        return step(self, w, ins, g, mask)
    emu.Cta.exec = exec_
    share(max(a.jobs, 1), ran, atomics)
    xtest.kernels = kernels
    sys.argv = sys.argv[:1]             # (test_xmath reads its own)
    import test_xmath
    import test_xrows
    import test_xattn
    import test_xmoe
    import test_xk64
    import test_xgptoss
    import test_xmamba
    import test_xnmoe
    import test_xink
    import test_x35
    import test_xelem
    import test_x4
    import test_x4i
    import test_xsteer
    import test_xheads
    import test_xgemma
    import test_gemma_fast
    import test_gemma_tile
    import test_xmuse
    mods = (test_xmath, test_xrows, test_xattn, test_xheads, test_xmoe, test_xk64, test_xgptoss, test_xmamba, test_xnmoe, test_xink, test_x35, test_xelem, test_x4, test_x4i, test_xsteer, test_xgemma, test_gemma_fast, test_gemma_tile, test_xmuse)
    own = (test_xgemma, test_gemma_fast, test_gemma_tile, test_xmuse)
    if sorted(sum(PARTS.values(), [])) != sorted(m.__name__ for m in mods if m not in own):
        sys.exit("audit_exact.py: PARTS are not the modules of the whole run, each once")
    shares = {m: tuple(int(x) for x in s.split("/")) for m, _, s in (x.partition(":") for x in a.only.split(",")) if s}      # {module: (I, N)}
    for m, (i, n) in shares.items():
        if not 1 <= i <= n or m not in [x.__name__ for x in mods if hasattr(x, "GROUPS")]:
            sys.exit("audit_exact.py: no share %d/%d of %s" % (i, n, m))
    only = [x.partition(":")[0] for x in a.only.split(",")] if a.only else (PARTS[a.part] or [{"attn64": "test_xattn", "wide": "test_xheads"}[a.part]]) if a.part else []
    todo = []
    for mod in mods:
        if mod.__name__ not in only if only else mod in own:
            continue                    # (scripts/gpu/test_gemma.sh kernels, test_muse.sh kernels)
        names = ([g for g in mod.GROUPS if g.endswith("_h64") == (a.part == "attn64")] if a.part and mod is test_xattn else
                 [g for g in mod.GROUPS if g.startswith("attnq") == (a.part == "wide")] if a.part and mod is test_xheads else [])
        # (k_x_gate35's, k_x_route's, k_x_gate_add's, k_x_ssm_dt's, k_x_nm_route's and some of Qwen4's binary64 instructions are xemu's alone:
        # XEMU_COLLECT=1 test_x35.py gate, test_xmoe.py route gate, test_xmamba.py dt, test_xnmoe.py route, test_xink.py; Qwen4's: test_x4.py f64)
        names = ([g for g in mod.GROUPS if g != "gate"] if mod is test_x35 else [g for g in mod.TESTS if g not in mod.F64] if mod is test_xmoe else
                 [g for g in mod.GROUPS if g not in mod.F64] if mod in (test_xmamba, test_xnmoe, test_xink, test_x4) else names)
        if mod.__name__ in shares:
            i, n = shares[mod.__name__]
            names = list(names or mod.GROUPS)[i - 1::n]
            if not names:
                sys.exit("audit_exact.py: %s has fewer than %d groups" % (mod.__name__, i))
        # (a group has random numbers of its own, but in those two modules; one without kern() would make its images in each process)
        apart = a.jobs > 1 and mod not in (test_xrows, test_x4i) and hasattr(mod, "GROUPS") and hasattr(mod, "kern")
        cut = getattr(mod, "SHARES", {})        # (a long group in shares of its cases: "attnr:2/8")
        todo += [(mod, [g] if cut.get(g, 1) == 1 else ["%s:%d/%d" % (g, i + 1, cut[g])]) for g in names or mod.GROUPS for i in range(cut.get(g, 1))] if apart else [(mod, names)]

    def one(mod, names):
        if len(names) == 1 and ":" in names[0]:
            g, _, s = names[0].partition(":")
            names, xtest.PART[:] = [g], [int(s.split("/")[0]) - 1, int(s.split("/")[1]), 0]
        if mod in (test_x35, test_xmoe, test_xmamba, test_xnmoe, test_xink, test_x4):
            return mod.main(names)
        sys.argv = [mod.__file__] + names
        return mod.main()
    ok &= side_by_side(a.jobs, todo, one, ran, MADE)
    ok &= k_x_copy(k)
    ok &= k_x_fin(k)

    hz, adv = {}, {}
    for kk in MADE:
        for (pc, _), line in kk.hazards.items():
            hz[line] = pc
        for (pc, _), line in kk.advisories.items():
            adv[line] = pc
    for line in sorted(adv):
        print("advisory", line)
    for line in sorted(hz):
        print("HAZARD", line)
    print("dynamic: %d hazard sites, %d advisories (memory-op sources: scoreboard wait; integer latency: %s)"
          % (len(hz), len(adv), a.int_lat or "per op, MOV from c[0x0] 6"))
    ok &= not hz
    # the instructions of each kernel of the full image that no case ran
    # (padding and S_END_KERNEL's tail aside)
    of = {}                                 # (once over the image, not once for each kernel)
    for pc in k.code:
        if k.code[pc].name not in ("?", "S_END_KERNEL"):
            of.setdefault(top(k, pc), []).append(pc)
    for kn in sorted(n for n in k.syms if n.startswith(("k_x_", "k_h_", "k_g_", "k_gm_t")) and "." not in n):
        pcs = of.get(kn, [])
        miss = [pc for pc in pcs if (kn, pc - k.syms[kn]) not in ran]
        movs_miss = [pc for pc in miss if k.code[pc].name == "S_MOV_C0"]
        print("coverage %-14s %4d of %4d instructions run; not run: %d (MOVs from c[0x0]: %d)"
              % (kn, len(pcs) - len(miss), len(pcs), len(miss), len(movs_miss)))
    print("audit_exact:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
