#!/usr/bin/env python3
"""replay.py ENGINE TRACE [options] -- run a GPU engine's launches on the SASS
emulator: TRACE is ./trace.bin of ENGINE linked against the tracing NVRM with
TRACE_DATA=1 (scripts/gpu/trace/link.sh), which holds every byte copied to
the GPU, the CPU-visible allocations at each submit and each launch's QMD and
constant bank. Launches run in order on xemu's memory (host writes applied
as the trace has them); no GPU needed. For checking a model's exact logits
against the CPU engine on a small file.

  --stop-at-argmax N  stop before the Nth argmax launch (default 1: the
                      prompt's head) and write the logits it would read
  --logits FILE       where (float32); each earlier argmax's to FILE.1, FILE.2, ..
  --max-ctas N        run only the first N CTAs of a larger grid (the LM
                      head over a large vocabulary: its first rows); each
                      launch cut so is named on a line of its own
  --head-ctas N       the same for the launch before each argmax (the LM
                      head) alone; of a head over several rows, for each row
  --ids FILE          the prompt's ids: a vocabulary's rows made at load
                      (k_x_cv_*kg, k_x_ip_q80 on more than 65535 rows: the embedding, a
                      CTA a row and super-block) for these ids and the rows
                      the head's CTAs read alone (16 a CTA of Q4_K, 4 of
                      Q8_0); named on a line of its own
  --made FILE         rows made at load (k_x_cv_*kg, k_x_ip_q80) kept from one replay to
                      the next, by kernel and source bytes: each different row
                      is run once.  And whole matrices (the other k_x_cv_*, on
                      a small file most of a replay's time), by those of all rows
  --jobs N            the CTAs of a launch shared among N processes (default 1);
                      a launch with an atomic runs in one
  --last-first        chains of launches that one submit starts side by side (two
                      lanes, encoders/qmd3_lanes.inc; a request each, qmd3_side.inc) in the other order: the
                      last started runs first, whole.  In either order a launch
                      that touches what a launch of a chain beside it wrote is
                      an error: on a GPU the two run at the same time.  The one
                      exception is said where it is made
  --no-noise          MUFU without the emulator's 0 .. 2 ulp of its own: for two traces whose bytes are compared (the
                      noise goes by CTA, and which one joins a launch's parts is open)
  --audit             the scoreboard / latency audit on the pack's kernels
                      (upstream's run without it)
  --skip K1,K2        do not run launches of these kernels (name prefixes)
  --code ENGINE       the kernels' code by name from another engine, for a Blackwell
                      build's trace (link120.sh): the emulator reads their sm_86
                      form, which scripts/gpu/ops.sh's tieops has
  -v                  each launch
  --host-reads        what the kernels read from the computer's memory (allocations a card reaches over PCIe), by kernel:
                      launches, CTAs, loads (an instruction of one warp) and the 32-byte pieces they ask for; the same
                      for memory of the card that the CPU writes. A launch that writes into either without being an
                      argmax is an error, or a look at a prompt's rows (k_x_fin), which has two words there (looked)
  --bounds            a kernel that reads or writes a byte that no allocation was asked for is an error, also when a card's
                      pages, or the next allocation, would have it: with a trace of link.sh's TRACE_GUARD=1, where it is so without a word
                      unless there are more --jobs than one (--no-bounds: not)
  --places FILE       where each request's own memory is, a line for each piece: address, bytes, the first request, how many (tieops
                      slots says it).  A launch that touches another request's than those it is for (the trace has them), or two
                      requests' at once, is an error
  --short N           each allocation counts as N bytes shorter there, which has to be found (the check's own test)
  --names             run nothing: each launch's kernel and grid up to the argmax; with --host-reads also which have
                      an address in the CPU's state block among their constants
"""
import bisect
import hashlib
import os
import pickle
import re
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import memo  # noqa: E402
import xemu  # noqa: E402

IMAGES = {"sass_kernels_start": "sass_kernels_end", "pack_code_start": "pack_code_end",
          "q35_sass_begin": "q35_sass_end", "ma_sass_kernels_start": "ma_sass_kernels_end",
          "ma_k_gemv_f32_4w": "ma_sass_moe_end", "kq128_start": "kq128_end"}

STATE_BLOCK = 16384             # the bytes of the state block and a chunk's ids (gpu/bm/runtime/ops/prog.asm alloc_forms)
CODE_ROOM = 16384 + 4096        # what the encoder leaves behind each (gpu/bm/runtime/ops/encoders/qmd3.asm)


def image_in(size, images):
    """the one of images, [(what, bytes)], that an allocation of that size holds: the encoder's own size for it, in
    whole pages; else (another engine's allocation) the image that fills it best; None if none fits"""
    own = [m for m in images if (m[1] + CODE_ROOM + 4095) & -4096 == size]
    return own[0] if own else min((m for m in images if 0 <= size - m[1] < 0x100000), key=lambda m: size - m[1], default=None)


EXACT120 = "k_x_quant_l", "k_x_swiglu_l", "k_x_geglu_l", "k_x_gl_q4ka", "k_x_gl_q80a", "k_x_gl_q5a", "k_x_conv35_4", "k_x_gnorm35_4", "k_x_ge_q4kg", "k_x_ge_iq4xs", "k_x_gate_add1", "k_x_gate_fma1"


def exact_prompt():
    """the sm_86 form of exact mode's kernels that a Blackwell build alone has (exact_elem.inc, exact_gemml.inc)"""
    parts = ("exact_kernels exact_gemm exact_attn exact_cv exact_cv5 exact_moe exact_gemmg exact_gemvg exact_gemvr exact_q35 exact_gemmt exact_gemvt exact_gptoss "
             "exact_gemms exact_gemmw exact_gemml exact_elem gate120")
    return xemu.Kernels(*xemu.assemble("".join('%%include "%s.inc"\n' % p for p in parts.split())))


def fast_experts():
    """the sm_86 form of moe_fast.inc's kernels, and of a token's that Blackwell's pack alone has (exact_gemvr.inc, gate120.inc)"""
    return xemu.Kernels(*xemu.assemble("".join('%%include "%s.inc"\n' % n for n in (
        "exact_kernels", "exact_gemm", "exact_attn", "exact_cv", "exact_cv5", "exact_moe", "exact_gemmg", "exact_gemvg", "exact_q35", "exact_gemvr", "gate120", "exact_elem", "moe_fast"))))


def one_token():
    """the sm_86 form of gemv120.inc's kernels"""
    return xemu.Kernels(*xemu.assemble('%include "exact_ext.inc"\n%include "gemv120.inc"\n'))


def half_tiles():
    """the sm_86 form of kq128.inc's kernels for matrices of 128 k + 64 rows"""
    return xemu.Kernels(*xemu.assemble('%macro S_PAD_256 0\nalign 256\n%endmacro\n%define KH_HALVES\n%include "kq128.inc"\n', [("F32_ZERO", "0")]))


def delta_chunks():
    """The delta rule's chunkwise kernels, which upstream has for Blackwell alone, for chunks of any length -> their sm_86 form, all three"""
    d = os.path.join(HERE, "..", "..", "..", "00-engine", "kernels", "sm86", "qwen35-moe")
    with open(os.path.join(d, "kernels_sm120_prefill.asm")) as f:
        t = f.read()
    t = t[t.index("%define DWY_REC "):]
    with open(os.path.join(d, "kernels.asm")) as f:
        numbers = "".join(re.findall(r"^%define\s+F32_\w+\s+0x\w+[^\n]*\n", f.read(), re.M))
    end = t.index("FINISH\n", t.index("KERNEL k_delta_chunk_state"))
    return xemu.assemble('%include "sass_qwen35_ext.inc"\n' + numbers + t[:end + 7], [("WY_MASK_TAIL", "1")], [d + "/"])


def attention(name):
    """The sm_86 form of att.asm's k_att128, k_att128f or k_att256"""
    with open(os.path.join(HERE, "..", "..", "..", "gpu", "arm64", "att.asm")) as f:
        return xemu.assemble(f.read(), [("ATT_ONLY", "1280" if name.endswith("f") else name[-3:])], [xemu.Q35 + "/"])[0]


def code_of(engine):
    """-> the code image that holds a kernel of an engine, and where in it: by name"""
    b = open(engine, "rb").read()
    syms = {p[2]: int(p[0], 16) for p in map(str.split, subprocess.run(["nm", engine], capture_output=True, text=True).stdout.split("\n")) if len(p) == 3}
    at, n = struct.unpack_from("<Q", b, 40)[0], struct.unpack_from("<H", b, 60)[0]
    secs = [struct.unpack_from("<IIQQQQ", b, at + 64 * i) for i in range(n)]
    images = {}

    def find(name):
        if name == "q35_k_swiglu_batch_f32" and name not in syms:
            name = "k_swiglu_batch_f32"                         # upstream's Blackwell copy: the same constants and work
        va = syms.get(name)
        if name.startswith("k_fx_"):                            # no sm_86 build has them
            if "k_fx" not in images:
                k = fast_experts()
                images["k_fx"] = k, dict(k.syms)                # (a launch puts its own there)
            return images["k_fx"][0], images["k_fx"][1][name]
        own = next((f for f in (one_token, half_tiles) if name.startswith("k_fg_") and f is one_token or name.endswith("_128h") and f is half_tiles), None)
        if own:                                                 # nor these
            if own not in images:
                k = own()
                images[own] = k, dict(k.syms)
            return images[own][0], images[own][1][name]
        if name in EXACT120:
            if "x120" not in images:
                k = exact_prompt()
                images["x120"] = k, dict(k.syms)
            return images["x120"][0], images["x120"][1][name]
        if name.startswith(("q35_k_delta_chunk_", "q35_k_delta_gates_log")):    # nor these (read120_rows.inc)
            if "delta" not in images:
                images["delta"] = delta_chunks()
            code, at_ = images["delta"]
            if name not in images:
                images[name] = xemu.Kernels(code[at_[name[4:]]:], {})
            return images[name], 0
        if name in ("k_att128", "k_att128f", "k_att256"):
            if name not in images:
                images[name] = xemu.Kernels(attention(name), {})
            return images[name], 0
        if name == "k_f16p":                                    # nor it
            if name not in images:
                with open(os.path.join(HERE, "..", "..", "..", "gpu", "arm64", "f16p.asm")) as f:
                    images[name] = xemu.Kernels(xemu.assemble(f.read().replace('%include "sass_sm86.inc"\n', ""))[0], {})
            return images[name], 0
        img = va and next(((syms[s], syms[e]) for s, e in IMAGES.items() if s in syms and syms[s] <= va < syms[e]), None)
        if not img:
            raise SystemExit("replay: %s has no kernel %s" % (engine, name))
        if img not in images:
            _, _, _, a, off, _ = next(x for x in secs if x[1] == 1 and x[3] <= img[0] < x[3] + x[5])
            images[img] = xemu.Kernels(b[off + img[0] - a:off + img[1] - a], {})
        return images[img], va - img[0]
    return find


with open(os.path.join(HERE, "../../../gpu/bm/runtime/ops/ops.inc")) as _f:
    _s = _f.read()
ST_FIN, ST_LOOKS, ST_LOOKS_N = (int(re.search(r"^%%define %s\s+(\d+)" % n, _s, re.M)[1]) for n in ("ST_FIN", "ST_LOOKS", "ST_LOOKS_N"))


def looked(params, mem):
    """k_x_fin answers in the state block, as an argmax does (ops.inc OP_FINITE): the addresses of its two words of 32 bits, ST_FIN and the one
    of ST_LOOKS that is its own; () if what it was given isn't that"""
    fin, look = struct.unpack_from("<Q", params, 8)[0], struct.unpack_from("<Q", params, 0x18)[0]
    for a, e, _ in mem.watch:
        if e - a == STATE_BLOCK and fin == a + ST_FIN and look in range(a + ST_LOOKS, a + ST_LOOKS + 4 * ST_LOOKS_N, 4):
            return fin, look
    return ()


def is_argmax(name):
    """the first launch of an argmax (the dense image's, exact mode's, upstream qwen35's)"""
    return name.startswith(("k_argmax_p1", "k_x_argmax_p1", "q35_k_argmax_fast_p1"))


class DevMemory(xemu.Memory):
    """Device memory: allocations read as zeros until written (the tracing
    NVRM's arena is zeroed pages); anything else is an error."""
    bulk_read = True            # (an address's first use maps its page: xemu.Memory.gather)

    def __init__(self):
        super().__init__()
        self.ranges = []
        self.exact, self.out = None, {}         # --bounds: the allocations' first bytes and ends, sorted; what lies outside
        self.watch, self.count = [], None       # --host-reads: (first, end, which), and [loads, pieces, writes] of each
        self.put = set()                        # and where a launch wrote there: (address, bytes)
        self.places, self.whose = None, {}      # --places: the pieces' first bytes, ends, a request's bytes, first requests; whose a launch touched

    def owner(self, va, n):
        a, e, by, first = self.places
        i = np.searchsorted(a, va, "right") - 1
        i, va = i[i >= 0], va[i >= 0]
        for x in 0, n - 1:
            hit = va + x < e[i]
            who = first[i[hit]] + (va[hit] + x - a[i[hit]]) // by[i[hit]]
            for w in np.unique(who):
                self.whose.setdefault(int(w), int(va[hit][who == w][0]))

    def loaded(self, va, n, cta):
        """one load of a warp of each of the CTAs that the emulator runs at once: the lanes' addresses and CTAs"""
        for a, e, which in self.watch:
            hit = (va >= a) & (va < e)
            if hit.any():
                at, by = va[hit], cta[hit]
                self.count[which][0] += len(np.unique(by))
                self.count[which][1] += len(np.unique(np.concatenate([by << 44 | at >> 5, by << 44 | (at + n - 1) >> 5])))

    def inside(self, va, n, how):
        a, e = self.exact
        i = np.searchsorted(a, va, "right") - 1
        bad = (i < 0) | (va + n > e[np.maximum(i, 0)])
        if bad.any():
            x = int(va[bad][0])
            self.out.setdefault(how, [x, x - int(e[max(int(i[bad][0]), 0)]), 0])[2] += int(bad.sum())

    def gather(self, va, n):
        if self.exact is not None:
            self.inside(va, n, "reads")
        if self.places is not None:
            self.owner(va, n)
        return super().gather(va, n)

    def scatter(self, va, n, val):
        if self.exact is not None:
            self.inside(va, n, "writes")
        if self.places is not None:
            self.owner(va, n)
        for a, e, which in self.watch if self.count is not None else ():
            hit = (va >= a) & (va < e)
            if hit.any():
                self.count[which][2] += 1
                self.put.update((int(x), n) for x in va[hit])
        super().scatter(va, n, val)

    def fill(self, va, n, word):
        """n bytes of one 32-bit word over and over"""
        while n:
            p, o = divmod(va, self.PAGE)
            k = min(n, self.PAGE - o)
            np.frombuffer(self._page(p), np.uint32)[o // 4:(o + k) // 4] = word
            va, n = va + k, n - k

    def read(self, va, n):
        for a, size in self.ranges:
            if a <= va and va + n <= a + size:
                p0, p1 = va // self.PAGE, (va + n - 1) // self.PAGE
                for pg in range(p0, p1 + 1):
                    self._page(pg)
                break
        return super().read(va, n)


class Side:
    """The words a chain wrote, each with the kernel that did"""

    def __init__(self):
        self.parts, self.names, self.words = [], [], None

    def add(self, name, wrote):
        w = [words(va, n) for va, n, _ in wrote]
        if w:
            w = np.unique(np.concatenate(w))
            self.parts.append((w, np.full(len(w), len(self.names))))
            self.names.append(name)
            self.words = None

    def find(self, w):
        """{kernel: an address} of those among the words w that the chain wrote"""
        if self.words is None:
            a = np.concatenate([p for p, _ in self.parts] or [np.zeros(0, np.int64)])
            by = np.concatenate([p for _, p in self.parts] or [np.zeros(0, np.int64)])
            o = np.argsort(a, kind="stable")
            self.words, self.by = a[o], by[o]
        if not len(self.words):
            return {}
        at = np.minimum(np.searchsorted(self.words, w), len(self.words) - 1)
        hit = np.nonzero(self.words[at] == w)[0]
        return {self.names[self.by[at[h]]]: int(w[h]) << 2 for h in hit[::-1]}


def words(va, n):
    """the 32-bit words of n bytes at each address"""
    va = np.atleast_1d(np.asarray(va, np.int64))
    k = (n + 3) // 4
    w = np.concatenate([(va >> 2) + i for i in range(k)])
    return w if not (va & 3).any() else np.concatenate([w, (va + n - 1) >> 2])


class Tap:
    """What a launch does to the memory while it runs: its writes, in order, each (address or addresses, bytes, what);
    whether it has an atomic; and where it touches what `beside` holds (Side: the chain beside this one)"""

    def __init__(self, mem, beside):
        self.mem, self.beside, self.wrote, self.atomic, self.hits = mem, beside, [], False, {}
        mem.atomic = False                      # (xemu sets it, by whatever name the instruction goes)

    def look(self, va, n, how):
        if self.beside:
            for name, at in self.beside.find(words(va, n)).items():
                self.hits.setdefault((name, how), at)

    def __enter__(self):
        mem = self.mem
        read, write = mem.read, mem.write
        gather, scatter = getattr(mem, "gather", None), getattr(mem, "scatter", None)

        def write_(va, data):
            data = bytes(data)
            self.wrote.append((va, len(data), data))
            self.look(va, len(data), "writes")
            write(va, data)

        def scatter_(va, n, val):
            self.wrote.append((va.copy(), n, val.copy()))
            self.look(va, n, "writes")
            scatter(va, n, val)

        def read_(va, n):
            self.look(va, n, "reads")
            return read(va, n)

        def gather_(va, n):
            self.look(va, n, "reads")
            return gather(va, n)
        mem.write = write_
        if scatter:
            mem.scatter = scatter_
        if self.beside:
            mem.read = read_
            if gather:
                mem.gather = gather_
        return self

    def __exit__(self, *a):
        for n in ("read", "write", "gather", "scatter"):
            self.mem.__dict__.pop(n, None)
        self.atomic = self.mem.atomic


class Own:
    """What a process changes in its own copy of the memory: a page as it was is kept at the first store into it, and
    changed() gives the bytes that differ, page by page.  (Two CTAs of a launch that store different bytes in one place
    race on a card; here the later one's stay, unless they are what was there before.)"""

    def __init__(self, mem):
        self.mem, self.was = mem, {}

    def note(self, pages):
        for p in pages:
            if p not in self.was:
                self.was[p] = bytes(self.mem.pages[p]) if p in self.mem.pages else None

    def __enter__(self):
        mem = self.mem
        write, scatter, size = mem.write, getattr(mem, "scatter", None), mem.PAGE

        def write_(va, data):
            self.note(range(va // size, (va + max(len(data), 1) - 1) // size + 1))
            write(va, data)

        def scatter_(va, n, val):
            if len(va):
                lo, hi = int(va.min()) // size, (int(va.max()) + n - 1) // size
                self.note((lo,) if lo == hi else np.unique(np.concatenate([va // size, (va + n - 1) // size])).tolist())
            scatter(va, n, val)
        mem.write = write_
        if scatter:
            mem.scatter = scatter_
        return self

    def __exit__(self, *a):
        for n in ("write", "scatter"):
            self.mem.__dict__.pop(n, None)

    def changed(self):
        out = []
        for p, was in self.was.items():
            now = np.frombuffer(self.mem._page(p), np.uint8)
            at = np.nonzero(now != (np.frombuffer(was, np.uint8) if was is not None else 0))[0]
            if len(at) or was is None:
                out.append((p, at.astype(np.uint16), now[at]))
        return out

    @staticmethod
    def put(mem, changed):
        for p, at, what in changed:
            np.frombuffer(mem._page(p), np.uint8)[at] = what


TAKES = {}                      # seconds a CTA, of each kernel's latest launch


def run_launch(k, jobs, order, mem, beside=None, log=False, kind=None, **how):
    """The launch's CTAs in `jobs` processes, each on its own copy of the memory; what they changed is changed here in
    the CTAs' order, as one process would have.  -> with `log` each of its writes, and where it touches `beside`"""
    jobs = min(jobs, len(order))
    log = log or beside is not None
    t = time.monotonic()
    if TAKES.get(kind, 9) * len(order) < 0.2:           # (a process costs about as much as a small launch)
        jobs = 1
    kids = []
    sys.stdout.flush()
    for i in range(jobs if jobs > 1 else 0):
        part = order[len(order) * i // jobs:len(order) * (i + 1) // jobs]
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            err = None
            if not log:
                mem.atomic = False
                with Own(mem) as own:
                    try:
                        k.launch(ctas=part, mem=mem, **how)
                    except BaseException as e:
                        err = "%s: %s" % (type(e).__name__, e)
                with os.fdopen(w, "wb") as p:
                    pickle.dump((own.changed() if not mem.atomic else [], mem.atomic, {}, err), p, 5)
                os._exit(0)
            with Tap(mem, beside) as tap:
                try:
                    k.launch(ctas=part, mem=mem, **how)
                except BaseException as e:
                    err = "%s: %s" % (type(e).__name__, e)
            with os.fdopen(w, "wb") as p:
                pickle.dump((tap.wrote, tap.atomic, tap.hits, err), p)
            os._exit(0)
        os.close(w)
        kids.append((pid, r))
    got = []
    for pid, r in kids:
        with os.fdopen(r, "rb") as p:
            b = p.read()
        os.waitpid(pid, 0)
        got.append(pickle.loads(b) if b else ([], False, {}, "a process of the replay ended early"))
    if not got or any(g[1] for g in got):
        t = time.monotonic()
        if log:
            with Tap(mem, beside) as tap:
                k.launch(ctas=order, mem=mem, **how)
        else:
            k.launch(ctas=order, mem=mem, **how)
        TAKES[kind] = (time.monotonic() - t) / max(len(order), 1)
        return (tap.wrote, tap.hits) if log else ([], {})
    TAKES[kind] = (time.monotonic() - t) * len(got) / len(order)
    hits = {}
    for wrote, _, h, err in got:
        if err:
            raise RuntimeError(err)
        if not log:
            Own.put(mem, wrote)
            continue
        for va, n, what in wrote:
            if isinstance(what, bytes):
                mem.write(va, what)
            else:
                mem.scatter(va, n, what)
        hits.update(h)
    return [x for g in got for x in g[0]] if log else [], hits


def records(b, last_first, tell=True):
    """Where the trace's records start, in the order to run them; with each launch that has a chain beside its own,
    their group's number and which of them this one is in, as they run."""
    p, out, roots, held, pairs, was = 0, [], [], [], [0], 0

    def flush():
        two = len(held) > 1
        pairs[0] += two
        for i, chain in enumerate(reversed(held) if last_first else held):
            out.extend((p, (pairs[0], i) if two else None) for p in chain)
        del held[:]
    while p < len(b):
        t = chr(b[p])
        if t in "ADSWHF":
            flush()
            out.append((p, None))
            y = struct.unpack_from("<Q", b, p + 8)[0], struct.unpack_from("<Q", b, p + 16)[0]
            p += 32
            if t in "DH":
                p += (y[1] + 7) & ~7
            elif t == "S":                              # the chains it starts, by the group between two waits
                d = struct.unpack_from("<%dI" % y[0], b, p)
                p += 4 * y[0]
                roots, group, i = [], 0, 0
                while i < len(d):
                    n, m = d[i] >> 16 & 0x1fff, (d[i] & 0x1fff) << 2
                    if m == 0x2b4:                      # SEND_PCAS_A
                        roots.append((d[i + 1] << 8, group))
                    elif m == 0x5c and d[i + 5] & 7 == 3:   # a semaphore, acquired
                        group += 1
                    i += 1 + n
                roots.reverse()
                now = off = None
        elif t == "L":
            branch, va = struct.unpack_from("<IQ", b, p + 4)
            if branch != was and branch != 2:           # (Blackwell's, in one submit: trace_nvrm.asm walk)
                flush()
            if branch and branch != was:
                held.append([])
            was = branch
            if roots and off is None:                   # (Blackwell's channel starts a launch's v05 form, 1,024 bytes behind the one recorded)
                off = 1024 if roots[-1][0] == va + 1024 else 0
            if roots and va + off == roots[-1][0]:
                g = roots.pop()[1]
                if g != now:
                    flush()
                now = g
                held.append([])
            if held:
                held[-1].append(p)
            else:
                out.append((p, None))
            p += 16 + 1024
        else:
            raise SystemExit("bad record %r at %d" % (t, p))
    flush()
    if pairs[0] and tell:
        print("replay: %d times chains side by side" % pairs[0], flush=True)
    return out


def opt(name, default, conv=int):
    return conv(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def kernels_of(engine):
    """{name: (its image's first symbol, offset in the image, bytes)} of an engine's kernels, and {that symbol: the image}"""
    b = open(engine, "rb").read()
    syms = sorted((int(p[0], 16), p[2]) for p in map(str.split, subprocess.run(["nm", engine], capture_output=True, text=True).stdout.split("\n")) if len(p) == 3)
    at_of = {n: a for a, n in syms}
    at, n = struct.unpack_from("<Q", b, 40)[0], struct.unpack_from("<H", b, 60)[0]
    secs = [struct.unpack_from("<IIQQQQ", b, at + 64 * i) for i in range(n)]
    out, images = {}, {}
    for st, en in IMAGES.items():
        if st not in at_of:
            continue
        x, y = at_of[st], at_of[en]
        a, o = next((s[3], s[4]) for s in secs if s[1] == 1 and s[3] <= x < s[3] + s[5])
        images[st] = b[o + x - a:o + y - a]
        # (a kernel ends where the next one's name is; the labels inside have a dot)
        own = [(v, m) for v, m in syms if x <= v < y and "." not in m and m not in IMAGES]
        for i, (v, m) in enumerate(own):
            end = next((w for w, _ in own[i + 1:] if w > v), y)
            out[m] = st, v - x, images[st][v - x:end - x]
    return out, images


def identity(engine, trace, stop_n, code):
    """All that the launches up to the Nth argmax are made of, wherever the trace has its memory: every allocation by the
    order in which it is first used, the bytes that the CPU put into each, and of each launch its kernel's bytes, its shape
    and its constants.  -> (that, the kernels), or (None, why not)"""
    b = open(trace, "rb").read()
    mine, images = kernels_of(engine)
    from_ = kernels_of(code)[0] if code else mine
    where = {}                                      # (image, offset) -> name
    for n, (st, off, _) in mine.items():
        where.setdefault((st, off), n)
    sizes = [(st, len(i)) for st, i in images.items()]
    allocs, starts, number, used, out = [], [], {}, {}, []

    def of(v):
        i = bisect.bisect_right(starts, v) - 1
        return allocs[i] if i >= 0 and v < allocs[i][0] + allocs[i][1] else None

    def name_of(al):
        if al[0] not in number:
            number[al[0]] = len(number)
            out.append(("allocation", number[al[0]], al[1] if image_in(al[1], sizes) is None or al[0] not in holds else 0, al[2]))
        return number[al[0]]
    holds, nargmax = {}, 0
    for p, lane in records(b, "--last-first" in sys.argv, False):
        t = chr(b[p])
        x, y, z = struct.unpack_from("<QQQ", b, p + 8)
        if t == "A":
            i = bisect.bisect_left(starts, x)
            starts.insert(i, x)
            allocs.insert(i, (x, y, z))
        elif t == "F":
            al = of(x)
            if al is None:
                return None, "bytes outside every allocation"
            out.append((t, name_of(al), x - al[0], y, z))
        elif t in "DH":
            d, al = b[p + 32:p + 32 + y], of(x)
            if al is None:
                return None, "bytes outside every allocation"
            img = image_in(al[1], sizes)
            if t == "D" and x == al[0] and img and d[:img[1]] == images[img[0]][:len(d)] and len(d) >= img[1]:
                holds[al[0]] = img[0]               # the kernels: by the launches that use them
                continue
            out.append((t, name_of(al), x - al[0], hashlib.sha256(d).hexdigest()))
        elif t == "L":
            q, cb = struct.unpack_from("<64I", b, p + 16), b[p + 16 + 256 + 0x160:p + 16 + 256 + 0x300]
            pa = q[48] | (q[49] & 0x1ffff) << 32
            al = of(pa)
            n = al and where.get((holds.get(al[0]), pa - al[0]))
            if not n or n not in from_:
                return None, "a kernel without a name"
            nargmax += is_argmax(n)
            used.setdefault(n, from_[n][2])
            c, i = [], 0
            while i < len(cb):
                v = struct.unpack_from("<Q", cb, i)[0] if i + 8 <= len(cb) else 0
                al = of(v) if v >> 32 else None
                c.append((name_of(al), v - al[0]) if al else struct.unpack_from("<I", cb, i)[0])
                i += 8 if al else 4
            out.append(("L", n, hashlib.sha256(used[n]).hexdigest(), q[12:15], q[17], q[18], lane, c))
            if nargmax == stop_n:
                return out, used
    return None, "no such argmax"


def stays_inside(used):
    """whether no kernel of these can leave its own bytes: then those are all that it runs"""
    for n, b in used.items():
        k = xemu.Kernels(b, {})
        for i in k.code.values():
            if i.target is not None and not 0 <= i.target < len(b) or any(x in i.name for x in ("CALL", "RET", "BRX", "JMP", "JMX", "LEPC")):
                return False
    return True


def count_loads(mem):
    """each load of a warp told to mem.loaded"""
    ldg = xemu.Cta._ldg

    def counted(self, w, a, g, n, signed):
        on, va = self._lanes_at(w, a[2], a[3], g, n, True, "misaligned load")
        mem.loaded(va, n, (np.arange(len(g)) if on is None else on) // (len(g) // self.n))
        ldg(self, w, a, g, n, signed)
    xemu.Cta._ldg = counted


def told(seen):
    """--host-reads' table"""
    print("%-40s %8s %8s | %10s %10s | %10s %10s" % ("", "", "", "computer's", "memory", "card's, by", "the CPU"))
    print("%-40s %8s %8s | %10s %10s | %10s %10s" % ("kernel", "launches", "CTAs", "loads", "pieces", "loads", "pieces"))
    rows = sorted(seen.items(), key=lambda r: (-r[1][2], -r[1][4]))
    for name, r in rows + [("all", [sum(x) for x in zip(*seen.values())])]:
        if any(r[2:]):
            print("%-40s %8d %8d | %10d %10d | %10d %10d" % (name, *r))


def main():
    """run(), or what it came to when all that goes into it was the same (memo.py)"""
    if not memo.on() or "--names" in sys.argv or "-v" in sys.argv:
        return run()
    engine, trace, a = sys.argv[1], sys.argv[2], sys.argv[3:]
    what, used = identity(engine, trace, opt("--stop-at-argmax", 1), opt("--code", None, str))
    if what is None:
        print("replay: not kept: %s" % used)
        return run()
    for n in ("--logits", "--made", "--jobs", "--code"):        # where to, or how fast
        if n in a:
            a[a.index(n):a.index(n) + 2] = [n] if n == "--logits" else []
    if "--ids" in a:
        i = a.index("--ids")
        a[i + 1] = open(a[i + 1]).read()
    k = memo.key("replay 1", memo.sources(__file__), [(os.path.basename(f), hashlib.sha256(open(f, "rb").read()).hexdigest()) for f in xemu.MACRO_FILES], a, what)
    was, out = memo.get(k), opt("--logits", None, str)
    if was:
        sys.stdout.write(was["words"])
        print("replay: (kept from an earlier run: the same launches of the same kernels on the same data)")
        for end, b in was["logits"].items():
            with open(out + end, "wb") as f:
                f.write(b)
        return 0
    words, whole = [], sys.stdout.write
    sys.stdout.write = lambda s: (words.append(s), whole(s))[1]
    try:
        rc = run()
    finally:
        del sys.stdout.write
    ends = [""] + [".%d" % i for i in range(1, opt("--stop-at-argmax", 1))] if out else []
    if not rc and all(os.path.exists(out + e) for e in ends) and stays_inside(used):
        memo.put(k, {"words": "".join(words), "logits": {e: open(out + e, "rb").read() for e in ends}})
    return rc


def run():
    engine, trace = sys.argv[1], sys.argv[2]
    stop_n = opt("--stop-at-argmax", 1)
    out = opt("--logits", None, str)
    max_ctas = opt("--max-ctas", 0)
    head_ctas = opt("--head-ctas", 0)
    ids = opt("--ids", None, str)
    ids = set(int(x) for x in open(ids).read().split(",")) if ids and head_ctas else None
    madef = opt("--made", None, str)
    made = pickle.load(open(madef, "rb")) if madef and os.path.exists(madef) else {}
    audit = "--audit" in sys.argv
    if "--no-noise" in sys.argv:
        xemu.Cta.ulps = lambda self: np.zeros(self.L, np.int32)
    jobs = opt("--jobs", 1)
    verbose, names = "-v" in sys.argv, "--names" in sys.argv
    host_reads = "--host-reads" in sys.argv
    if host_reads and (jobs > 1 or "--last-first" in sys.argv):
        raise SystemExit("replay: --host-reads counts in one process, in one order")
    bounds, short = "--bounds" in sys.argv, opt("--short", 0, int)
    if bounds and jobs > 1:
        raise SystemExit("replay: --bounds looks in one process")
    unsaid = not bounds and jobs == 1 and "--no-bounds" not in sys.argv
    places = opt("--places", None, str)
    if places:
        x = np.array(sorted(tuple(map(int, line.split())) for line in open(places)), np.int64).reshape(-1, 4)
        places = x[:, 0], x[:, 0] + x[:, 1] * x[:, 3], x[:, 1], x[:, 2]
        if jobs > 1:
            raise SystemExit("replay: --places looks in one process")
    seen, wrong, asked = {}, 0, []
    skip = opt("--skip", "", str).split(",") if "--skip" in sys.argv else []
    syms = []
    for line in subprocess.run(["nm", engine], capture_output=True, text=True).stdout.split("\n"):
        p = line.split()
        if len(p) == 3:
            syms.append((int(p[0], 16), p[2]))
    symd = dict((n, a) for a, n in syms)
    syms.sort()
    sa = [a for a, _ in syms]
    b = open(trace, "rb").read()
    mem = DevMemory()
    if host_reads:
        count_loads(mem)
    allocs = []
    kern_cache = {}
    code = code_of(opt("--code", None, str)) if "--code" in sys.argv else None
    nargmax = 0
    p = 0
    t0 = time.time()
    nl = 0

    def alloc_of(v):
        starts = [a for a, _ in allocs]
        i = bisect.bisect_right(starts, v) - 1
        if i >= 0 and v < allocs[i][0] + allocs[i][1]:
            return allocs[i]
        return None

    def image_of(al):
        return image_in(al[1], [(st, symd[en] - symd[st]) for st, en in IMAGES.items() if st in symd])

    def name_at(pa):
        al = alloc_of(pa)
        if al is None:
            raise SystemExit("program address %#x in no allocation" % pa)
        a = symd[image_of(al)[0]] + pa - al[0]
        j = bisect.bisect_right(sa, a) - 1
        return al, syms[j][1] if syms[j][0] == a else "%s+%x" % (syms[j][1], a - syms[j][0])

    def kernels_at(pa):
        al, name = name_at(pa)
        if code:
            return (*code(name), name)
        if al[0] not in kern_cache:
            img, size = image_of(al)
            kern_cache[al[0]] = (xemu.Kernels(mem.read(al[0], size), {}), img)
        return kern_cache[al[0]][0], pa - al[0], name

    # --head-ctas: the launch before each argmax to the stop's (the LM head; a
    # logit scale or soft cap between them, granite's and gemma4's, is passed over), found by a
    # first walk over the trace (allocations and launches only)
    heads, vocab = set(), set()
    if head_ctas:
        q = n = 0
        last = -1
        while q < len(b):
            t = chr(b[q])
            if t in "ADSWHF":
                x, y, z = struct.unpack_from("<QQQ", b, q + 8)
                q += 32
                if t == "A":
                    allocs.append((x, y))
                    allocs.sort()
                elif t in "DH":
                    q += (y + 7) & ~7
                elif t == "S":
                    q += 4 * x
            elif t == "L":
                d = struct.unpack_from("<64I", b, q + 16)
                at = q
                q += 16 + 1024
                nm = name_at(d[48] | ((d[49] & 0x1ffff) << 32))[1]
                if is_argmax(nm):
                    n += 1
                    heads.add(last)                     # (by where its record is)
                    vocab |= set(struct.unpack_from("<I", b, at + 16 + 256 + 0x170))   # (the values it looks through)
                    if n == stop_n:
                        break
                elif not nm.startswith(("k_x_scale", "k_x_softcap")):
                    last = at
            else:
                raise SystemExit("bad record %r at %d" % (t, q))
        del allocs[:]

    beside, pair, clash = Side(), None, 0
    for p, lane in records(b, "--last-first" in sys.argv):
        t, at = chr(b[p]), p
        if t in "ADSWHF":
            x, y, z = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                allocs.append((x, y))
                allocs.sort()
                mem.ranges.append((x, y))
                bounds |= unsaid and z >> 31 & 1 == 1
                if bounds:
                    asked.append((x, x + y - (z >> 32) - short))
                    asked.sort()
                    ends = np.array(asked, np.int64)
                if z & 3:                               # system memory; the card's that the CPU writes
                    mem.watch.append((x, x + y, not z & 1))
            elif t == "F":
                if not names:
                    mem.fill(x, y, z)
            elif t in "DH":
                if not names:
                    mem.write(x, b[p:p + y])
                p += (y + 7) & ~7
            elif t == "S":
                p += 4 * x
        elif t == "L":
            mine = struct.unpack_from("<H", b, p + 2)[0]
            q = struct.unpack_from("<64I", b, p + 16)
            cb = b[p + 16 + 256:p + 16 + 1024]
            p += 16 + 1024
            pa = q[48] | ((q[49] & 0x1ffff) << 32)
            if names:
                name = name_at(pa)[1]
                nargmax += is_argmax(name)
                if nargmax == stop_n:
                    return 0
                far = ""                                # (that block alone: a pair of small numbers can look like another address;
                                                        # from 64 bytes before it: a kernel may add an offset to what it is given)
                if host_reads and any(a - 64 <= v < e - 64 and not which and e - a == STATE_BLOCK for i in range(0, 0x19c, 4) for v in struct.unpack_from("<Q", cb, 0x160 + i)
                                      for a, e, which in mem.watch):
                    far = " the state block"
                print(name, q[12], q[13] & 0xffff, q[14] & 0xffff, far)
                continue
            k, off, name = kernels_at(pa)
            # the constants stand in memory too, where a kernel may read a block of its own launch's as any other's (qwen35_args.inc
            # q_flash_ends): an allocation of more than 8 MiB has no H record (trace_nvrm.asm)
            mem.write(q[32] | (q[33] & 0x1ffff) << 32, cb)
            if is_argmax(name):
                nargmax += 1
                if out or nargmax == stop_n:
                    lva, m = struct.unpack_from("<Q", cb, 0x160)[0], struct.unpack_from("<I", cb, 0x170)[0]
                    lg = mem.get(lva, np.float32, m)
                    if out and nargmax < stop_n:
                        lg.tofile("%s.%d" % (out, nargmax))
                if nargmax == stop_n:
                    if host_reads:
                        told(seen)
                    print("replay: %d launches in %.0f s; logits at %#x, %d values" % (nl, time.time() - t0, lva, m))
                    if out:
                        lg.tofile(out)
                    if madef:
                        pickle.dump(made, open(madef, "wb"))
                    if clash:
                        print("replay: %d times a launch touches what one beside it wrote" % clash)
                    return clash != 0 or wrong != 0
            if any(name.startswith(x) for x in skip):
                if verbose:
                    print("      skip %s" % name, flush=True)
                continue
            # the QMD version the GPU takes (xemu reads only the words it needs:
            # a v03_00 byte in a Volta trace runs here and nowhere else)
            if xemu.ARCH == "sm70" and (q[18] & 0xff) != 0x22:
                raise SystemExit("replay: launch %d %s: QMD version %#x, not v02_02's 0x22"
                                 % (nl + 1, name, q[18] & 0xff))
            grid = (q[12], q[13] & 0xffff, q[14] & 0xffff)
            rows = range(grid[0])
            cv = name.startswith("k_x_cv_") and name.endswith(("kg", "bf16"))
            ip = name == "k_x_ip_q80"       # (made where they are)
            if ids is not None and (cv or ip) and grid[0] in vocab:     # (256 experts have as many rows, and need them all)
                rows = sorted(ids | set(range((16 if name == "k_x_cv_q4kg" else 4) * head_ctas)))
                print("replay: (launch %d %s: the ids' and the head's %d of %d rows)" % (nl + 1, name, len(rows), grid[0]),
                      flush=True)
            keys = {}
            if (cv or ip) and madef:        # rows an earlier replay made: their bytes
                d, w, _, ws, ds = struct.unpack_from("<QQIII", cb, 0x160)
                if ip:
                    d, _, ws = struct.unpack_from("<QII", cb, 0x160)
                    w, ds = d, ws
                for x in rows:
                    key = (name, ds, bytes(mem.get(w + x * ws, np.uint8, ws)))
                    if key in made:
                        mem.write(d + x * ds, made[key])
                    else:
                        keys[x] = key
                rows = list(keys)
            whole = None
            if name.startswith("k_x_cv_") and not cv and madef and not lane and grid[2] == 1:
                d, w, *how = struct.unpack_from("<QQIII", cb, 0x160)    # (exact_args.inc a_x_cv: a row a y; K, the strides)
                whole = (name, grid, *how, hashlib.sha256(mem.get(w, np.uint8, grid[1] * how[1])).digest())
                if whole in made:
                    mem.write(d, made[whole])
                    nl += 1
                    if verbose:
                        print("%5d %-24s g%s made before" % (nl, name, grid), flush=True)
                    continue
            block = (q[18] >> 16) & 0xffff
            smem = q[17] & 0x3ffff
            order = [(x, y, z) for z in range(grid[2]) for y in range(grid[1]) for x in rows]
            cut = head_ctas if at in heads else max_ctas
            if at in heads and grid[2] > 1 and grid[0] > cut:
                print("replay: launch %d %s: the first %d of %d CTAs a row" % (nl + 1, name, cut, grid[0]), flush=True)
                order = [o for o in order if o[0] < cut]
            elif cut and len(order) > cut:
                print("replay: launch %d %s: the first %d of %d CTAs" % (nl + 1, name, cut, len(order)),
                      flush=True)
                order = order[:cut]
            k.syms = {"e": off}
            st = time.time()
            if lane and lane[0] != pair:
                beside, pair, own = Side(), lane[0], [0]
            if lane and lane[1] != own[0]:              # the chain before this one is whole
                for x in own[1:]:
                    beside.add(*x)
                own = [lane[1]]
            if host_reads:
                mem.count, mem.put = [[0, 0, 0], [0, 0, 0]], set()
                answer = looked(cb[0x160:0x300], mem) if name == "k_x_fin" else ()
                was = mem.get(answer[1], np.int32, 1)[0] if answer else None
            if bounds:
                mem.exact = ends[:, 0], ends[:, 1]
            mem.places, mem.whose = places, {}
            wrote, hits = run_launch(k, jobs, order, mem, beside if lane and lane[1] else None, log=bool(lane), kind=name, name="e", grid=grid, block=block,
                                     params=bytes(cb[0x160:0x300]), shmem=(smem + 255) & ~255,
                                     audit=audit and name.startswith(("k_x_", "k_h_")))
            for how, (va, past, n) in mem.out.items():
                wrong += 1
                print("replay: launch %d %s grid %s %s %d words outside every allocation, the first at %#x, %d bytes behind the end of the one before" % (
                    nl + 1, name, grid, how, n, va, past), flush=True)
            mem.exact, mem.out, mem.places = None, {}, None
            if mem.whose and (len(mem.whose) > 1 or any(not mine >> w & 1 for w in mem.whose)):
                wrong += 1
                print("replay: launch %d %s grid %s is for the requests %s and touches the memory of %s" % (
                    nl + 1, name, grid, [w for w in range(16) if mine >> w & 1], ", ".join("request %d at %#x" % x for x in sorted(mem.whose.items()))), flush=True)
            if host_reads:
                c, mem.count = mem.count, None
                if name == "k_x_fin":
                    # (its finding: 0, or 1 and the number of a group of four values, of as many as it was given)
                    found, ran = [mem.get(x, np.uint32, 1)[0] for x in answer] or (0, 0)
                    if not answer or was != -2 or ran != 1 or found > struct.unpack_from("<I", cb, 0x170)[0] or not mem.put <= {(x, 4) for x in answer}:
                        wrong += 1
                        print("replay: launch %d %s writes into other places than its two words of the state block, or doesn't say that it ran: %s, given %s, whose word was %s" % (
                            nl + 1, name, sorted(mem.put)[:4], answer, was), flush=True)
                elif (c[1][2] or c[0][2]) and "argmax" not in name:
                    wrong += 1
                    print("replay: launch %d %s writes into %s" % (nl + 1, name, "the card's memory that the CPU writes" if c[1][2] else "the computer's memory"), flush=True)
                r = seen.setdefault(name, [0] * 6)
                for i, v in enumerate((1, len(order), *c[0][:2], *c[1][:2])):
                    r[i] += v
            if lane:
                own.append((name, wrote))
            for (other, how), va in hits.items():
                # (attention reads its last tile of keys and values whole and gives the positions after its own no
                # weight: the first token's may see the second's there or not, as a row of a chunk does)
                if "--last-first" in sys.argv and how == "reads" and "attn" in name and "rope" in other:
                    continue
                clash += 1
                print("replay: launch %d %s %s %#x, which %s beside it wrote" % (nl + 1, name, how, va, other), flush=True)
            if whole:
                made[whole] = bytes(mem.get(d, np.uint8, grid[1] * how[2]))
            for x, key in keys.items():
                made[key] = bytes(mem.get(d + x * ds, np.uint8, ds))
            nl += 1
            if verbose:
                print("%5d %-24s g%s b%d %.1fs" % (nl, name, grid, block, time.time() - st), flush=True)
        else:
            raise SystemExit("bad record %r at %d" % (t, p))
    print("replay: %d launches, no argmax %d" % (nl, stop_n))
    return 1


if __name__ == "__main__":
    sys.exit(main())
