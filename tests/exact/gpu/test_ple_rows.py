#!/usr/bin/env python3
"""test_ple_rows.py [--time]: the host's part of Qwen4's n-gram layer (gpu/bm/kernels/sm86/qwen4_ple.inc and shared/ple_rows.inc), by itself, on a small table: every
row's values against numpy's (hashes, windows cut by an EOS and by the start, prompts in pieces, single tokens); what is asked of the host when
rows are in memory (nothing) and when one isn't (those that follow, a few thousand at a time, and that they are here); a row with a scale that isn't finite, which ends the answer; the same rows fetched ahead, while the GPU
runs the chunk before, also when another run comes than the one that was looked at; and that the host's call (shared/host_ahead.inc) brings the
pages that it is given and no others.  x86-64 Linux with nasm, ld and numpy; no GPU.  --time: a chunk of 2,048 tokens, in memory and from
the disk, with the host's call and without it."""
import ctypes, mmap, os, random, re, subprocess, sys, tempfile, time
import numpy as np

TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
SIDE = int(re.search(r"PLE_NUM PLE_SIDE, +(\d+)", open(TOP + "/shared/ple_nums.inc").read()).group(1))     # rows asked for at a time
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
NH, EOS, CHUNK, M64 = 16, 7, 2048, (1 << 64) - 1
SRC = """
bits 64
default rel
%define Q4_PLE_HEADS 32
%define host_ahead ahead_seen
%include "qwen4_ple.inc"
%undef host_ahead
global sent_at, sent_n, asked_n, asked_at, asked_calls, asked_real, asked_sum, ops_run_ids, host_ahead, q4_ple_stage
global q4_ple_bytes, q4_ple_lay, q4_ple_next, ops_next_ids, ops_next_at, ops_next_n
global q4_ple_tab, q4_ple_buf, q4_ple_at, q4_ple_eos, q4_ple_mult, q4_ple_off, q4_ple_voc, q4_ple_prev, q4_ple_nh, q4_ple_pld, q4_ple_cold, fin_hit
fam_send:                               ; (what a card in confidential mode is sent)
    mov [rel sent_at],rdi
    mov [rel sent_n],rsi
    ret
ahead_seen:
    inc qword [rel asked_calls]
    add [rel asked_sum],rsi
    mov [rel asked_at],rdi
    mov [rel asked_n],rsi
    cmp qword [rel asked_real],0
    jne host_ahead
    ret
%include "host_ahead.inc"
HOST_AHEAD host_ahead
section .bss
alignb 8
sent_at: resq 1
sent_n: resq 1
asked_n: resq 1
asked_at: resq 1
asked_calls: resq 1
asked_real: resq 1
asked_sum: resq 1
ops_next_ids: resq 1
ops_next_at: resd 1
ops_next_n: resd 1
ops_run_ids: resq 1
q4_ple_tab: resq 1
q4_ple_buf: resq 1
q4_ple_at: resq 1
q4_ple_raw: resq 1
q4_ple_ids: resq 1
q4_ple_eos: resq 1
q4_ple_pld: resq PLD_N
alignb 8
q4_ple_mult: resq 3
q4_ple_off: resq Q4_PLE_HEADS
q4_ple_voc: resq Q4_PLE_HEADS
q4_ple_prev: resd 2
q4_ple_was: resd 2
q4_ple_then: resd 2
q4_ple_start: resd 1
q4_ple_n: resd 1
q4_ple_nh: resd 1
fin_hit: resd 1
"""


def build(d, name, *defs):
    open(os.path.join(d, "one.asm"), "w").write(SRC)
    o, so = os.path.join(d, name + ".o"), os.path.join(d, name + ".so")
    subprocess.check_call(["nasm", "-f", "elf64", *defs, "-I" + TOP + "/gpu/bm/kernels/sm86/", "-I" + TOP + "/shared/", "-I" + TOP + "/gpu/bm/runtime/ops/", os.path.join(d, "one.asm"), "-o", o])
    subprocess.check_call(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", o, "-o", so])
    return ctypes.CDLL(so)


class Stage:
    """The routine with its variables, on a table at an address"""

    def __init__(self, lib, table, rows_a_head, seed=1):
        r = random.Random(seed)
        self.lib, self.per = lib, rows_a_head
        self.mult = [r.getrandbits(63) | 1 for _ in range(3)]
        self.voc = [rows_a_head - r.randrange(9) for _ in range(NH)]
        self.off = [i * rows_a_head for i in range(NH)]
        self.out = np.zeros((CHUNK * NH, 128), np.float32)
        q = lambda n: ctypes.c_uint64.in_dll(lib, n)
        q("q4_ple_tab").value, q("q4_ple_eos").value = table, EOS
        q("q4_ple_buf").value = self.out.ctypes.data
        for n, v in (("q4_ple_mult", self.mult), ("q4_ple_off", self.off), ("q4_ple_voc", self.voc)):
            (ctypes.c_uint64 * len(v)).in_dll(lib, n)[:] = v
        ctypes.c_uint32.in_dll(lib, "q4_ple_nh").value = NH
        at = lambda n: ctypes.addressof(ctypes.c_uint64.in_dll(lib, n))
        (ctypes.c_uint64 * 7).in_dll(lib, "q4_ple_pld")[:] = [3, NH // 2, 128, at("q4_ple_mult"), at("q4_ple_off"), at("q4_ple_voc"), NH]
        lib.q4_ple_bytes.restype = ctypes.c_uint64
        self.own = np.zeros(lib.q4_ple_bytes(CHUNK) + 64, np.uint8)
        self.own[-64:] = 77
        lib.q4_ple_lay(ctypes.c_void_p(self.own.ctypes.data), CHUNK)
        self.at = self.own[:CHUNK * NH * 8].view(np.uint64)
        self.q, self.hist = q, []

    def ahead(self, ids, start):
        """the look at a run while the GPU has the one before"""
        self.next = np.array(ids, np.int32)
        self.q("ops_next_ids").value = self.next.ctypes.data
        ctypes.c_uint32.in_dll(self.lib, "ops_next_at").value = start
        ctypes.c_uint32.in_dll(self.lib, "ops_next_n").value = len(ids)
        self.q("asked_calls").value = 0
        self.lib.q4_ple_next()
        ctypes.c_uint32.in_dll(self.lib, "ops_next_n").value = 0
        return self.q("asked_calls").value

    def __call__(self, ids, start, step=False):
        ids = np.asarray(ids, np.int32)
        self.out[:] = np.nan
        self.q("ops_run_ids").value = 0 if step else ids.ctypes.data
        self.q("asked_calls").value = self.q("asked_sum").value = 0
        t = time.perf_counter()
        self.lib.q4_ple_stage(0, int(ids[0]) if step else 0, start, len(ids))
        self.took = time.perf_counter() - t
        return self.out[:len(ids) * NH]

    def places(self, ids, start):
        """the rows that docs/EXACT.md's hashes give"""
        if start == 0:
            self.hist = []
        got = []
        for t in ids:
            w = [t]
            for back in (1, 2):
                p = self.hist[-back] if len(self.hist) >= back else EOS
                w.append(EOS if w[-1] == EOS and back == 2 else p)
            two = (w[0] * self.mult[0] & M64) ^ (w[1] * self.mult[1] & M64)
            three = two ^ (w[2] * self.mult[2] & M64)
            got += [self.off[h] + (two if h < NH // 2 else three) % self.voc[h] for h in range(NH)]
            self.hist.append(t)
        return np.array(got)


def values(table, rows):
    b = table.reshape(-1, 4, 18)[rows]
    d = b[:, :, :2].copy().view("<f2").astype(np.float32)
    q = np.concatenate([b[:, :, 2:] & 15, b[:, :, 2:] >> 4], 2)
    return (KV[q] * d).reshape(-1, 128)


def table_of(rows, seed):
    r = np.random.default_rng(seed)
    t = r.integers(0, 256, (rows, 4, 18), np.uint8)
    d = (r.integers(0, 31 << 10, (rows, 4)) | r.integers(0, 2, (rows, 4)) << 15).astype("<u2")     # finite: also 0 and subnormal ones
    d[0] = [0, 0x8000, 1, 0x83ff]
    t[:, :, :2] = d[..., None].view(np.uint8)
    return t


def there(addr, size):
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    v = np.zeros((size + 4095) // 4096, np.uint8)
    assert libc.mincore(addr, size, v.ctypes.data) == 0
    return v & 1


def dropped(path):
    f = os.open(path, os.O_RDONLY)
    os.fsync(f); os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED); os.close(f)


libc = ctypes.CDLL(None, use_errno=True)


def check(ok, what):
    print("%s  %s" % ("ok   " if ok else "FAIL ", what))
    if not ok:
        check.bad += 1


check.bad = 0


def main():
    here = os.path.join(TOP, "build/ple-rows")          # (a disk, not a tmpfs: pages must be able to leave memory)
    os.makedirs(here, exist_ok=True)
    d = tempfile.mkdtemp(dir=here)
    per = 3000
    t = table_of(NH * per, 3)
    r = random.Random(4)
    ids = [r.choice([EOS, r.randrange(1, 248000), r.randrange(1, 248000), r.randrange(1, 248000)]) for _ in range(3000)]
    lib = build(d, "one", "-DPLE_SLOW_TSC=0x7fffffff")
    for lib, name, asks in ((lib, "rows in memory", False), (build(d, "slow", "-DPLE_SLOW_TSC=0"), "rows not in memory", True)):
        s, at, bad, calls = Stage(lib, t.ctypes.data, per), 0, 0, 0
        for n in (1, 2, 517, CHUNK, 1, 1, 300):
            run = ids[at:at + n]
            want = s.places(run, at)
            got = s(run, at, step=n == 1 and at > 0)
            bad += got.tobytes() != values(t, want).tobytes()
            bad += (s.q("sent_at").value, s.q("sent_n").value) != (s.out.ctypes.data, n * NH * 512)
            c = s.q("asked_calls").value
            calls += c
            if asks:
                k = s.q("asked_n").value
                first = (s.q("asked_at").value - s.at.ctypes.data) // 8
                rows = [(i + 1, min(SIDE, n * NH - i - 1)) for i in range(0, n * NH - 1, SIDE + 1)]      # a slow row, and those behind it
                bad += c != len(rows) or (first, k) != rows[-1] or s.q("asked_sum").value != sum(x for _, x in rows)
                bad += not np.array_equal(s.at[:n * NH], t.ctypes.data + want.astype(np.uint64) * 72)
            at += n
        s(ids[:5], 0)
        bad += s.out[:5 * NH].tobytes() != values(t, s.places(ids[:5], 0)).tobytes()       # (a new request)
        check(bad == 0 and (asks or calls == 0), "%s: 8 runs of 1 to 2,048 tokens, the values of numpy, all of them handed to fam_send; %s" % (name, "behind a slow row %d at a time asked for" % SIDE if asks else "nothing asked for"))
        hit, last = ctypes.c_uint32.in_dll(lib, "fin_hit"), s.places(ids[:5], 0)[-1]
        sound, keep = hit.value, t[last].copy()
        seen = []
        for scale in (0x7c00, 0xfc00, 0x7e01):                                              # the last scale of the last row: inf, -inf, NaN
            t[last, 3, :2] = [scale & 255, scale >> 8]
            hit.value = 0
            s(ids[:5], 0)
            seen.append(hit.value)
        t[last] = keep
        check(sound == 0 and seen == [1, 1, 1], "%s: a row with a scale that isn't finite is noticed (inf, -inf, NaN), and no sound one" % name)
        # fetched ahead: (what is looked at, what comes)
        bad = at = 0
        look = lambda n: (ids[at:at + n], at)
        s(ids[:1], 0); s.places(ids[:1], 0); at = 1
        for what, n in (("it", 2047), ("it", 300), ("none", 5), ("other tokens", 64), ("the last token another", 64), ("shorter", 64), ("elsewhere", 64), ("it", 1), ("it", 33)):
            run, start = look(n)
            seen, begin = list(run), start
            if what == "other tokens":
                seen = ids[7:7 + n]
            elif what == "the last token another":
                seen[-1] ^= 1
            elif what == "shorter":
                seen = seen[:-1]
            elif what == "elsewhere":
                begin += 1
            if what != "none":
                bad += s.ahead(seen, begin) != (len(range(0, len(seen) * NH - 1, SIDE + 1)) if asks else 0)
            got = s(run, start)
            bad += got.tobytes() != values(t, s.places(run, start)).tobytes()
            bad += s.q("asked_calls").value != (len(range(0, n * NH - 1, SIDE + 1)) if asks and what != "it" else 0)
            at += n
        check(all(lib.q4_ple_cold() == asks for _ in range(50)), "%s: the look before a prompt says so" % name)
        s.ahead(ids[at:at + 9], at)                                                         # (a request that ends there, and a new one)
        bad += s(ids[:9], 0).tobytes() != values(t, s.places(ids[:9], 0)).tobytes()
        bad += (s.own[-64:] != 77).any()
        check(bad == 0, "%s: fetched ahead, 4 runs as they came and 6 other ones than were looked at" % name)
    # the host's call, on a file
    big = 40000 if "--time" not in sys.argv else 4 << 30
    path = os.path.join(d, "table")
    if "--time" in sys.argv:
        with open(path, "wb") as f:
            for i in range(big >> 26):
                f.write(np.random.default_rng(i).integers(0, 256, 1 << 26, np.uint8).tobytes())
        per = big // 72 // NH
    else:
        per = 40000
        table_of(NH * per, 5).tofile(path)
    size = os.path.getsize(path)
    f = os.open(path, os.O_RDONLY)
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    a = libc.mmap(None, size, 1, 2, f, 0)
    libc.madvise(ctypes.c_void_p(a), ctypes.c_size_t(size), 1)                              # MADV_RANDOM: no page by a neighbour's reading
    dropped(path)
    before = there(a, size)
    pages = r.sample(range(1, size // 4096 - 1), 200)
    want = sorted({p for p in pages} | {p + 1 for p in pages[:50]})
    addr = np.array([a + p * 4096 + (4096 - 30 if i < 50 else 100) for i, p in enumerate(pages)], np.uint64)
    lib.host_ahead(ctypes.c_void_p(addr.ctypes.data), ctypes.c_size_t(len(addr)), 72)
    for _ in range(200):
        now = there(a, size)
        if now[want].all():
            break
        time.sleep(0.02)
    check(before.mean() < 0.05 and now[want].all() and now.sum() <= before.sum() + len(want), "the host's call: %d pages of 200 rows, 50 of them in two pages, came into memory; before %d were there, afterwards %d" % (len(want), before.sum(), now.sum()))
    if "--time" in sys.argv:
        fast = build(d, "real")
        for name, real, cold in (("in memory", 1, False), ("in memory again", 1, False), ("from the disk, one after the other", 0, True), ("from the disk, asked for", 1, True)) * 2:
            s = Stage(fast, a, per)
            s.q("asked_real").value = real
            run = [r.randrange(8, 248000) for _ in range(CHUNK)]
            libc.madvise(ctypes.c_void_p(a), ctypes.c_size_t(size), 4 if cold else 1)
            if cold:
                dropped(path)
            else:
                s(run, 0)
            m = open("/proc/self/stat").read().rsplit(")", 1)[1].split()[9]
            s(run, 0)
            print("%-36s %8.2f ms for %d tokens, %s disk waits, %d calls" % (name, 1e3 * s.took, CHUNK, int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[9]) - int(m), s.q("asked_calls").value))
    os.remove(path)
    print("test_ple_rows: %s" % ("ok" if not check.bad else "%d FAILED" % check.bad))
    return bool(check.bad)


if __name__ == "__main__":
    sys.exit(main())
