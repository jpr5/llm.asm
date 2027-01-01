#!/usr/bin/env python3
"""few_tokens_test.py --bin ASM-LLM [--modes=--exact,--fast] [--show] FILE.gguf ..: a pass of few tokens has no more work than its share.

A pass with guesses has 2 to 16 tokens, and so has the end of a prompt.  A kernel that always works on 16 of them, whatever there is, gives the
right bytes and takes the time of 16.  Here the instructions of each call of a matrix kernel are counted: the engine (one with its symbols:
mk/ways.mk) answers prompts of 2 to 17 tokens and requests with guesses, on one thread, and the first call of each kind is run one instruction at
a time (ptrace).  No clock is read, so a busy machine counts the same.

For each kernel: a call for n tokens has to save half of what the other 16 - n would take in equal parts.  The rest is for what is done once for all
(a row's codes taken apart).  Kernels that take one token a call are left out: the engine calls them again and again for the same rows.
Linux, an engine for this machine (no emulator).  A kernel that this machine hasn't isn't seen, and AMX's aren't counted: the last lines name those that were."""
import argparse
import bisect
import ctypes
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import threading

X86 = platform.machine() == "x86_64"
SAVES = 0.5         # of what the tokens that aren't there would take in equal parts, so much has to be saved
ROWS = 16
TILES = re.compile(r"(q4kfa|q4ka|q8f_amx|q5f_amx)_range$")      # AMX: a tile's time goes by its rows, a count says nothing of it
INSIDE = "inside"
KERNEL = re.compile(r"^(mf_|me_)?(matmul_q|q[4-8]|mxf4|mxg|nvf4|cr|crb)[a-z0-9_]*(range|range_any|range_any_lone|batch|rows|_tr|_any|batch_any)(_[a-z0-9]+)?$")
ITEMS = re.compile(r"(q40|mxg|q8g|q5g|q4g)_rows$")
FAST = re.compile(r"q4kfa?_|q4kf2_|crb?_")       # (tokens 0 .. q4kf_nf - 1)
CALL = re.compile(rb"\xe8.{4}$|\xff.{1,6}$", re.S)          # what stands in front of the address that a function goes back to
TRACEME, CONT, STEP, GETREGSET, SETREGSET = 0, 7, 9, 0x4204, 0x4205
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
libc.ptrace.restype = ctypes.c_long


def pt(what, pid, a=0, b=0):
    ctypes.set_errno(0)
    r = libc.ptrace(what, pid, a, b)
    if r == -1 and ctypes.get_errno():
        raise OSError(ctypes.get_errno(), "ptrace %d" % what)
    return r


class Traced:
    """the engine's one thread, with a stop at the start of every kernel"""
    NREG = 27 if X86 else 34
    PC, SP = (16, 19) if X86 else (32, 31)

    def __init__(self, pid, sym):
        self.pid, self.mem, self.sym = pid, open("/proc/%d/mem" % pid, "r+b", 0), sym
        self.names = {a: n for n, a in sym.items() if KERNEL.match(n)}
        self.at = sorted((a, n) for n, a in sym.items())
        self.keys = [a for a, _ in self.at]
        self.buf = (ctypes.c_uint64 * self.NREG)()
        self.iov = (ctypes.c_uint64 * 2)(ctypes.addressof(self.buf), ctypes.sizeof(self.buf))
        self.trap = b"\xcc" if X86 else struct.pack("<I", 0xD4200000)
        with open("/proc/%d/maps" % pid) as f:
            self.code = [int(x, 16) for x in next(l for l in f if " r-xp " in l and "[" not in l).split()[0].split("-")]
        self.was = {a: self.read(a, len(self.trap)) for a in self.names}

    def read(self, at, n):
        self.mem.seek(at)
        return self.mem.read(n)

    def write(self, at, b):
        self.mem.seek(at)
        self.mem.write(b)

    def word(self, name):
        return struct.unpack("<Q", self.read(self.sym[name], 8))[0] if name in self.sym else 0

    def regs(self):
        self.iov[1] = ctypes.sizeof(self.buf)
        pt(GETREGSET, self.pid, 1, ctypes.addressof(self.iov))
        return self.buf

    def set(self):
        pt(SETREGSET, self.pid, 1, ctypes.addressof(self.iov))

    def wait(self):
        _, st = os.waitpid(self.pid, 0x40000000)
        if os.WIFEXITED(st) or os.WIFSIGNALED(st):
            return None
        return os.WSTOPSIG(st)

    def plant(self, on):
        for a, b in self.was.items():
            self.write(a, self.trap if on else b)

    def run(self, seen, note):
        """until the engine ends: seen(name, regs) -> a key to count under, None, or INSIDE (it's the kernels it calls that count)"""
        sig, known = 0, 0
        while True:
            pt(CONT, self.pid, 0, sig)
            sig = self.wait()
            if sig is None:
                return
            if sig == signal.SIGSTOP:   # (another request comes: look again)
                self.plant(True)
                sig, known = 0, 0
                continue
            if sig != 5:
                continue
            sig = 0
            r = self.regs()
            pc = r[self.PC] - (1 if X86 else 0)
            if pc not in self.names:
                continue
            r[self.PC] = pc
            self.set()
            r = self.regs()
            back = struct.unpack("<Q", self.read(r[self.SP], 8))[0] if X86 else r[30]
            if X86 and not (self.code[0] + 7 < back < self.code[1] and CALL.search(self.read(back - 7, 7))):   # (a label inside a kernel)
                self.write(pc, self.was.pop(pc))
                del self.names[pc]
                continue
            key = seen(self.names[pc], r)
            if key == INSIDE:           # (past its own stop, and on to those that it calls)
                self.write(pc, self.was[pc])
                pt(STEP, self.pid)
                self.wait()
                self.write(pc, self.trap)
                continue
            self.plant(False)
            known = known + 1 if key is None else 0
            if known > 200:             # (the output matrix, in pieces: nothing new until the next request)
                continue
            sp = r[self.SP]
            if key is None:             # (and nothing that it calls, either)
                there = self.read(back, len(self.trap))
                self.write(back, self.trap)
                while True:
                    pt(CONT, self.pid)
                    if self.wait() is None:
                        return
                    r = self.regs()
                    if r[self.PC] - (1 if X86 else 0) == back:
                        break
                r[self.PC] = back
                self.set()
                self.write(back, there)
                self.plant(True)
                continue
            whole = list(r)             # ROWS of its rows are counted, and then it does all of them as it was asked
            r0, r1 = (9, 8) if X86 else (4, 5)
            r[r1] = min(r[r1], r[r0] + ROWS)
            self.set()
            n, where = 0, {}
            while True:
                pt(STEP, self.pid)
                self.wait()
                n += 1
                if n > 200000:
                    raise SystemExit("few_tokens_test: %r doesn't come back" % (key,))
                r = self.regs()
                pc = r[self.PC]
                where[pc] = where.get(pc, 0) + 1
                if pc == back and r[self.SP] >= sp:
                    break
            by = {}
            for a, c in where.items():
                f = self.at[bisect.bisect_right(self.keys, a) - 1][1]
                by[f] = by.get(f, 0) + c
            note(key, n, max(by, key=by.get))
            r[:] = whole
            if X86:
                self.write(sp, struct.pack("<Q", back))
                r[15] = 2 ** 64 - 1     # (orig_rax: no system call is under way)
            self.set()
            pt(STEP, self.pid)          # (past its own stop)
            self.wait()
            self.plant(True)


def wide(by):
    """{tokens: instructions}: the numbers of tokens that take too much of what 16 take"""
    return [n for n in (2, 4, 8) if n in by and by[16] - by[n] < SAVES * (16 - n) / 16 * by[16]]


def symbols(nm, path):
    out = subprocess.run([nm, path], check=True, capture_output=True, text=True).stdout
    return {p[2]: int(p[0], 16) for p in map(str.split, out.splitlines()) if len(p) == 3 and "." not in p[2] and "@" not in p[2] and "$" not in p[2]}


def ids(e, them):
    """a request of these tokens, one to answer"""
    import bench
    os.kill(e.p.pid, signal.SIGSTOP)
    p = struct.pack("<IIffQII", 1 | 4 | 64, 1, 0.0, 0.95, 7, 1, 0) + struct.pack("<II", 1, len(them)) + struct.pack("<%dI" % len(them), *them)
    e.p.stdin.write(struct.pack("<IBBH", len(p), 1, bench.GEN, 0) + p)
    e.p.stdin.flush()
    while True:
        t, _, p = e.read()
        if t == bench.ERROR:
            raise SystemExit("ERROR %r" % p)
        if t == bench.DONE:
            return


def main():
    if wide({2: 2938, 4: 2950, 8: 2974, 16: 3022}) != [2, 4, 8] or wide({2: 1295, 4: 1542, 8: 2036, 16: 3025}):
        raise SystemExit("few_tokens_test: the rule itself is wrong")       # (q4kf_batch_range before and after it had passes of 8, 4, 2 and 1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--modes", default="--exact,--fast")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guess"))
    import bench
    sym = symbols(a.nm, a.bin)
    took, bad = {}, 0           # (mode, kernel asked for, kernel that ran, K) -> {tokens: instructions}
    single = set()              # those called again and again, for one token each
    for f in a.files:
        for mode in a.modes.split(","):
            for guess in (1, 3, 7, 15):
                e = bench.Engine.__new__(bench.Engine)
                # (traced from its first instruction on: once it runs, it lets nobody in)
                e.p = subprocess.Popen([a.bin, "-m", f, "--worker", "-c", "512", "-t", "1", *mode.split(), "--guess", str(guess)],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=lambda: pt(TRACEME, 0))
                pid, left, last = e.p.pid, {}, [None]

                def ask():
                    try:
                        t_, _, p = e.read()
                        if t_ != bench.READY:
                            raise SystemExit("no READY: %r" % p)
                        requests()
                    except SystemExit as x:
                        print(x)
                    e.p.stdin.close()

                def requests():
                    for n in ((2, 3, 4, 5, 8, 9, 16, 17) if guess == 1 else ()):
                        ids(e, [3 + i for i in range(n)])
                    os.kill(pid, signal.SIGSTOP)
                    e.ask(["one two three one two three one two three one two three "], 24, 0.0)
                os.waitpid(pid, 0x40000000)
                t = Traced(pid, sym)

                def seen(name, r):
                    k, r0, r1 = (r[11], r[9], r[8]) if X86 else (r[3], r[4], r[5])
                    what, out = (name, k, r0, r1), r[12] if X86 else r[2]
                    if last[0] == what:
                        last[1:] = [*last[1:], out][-5:]
                    else:
                        last[:] = [what, out]
                    if len(last) == 6 and len({y - x for x, y in zip(last[1:], last[2:])}) == 1:
                        single.add(name)    # (five calls for the same rows, the results at equal distances)
                    all_, fast, first = t.word("q8b_n"), t.word("q4kf_nf"), t.word("q4k_tstart")
                    if name.endswith("_tr") and X86:
                        n = (r[13] >> 32) - (r[13] & 0xffffffff)
                    elif FAST.match(name):
                        n = fast
                    elif ITEMS.match(name):
                        n = out                 # (rsi, rdx: the tokens of an expert)
                    elif first and name.startswith("q4k"):      # (the tokens behind the fast ones)
                        n = all_ - first
                    elif first:
                        return INSIDE
                    else:
                        n = max(all_, fast if t.word("q35_kf_on") & 0xffffffff else 0) or 1
                    if not (0 < k <= 4096 and r0 < r1 < 1 << 24 and 0 < n <= 16):
                        return None
                    key = (mode, name, k, n)
                    if key in left or r1 - r0 < ROWS or k % 128:
                        return None
                    left[key] = 1
                    return key

                def note(key, n, ran):
                    took.setdefault((key[0], key[1], ran, key[2]), {})[key[3]] = n
                th = threading.Thread(target=ask, daemon=True)
                th.start()
                try:
                    t.run(seen, note)
                except BaseException:
                    e.p.kill()
                    raise
                th.join()
    single = {ran for _, name, ran, _ in took if name in single}
    for (mode, name, ran, k), by in sorted(took.items()):
        if a.show:
            print("%-13s %-28s %-24s K %5d: %s" % (mode, name, ran, k, " ".join("%d:%d" % x for x in sorted(by.items()))))
        if 16 in by and ran not in single and not TILES.match(ran):
            much = wide(by)
            bad += bool(much)
            for n in much:
                print("FAIL %s, %s (called as %s), rows of %d: %d tokens take %d instructions, 16 take %d" % (mode, ran, name, k, n, by[n], by[16]))
    print("few_tokens_test: seen with 16 tokens: %s" % " ".join(sorted({ran for (_, _, ran, _), by in took.items() if 16 in by and ran not in single and not TILES.match(ran)})))
    print("few_tokens_test: %d wrong" % bad if bad else "few_tokens_test: ok")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
