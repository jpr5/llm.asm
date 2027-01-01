#!/usr/bin/env python3
"""carry_test.py -- what an engine keeps from one step to the next, and whose it is: found by overwriting it, not by reading the code.

  carry_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB] [--modes "--exact --fast"] [--jobs N] [--show]     (make test-carry)

An engine with several slots computes for several requests in one step, and has memory that belongs to one of them, memory that all of a
step uses, and its own books.  Memory of the second kind must hold nothing that a later step needs: there the next request reads what
the one before has left.  Tests of answers see that only if two requests happen to meet there.  This one looks at the memory itself:

  1. Two requests run beside each other, in slots 0 and 1.  Each time the engine asks for its next frame, between two steps, the test
     stops it and looks which words (4 bytes) of its memory have changed since it was ready.
  2. The same again, and each time all these words are overwritten.  An answer that changes had something in them.  Half of them, half of
     that and so on, down to a word, say where.  What changes one request's answer is that one's.  What changes both is shared, and has to
     be in tests/exact/carry.txt, with the reason why it's right.  And beside each other each gets the answer that it gets by itself.
  3. One request after the other: what the first one leaves and the second one's answer depends on has to be in the list too.
  4. The threads' stacks below where each one stands, and the vector registers of the thread that reads the frames: what an earlier step or
     request has left there is nobody's any more.  All of it is overwritten between two steps, and no answer may change.

Memory that always has the same bytes between two steps carries nothing, and isn't overwritten.  A line of the list that no model needs
any more is an error (with all models).  Linux, x86-64 and ARM64, python3 and numpy.  Not seen: the general registers, and the vector registers of the other threads."""
import argparse
import bisect
import concurrent.futures as cf
import ctypes
import fcntl
import fnmatch
import mmap
import multiprocessing
import os
import platform
import random
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "scripts"), os.path.join(HERE, "..", "..", "aarch64", "tests")]
import models_test as mt  # noqa: E402
import worker_test as wt  # noqa: E402

LINE = 4
LIST = os.path.join(HERE, "carry.txt")
ARCH = {"x86_64": "x86", "aarch64": "a64"}.get(platform.machine(), "")
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
libc.ptrace.restype = ctypes.c_long
SYSCALL, SEIZE, INTERRUPT, SYSCALL_INFO = 24, 0x4206, 0x4207, 0x420e
SYSGOOD, EXITKILL = 1, 0x100000
SETREGSET, GETREGSET = 0x4205, 0x4204
VECTORS = {"x86": 0x202, "a64": 2}  # NT_X86_XSTATE; NT_PRFPREG (with SVE: the registers' lower 128 bits, and the rest becomes 0)
STACK = {"x86": 262144, "a64": 0x50000}  # WORKER_STACK_SIZE
READ, PPOLL, POLL = (0, 271, 7) if ARCH == "x86" else (63, 73, -1)

RUNS = 400               # (of an engine, for the words of one name)


def states():
    """x86-64: where ymm, k and zmm lie in what the kernel gives of a thread's registers -> {state: (offset, bytes)}; Intel's and AMD's differ"""
    code = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    code.write(bytes.fromhex("53 4989f0 89f9 b80d000000 0fa2 418900 41895804 5b c3"))  # (cpuid 13, edi: eax and ebx to rsi)
    ask, out = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_void_p)(ctypes.addressof(ctypes.c_char.from_buffer(code))), {}
    for k in (2, 5, 6, 7):
        two = (ctypes.c_uint32 * 2)()
        ask(k, ctypes.addressof(two))
        out[k] = (two[1], two[0])
    return out


def trace(what, pid, a=0, b=0):
    if libc.ptrace(what, pid, a, b) < 0:
        raise OSError(ctypes.get_errno(), "ptrace %#x" % what)


def call_of(pid):
    """-> the number and the first argument of the system call that the thread goes into, or None where it comes out of one"""
    buf = ctypes.create_string_buffer(128)
    trace(SYSCALL_INFO, pid, 128, ctypes.addressof(buf))
    return struct.unpack_from("<QQ", buf.raw, 24) if buf.raw[0] == 1 else None


STATES = states() if ARCH == "x86" else {}


class Engine:
    """an engine that stops each time it looks for a frame; one thread uses it from the start to the end"""

    def __init__(self, argv, folder):
        # (setarch -R: the same addresses every time)
        self.p = subprocess.Popen(["setarch", "-R"] + argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=folder)
        self.pid, self.out, self.dead, self.stacks = self.p.pid, bytearray(), False, {}
        self.reader = threading.Thread(target=self.pump, daemon=True)
        self.reader.start()
        until = time.monotonic() + 60
        while len(self.out) < 8 and self.reader.is_alive() and time.monotonic() < until:  # (READY)
            time.sleep(0.0005)
        self.ready = len(self.out) >= 8
        if self.ready:
            trace(SEIZE, self.pid, 0, SYSGOOD | EXITKILL)
            trace(INTERRUPT, self.pid)
            os.waitpid(self.pid, 0)

    def pump(self):
        fd = os.dup(self.p.stdout.fileno())
        while c := os.read(fd, 1 << 16):
            self.out += c
        os.close(fd)

    def step(self, until):
        """on to the next look at stdin -> "poll", "read", or None: it has ended, or hangs"""
        try:
            return self.go(until)
        except ProcessLookupError:  # (it ended while it was stopped: by another of its threads)
            self.kill()
            return None

    def go(self, until):
        sig = 0
        while True:
            trace(SYSCALL, self.pid, 0, sig)
            while True:
                pid, st = os.waitpid(self.pid, os.WNOHANG)
                if pid:
                    break
                if time.monotonic() > until:
                    self.kill()
                    return None
                time.sleep(0.00005)
            if os.WIFEXITED(st) or os.WIFSIGNALED(st):
                self.dead = True
                return None
            sig = os.WSTOPSIG(st)
            if st >> 16:  # (ptrace's own: the stop that was asked for)
                sig = 0
                continue
            if sig != signal.SIGTRAP | 0x80:
                if sig in (signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE, signal.SIGABRT):
                    self.kill()
                    return None
                continue
            sig = 0
            call = call_of(self.pid)
            if call:
                nr, fd = call
                if nr == READ and fd == 0:
                    return "read"
                if nr in (PPOLL, POLL) and self.peek(fd, 4) == b"\0\0\0\0":
                    return "poll"

    def peek(self, at, n):
        with open("/proc/%d/mem" % self.pid, "rb", 0) as f:
            f.seek(at)
            return f.read(n)

    def kill(self):
        if not self.dead:
            self.dead = True
            try:
                os.kill(self.pid, signal.SIGKILL)  # (Popen.kill asks for its state first, and takes a stop for its end)
            except ProcessLookupError:
                pass
            try:
                os.waitpid(self.pid, 0)
            except ChildProcessError:
                pass
        self.p.returncode = -9
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass

    def below(self):
        """[(from, to)] of each thread's stack below where it stands, and how many threads don't say where that is (they run)"""
        out, runs, maps = [], 0, [[int(v, 16) for v in x.split()[0].split("-")] for x in open("/proc/%d/maps" % self.pid) if x.split()[1][:2] == "rw"]
        for t in os.listdir("/proc/%d/task" % self.pid):
            until = time.monotonic() + 0.2
            while len(w := open("/proc/%d/task/%s/syscall" % (self.pid, t)).read().split()) < 3 and time.monotonic() < until:
                time.sleep(0.0005)
            if len(w) < 3:
                runs += 1
                continue
            sp = int(w[-2], 16)
            a = next((a for a, b in maps if a <= sp < b), None)
            if a is not None:  # (a worker's: its own stack alone, without what lies before it)
                out.append((max(a, sp - (1 << 23 if int(t) == self.pid else STACK[ARCH] - 65536)), sp - 256 & -16))
        return out, runs

    def leave(self, byte):
        """nothing of what the steps before have left below the stacks and in the vector registers -> bytes that were there"""
        n, (parts, self.runs) = 0, self.below()
        with open("/proc/%d/mem" % self.pid, "r+b", 0) as f:
            for a, b in parts:
                f.seek(a)
                was = np.frombuffer(f.read(b - a), np.uint8)
                page = np.flatnonzero(was.reshape(-1, 16).any(1)) if len(was) % 16 == 0 else np.zeros(0, int)
                n += int(np.count_nonzero(was))
                for run in np.split(page, np.flatnonzero(np.diff(page) != 1) + 1) if len(page) else ():
                    f.seek(a + 16 * int(run[0]))
                    f.write(bytes([byte]) * (16 * len(run)))
        buf = ctypes.create_string_buffer(16384)
        iov = (ctypes.c_uint64 * 2)(ctypes.addressof(buf), len(buf))
        trace(GETREGSET, self.pid, VECTORS[ARCH], ctypes.addressof(iov))
        size = iov[1]
        if ARCH == "a64":
            ctypes.memset(ctypes.addressof(buf), byte, 512)
        else:  # (the legacy part's xmm, and behind the header what the CPU has of ymm, k and zmm: with its own bits in the header)
            ctypes.memset(ctypes.addressof(buf) + 160, byte, 256)
            has = struct.unpack_from("<Q", buf.raw, 464)[0]  # (the kernel's: which states there are)
            for k, (o, m) in STATES.items():
                if has >> k & 1:
                    assert m and o + m <= size, "state %d of the registers: %d bytes at %d of %d" % (k, m, o, size)
                    ctypes.memset(ctypes.addressof(buf) + o, byte, m)
            struct.pack_into("<Q", buf, 512, struct.unpack_from("<Q", buf.raw, 512)[0] | has & 0xe6)
        trace(SETREGSET, self.pid, VECTORS[ARCH], ctypes.addressof(iov))
        return n

    def areas(self):
        """[(from, to)] of the memory that it writes: its own data and what it has mapped, without the stacks"""
        out, until = [], time.monotonic() + 2
        while True:  # (a thread that runs doesn't say where its stack is: wait for it once)
            for t in os.listdir("/proc/%d/task" % self.pid):
                if t not in self.stacks:
                    w = open("/proc/%d/task/%s/syscall" % (self.pid, t)).read().split()
                    if len(w) > 2:
                        self.stacks[t] = int(w[-2], 16)
            if len(self.stacks) >= len(os.listdir("/proc/%d/task" % self.pid)):
                break
            assert time.monotonic() < until, "a thread whose stack can't be found"
            time.sleep(0.001)
        stacks = self.stacks.values()
        for x in open("/proc/%d/maps" % self.pid):
            w = x.split()
            a, b = (int(v, 16) for v in w[0].split("-"))
            name = w[5] if len(w) > 5 else ""
            if w[1][:2] != "rw" or name.startswith("[") and name != "[heap]" or name.startswith("/") and w[1][3] != "p":
                continue
            if name.startswith("/") and not os.path.samefile(name, "/proc/%d/exe" % self.pid):
                continue
            cuts = sorted((max(a, s - 65536) & -4096, min(b, s + 65536) & -4096) for s in stacks if a <= s < b)
            for c, d in cuts:
                if c > a:
                    out.append((a, c))
                a = max(a, d)
            if b > a:
                out.append((a, b))
        return out


def frames(raw):
    out, i = [], 0
    while i + 8 <= len(raw):
        n, _, t, slot = struct.unpack_from("<IBBH", raw, i)
        if i + 8 + n > len(raw):
            break
        out.append((t, slot, bytes(raw[i + 8:i + 8 + n])))
        i += 8 + n
    return out


def answers(raw, n, only=None, each=False):
    """what each request got, without the times"""
    got = [b""] * n
    over = [False] * n
    order = {}
    for t, s, p in frames(raw)[1:]:
        k = order.get(s, s)
        if k >= n:
            return None
        got[k] += bytes([t]) + (struct.pack("<4I", *struct.unpack_from("<4I", p)) if t == wt.T_DONE else p)
        if t in (wt.T_DONE, wt.T_ERROR):
            over[k] = True
            if not each:
                order[s] = s + 1  # (one after the other in slot 0: the next request's)
    return got if all(o or only not in (None, k) for k, o in enumerate(over)) else None


class Case:
    def __init__(self, argv, folder, reqs, beside):  # beside: each in a slot of its own; else one after the other
        self.argv, self.folder, self.reqs, self.beside = argv, folder, reqs, beside
        self.lines = self.want = None
        self.takes, self.only, self.ones = 2, None, ()
        self.each = False  # one after the other, and still each in its own slot

    def run(self, look=None, spoil=None, byte=0xFF, leave=None):
        """-> the answers. look(engine): between two steps. spoil: the lines that are overwritten there.  leave: the byte that the
        threads' dead stacks and the vector registers get there"""
        e = Engine(self.argv, self.folder)
        self.sent = self.dead = self.runs = 0
        until, sent, n = time.monotonic() + (120 if look else 5 * self.takes + 1), 0, len(self.reqs)
        try:
            if not e.ready:
                return None
            if look:
                look(e, True)
            for k, (kind, p) in enumerate(self.reqs[:n if self.beside else 1]):
                if self.only not in (None, k):
                    sent += 1
                    continue
                e.p.stdin.write(wt.frame(kind, p, reserved=k))
                sent += 1
            e.p.stdin.flush()
            while True:
                self.sent = sent
                at = e.step(until)
                if at is None:
                    break
                if at == "read" and not self.pending(e):
                    if look:
                        look(e, False)
                    if sent == n:
                        break
                    if spoil is not None:
                        self.spoil(e, spoil, byte)
                    if leave is not None:
                        self.dead += e.leave(leave)
                        self.runs += e.runs
                    kind, p = self.reqs[sent]
                    e.p.stdin.write(wt.frame(kind, p, reserved=sent if self.each else 0))
                    e.p.stdin.flush()
                    sent += 1
                elif at == "poll" and (self.beside or self.each) and not self.pending(e):
                    if look:
                        look(e, False)
                    if spoil is not None:
                        self.spoil(e, spoil, byte)
                    if leave is not None:
                        self.dead += e.leave(leave)
                        self.runs += e.runs
        finally:
            e.kill()
            e.reader.join(5)
        return answers(e.out, n, self.only, self.each)

    @staticmethod
    def pending(e):
        """a frame is there, or in the middle of being read"""
        r = os.open("/proc/%d/fd/0" % e.pid, os.O_RDONLY | os.O_NONBLOCK)
        try:
            return struct.unpack("i", fcntl.ioctl(r, 0x541B, b"\0\0\0\0"))[0] > 0
        finally:
            os.close(r)

    def spoil(self, e, lines, byte):
        fd = os.open("/proc/%d/mem" % e.pid, os.O_WRONLY)
        try:
            cut = np.flatnonzero(np.diff(lines) != LINE) + 1
            for run in np.split(lines, cut):
                try:
                    os.pwrite(fd, bytes([byte]) * (len(run) * LINE), int(run[0]))
                except OSError:  # (not mapped yet, or not any more: then it carries nothing either)
                    pass
        finally:
            os.close(fd)

    def learn(self):
        """the answers, the words that change between the steps, and those of them that change once: {address: what they have then}"""
        self.by = [[] for _ in range(len(self.reqs) + 1)]  # what changed while so many requests had been sent
        seen = {}  # by area: the memory at the look before, and how often each word has changed

        def look(e, start):
            with open("/proc/%d/mem" % e.pid, "rb", 0) as f:
                self.names = Names(e)  # (the pointers that there are at the end)
                for a, b in e.areas():
                    f.seek(a)
                    now = np.frombuffer(f.read(b - a), np.uint32).copy()
                    old = [(c, d) for c, d in seen if c < b and d > a]
                    times = np.zeros(len(now), np.uint8)
                    was = now.copy()
                    for c, d in old:
                        lo, hi = max(a, c), min(b, d)
                        here, there = slice((lo - a) // LINE, (hi - a) // LINE), slice((lo - c) // LINE, (hi - c) // LINE)
                        w, t = seen[(c, d)]
                        was[here], times[here] = w[there], t[there]
                    for k in old:
                        if a <= k[0] and k[1] <= b:
                            del seen[k]
                    self.by[self.sent].append(np.flatnonzero(now != was) * LINE + a)
                    seen[(a, b)] = now, np.minimum(times + (now != was), 2).astype(np.uint8)
        t0 = time.monotonic()
        if self.run() is None:
            return False
        self.takes = time.monotonic() - t0
        self.want = self.run(look=look)
        parts = sorted(seen.items())
        self.lines = np.concatenate([np.flatnonzero(t) * LINE + a for (a, _), (_, t) in parts] or [np.zeros(0, np.int64)]).astype(np.int64)
        self.once = {a + LINE * int(i): int(w[i]) for (a, _), (w, t) in parts for i in np.flatnonzero(t == 1)}
        return self.want is not None

    def hit(self, lines):
        """-> the requests whose answers change when these words are overwritten, and whether the engine ends or hangs by it"""
        out, broken = set(), False
        for byte in (0xFF, 0x3C):
            t0 = time.monotonic()
            got = self.run(spoil=lines, byte=byte)
            if os.environ.get("CARRY_LOG"):
                print("  %6d words from %#x, %02x: %s, %.2f s" % (len(lines), lines[0], byte, "none" if got is None else [k for k in range(len(got)) if got[k] != self.want[k]], time.monotonic() - t0),
                      file=sys.stderr, flush=True)
            broken |= got is None
            out |= {k for k in range(len(self.reqs)) if got is not None and got[k] != self.want[k]}
        return out, broken

    def find(self, lines, most=6):
        """the words among these that both requests depend on; one after the other: that the second does.  An engine that ends doesn't
        say whose word it was: then it's one's if only that one's slot changes it when it runs alone.  After RUNS runs it stops, and
        the place where it was counts as such a word: where every word ends the engine, it would take hours"""
        out, work, runs = [], [lines], 0
        while work and len(out) < most:
            part, runs = work.pop(), runs + 1
            if runs > RUNS:
                return out + [int(part[0])]
            h, broken = self.hit(part) if len(part) else ((), False)
            if not broken and not (len(h) > 1 if self.beside else 1 in h):
                continue
            if len(part) > 1:
                work += [part[len(part) // 2:], part[:len(part) // 2]]
            elif len(h) > 1 or not self.beside or int(self.names.key(part)[0]) not in self.ones:
                out.append(int(part[0]))
        return out

    def shared(self, names, wide):
        """{name: words of it} of what is shared and carries something. names: {name: its words}"""
        def all_of(some):
            return np.array(sorted(x for n in some for x in names[n]), np.int64)
        h, broken = self.hit(all_of(names))
        if not broken and not h:
            return {}
        with cf.ThreadPoolExecutor(wide) as pool:
            return {n: x for n, x in zip(sorted(names), pool.map(lambda n: self.find(all_of([n])), sorted(names))) if x}

    def alone(self):
        """each request by itself.  The words that change for one alone are its own; those that change once, and to the same for
        both, are as they are whatever the request was: an address, a table that the first one had made"""
        cases = []
        for k in range(len(self.reqs)):
            one = Case(self.argv, self.folder, self.reqs if self.beside else [self.reqs[k]], self.beside)
            one.only = k if self.beside else None
            assert one.learn(), "no answer by itself"
            cases.append(one)
        self.single = [c.want[k if self.beside else 0] for k, c in enumerate(cases)]
        x, y = cases
        if self.beside:  # (in turn, so that everything lies where it does beside each other)
            turn = Case(self.argv, self.folder, self.reqs, False)
            turn.each = True
            assert turn.learn(), "no answers in turn"
            self.ones = set.symmetric_difference(*(set(turn.names.key(np.concatenate(turn.by[k])).tolist()) for k in (1, 2)))
        every = set(x.once.items()) & set(y.once.items())  # (by address: what is mapped at the first request's start lies the same)
        self.lines = self.lines[~np.isin(self.lines, np.array(sorted(a for a, _ in every), np.int64))]
        return len(every)


class Names:
    """an address's name: the variable, or the variable that points before it"""

    def __init__(self, e):
        exe = os.readlink("/proc/%d/exe" % e.pid)
        syms = []
        for x in subprocess.run(["nm", "-n", exe], capture_output=True, text=True, check=True).stdout.splitlines():
            w = x.split()
            if len(w) == 3 and w[1] in "bBdDvVuCc" and not re.match(r"[$.]|L\d", w[2]):
                syms.append((int(w[0], 16), w[2]))
        self.at = [a for a, _ in syms]
        self.name = [n for _, n in syms]
        self.own = [(a, b) for a, b in e.areas() if self.at and a <= self.at[-1] + (1 << 28) and b > self.at[0] and b < 1 << 40]
        self.roots = []
        with open("/proc/%d/mem" % e.pid, "rb", 0) as f:
            for a, b in self.own:
                f.seek(a)
                words = np.frombuffer(f.read(b - a), np.uint64)
                for c, d in e.areas():
                    if (c, d) in self.own:
                        continue
                    for i in np.flatnonzero((words >= c) & (words < d)):
                        self.roots.append((int(words[i]), a + 8 * int(i)))
        self.roots.sort()

    def key(self, x):
        """a word's place that's the same in each run: its address in the engine's own data, else the pointer before it and how far behind"""
        x = np.asarray(x, np.int64)
        own = np.zeros(len(x), bool)
        for a, b in self.own:
            own |= (x >= a) & (x < b)
        to, at = (np.array([v[k] for v in self.roots] or [0], np.int64) for k in (0, 1))
        i = np.maximum(np.searchsorted(to, x, "right") - 1, 0)
        return np.where(own, x << 34, (at[i] << 34) + (x - to[i]) % (1 << 34))

    def start(self, n):
        """where the memory of that name begins"""
        if n[0] != "*":
            return self.at[self.name.index(n)] if n in self.name else 0
        v, _, d = n[1:].rpartition("+")
        at = self.at[self.name.index(v)] + int(d)
        return next(x for x, w in self.roots if w == at)

    def of(self, x):
        if any(a <= x < b for a, b in self.own):
            i = bisect.bisect_right(self.at, x + LINE - 1) - 1
            return self.name[i] if i >= 0 else "?"
        i = bisect.bisect_right(self.roots, (x + LINE - 1, 1 << 62)) - 1
        if i < 0:
            return "?"
        j = bisect.bisect_right(self.at, self.roots[i][1]) - 1
        return "*%s+%d" % (self.name[j], self.roots[i][1] - self.at[j])


def slots_of(argv, folder):
    """how many requests the engine takes at a time: the word behind the READY of one that isn't asked for slots"""
    at = argv.index("--slots")
    long = []
    for args in (argv, argv[:at] + argv[at + 2:]):
        e = Engine(args, folder)
        time.sleep(0.002)
        long.append(frames(e.out)[0][2])
        e.kill()
    assert len(long[0]) > wt.ready_size(len(long[1])), "READY says nothing of slots"
    return struct.unpack_from("<I", long[0], wt.ready_size(len(long[1])))[0]


def reasons():
    """[(engine, models, name)] of carry.txt"""
    out = []
    if os.path.exists(LIST):
        for x in open(LIST, encoding="utf-8"):
            if x.strip() and not x.startswith("#"):
                f = [v.strip() for v in x.split("|")]
                assert len(f) == 4 and f[3], "carry.txt: engine | models | names | reason: %r" % x
                out += [(f[0], f[1], n) for n in f[2].split()]
    return out


def place(x):
    """NAME, NAME:FROM-TO or NAME:FROM-TO%SIZE, bytes of a variable, or of each of the SIZE bytes in it -> name, from, to, size"""
    m = re.fullmatch(r"([^:]+)(?::(\d+)-(\d+)(?:%(\d+))?)?", x)
    assert m, "carry.txt: %r" % x
    return m[1], int(m[2] or 0), int(m[3] or 1 << 62), int(m[4] or 0)


def one(a, name, mode, folder):
    c = mt.CASES[name]
    path = os.path.join(folder, "%s%s.gguf" % (name, mode.replace(" ", "")))
    exe = a.bin35 if c["q35"] and a.bin35 else a.bin
    files = c["build"]()
    for tail, b in zip(("", ".ple"), files if isinstance(files, tuple) else (files,)):
        with open(path + tail, "wb") as f:
            f.write(b)
    tokens = len(mt.ref.ga.GGUF(path).kv["tokenizer.ggml.tokens"])
    rnd = random.Random("%s %s" % (name, mode))
    ids = lambda n: [rnd.randrange(tokens) for _ in range(n)]  # noqa: E731
    gen = lambda n, **kw: (wt.T_GENERATE, wt.generate_payload([wt.seg_tokens(ids(n))], **dict(dict(max_tokens=3, top_n=3), **kw)))  # noqa: E731
    reqs = [gen(9), gen(14, temp=0.9, seed=11)]
    argv = [exe, "-m", path, "-t", "2"] + mode.split() + ["-c", "256", "--kv", mt.KV[c["kv"]]] + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []) + ["--worker"]
    known, used, bad, said = reasons(), set(), [], []
    for beside in (True, False):
        case = Case(argv + ["--slots", "4"], folder, reqs, beside)
        what = "beside each other" if beside else "one after the other"
        if beside and slots_of(case.argv, folder) < len(reqs):
            said.append("one slot")
            continue
        if not case.learn() or not len(case.lines) or any(w[0] in (b"", wt.T_ERROR) or bytes([wt.T_TOKEN]) not in w[:1] + w for w in case.want):
            bad.append("%s: no answers to look at" % what)
            break
        total, fixed = len(case.lines), case.alone()
        other = [k for k in range(len(reqs)) if case.want[k] != case.single[k]]
        if other:
            bad.append("%s: another answer to request %s than by itself, and nothing was overwritten" % (what, other))
        names = {}
        for x in case.lines:
            names.setdefault(case.names.of(int(x)), []).append(int(x))
        ok = [x for x in known if x[0] in ("*", ARCH) and fnmatch.fnmatch(name, x[1])]
        open_ = {}
        for n, v in names.items():
            left = v
            for x in ok:
                form, lo, hi, every = place(x[2])
                if form != n:
                    continue
                at = case.names.start(n)
                kept = [y for y in left if not lo <= ((y - at) % every if every else y - at) <= hi]
                if len(kept) < len(left):
                    used.add(x)
                left = kept
            if left:
                open_[n] = left
        for byte in (0xFF, 0x3C):
            got = case.run(leave=byte)
            if got != case.want:
                bad.append("%s: %s with %#04x below the threads' stacks and in the vector registers" % (what, "the engine ends" if got is None else "another answer to request %s" % [k for k in range(len(got)) if got[k] != case.want[k]], byte))
        said.append("%d bytes left on the stacks%s" % (case.dead, ", %d looks at a thread that ran" % case.runs if case.runs else ""))
        said.append("%s: %d words change, %d of them once and to the same for any request, %d looked at" % (what, total, fixed, sum(map(len, open_.values()))))
        if a.show:
            said += ["    %-40s %d words" % (n, len(v)) for n, v in sorted(names.items())]
        # (where an answer differs already, what carries it over isn't to be found by overwriting: every word would answer for it)
        for n, x in sorted(({} if other else case.shared(open_, a.wide)).items()):
            bad.append("%s: %s, at +%s" % (what, n, ", ".join("%#x" % (y - case.names.start(n)) for y in x)))
    for tail in ("", ".ple"):
        if os.path.exists(path + tail):
            os.unlink(path + tail)
    return "%s %-24s %-8s %s" % ("FAIL" if bad else "ok  ", name, mode, "; ".join(said) if not a.show else "\n".join(said)) + "".join("\n    " + b for b in bad), len(bad), used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--only", default="*")
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    ap.add_argument("--wide", type=int, default=4, help="engines at a time for each model, where something is found")
    ap.add_argument("--show", action="store_true", help="every variable whose lines change")
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    names = [n for n in mt.CASES if fnmatch.fnmatch(n, a.only)]
    bad, used, jobs = 0, set(), []
    # processes, not threads: only the thread that started an engine can trace it
    with tempfile.TemporaryDirectory() as folder, cf.ProcessPoolExecutor(a.jobs, multiprocessing.get_context("fork")) as pool:
        for n in names:
            jobs += [pool.submit(one, a, n, m, folder) for m in a.modes.split()]
        for f in cf.as_completed(jobs):
            text, b, u = f.result()
            bad += b
            used |= u
            print(text, flush=True)
    if a.only == "*":
        for e, m, n in reasons():
            if e in ("*", ARCH) and (e, m, n) not in used:
                bad += 1
                print("carry.txt: no model needs %s (%s) any more" % (n, m))
    print("carry_test: %s, %d models" % ("FAIL, %d" % bad if bad else "ok", len(names)))
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main())
