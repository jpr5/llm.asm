#!/usr/bin/env python3
"""frames_fuzz.py ENGINE MODEL.gguf [options] -- every field of the worker's protocol (aarch64/DESIGN.md, "Worker mode") with other numbers, in the CPU
engines (scripts/test_frames_cpu.sh) and in the GPU containers' engine without a GPU (scripts/gpu/test_frames_fuzz.sh builds it: the null family with a
model whose tokens hang on every token before them in the same slot).

A case is one frame, or a few: a GENERATE with every kind of segment, a bias, a schema, a program for tools and an owner, a SCORE, a CANCEL, a SPEC, in which
one field has another number (each field in turn with each number of NUMBERS), or several do, or bytes are other ones, cut off or twice
(at random).  After each: the engine lives, or it has ended as the protocol says (exit 5, after an ERROR); it says nothing that isn't a frame; and
two requests that are always the same ones, in two slots at once, get the frames they got at the very beginning, byte for byte.  With --guard the
engine runs under scripts/guard_run.c, so that a byte read or written behind any of its blocks ends it.

--orders instead: whole requests one after another, a RESET, a guess-ahead's PROMPT, a GENERATE that goes on, a DRAFT, a SPEC, a SCORE, a POINT and a
CHAT, each with its count at 0, 1, its limit and one more, in every order of three (and so of two): one long row of them in which each three stand once.
Every one is answered or refused, as its count says, nothing ends the engine, and a request that starts anew, with all that came behind it, gets what it got
the first time.  With --slots 2 and more every order of two, in the slots in turn, several at once.

--behind instead: every kind of request behind every kind that ended another way: answered; refused at each step of its reading (its frame ends behind each
field in turn, and each field in turn is a number that is too large), with a prompt or an answer that the context doesn't take; cancelled at once and behind its first
frame.  The first ones have other tokens and words than the second ones.  What comes behind has to be the frames that it gets as the first request of an engine of its own,
byte for byte but for times.  With --slots 2 and more a third one writes in another slot meanwhile, and gets its own frames, too.  (Left out: what goes on by itself from the one before,
without a RESET.  --orders has that.)

  --guard RUN      build/guard_run
  --places FILE    (with --guard) scripts/blocks.py's: says at the end how much of the engine's front ran
  --slots N        (4)      --mode exact|fast (fast)
  --seconds S      so long at random after the fields in turn (60)      --seed N
  --every N        only each Nth of the fields in turn (1)
  --at-least P     fewer than P percent of the places is an error
  --orders P/N     the Pth of N pieces of the row (1/1: all of it)
  --behind P/N     the Pth of N pieces of the pairs (1/1: all)
  --more ARG       one more argument for the engine, any number of them (--more --ple --more FILE)
  --ctx N          the context (512; with --orders 64: many of them run to its end; with --behind 256)
  --leave          before each case all that the engine keeps for a request alone is written over (tests/security/host_memory.txt)"""
import hashlib
import os
import random
import re
import select
import struct
import subprocess
import sys
import time

TOP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(TOP, "scripts")]
import blocks  # noqa: E402
import jgram_ref  # noqa: E402

GEN, CANCEL, SCORE, POINT, SPEC = 1, 2, 3, 4, 5
READY, TOKEN, DONE, ERROR, SCORED, LOGPROBS, HIDDEN, SPECD, PROMPT, CALL, NOTES = range(0x81, 0x8C)
F_RESET, F_THINK, F_SEED, F_LP, F_BIAS, F_GRAM, F_PROMPT, F_OWNER = 1, 2, 4, 8, 16, 32, 64, 128
S_PROMPT, S_DRAFT = 4, 8                               # (a SPEC's flags beside F_RESET)
NUMBERS = [0, 1, 2, 3, 4, 7, 8, 9, 20, 21, 31, 32, 33, 255, 256, 1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193, 16384, 16385, 65535, 65536, 0xfffff, 0x100000, 0x100001,
           0x7ffffff8, 0x7fffffff, 0x80000000, 0x80000001, 0xc0000000, 0xfffffff0, 0xfffffff7, 0xfffffff8, 0xfffffffc, 0xffffffff, 0x3f800000, 0xbf800000, 0x7f800000, 0x7fc00000, 0x42c80001]


class F(list):
    """a payload as its fields: [name, bytes]"""
    segments = 0

    def u32(self, name, *v):
        for i, x in enumerate(v):
            self.append(["%s%s" % (name, "[%d]" % i if len(v) > 1 else ""), struct.pack("<I", x & 0xffffffff)])
        return self

    def f32(self, name, v):
        self.append([name, struct.pack("<f", v)])
        return self

    def raw(self, name, b):
        self.append([name, bytes(b)])
        return self

    def bytes(self):
        return b"".join(x[1] for x in self)


def segment(f, kind, data, n=None):
    k, f.segments = f.segments, f.segments + 1
    f.u32("seg%d.kind" % k, kind).u32("seg%d.n" % k, n if n is not None else len(data))
    if kind == 1:
        f.u32("seg%d.id" % k, *data)
        f[-len(data) - 1][1] = struct.pack("<I", len(data))
    elif data:
        f.raw("seg%d.text" % k, data)


def generate(flags, n, segs, temp=0.0, top_p=0.95, seed=1, top=0, bias=(), gram=None, owner=None):
    f = F().u32("flags", flags).u32("max_tokens", n).f32("temperature", temp).f32("top_p", top_p).raw("seed", struct.pack("<Q", seed)).u32("n_segments", len(segs)).u32("top_n", top)
    for s in segs:
        segment(f, *s)
    if flags & F_BIAS:
        f.u32("bias.n", len(bias))
        for i, (t, b) in enumerate(bias):
            f.u32("bias%d.id" % i, t).f32("bias%d.value" % i, b)
    if flags & F_GRAM:
        f.u32("gram.kind", gram[0]).u32("gram.n", len(gram[1]))
        if gram[0] == 3:                                # (a program: each of its numbers is a field)
            for i in range(0, len(gram[1]) // 4 * 4, 4):
                f.raw("program+%d" % i, gram[1][i:i + 4])
            f.raw("program.end", gram[1][len(gram[1]) // 4 * 4:])
        else:
            f.raw("gram.text", gram[1])
    if flags & F_OWNER:
        f.raw("owner", owner)
    return f


def spec(flags, n, segs, keep=0, p_min=0.0):
    f = F().u32("flags", flags).u32("max_tokens", n).u32("keep", keep).f32("p_min", p_min).raw("zero", bytes(8)).u32("n_segments", len(segs)).u32("zero2", 0)
    for s in segs:
        segment(f, *s)
    return f


def marked(segs):
    """a SCORE or a POINT"""
    f = F().u32("flags", 0).u32("n_segments", len(segs)).raw("zero", bytes(8))
    for s in segs:
        segment(f, *s)
    return f


SCHEMA = (b'{"type":"object","properties":{"a":{"type":"string","maxLength":9},"b":{"type":"array","items":{"type":"integer","minimum":-3,"maximum":70},"maxItems":3},'
          b'"c":{"anyOf":[{"enum":["x","yy"]},{"type":"null"}]},"d":{"$ref":"#/$defs/e"}},"required":["a","b"],"additionalProperties":false,"$defs":{"e":{"type":"boolean"}}}')


TOOLS = [(b"get_weather", b'{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}', 1),
         (b"add", b'{"type":"object","properties":{"x":{"type":"number"},"y":{"type":"array","items":{"type":"string"}}}}', 0)]


def templates(vocab):
    ids = [300 + 37 * i for i in range(20)]
    text = "Hello, wörld! 12 34 <|im_start|> \U0001f600 end".encode()
    out = {
        "tokens": (GEN, generate(F_RESET | F_SEED, 6, [(1, ids)])),
        "all": (GEN, generate(F_RESET | F_SEED | F_LP | F_BIAS | F_PROMPT | F_OWNER, 5, [(1, ids[:5]), (2, text), (3, b"What is 2+2?")], temp=0.7, seed=99, top=5,
                              bias=[(300, 5.0), (301, -100.0), (302, 100.0)], owner=bytes(range(32)))),
        "schema": (GEN, generate(F_RESET | F_SEED | F_LP | F_GRAM, 24, [(1, ids[:7])], top=20, gram=(2, SCHEMA))),
        "object": (GEN, generate(F_RESET | F_SEED | F_GRAM | F_BIAS, 16, [(2, text)], temp=1.0, gram=(1, b""), bias=[(400, 1.0)])),
        "score": (SCORE, marked([(1, ids[:4]), (4, b""), (1, ids[4:6]), (5, b""), (1, [300]), (5, b""), (1, [301, 302]), (5, b""), (2, b" yes")])),
        "point": (POINT, marked([(4, b""), (1, ids[:4]), (6, b"")])),
        "cancel": (CANCEL, F()),
        "spec-prompt": (SPEC, spec(F_RESET | S_PROMPT, 9, [(1, ids[:6]), (2, text)])),
        "spec-draft": (SPEC, spec(F_RESET | S_PROMPT | S_DRAFT, 16, [(1, ids[:6]), (3, b"Hi")], p_min=0.001)),
        "draft": (SPEC, spec(S_DRAFT, 5, [(1, ids[:3])], keep=2)),
        "spec": (SPEC, spec(0, 0, [(1, ids[:7])])),
    }
    # (the two forms whose tokens a Qwen3 file's vocabulary has; Gemma's needs its own)
    for name, form in (("json", jgram_ref.form_qwen3(TOOLS, "required", True, False)), ("xml", jgram_ref.form_xml(TOOLS, "required", True, False, "qwen35"))):
        out["tools-" + name] = (GEN, generate(F_RESET | F_SEED | F_GRAM | F_LP, 40, [(1, ids[:7])], gram=(3, form), top=2))
    return out


def frame(typ, payload=b"", slot=0, ver=1, length=None):
    return struct.pack("<IBBH", len(payload) if length is None else length & 0xffffffff, ver, typ, slot) + payload


class Ended(Exception):
    pass


class Worker:
    def __init__(self, o, prog, model, n):
        self.slots = o["--slots"]
        self.places = o["--places"] and "%s.%d" % (o["--places"], n)
        cmd = []
        if o["--guard"]:
            if self.places:
                with open(o["--places"]) as f, open(self.places, "w") as g:
                    g.write(f.read())
            cmd = [o["--guard"]] + (["-c", self.places] if self.places else [])
        self.err = open(o["work"] + "/err%d" % n, "w+b")
        self.p = subprocess.Popen(cmd + [prog, "-m", model, "-c", str(o["--ctx"]), "-t", "1", "--" + o["--mode"], "--slots", str(o["--slots"])] + o["--more"] + (["--ple", model + ".ple"] if os.path.exists(model + ".ple") else []) + ["--worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err)
        self.b = b""
        try:
            t, _, p = self.read(600)
        except Ended:
            sys.exit("frames_fuzz: the engine doesn't start: status %d: %s" % self.end())
        assert t == READY, "the first frame is %r" % t
        self.ready = struct.unpack("<%dI" % (len(p) // 4), p[:len(p) // 4 * 4])
        if o["--behind"] and len(self.ready) in (10, 11, 17, 18, 20, 21):   # (READY says how many this model has: one, maybe)
            self.slots = self.ready[-2 if len(self.ready) in (11, 18, 21) else -1]

    def send(self, b):
        try:
            while b:
                # (it may answer and wait for us to read before it takes the rest)
                r, w, _ = select.select([self.p.stdout], [self.p.stdin], [], 60)
                if r:
                    x = os.read(self.p.stdout.fileno(), 1 << 16)
                    if not x:
                        raise Ended
                    self.b += x
                elif w:
                    b = b[os.write(self.p.stdin.fileno(), b[:4096]):]
                else:
                    raise AssertionError("it takes no more bytes")
        except BrokenPipeError:
            raise Ended from None

    def read(self, wait=60):
        while len(self.b) < 8 or len(self.b) < 8 + struct.unpack_from("<I", self.b)[0]:
            if not select.select([self.p.stdout], [], [], wait)[0]:
                raise AssertionError("no frame for %d s; %d bytes came: %r" % (wait, len(self.b), self.b[:16]))
            x = os.read(self.p.stdout.fileno(), 1 << 16)
            if not x:
                assert not self.b, "a frame cut short: %r" % self.b[:40]
                raise Ended
            self.b += x
        n, ver, typ, slot = struct.unpack_from("<IBBH", self.b)
        assert ver == 1 and n <= 1 << 20 and READY <= typ <= NOTES, "no frame: %r" % self.b[:16]
        p, self.b = self.b[8:8 + n], self.b[8 + n:]
        return typ, slot, p

    def end(self):
        rc = self.p.wait(60)
        self.err.seek(0)
        said = self.err.read()[-400:].decode(errors="replace")
        self.err.close()
        return rc, said

    def hits(self):
        if not self.places or not os.path.exists(self.places + ".hit"):
            return set()
        with open(self.places + ".hit") as f:
            return {int(x, 16) for x in f}


def steady(w):
    """what the two requests that are always the same get: every byte of their frames but the times"""
    a = generate(F_RESET | F_SEED | F_LP | F_PROMPT, 7, [(1, [500 + 3 * i for i in range(33)])], top=3).bytes()
    b = generate(F_RESET | F_SEED | F_BIAS, 5, [(1, [900 + i for i in range(9)]), (2, b"the same words")], bias=[(1000 + ord("e"), 0.5)]).bytes()
    got, over = {0: [], 1: []}, set()
    if w.slots == 1:                                    # (one after the other)
        for k, x in enumerate((a, b)):
            w.send(frame(GEN, x))
            while not got[k] or got[k][-1][0] not in (DONE, ERROR):
                t, s, p = w.read()
                got[k].append((t, p[:16] + p[32:] if t == DONE else p))
        return got
    w.send(frame(GEN, a, 0) + frame(GEN, b, 1))
    while len(over) < 2:
        t, s, p = w.read()
        assert s in got and s not in over, "a frame 0x%x for slot %d, which asked for nothing" % (t, s)
        if t in (DONE, ERROR):
            over.add(s)
            p = p[:16] + p[32:] if t == DONE else p     # (two times in it)
        got[s].append((t, p))
    return got


MARK = [0]


def settle(w, asked):
    """the frames until every request of a case is over: a CANCEL for each slot, then in each a request that asks for its prompt's ids, which no other one
    has.  Frames are read in order: once these come back, everything before is answered.  A slot that is still busy refuses it (13): again"""
    w.send(b"".join(frame(CANCEL, b"", s) for s in range(asked)))
    errors, t0 = [], time.time()
    for slot in range(asked):
        there = False
        while not there:
            MARK[0] += 1
            ids = [2000 + MARK[0] % 100000, 2000 + MARK[0] // 100000, 1999]
            w.send(frame(GEN, generate(F_RESET | F_PROMPT, 0, [(1, ids)]).bytes(), slot))
            refused = False
            while True:
                # (what the one before still has to say may come behind the refusal)
                if refused and not w.b and not select.select([w.p.stdout], [], [], 0.02)[0]:
                    break
                t, s, p = w.read()
                if t == ERROR:
                    c = struct.unpack_from("<I", p)[0]
                    errors.append(c)
                    if c == 13 and s == slot:
                        errors.pop()
                        refused = True
                if t == PROMPT and s == slot and p == struct.pack("<3I", *ids):
                    there = True
                elif there and s == slot:
                    assert t == DONE, "a frame 0x%x behind PROMPT" % t
                    break
            assert time.time() - t0 < 60, "it doesn't come to an end"
    return errors


def counted(ready, chat, back):
    """[(name, what a frame is at KV position pos: (type, payload), what it gets: 0 an answer, an ERROR's number, or None: either, or
    {the name of the request right before it: one of these})].
    chat: the longest message that the context takes; back: a DRAFT can go back to any position (not with a recurrent state)"""
    ctx, most = ready[2], ready[4]
    each = ctx - 4                                      # (a POINT's marks in one group, behind four tokens before all of them)
    point = max(n for n in range(1024) if n + (n + each - 1) // each <= 1024)
    ids = lambda n, a=300: [a + 7 * i % min(9000, ready[1] - 1000) for i in range(n)]
    text = lambda n: bytes(97 + i * 5 % 26 for i in range(n))
    cands = lambda n: [(1, ids(4)), (4, b"")] + [x for i in range(n) for x in ((5, b""), (1, ids(1, 300 + i % 600)))]

    def marks(n):                                       # (n of them, in groups that fit the context)
        out = [(1, ids(4))]
        for i in range(0, max(n, 1), each):
            out.append((4, b""))
            out += [x for k in range(i, min(n, i + each)) for x in ((1, ids(1, 300 + k % 600)), (6, b""))]
        return out

    out = []
    for n, e in ((0, 9), (1, 0), (ctx, 0), (ctx + 1, 8)):
        out.append(("RESET with a prompt of %d" % n, lambda pos, n=n: (GEN, generate(F_RESET | F_SEED | F_LP, 1, [(1, ids(n))], top=2)), e))
        out.append(("PROMPT of %d" % n, lambda pos, n=n: (SPEC, spec(F_RESET | S_PROMPT, most, [(1, ids(n))])), e))
    out.append(("PROMPT of %d" % (ctx - 9), lambda pos: (SPEC, spec(F_RESET | S_PROMPT, most, [(1, ids(ctx - 9))])), 0))
    for n, e in ((0, 0), (1, 0), (most, 0), (most + 1, 5)):
        out.append(("GENERATE of %d" % n, lambda pos, n=n: (GEN, generate(0, n, [(1, [777])])), e))
    out.append(("GENERATE refused behind its prompt's end", lambda pos: (GEN, generate(F_RESET | F_SEED, 1, [(1, ids(5)), (7, b""), (1, [ready[1]])])), 7))
    for k in (0, 1):
        out.append(("GENERATE of 1 with all the room%s" % (" and one more" if k else ""), lambda pos, k=k: (GEN, generate(0, 1, [(1, ids(max(ctx - pos, 1) + k))])), None))
    # (an engine that keeps the states of the last positions alone has none at 21 behind the second one, whatever the first left there)
    for n in (20, 45):
        out.append(("a DRAFT's PROMPT of %d" % n, lambda pos, n=n: (SPEC, spec(F_RESET | S_PROMPT | S_DRAFT, 3, [(1, ids(n))])), 0))
    out.append(("DRAFT from 21", lambda pos: (SPEC, spec(S_DRAFT, 2, [(1, [887])], keep=min(21, pos))), None if back else {"a DRAFT's PROMPT of 45": 5}))
    for n in (0, 1, 16, 17):                            # (one outside of 1..16 is taken as the nearest)
        out.append(("DRAFT of %d" % n, lambda pos, n=n: (SPEC, spec(S_DRAFT, n, [(1, [888])], keep=min(n // 2, pos))), 0 if back else None))
    for k, e in ((0, None), (1, 5)):
        out.append(("DRAFT from the end%s" % (" and one more" if k else ""), lambda pos, k=k: (SPEC, spec(S_DRAFT, 2, [(1, [889])], keep=pos + k)), e))
    for n in (0, 1, 15, 16):
        out.append(("SPEC with %d" % n, lambda pos, n=n: (SPEC, spec(0, 0, [(1, ids(n, 400))])), None))
    for n, e in ((0, 6), (1, 0), (1023, 0), (1024, 6)):
        out.append(("SCORE of %d" % n, lambda pos, n=n: (SCORE, marked(cands(n))), e))
    for n, e in ((ctx - 3, 0), (ctx - 2, 8)):
        out.append(("SCORE of one with %d tokens" % n, lambda pos, n=n: (SCORE, marked([(1, ids(4)), (4, b""), (5, b""), (1, ids(n))])), e))
    for n, e in ((0, 6), (1, 0), (point, 0), (point + 1, 6)):
        out.append(("POINT at %d" % n, lambda pos, n=n: (POINT, marked(marks(n))), e))
    for n, e in ((0, 0), (1, 0), (chat, 0), (chat + 1, 8)):
        out.append(("CHAT of %d bytes" % n, lambda pos, n=n: (GEN, generate(F_RESET | F_SEED | F_PROMPT, 2, [(3, text(n))])), e))
    return out


def row_of(k, n):
    """every n numbers below k one after another, each such n once: the shortest row (de Bruijn's), with its beginning again at its end"""
    out, a = [], [0] * (k * n)

    def more(t, p):
        if t > n:
            if n % p == 0:
                out.extend(a[1:p + 1])
            return
        a[t] = a[t - p]
        more(t + 1, p)
        for j in range(a[t - p] + 1, k):
            a[t] = j
            more(t + 1, t)
    more(1, 1)
    return out + out[:n - 1]


def ask(w, typ, p, slot=0):
    """a request alone, and all that it gets"""
    w.send(frame(typ, p, slot))
    return rest(w, slot)


def rest(w, slot, got=None):
    got = [] if got is None else got
    while not got or got[-1][0] not in (DONE, ERROR, SPECD):
        t, s, p = w.read()
        assert s == slot, "a frame 0x%x for slot %d, which asked for nothing" % (t, s)
        got.append((t, p[:16] + p[32:] if t == DONE else p))
    return got


def orders(o, prog, model):
    """--orders: what is wrong"""
    w = Worker(o, prog, model, 0)
    lo, hi = 1, 4 * w.ready[2]                          # the longest message for the context, in bytes
    while hi - lo > 1:
        n = (lo + hi) // 2
        r = ask(w, GEN, generate(F_RESET, 0, [(3, bytes(97 + i * 5 % 26 for i in range(n)))]).bytes())
        lo, hi = (lo, n) if r[-1][0] == ERROR else (n, hi)
    slots = o["--slots"]
    ask(w, GEN, generate(F_RESET, 0, [(1, [300, 301, 302])]).bytes())
    if slots == 1:
        ask(w, SPEC, spec(F_RESET | S_PROMPT | S_DRAFT, 2, [(1, [300, 301, 302])]).bytes())
    kinds = counted(w.ready, lo, slots > 1 or ask(w, SPEC, spec(S_DRAFT, 1, [(1, [303])], keep=1).bytes())[-1][0] == SPECD)
    ask(w, SCORE, marked([(1, [300]), (4, b""), (5, b""), (1, [301])]).bytes())    # (and nothing is left of these)
    row = row_of(len(kinds), 2 if slots > 1 else 3)
    part, parts = map(int, o["--orders"].split("/"))
    each = (len(row) + parts - 1) // parts
    row = row[max((part - 1) * each - 2, 0):part * each]
    print("frames_fuzz: %d requests, %d in this row; a message of %d bytes fills the context" % (len(kinds), len(row), lo), flush=True)
    wrong, first, since, last, errors, pos, t0, no = [], {}, ("nothing",), [], {}, 0, time.time(), 1
    digest = hashlib.sha256()                           # (of all answers with one slot: in exact mode both CPU engines have the same)
    busy, done, i = {}, 0, 0                            # (slots: what each is at)
    drafting = False                                    # (a DRAFT goes on behind one that was answered, and behind nothing else)

    def over(slot, name, key, want, got):
        e = struct.unpack_from("<I", got[-1][1])[0] if got[-1][0] == ERROR else 0
        errors[e] = errors.get(e, 0) + 1
        if want is not None:
            assert e == want, "%s: %s, not %s" % (name, "ERROR %d" % e if e else "an answer", "ERROR %d" % want if want else "an answer")
        if slots == 1:
            digest.update(repr(got).encode())
        if key is not None:
            assert first.setdefault(key, got) == got, "%s gets another answer than the first time" % name
        return e

    while i < len(row) or busy:
        name = "the end"
        try:
            if slots == 1:
                name, make, want = kinds[row[i]]
                if isinstance(want, dict):
                    want = want.get(last[-1][0] if last else None)
                typ, f = make(pos)
                p = f.bytes()
                last = last[-7:] + [(name, frame(typ, p))]
                i += 1
                new = typ in (SCORE, POINT) or struct.unpack_from("<I", p)[0] & F_RESET
                since = (hash((typ, p)),) if new else since and since + (hash((typ, p)),)
                got = ask(w, typ, p)
                draft = typ == SPEC and struct.unpack_from("<I", p)[0] & S_DRAFT
                e = over(0, name, since, 5 if draft and not new and not drafting else want, got)
                drafting = draft and got[-1][0] == SPECD
                if got[-1][0] == DONE:
                    pos = struct.unpack_from("<I", got[-1][1], 16)[0]
                    if typ in (SCORE, POINT):           # (they leave nothing: whatever comes next, it's the same behind each of them)
                        since = ("nothing",)
                        assert pos == 0, "%s leaves the conversation at %d" % (name, pos)
                elif got[-1][0] == SPECD:
                    pos = struct.unpack_from("<I", got[-1][1], 12)[0]
                if e and new:                           # (what a refused one leaves is as it was: nothing to compare)
                    since = None
                done += 1
                continue
            if i < len(row) and i % slots not in busy:
                name, make, want = kinds[row[i]]
                typ, f = make(0)
                p = f.bytes()
                busy[i % slots] = [name, typ, p, 4 if typ == SPEC else None if name.startswith("GENERATE of 1 with") else want, []]
                last = last[-7:] + [(name, frame(typ, p, i % slots))]
                w.send(frame(typ, p, i % slots))
                i += 1
                continue
            t, s, p = w.read()
            assert s in busy, "a frame 0x%x for slot %d, which asked for nothing" % (t, s)
            name, typ, sent, want, got = busy[s]
            got.append((t, p[:16] + p[32:] if t == DONE else p))
            if t not in (DONE, ERROR, SPECD):
                continue
            if t == ERROR and struct.unpack_from("<I", p)[0] == 13 and typ in (SCORE, POINT):
                assert len(got) == 1, "refused as busy after a part of its answer"
                errors[13] = errors.get(13, 0) + 1      # (an engine that takes it alone: once the others are through)
                del busy[s]
                while busy:
                    t, s2, p = w.read()
                    assert s2 in busy, "a frame 0x%x for slot %d, which asked for nothing" % (t, s2)
                    x = busy[s2]
                    x[4].append((t, p[:16] + p[32:] if t == DONE else p))
                    if t in (DONE, ERROR, SPECD):
                        if t == ERROR and struct.unpack_from("<I", p)[0] == 13:
                            del busy[s2]                # (that one too: left out here)
                            continue
                        over(s2, x[0], (x[1], x[2]), x[3], x[4])
                        done += 1
                        del busy[s2]
                got = ask(w, typ, sent, s)
            else:
                del busy[s]
            over(s, name, (typ, sent), want, got)
            done += 1
        except (Ended, AssertionError) as e:
            if isinstance(e, Ended):
                e = "%s: it ended with status %d: %s" % ((name,) + w.end())
            else:
                w.p.kill()
                w.end()
            wrong.append(str(e))
            with open("orders-%d.bin" % i, "wb") as f:
                f.write(b"".join(x[1] for x in last))
            print("FAIL %s; the last of them: %s (their bytes: orders-%d.bin)" % (e, ", ".join(x[0] for x in last), i), flush=True)
            if len(wrong) >= 20:
                break
            w, since, pos, no, busy, drafting = Worker(o, prog, model, no), None, 0, no + 1, {}, False
    if len(wrong) < 20:
        w.p.stdin.close()
        try:
            while True:
                t, _, _ = w.read()
                assert False, "a frame 0x%x at the end of the input" % t
        except (Ended, AssertionError) as e:
            rc, said = w.end()
            if rc or not isinstance(e, Ended):
                wrong.append("the end")
                print("FAIL the end of the input: status %d: %s %s" % (rc, e, said))
    print("frames_fuzz: %d requests in %.0f s, %d answers to compare%s; errors by number: %s" % (
        done, time.time() - t0, len(first), slots == 1 and ", sha256 of them all " + digest.hexdigest()[:16] or "", dict(sorted(errors.items()))))
    return wrong


def first_ones(vocab, ctx):
    """[(name, type, payload, None or behind how many frames it is cancelled)]: requests that end in every way there is"""
    ids = lambda n: [310 + 11 * i % 700 for i in range(n)]
    all_ = dict(templates(vocab), **{
        "a prompt's end": (GEN, generate(F_RESET | F_SEED | F_LP, 4, [(1, ids(9)), (7, b""), (1, ids(5))], top=3)),
        "a chat that thinks": (GEN, generate(F_RESET | F_SEED | F_THINK, 4, [(3, b"why?")], temp=1.0, seed=5)),
        "to the context's end": (GEN, generate(F_RESET | F_SEED, 60, [(1, ids(ctx - 20))])),
        "over the context": (GEN, generate(F_RESET | F_SEED, 1, [(1, ids(ctx + 1))])),
        "over the context, a prompt's end": (GEN, generate(F_RESET | F_SEED, 1, [(1, ids(7)), (7, b""), (1, ids(ctx + 1))])),
        "a long point": (POINT, marked([(1, ids(ctx // 2)), (4, b""), (1, ids(9)), (6, b"")]))})
    del all_["cancel"]
    out = []
    for name, (typ, f) in all_.items():
        g = [[n, struct.pack("<I", struct.unpack("<I", b)[0] + 1) if re.match(r"seg\d+\.id", n) else b.swapcase() if n.endswith(".text") else b] for n, b in f]
        whole = [b for _, b in g]
        out += [(name + ", " + how, typ, b"".join(whole), at) for how, at in (("answered", None), ("cancelled at once", 0), ("cancelled behind its first frame", 1))]
        for i, (field, b) in enumerate(g):
            if field.startswith("program+") and i % 16 or re.search(r"\.id\[(?!0\])", field) and len(whole) > 60:
                continue
            out.append(("%s, cut behind %s" % (name, field), typ, b"".join(whole[:i + 1]), None))
            if len(b) == 4:
                out.append(("%s, %s = 0xffffffff" % (name, field), typ, b"".join(whole[:i]) + b"\xff" * 4 + b"".join(whole[i + 1:]), None))
    return out


def second_ones(vocab):
    """{name: [(type, payload)]}: requests of somebody else, a guess-ahead's two steps among them"""
    t = templates(vocab)
    out = {n: [(typ, f.bytes())] for n, (typ, f) in t.items() if n not in ("cancel", "draft", "spec-prompt")}
    out["spec-prompt, spec"] = [(t[n][0], t[n][1].bytes()) for n in ("spec-prompt", "spec")]
    out["one token"] = [(GEN, generate(F_RESET | F_SEED | F_LP | F_PROMPT, 3, [(1, [333])], top=20).bytes())]
    out["drawn without a seed"] = [(GEN, generate(F_RESET | F_LP | F_PROMPT, 6, [(1, [333, 334, 335])], temp=1.0, top_p=1.0, top=2).bytes())]    # (a GPU engine refuses it)
    out["a chat"] = [(GEN, generate(F_RESET | F_SEED | F_LP | F_PROMPT, 3, [(3, b"hello")], top=2).bytes())]
    out["a kept prompt"] = [(GEN, generate(F_RESET | F_SEED | F_LP | F_OWNER, 2, [(1, [320 + 13 * i % 690 for i in range(150)])], top=3, owner=b"k" * 32).bytes())]    # (from the second time on its start is there)
    out["a score of two groups"] = [(SCORE, marked([(1, [340, 341]), (4, b""), (5, b""), (1, [342]), (4, b""), (1, [343]), (5, b""), (1, [344, 345]), (5, b""), (1, [346])]).bytes())]
    out["a point at two places"] = [(POINT, marked([(4, b""), (1, [350]), (6, b""), (1, [351, 352]), (6, b"")]).bytes())]
    return out


def said(t, p):
    """a frame without its times and what was kept"""
    return t, p[:16] + p[32:36] if t == DONE else p


class Mixed:
    """the frames of several slots, each slot's by itself"""

    def __init__(self, w):
        self.w, self.got = w, {}

    def send(self, slot, typ, p):
        self.got[slot] = []
        self.w.send(frame(typ, p, slot))

    def over(self, slot):
        return bool(self.got[slot]) and self.got[slot][-1][0] in (DONE, ERROR, SPECD)

    def wait(self, slot, n=None):
        """until its request is over, or it has said n frames"""
        while not self.over(slot) and (n is None or len(self.got[slot]) < n):
            t, s, p = self.w.read()
            assert s in self.got and not self.over(s), "a frame 0x%x for slot %d, which asked for nothing" % (t, s)
            self.got[s].append(said(t, p))
        return self.got[slot]


def behind(o, prog, model):
    """--behind: what is wrong"""
    no, wrong, errors, t0 = 0, [], {}, time.time()
    second, alone = {}, {}

    def refused(got):
        return struct.unpack_from("<I", got[-1][1])[0] if got[-1][0] == ERROR else 0

    def whole(m, slot, frames, before=None):
        """a second one's frames; an engine that takes it alone (13) gets it again once the one in slot before is through"""
        out = []
        for typ, p in frames:
            m.send(slot, typ, p)
            got = m.wait(slot)
            if refused(got) == 13 and before is not None:
                m.wait(before)
                m.send(slot, typ, p)
                got = m.wait(slot)
            out += got
        return out

    w = Worker(o, prog, model, no)
    vocab, ctx, slots = *w.ready[1:3], w.slots
    for name, frames in second_ones(vocab).items():
        if w is None:
            no += 1
            w = Worker(o, prog, model, no)
        try:
            second[name], alone[name] = frames, whole(Mixed(w), 0, frames)
            w.p.kill()
            w.end()
        except Ended:
            wrong.append(name)
            print("FAIL %s, the first request of an engine: it ended with status %d: %s" % (name, *w.end()), flush=True)
        w = None
    if wrong:
        return wrong
    writers = [n for n, f in second.items() if len(f) == 1 and f[0][0] == GEN and not refused(alone[n])]
    first = first_ones(vocab, ctx)
    part, parts = map(int, o["--behind"].split("/"))
    pairs = [(a, b) for a in range(len(first)) for b in second][part - 1::parts]
    answers = sum(not refused(x) for x in alone.values())
    print("frames_fuzz: %d requests, %d kinds behind each (%d of them answered), %d pairs in this piece, %d slots" % (len(first), len(second), answers, len(pairs), slots), flush=True)
    assert answers >= min(len(second), 8), "most of the second requests are refused by themselves: %s" % {n: refused(x) for n, x in alone.items()}
    done = 0
    for k, (a, name) in enumerate(pairs):
        what, typ, p, cancel = first[a]
        try:
            if w is None:
                no += 1
                w = Worker(o, prog, model, no)
            m, slot, other = Mixed(w), k % slots, (k + 1) % slots
            beside = writers[k // len(second) % len(writers)] if slots > 1 else None
            if beside:
                m.send(other, *second[beside][0])
            m.send(slot, typ, p)
            if cancel is not None:
                m.wait(slot, cancel)
                if not m.over(slot):
                    w.send(frame(CANCEL, b"", slot))
            e = refused(m.wait(slot))
            errors[e] = errors.get(e, 0) + 1
            if name == "spec" and typ == SPEC and not e:
                continue                                # (it goes on with that one)
            got = whole(m, slot, second[name], other if beside else None)
            assert got == alone[name], "%s gets %r, by itself %r" % (name, *next((x, y) for x, y in zip(got + [None], alone[name] + [None]) if x != y))
            if beside:
                got = m.wait(other)
                assert got == alone[beside], "%s beside it gets %r, by itself %r" % (beside, *next((x, y) for x, y in zip(got + [None], alone[beside] + [None]) if x != y))
            done += 1
        except (Ended, AssertionError) as e:
            if isinstance(e, Ended):
                e = "it ended with status %d: %s" % w.end()
            else:
                w.p.kill()
                w.end()
            w = None
            wrong.append(what)
            print("FAIL behind \"%s\": %s" % (what, str(e)[:700]), flush=True)
            if len(wrong) >= 20:
                break
        finally:
            if w is not None and slots > 1:             # (nothing is left running)
                for s in list(m.got):
                    m.wait(s)
    if w is not None:
        w.p.stdin.close()
        rc, text = w.end()
        if rc:
            wrong.append("the end")
            print("FAIL the end of the input: status %d: %s" % (rc, text))
    print("frames_fuzz: %d pairs in %.0f s; how the first ones ended, by the ERROR's number: %s" % (done, time.time() - t0, dict(sorted(errors.items()))))
    return wrong


def cases(vocab, o):
    """(what, bytes): the fields in turn, then at random without end"""
    t = templates(vocab)
    turn = []
    for name, (typ, f) in t.items():
        turn.append((name, frame(typ, f.bytes())))
        for i, (field, b) in enumerate(f):
            for v in NUMBERS if len(b) in (4, 8) else ():
                for x in {struct.pack("<I", v)} if len(b) == 4 else {struct.pack("<Q", v), struct.pack("<Q", v << 32 | 1)}:
                    if x != b:
                        g = f[:i] + [[field, x]] + f[i + 1:]
                        turn.append(("%s: %s = %#x" % (name, field, int.from_bytes(x, "little")), frame(typ, b"".join(y[1] for y in g))))
            if len(b) > 8 or len(b) not in (4, 8):
                for k in (0, 1, len(b) - 1):
                    turn.append(("%s: %s cut to %d" % (name, field, k), frame(typ, b"".join(y[1] for y in f[:i]) + b[:max(k, 0)] + b"".join(y[1] for y in f[i + 1:]))))
        p = f.bytes()
        for k in sorted({0, 1, 3, 4, 15, 16, 31, 32, len(p) - 1, len(p) - 4} & set(range(len(p)))):
            turn.append(("%s cut to %d" % (name, k), frame(typ, p[:k])))
        turn.append((name + " and a byte", frame(typ, p + b"\0")))
        for s in sorted({1, max(o["--slots"] - 1, 1), o["--slots"], 0x7fff, 0x8000, 0xffff}):
            turn.append(("%s: slot %d" % (name, s), frame(typ, p, s)))
        for v in (0, 2, 255):
            turn.append(("%s: version %d" % (name, v), frame(typ, p, ver=v)))
        for x in range(0, 256, 1 if name == "cancel" else 37):
            turn.append(("%s: type %d" % (name, x), frame(x, p)))
        for n in NUMBERS:
            if n > 1 << 20:                             # (a longer one than it takes: fatal, whatever follows)
                turn.append(("%s: length %#x" % (name, n), frame(typ, p, length=n)))
    yield from turn[o["--seed"] % o["--every"]::o["--every"]]
    r, all_ = random.Random(o["--seed"]), list(t.values())
    yield None, None                                    # (from here on at random)
    while True:
        out, what = b"", []
        for _ in range(r.choice([1, 1, 1, 2, 3, 5])):
            typ, f = r.choice(all_)
            f = [list(x) for x in f]
            for _ in range(r.choice([0, 1, 1, 2, 4])):
                if not f:
                    break
                i, how = r.randrange(len(f)), r.random()
                b = f[i][1]
                what.append(f[i][0])
                if how < 0.55:
                    f[i][1] = struct.pack("<I", r.choice(NUMBERS) + r.choice([0, 0, 0, -1, 1]) & 0xffffffff)[:max(len(b), 4)]
                elif how < 0.7:
                    f[i][1] = bytes(x ^ (1 << r.randrange(8)) if r.random() < 0.1 else x for x in b)
                elif how < 0.8:
                    f[i][1] = b[:r.randrange(len(b) + 1)]
                elif how < 0.9:
                    f.insert(i, list(r.choice(f)))
                else:
                    f[i][1] = r.randbytes(r.choice([1, 4, 8, 100, 5000]))
            p = b"".join(x[1] for x in f)
            ver = 1 if r.random() < 0.995 else r.randrange(256)
            out += frame(typ if r.random() < 0.97 else r.randrange(256), p, r.choice([0, 0, 1, 2, 3, r.randrange(1 << 16)]), ver,
                         None if r.random() < 0.997 else r.choice([n for n in NUMBERS if n > 1 << 20]))    # (as above; a shorter one than that is waited for)
        yield "at random: " + ", ".join(what[:6]), out


def main():
    a, o = sys.argv[1:], {"--guard": "", "--places": "", "--slots": 4, "--mode": "fast", "--seconds": 60, "--seed": 1, "--every": 1, "--at-least": 0, "--orders": "", "--behind": "", "--ctx": 0, "--more": ""}
    more = [a.pop(i + 1) for i in reversed(range(len(a) - 1)) if a[i] == "--more"][::-1]
    a = [x for x in a if x != "--more"]
    for k, v in o.items():
        if k in a:
            i = a.index(k)
            o[k] = type(v)(a[i + 1])
            del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    import tempfile
    prog, model = map(os.path.abspath, a)
    o["--ctx"], o["--more"] = o["--ctx"] or (64 if o["--orders"] else 256 if o["--behind"] else 512), more
    if o["--orders"] or o["--behind"]:
        with tempfile.TemporaryDirectory() as o["work"]:
            wrong = (orders if o["--orders"] else behind)(o, prog, model)
        print("frames_fuzz: " + ("FAILED: %d" % len(wrong) if wrong else "ok"))
        return int(bool(wrong))
    count, errors, ends, hits, wrong, t0 = 0, {}, 0, set(), [], time.time()
    with tempfile.TemporaryDirectory() as o["work"]:
        w = Worker(o, prog, model, 0)
        first, vocab, until, what = steady(w), w.ready[1], None, "the steady requests"
        assert all(x[-1][0] == DONE and len(x) > 5 for x in first.values()), "the steady requests: %r" % first
        for what, b in cases(vocab, o):
            if what is None:
                until = time.time() + o["--seconds"]
                print("frames_fuzz: %d cases in turn in %.0f s" % (count, time.time() - t0), flush=True)
                continue
            if until and time.time() > until or len(wrong) >= 20:
                break
            count += 1
            try:
                w.send(b)
                for c in settle(w, o["--slots"]):
                    errors[c] = errors.get(c, 0) + 1
                got = steady(w)
                if got != first:
                    k = next(s for s in first if got[s] != first[s])
                    i = next((i for i, (x, y) in enumerate(zip(got[k], first[k])) if x != y), min(len(got[k]), len(first[k])))
                    raise AssertionError("after it a request gets another answer than before: slot %d, frame %d: %r, not %r" % (k, i, got[k][i:i + 1], first[k][i:i + 1]))
            except (Ended, AssertionError, subprocess.TimeoutExpired) as e:
                if isinstance(e, Ended):
                    rc, said = w.end()
                    ends += rc == 5
                    bad = rc != 5 and "it ended with status %d: %s" % (rc, said)
                    if rc == 5 and re.search(r"signal", said):
                        bad = said
                else:
                    bad = str(e)
                    w.p.kill()
                    w.end()
                if bad:
                    wrong.append(what)
                    with open("frames-%d.bin" % count, "wb") as f:
                        f.write(b)
                    print("FAIL %s: %s (its bytes: frames-%d.bin)" % (what, bad, count), flush=True)
                hits |= w.hits()
                w = Worker(o, prog, model, ends + len(wrong))
                assert steady(w) == first, "a new engine gives the steady requests other answers"
        w.p.stdin.close()
        try:
            while True:
                w.read()
        except Ended:
            rc, said = w.end()
            if rc:
                wrong.append("the end")
                print("FAIL the end of the input: status %d: %s" % (rc, said))
        hits |= w.hits()
        print("frames_fuzz: %d cases in %.0f s, %d ended the engine as they should; errors by number: %s" % (count, time.time() - t0, ends, dict(sorted(errors.items()))))
        if o["--places"]:
            r = blocks.ran(prog, o["--places"], hits)
            n, k = sum(x[0] for x in r.values()), sum(x[1] for x in r.values())
            print("frames_fuzz: %d of %d pieces of the engine's front ran, %.1f%%; not all of: %s" % (
                k, n, 100 * k / max(n, 1), ", ".join("%s %d/%d" % (m, x[1], x[0]) for m, x in sorted(r.items(), key=lambda y: y[1][1] - y[1][0])[:24] if x[1] < x[0])))
            if 100 * k < o["--at-least"] * n:
                wrong.append("fewer than %d%% of the pieces" % o["--at-least"])
    print("frames_fuzz: " + ("FAILED: %d" % len(wrong) if wrong else "ok"))
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
