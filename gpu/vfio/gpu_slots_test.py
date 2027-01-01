#!/usr/bin/env python3
"""gpu_slots_test.py TIE_GPU MODEL.gguf [--slots N] [--card [--sure] | --fails] [--exact|--fast]

Several requests at a time in the GPU container's worker (tie-gpu --slots N: gpu/vfio/worker.asm serve_many, gpu/bm/many.inc)
over the worker protocol (aarch64/DESIGN.md, "Slots").  Without a GPU TIE_GPU is a test's build whose GPU is none
(scripts/gpu/test_slots_worker.sh): its tokens mean nothing, and what is checked is each request's frames.  --card, on a GPU:
the answers too, against each request alone; in exact mode they have to be the same tokens.  --sure: in fast mode too (a
test's model, whose tokens hang on the ones before them alone: test_slots_server.sh).

  READY says N slots
  together   requests that come one after another, of all lengths: each gets its own TOKEN frames in its own slot, as many as it
             asked for, one DONE with its counts, and frames of the others come between its own
  refused    a busy slot (13), a slot that isn't there (1), SCORE while others run (13), a prompt over the context (8), none (9):
             never fatal, and nobody else notices
  cancel     one of them, while it writes and while its prompt is read; the slot takes a new request at once
  max_tokens 0, the context full, PROMPT's ids, SCORE alone in a slot other than 0
  kept       (CTX=1536: a prompt that takes several passes, so that one can be cancelled between them)  (OWNER, gpu/bm/runtime/ops/prefix.inc) a slot's next prompt of the same owner starts behind what its last one there began
             with too, also when that was read in pieces beside others; not another slot's, not another owner's, not nobody's
  end        EOF: a DONE for each, exit 0; a damaged header: DONEs, ERROR 2, exit 5
  --fails    (a build with -DNULL_FAIL) the GPU doesn't answer the first pass, the second and so on, while some write, one's prompt
             is read and one waits: ERROR 16 for each that was in it, and the slots take new requests, which end as they have to
  random     600 events at random: every request ends once, as it has to
"""
import os
import random
import select
import struct
import subprocess
import sys
import time

GEN, CANCEL, SCORE = 1, 2, 3
READY, TOKEN, DONE, ERROR, SCORED, PROMPT = 0x81, 0x82, 0x83, 0x84, 0x85, 0x89
RESET, SEED, WANT_PROMPT, OWNER, KEYED = 1, 4, 64, 128, 256
EOS, MAXTOK, FULL, CANCELLED, FAILED = 1, 2, 3, 4, 5
bad = []


def check(name, ok, info=""):
    print("%-66s %s %s" % (name, "ok  " if ok else "FAIL", info), flush=True)
    if not ok:
        bad.append(name)


def frame(typ, payload=b"", slot=0, ver=1):
    return struct.pack("<IBBH", len(payload), ver, typ, slot) + payload


def gen(slot, ids, n, flags=RESET | SEED, temp=0.0, seed=1, owner=None):
    seg = struct.pack("<II", 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids)
    return frame(GEN, struct.pack("<IIffQII", flags | (OWNER if owner else 0), n, temp, 0.95, seed, 1, 0) + seg + (owner or b""), slot)


class Worker:
    def __init__(self, prog, model, slots, mode, more=()):
        self.p = subprocess.Popen([prog, "-m", model, "-c", os.environ.get("CTX", "512"), "-t", "1", mode, "--slots", str(slots), *more, "--worker"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if "QUIET" in os.environ else None,
                                  pass_fds=[9] if "--fails" in sys.argv else [])
        self.b, self.log = b"", []
        t, _, p = self.read(300)
        assert t == READY, "the first frame is %r" % t
        self.ready = struct.unpack("<%dI" % (len(p) // 4), p[:len(p) // 4 * 4])

    def send(self, b):
        self.p.stdin.write(b)
        self.p.stdin.flush()

    def more(self, wait):
        if select.select([self.p.stdout], [], [], wait)[0]:
            b = os.read(self.p.stdout.fileno(), 1 << 16)
            self.b += b
            return bool(b)
        raise TimeoutError("no frame for %g s" % wait)

    def read(self, wait=60):
        """the next frame: type, slot, payload; None at the end"""
        while len(self.b) < 8 or len(self.b) < 8 + struct.unpack_from("<I", self.b)[0]:
            if not self.more(wait):
                assert not self.b, "a frame cut short: %r" % self.b[:40]
                return None, None, None
        n, ver, typ, slot = struct.unpack_from("<IBBH", self.b)
        assert ver == 1, self.b[:16]
        p, self.b = self.b[8:8 + n], self.b[8 + n:]
        self.log.append((typ, slot))
        return typ, slot, p

    def waiting(self):
        return len(self.b) >= 8 or bool(select.select([self.p.stdout], [], [], 0)[0])

    def take(self, got, until):
        """frames into got {slot: Got} until until() says so"""
        while not until():
            typ, slot, p = self.read()
            assert typ is not None, "the worker ended"
            got[slot].add(typ, p)

    def close(self):
        self.p.stdin.close()
        rest = {}
        while True:
            typ, slot, p = self.read()
            if typ is None:
                return self.p.wait(30), rest
            rest.setdefault(slot, []).append((typ, p))


class Got:
    """what came for one slot's request"""

    def __init__(self):
        self.ids, self.text, self.done, self.error, self.prompt, self.scored = [], b"", None, None, [], 0
        self.kept = None

    def add(self, typ, p):
        assert self.done is None and self.error is None, "a frame after the end: 0x%x" % typ
        if typ == TOKEN:
            i, n = struct.unpack_from("<II", p)
            assert len(p) == 8 + n
            self.ids.append(i)
            self.text += p[8:]
        elif typ == DONE:
            self.done = struct.unpack_from("<IIIIQQII", p)
            self.kept = struct.unpack("<I", p[40:])[0] if len(p) > 40 else None
        elif typ == ERROR:
            self.error = struct.unpack_from("<I", p)[0]
        elif typ == PROMPT:
            self.prompt += struct.unpack("<%dI" % (len(p) // 4), p)
        elif typ == SCORED:
            self.scored += 1
        else:
            raise AssertionError("frame 0x%x" % typ)

    def over(self):
        return self.done is not None or self.error is not None


def right(g, ids, n, ctx, eos, stop=None):
    """a request's frames for its prompt and max_tokens"""
    if g.done is None:
        return False
    s, flags, npr, ng, _, _, pos, cap = g.done
    room = ctx - len(ids) + 1
    if stop is not None:
        return s == stop and npr == len(ids) and ng == len(g.ids) and cap == ctx
    want = EOS if ng < min(n, room) else FULL if n > room else MAXTOK
    return (s == want and npr == len(ids) and ng == len(g.ids) and flags == 0 and pos == min(ctx, len(ids) + ng) and cap == ctx and
            not set(g.ids) & eos)


def main():
    a = sys.argv[1:]
    if "--fails" in a:
        os.dup2(os.memfd_create("fails"), 9)
        os.write(9, b"\0")
        os.set_inheritable(9, True)
    n = int(a[a.index("--slots") + 1]) if "--slots" in a else 4
    card, sure, mode = "--card" in a, "--sure" in a, "--fast" if "--fast" in a else "--exact"
    prog, model = os.path.abspath(a[0]), os.path.abspath(a[1])
    w = Worker(prog, model, n, mode)
    vocab, ctx, eos = w.ready[1], w.ready[2], set(w.ready[5:7])
    check("READY: %d slots" % n, w.ready[-2:] == (n, 2 if mode == "--fast" else 2 | 32), "it says %d, %d; context %d" % (*w.ready[-2:], ctx))
    if w.ready[-2] != n:
        return 1
    r = random.Random(3)

    def some(k):
        return [x for x in (r.randrange(256, min(vocab, 100000)) for _ in range(3 * k)) if x not in eos][:k]

    # together: 3 n requests, each slot's next one as soon as the one before has ended
    reqs = [(some(r.choice([1, 2, 7, 40, 70, 130, 200])), r.choice([1, 5, 12, 30])) for _ in range(3 * n)]
    todo, got, run, ends = list(enumerate(reqs)), {}, {}, {}
    w.log.clear()
    while todo or run:
        for s in range(n):
            if s not in run and todo and (len(run) < 2 or r.random() < 0.7):
                k, (ids, m) = todo.pop(0)
                run[s], got[s] = k, Got()
                w.send(gen(s, ids, m))
        typ, slot, p = w.read()
        got[slot].add(typ, p)
        if got[slot].over():
            ends[run.pop(slot)] = got[slot]
    wrong = [k for k, (ids, m) in enumerate(reqs) if not right(ends[k], ids, m, ctx, eos)]
    check("together: %d requests, each its frames and one DONE" % len(reqs), not wrong,
          "" if not wrong else "request %d: %r, prompt %d, max_tokens %d" % (wrong[0], ends[wrong[0]].done or ends[wrong[0]].error, len(reqs[wrong[0]][0]), reqs[wrong[0]][1]))
    turns = sum(x[1] != y[1] for x, y in zip(w.log, w.log[1:]))
    check("together: their frames come in between each other's", turns > len(reqs), "%d changes of slot in %d frames" % (turns, len(w.log)))
    if card:
        same = 0
        for k, (ids, m) in enumerate(reqs):
            g = {1: Got()}
            w.send(gen(1, ids, m))
            w.take(g, g[1].over)
            same += g[1].ids == ends[k].ids and g[1].text == ends[k].text
        check("together: the tokens each has alone", same == len(reqs) or mode == "--fast" and not sure, "%d of %d" % (same, len(reqs)))
        ids, m = some(50), 24
        g = {s: Got() for s in range(n)}
        for s in range(n):
            w.send(gen(s, ids, m, temp=0.9, seed=5 + s // 2))
        w.take(g, lambda: all(x.over() for x in g.values()))
        check("sampled: the same seed the same tokens, another seed others", g[0].ids == g[1].ids and (n < 3 or g[0].ids != g[2].ids) or mode == "--fast",
              str(g[0].ids[:6]))

    # refused, cancelled.  (A frame sent right behind a GENERATE comes before its first pass)
    got = {s: Got() for s in range(n)}
    for what, b, code, s in (("a busy slot", gen(0, some(5), 5), 13, 0), ("a slot that isn't there", gen(n, some(5), 5), 1, n),
                             ("an unknown frame", frame(9, b"", 1), 4, 1),
                             ("SCORE while another runs", frame(SCORE, struct.pack("<IIQ", 0, 0, 0), 1), 13, 1),
                             ("a prompt over the context", gen(1, [300] * (ctx + 1), 5), 8, 1), ("no prompt", gen(1, [], 5), 9, 1),
                             ("a token past the vocabulary", gen(1, [vocab], 5), 7, 1), ("a CANCEL with a payload", frame(CANCEL, b"x", 1), 1, 1)):
        ids, got[0] = some(20), Got()
        w.send(gen(0, ids, 6) + b)
        typ, slot, p = w.read()
        e = struct.unpack_from("<I", p)[0] if typ == ERROR else -1
        w.take(got, got[0].over)
        check("%s: ERROR %d, the other one goes on" % (what, code), slot == s and e == code and right(got[0], ids, 6, ctx, eos), str(e))
    w.send(gen(0, some(20), 200) + gen(1, some(300), 5) + frame(CANCEL, b"", 1))    # while its prompt is read
    got[0] = first = Got()
    w.take(got, got[1].over)
    check("cancelled in its prompt: DONE 4, nothing kept", got[1].done and got[1].done[0] == CANCELLED and not got[1].ids and got[1].done[1] == 2, str(got[1].done))
    for _ in range(20):                                 # (without a GPU it may have ended by then)
        got[1] = Got()
        w.send(gen(1, some(9), ctx - 20))
        w.take(got, lambda: len(got[1].ids) >= 2 or got[1].over())
        w.send(frame(CANCEL, b"", 1) + frame(CANCEL, b"", n - 1))    # (one without a request: nothing)
        w.take(got, got[1].over)
        if got[1].done[0] == CANCELLED:
            break
    check("cancelled while it writes: DONE 4", not card and got[1].done[0] == EOS or got[1].done[0] == CANCELLED and got[1].done[3] == len(got[1].ids) >= 2, str(got[1].done))
    got[1] = Got()
    ids = some(9)
    w.send(gen(1, ids, 4, flags=RESET | SEED | WANT_PROMPT))
    w.take(got, got[1].over)
    check("its slot takes another at once; PROMPT's ids", right(got[1], ids, 4, ctx, eos) and got[1].prompt == ids)
    got[1] = Got()
    w.send(gen(1, ids, 0))
    w.take(got, got[1].over)
    check("max_tokens 0: the prompt is read, DONE 2", got[1].done[:4] == (MAXTOK, 0, 9, 0), str(got[1].done))
    w.take(got, first.over)
    check("the first one had its 200 tokens", len(first.ids) == 200 or first.done[0] == EOS, "%d" % len(first.ids))
    got[1] = Got()
    ids = some(ctx - 3)
    w.send(gen(1, ids, 50))
    w.take(got, got[1].over)
    check("the context full: DONE 3", right(got[1], ids, 50, ctx, eos), str(got[1].done))
    tok = lambda ids: struct.pack("<II", 1, len(ids)) + struct.pack("<%dI" % len(ids), *ids)
    G, C = struct.pack("<II", 4, 0), struct.pack("<II", 5, 0)
    segs = [tok(some(12)), G, C, tok([300]), C, tok([301, 302])]
    s = n - 1
    got[s] = Got()
    w.send(frame(SCORE, struct.pack("<IIQ", 0, len(segs), 0) + b"".join(segs), s))
    w.take(got, got[s].over)
    check("SCORE alone, in slot %d" % s, got[s].done is not None and got[s].done[0] == 6 and got[s].scored == 2 or not card and got[s].error in (15, 16),
          str(got[s].done or got[s].error))

    # kept: slot 0's prompts, while slot 1 has a request all the time (so they are read in pieces of 64) or none has
    A, B = bytes(range(32)), bytes(range(31)) + b"x"
    for beside in (True, False):
        ids, other = some(300), {}
        ids2 = ids + some(40)
        ids3 = ids2[:200] + [x ^ 1 for x in some(100)]
        for k, (what, s, i, who, want) in enumerate((("the first", 0, ids, A, 0), ("the next message", 0, ids2, A, 256), ("in another slot", n - 1, ids2, A, 0),
                                                     ("another's", 0, ids2, B, 0), ("nobody's", 0, ids2, None, None), ("after nobody's", 0, ids2, A, 0),
                                                     ("parts at 200", 0, ids3, A, 128))):
            tokens = []
            for owner in (who, None) if card and mode == "--exact" and k in (1, 6) else (who,):    # (nobody's last: it leaves nothing)
                got = {x: Got() for x in range(n)}
                if beside:
                    w.send(gen(1, some(3), ctx - 20))
                    w.take(got, lambda: got[1].ids or got[1].over())
                g = got[s] = Got()
                w.send(gen(s, i, 9, owner=owner))
                w.take(got, g.over)
                if beside:
                    w.send(frame(CANCEL, b"", 1))
                    w.take(got, got[1].over)
                tokens.append(g.ids)
                if owner == who:
                    check("kept: %s%s" % (what, ", beside another" if beside else ""), right(g, i, 9, ctx, eos) and g.kept == want, str(g.kept))
            if len(tokens) == 2:
                check("kept: %s: the tokens of an empty cache" % what, tokens[0] == tokens[1], str(tokens[0][:6]))
    # ... with a key from its last message's end on; how many tokens of a guess at what is behind that are right isn't said (a template
    # may have no end behind a question)
    if mode == "--exact":
        eom = w.ready[12] if len(w.ready) >= 18 and w.ready[9] in (13, 22) else w.ready[5]     # (gpt-oss and Inkling 2 end a message with another
        head, tail, told = some(50) + [eom], some(40), []                                      # token than an answer: READY has its template's)
        for right_ones in (0, 1, 7, 20, 39, 40):
            for i in (head + tail, head + tail[:right_ones] + [x ^ 1 for x in some(60)]):
                got = {x: Got() for x in range(n)}
                w.send(gen(0, i, 3, flags=RESET | SEED | KEYED, owner=B))
                w.take(got, got[0].over)
            told.append(got[0].kept)
        check("kept: with a key from the last message's end on, and no word of what is behind it", told == [51] * 6, str(told))
    # ... of a prompt that was cancelled after some of its pieces: what was read; and nothing where a SCORE has run in between
    ids, most, wrong = some(ctx - 20), 0, []
    for _ in range(30):
        got = {x: Got() for x in range(n)}
        w.send(gen(1, some(3), ctx - 20))
        w.take(got, lambda: got[1].ids or got[1].over())
        t = time.time()
        w.take(got, lambda: len(got[1].ids) >= 5 or got[1].over())
        t = min((time.time() - t) / 4, 0.1)                # about a pass
        w.send(gen(0, ids, 9, owner=A))
        time.sleep(r.random() * 9 * t)
        w.send(frame(CANCEL, b"", 0) + frame(CANCEL, b"", 1))
        w.take(got, lambda: got[0].over() and got[1].over())
        g = got[0] = Got()
        w.send(gen(0, ids, 9, owner=A))
        w.take(got, g.over)
        if not right(g, ids, 9, ctx, eos) or g.kept % 128:
            wrong.append(g.done)
        most = max(most, g.kept if g.kept < (len(ids) - 1) // 128 * 128 else 0)
        w.send(gen(0, some(3), 0))                         # (nobody's: nothing of it is left)
        got[0] = Got()
        w.take(got, got[0].over)
    check("kept: a prompt cancelled in its pieces: what was read of it", not wrong and (most > 0 or ctx < 1200), str(wrong[:1] or most))
    tokens = []
    for owner, scored in ((A, False), (None, False), (A, False), (A, False), (A, True)):
        if scored:
            got[s] = Got()
            w.send(frame(SCORE, struct.pack("<IIQ", 0, len(segs), 0) + b"".join(segs), s))
            w.take(got, got[s].over)
        g = got[0] = Got()
        w.send(gen(0, ids, 9, owner=owner))
        w.take(got, g.over)
        tokens.append((g.kept, g.ids, right(g, ids, 9, ctx, eos)))
    check("kept: nothing after a SCORE", tokens[-1][2] and tokens[-1][0] == 0, str([t[0] for t in tokens]))
    check("kept: always the tokens of an empty cache", mode == "--fast" or not card or all(t[1] == tokens[1][1] for t in tokens))

    # random
    run, count, wrong = {}, 0, []
    for _ in range(600):
        s, x = r.randrange(n), r.random()
        if s not in run:
            ids, m = some(r.choice([1, 3, 20, 64, 65, 90, 150])), r.choice([0, 1, 3, 9, 40])
            run[s] = [Got(), ids, m, False]
            w.send(gen(s, ids, m, temp=r.choice([0.0, 0.0, 0.8]) if card else 0.0))
            count += 1
        elif x < 0.15:
            run[s][3] = True
            w.send(frame(CANCEL, b"", s))
        while w.waiting() or len(run) == n and r.random() < 0.8:
            typ, slot, p = w.read()
            q = run[slot]
            q[0].add(typ, p)
            if q[0].over():
                if not (right(*q[:3], ctx, eos) or q[3] and right(*q[:3], ctx, eos, CANCELLED)):
                    wrong.append((q[0].done, q[0].error, len(q[1]), q[2], q[3]))
                del run[slot]
    while run:
        typ, slot, p = w.read()
        run[slot][0].add(typ, p)
        if run[slot][0].over():
            del run[slot]
    check("random: %d requests, each ended once and as it has to" % count, not wrong, str(wrong[:1]) if wrong else "")

    # a pass that never ends: the first, the second ..  The GPU may still be at it, so each request at hand gets an error, the
    # worker ends without another word to it (gpu/bm/null/family.asm null_asked ends it with 97), and a new one answers
    hit = 0
    for k in list(range(n + 12)) + [n + 40, 2 * n + 90] if "--fails" in a else []:
        w.close()
        w = Worker(prog, model, n, mode)
        got = {s: Got() for s in range(n)}
        reqs = [(some(r.choice([1, 20, 150])), 300) for _ in range(n)]
        os.pwrite(9, bytes([k + 1]), 0)
        w.send(b"".join(gen(s, *reqs[s]) for s in range(n)))
        w.take(got, lambda: all(g.over() for g in got.values()))
        ends = [g.error if g.done is None else "right" if right(g, *reqs[s], ctx, eos) else g.done for s, g in got.items()]
        failed = os.pread(9, 1, 0) == b"\0"
        hit += failed
        if (ends.count(16) > 0) != failed or ends.count(16) + ends.count("right") != n:
            wrong.append((k, ends))
        os.pwrite(9, b"\0", 0)
        if failed:
            try:
                w.p.wait(30)                # (by itself: its input is open)
            except subprocess.TimeoutExpired:
                wrong.append((k, "the worker goes on"))
                w.p.kill()
                w = Worker(prog, model, n, mode)
                break
            rc, rest = w.close()
            if rc != 5 or rest:
                wrong.append((k, "the worker's end", rc, rest))
            w = Worker(prog, model, n, mode)
        g = {0: Got()}
        w.send(gen(0, *reqs[0]))
        w.take(g, g[0].over)
        if not right(g[0], *reqs[0], ctx, eos):
            wrong.append((k, "after it", g[0].done or g[0].error))
    if "--fails" in a:
        check("a pass without an answer: ERROR 16 for each, exit 5, a new worker answers", hit > 1 and not wrong, str(wrong[:2]) if wrong else "%d times" % hit)

    # the end: before the first pass, and while they write
    for busy in (False, True):
        got = {s: Got() for s in range(n)}
        w.send(b"".join(gen(s, some(30), 400) for s in range(n)))
        if busy:
            w.take(got, lambda: all(g.ids or g.over() for g in got.values()))
        rc, rest = w.close()
        for s, frames in rest.items():
            for f in frames:
                got[s].add(*f)
        check("EOF%s: a DONE for each, exit 0" % (" while they write" if busy else ""), rc == 0 and all(g.done and g.done[0] in
              (EOS, MAXTOK, FULL, CANCELLED) for g in got.values()), "exit %d" % rc)
        w = Worker(prog, model, n, mode)
    w.send(b"".join(gen(s, some(30), 400) for s in range(n)) + frame(GEN, b"", 0, ver=2))
    rc, rest = w.close()
    last = [(t, struct.unpack_from("<I", p)[0]) for f in rest.values() for t, p in f]
    check("another version: DONE 5 for each, ERROR 2, exit 5", rc == 5 and sorted(last) == [(DONE, FAILED)] * n + [(ERROR, 2)], "exit %d" % rc)
    print("gpu_slots_test: %s" % ("FAILED: " + "; ".join(bad) if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
