#!/usr/bin/env python3
"""What a slot keeps of its last prompt (OWNER, aarch64/DESIGN.md) against prompts read whole.

A worker that keeps prompts gets the same requests as one that is never told an owner, and must send the same TOKEN and LOGPROBS bytes
(the 20 likeliest tokens with their float64 probabilities, at every token), with one slot and with several:
  cut     a prompt that parts from the last one after 0, 1, 2, .. tokens, every place there is, and is shorter, as long, or longer
  chat    a chat whose prompts grow, answers in them; the same prompt again; one that fills the context, twice
  owner   another owner, or none: nothing is kept and DONE says 0 (or nothing at all), and the pages of the last one's are gone
  cancel  a request that is cancelled in its prompt or while it writes: the next one is right
  others  SCORE, POINT and a refused request in between: what they write over isn't used again
  slots   four chats of four owners side by side, and slots that change their owner
  state   a model with a running state (--state) goes on from the copies that the engine took of it: as many tokens as the rules
          of keep_state.inc give, written down here a second time (Copies); chats with the same first message

  keep_test.py --bin ENGINE --model FILE [FILE ..] [--state] [--modes "--exact --fast"] [--run RUNNER] [--every N]
               [--slots "1 4"] [--fast-step N]
  FILE.ple beside a Qwen4 FILE is its table (--ple)
"""
import argparse, os, random, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slots_test as st
from slots_test import SlotWorker, check
from worker_test import (frame, generate_payload, score_payload, point_payload, seg_tokens, T_GENERATE, T_CANCEL, T_SCORE, T_POINT,
                         T_TOKEN, T_LOGPROBS, T_DONE, T_ERROR, T_SCORED, T_HIDDEN)

F_OWNER, FEAT_KEEPS = 128, 2
STEP = [128]            # a request goes on from a multiple of so many tokens (--fast-step: another number in fast mode)
ME, YOU = b"M" * 32, b"M" * 31 + b"Y"


class Copies:
    """what aarch64/keep_state.inc and shared/keep_state.inc keep, over again"""
    MOST = 4

    def __init__(self, eos):
        self.eos, self.at, self.last, self.who = eos, set(), [], None

    def drop(self):
        self.at, self.last, self.who = set(), [], None

    def next(self, ids, owner):
        """-> the tokens that this prompt goes on from"""
        n, down = len(ids), lambda x: x // STEP[0] * STEP[0]
        same = 0
        if owner and owner == self.who:
            same = min(next((i for i, (a, b) in enumerate(zip(self.last, ids)) if a != b), min(len(self.last), n)), n - 1)
        self.at = {p for p in self.at if p <= same}
        start = max(self.at, default=0)
        if not owner:
            self.drop()
            return None
        end = down(n - 1)
        first = next((i + 1 for i in range(end) if ids[i] == self.eos), end)
        want = {end, max(end - STEP[0], 0), down(same), down(first)} - {0}
        for p in sorted(want - self.at):
            if p > start:
                if len(self.at) == self.MOST:
                    self.at.remove(min(self.at - want))
                self.at.add(p)
        self.last, self.who = ids[:n - 1], owner
        return start


class Keeper(SlotWorker):
    copies = None
    def ask(self, ids, owner=None, slot=0, **kw):
        kw = dict(dict(max_tokens=4, top_n=20), **kw)
        p = bytearray(generate_payload([seg_tokens(ids)], **kw))
        if owner:
            p[0] |= F_OWNER
            p += owner
        self.send(frame(T_GENERATE, bytes(p), reserved=slot))

    def answers(self, slots, on_token=None):
        """as collect, with DONE's cached tokens (None: it says nothing)"""
        out, left = {s: dict(raw=b"", ids=[]) for s in slots}, set(slots)
        while left:
            t, s, p = self.read()
            if t in (T_TOKEN, T_LOGPROBS):
                out[s]["raw"] += bytes([t]) + p
                if t == T_TOKEN:
                    out[s]["ids"].append(struct.unpack("<I", p[:4])[0])
                    if on_token:
                        on_token(s, len(out[s]["ids"]))
            elif t in (T_SCORED, T_HIDDEN):
                out[s]["raw"] += bytes([t]) + p
            elif t in (T_DONE, T_ERROR):
                w = struct.unpack("<%dI" % (len(p) // 4), p) if t == T_DONE else struct.unpack("<I", p[:4])
                out[s].update(done=t == T_DONE, stop=w[0], n=w[2] if t == T_DONE else 0, kept=w[10] if t == T_DONE and len(w) == 11 else None)
                left.discard(s)
            else:
                raise AssertionError("frame 0x%x" % t)
        return out

    def one(self, ids, owner=None, slot=0, **kw):
        self.ask(ids, owner, slot, **kw)
        r = self.answers([slot])[slot]
        if self.copies:
            r["rule"] = self.copies.next(ids, owner)
        return r


class Cold:
    """the same prompts on a worker that no owner is named to, each asked once"""
    def __init__(self, a, model):
        self.w, self.had = Keeper(a, model, slots=1), {}

    def one(self, ids, **kw):
        k = (tuple(ids), tuple(sorted(kw.items())))
        if k not in self.had:
            self.had[k] = self.w.one(ids, **kw)
            check(self.had[k]["kept"] is None, "DONE speaks of kept tokens without an owner")
        return self.had[k]


def same(what, got, want, kept):
    kept = got["rule"] if "rule" in got else kept and kept // STEP[0] * STEP[0]
    ok = got["raw"] == want["raw"] and got["stop"] == want["stop"] and got["done"] and got["n"] == want["n"]
    check(ok, "%s: another answer than from the whole prompt" % what)
    check(got["kept"] == kept, "%s: %r tokens kept, not %r" % (what, got["kept"], kept))


def rss(w):
    return sum(int(l.split()[1]) for l in open("/proc/%d/status" % w.p.pid) if l.startswith("RssAnon"))


def run(a, model, slots, rng):
    w, cold = Keeper(a, model, slots=slots), Cold(a, model)
    if not check(w.features & FEAT_KEEPS, "READY's features %#x: it keeps nothing" % w.features):
        return
    ctx, vocab = struct.unpack("<II", w.ready[8:12] + w.ready[4:8])
    if a.state:
        w.copies = Copies(struct.unpack("<I", w.ready[20:24])[0])
    ids = lambda n: [rng.randrange(1, min(vocab, 1000)) for _ in range(n)]
    last = w.slots - 1
    n0 = min(300, ctx - 50)         # (one synthetic model has a context of 256)
    a0 = ids(n0)
    for c in list(range(0, n0 + 1, a.every)) + [c for c in (1, 127, 128, 129, 130, 255, 256, 257, 258, n0 - 1, n0) if c <= n0]:
        w.one(a0, ME, last, max_tokens=2)
        for more in ((1,), (40,) if c % 3 == 0 else ()):
            for m in more:
                b = a0[:c] + [x if x != y else x % 900 + 1 for x, y in zip(ids(m), (a0 + [0] * m)[c:c + m])]
                w.one(a0, ME, last, max_tokens=1)
                same("cut at %d, %d more" % (c, m), w.one(b, ME, last), cold.one(b), min(c, len(a0) - 1, len(b) - 1))
        if c:
            w.one(a0, ME, last, max_tokens=1)
            same("the first %d again" % c, w.one(a0[:c], ME, last), cold.one(a0[:c]), c - 1)

    chat, had = ids(150), 0
    w.one(ids(9), YOU, 0)
    for turn in range(6):
        r = w.one(chat, ME, 0, max_tokens=12)
        same("turn %d of a chat" % turn, r, cold.one(chat, max_tokens=12), had)
        same("turn %d again" % turn, w.one(chat, ME, 0, max_tokens=12), cold.one(chat, max_tokens=12), len(chat) - 1)
        had = len(chat) - 1
        chat = (chat + r["ids"] + ids(rng.choice((1, 7, 145))))[:ctx - 30]
    full = ids(ctx)
    for k in (0, ctx - 1):
        same("a prompt that fills the context", w.one(full, ME, 0), cold.one(full), k)
    same("one less, sampled", w.one(full[:-1], ME, 0, temp=0.9, seed=5, max_tokens=8), cold.one(full[:-1], temp=0.9, seed=5, max_tokens=8), ctx - 2)

    big, small = ids(min(ctx - 8, 1500)), ids(5)
    w.one(big, ME, 0)
    before = rss(w) if not a.run and os.path.exists("/proc/self/status") else 0
    same("another owner with the same prompt", w.one(big[:700], YOU, 0), cold.one(big[:700]), 0)
    same("and the first one again", w.one(big[:700], ME, 0), cold.one(big[:700]), 0)
    w.one(big, ME, 0)
    same("nobody's", w.one(big[:700], None, 0), cold.one(big[:700]), None)
    same("somebody's after nobody's", w.one(big[:700], YOU, 0), cold.one(big[:700]), 0)
    w.one(big, ME, 0)
    same("a short one of another owner", w.one(small, YOU, 0), cold.one(small), 0)
    if before and "--exact" in a.engine_args:       # (fast mode's cache is half as large: hardly more than a page of 64 KiB)
        check(rss(w) < before - 50, "the last owner's pages are still there: %d kB, %d kB with them" % (rss(w), before))

    w.ask(big, ME, 0, max_tokens=50)
    w.send(frame(T_CANCEL, b"", reserved=0))
    r = w.answers([0])[0]
    if w.copies:            # (how far it read is the machine's: a clean start, once it is compared)
        w.copies = None
    got = w.one(big, ME, 0)
    same("after a cancel in the prompt", got, cold.one(big), got["kept"])
    check(got["kept"] is not None and got["kept"] <= r["n"], "%r kept of a prompt of which %d were read" % (got["kept"], r["n"]))
    if a.state:
        w.one(small, None, 0)
        w.copies = Copies(struct.unpack("<I", w.ready[20:24])[0])
        w.one(chat, ME, 0)
    w.ask(chat, ME, 0, max_tokens=400)
    w.answers([0], lambda s, k: k == 3 and w.send(frame(T_CANCEL, b"", reserved=0)))
    if w.copies:
        w.copies.next(chat, ME)
    if w.slots == 1:            # (a CANCEL that comes when all is over has nothing to cancel)
        same("after a cancel while it wrote", w.one(chat, ME, 0), cold.one(chat), len(chat) - 1)

    for kind, t, p in (("SCORE", T_SCORE, score_payload([seg_tokens(small)], [([], [[seg_tokens([7, 8])], [seg_tokens([9])]])])),
                       ("POINT", T_POINT, point_payload([seg_tokens(small)], [[[seg_tokens([7, 8])], [seg_tokens([9])]]]))):
        w.one(chat, ME, 0)
        w.send(frame(t, p, reserved=0))
        r = w.answers([0])[0]
        if w.copies and r["done"]:
            w.copies.drop()
        same("after a %s" % kind, w.one(chat, ME, 0), cold.one(chat), 0 if r["done"] else len(chat) - 1)
    w.one(chat, ME, 0)
    w.send(frame(T_GENERATE, generate_payload([seg_tokens([vocab])]), reserved=0))
    check(not w.answers([0])[0]["done"], "a token beyond the vocabulary is let through")
    same("after a refused request", w.one(chat, ME, 0), cold.one(chat), len(chat) - 1)

    if w.copies:            # chats that begin with the same message, in turns; and one whose end was never the same
        eos, chats = w.copies.eos, []
        w.one(small, None, 0)
        for i in range(3):
            chats.append(first + ids(rng.choice((90, 200))) if chats else (first := ids(min(300, ctx // 4)) + [eos] + ids(20)))
        for turn in range(4):
            for i in (0, 1, 2, 2, 1):
                chats[i] = (chats[i] + [eos] + ids(rng.choice((5, 60, 140))))[:ctx - 30]
                same("chat %d of three with the same first message, turn %d" % (i, turn), w.one(chats[i], ME, 0), cold.one(chats[i]), None)

    if w.slots > 1:
        chats = [ids(rng.randrange(100, 300))[:ctx - 30] for _ in range(w.slots)]
        who, had = [bytes([65 + i]) * 32 for i in range(w.slots)], [0] * w.slots
        for i in range(w.slots):
            w.one(small, YOU, i)
        for turn in range(6):
            for i in rng.sample(range(w.slots), w.slots):
                w.ask(chats[i], who[i], i, max_tokens=6 + 5 * i)
            r = w.answers(range(w.slots))
            for i in range(w.slots):
                same("slot %d, turn %d, beside the others" % (i, turn), r[i], cold.one(chats[i], max_tokens=6 + 5 * i), had[i])
                had[i] = len(chats[i]) - 1
                chats[i] = (chats[i] + r[i]["ids"] + ids(rng.randrange(1, 100)))[:ctx - 30]
            if turn == 3:       # two change places
                chats[0], chats[1], who[0], who[1], had[0], had[1] = chats[1], chats[0], who[1], who[0], 0, 0
    check(w.stop() == 0, "exit")
    cold.w.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--run", default="")
    ap.add_argument("--every", type=int, default=1, help="cut at every N-th token")
    ap.add_argument("--slots", default="1 4")
    ap.add_argument("--state", action="store_true", help="the models have a running state: they go on from copies of it")
    ap.add_argument("--fast-step", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    a.bin, a.run, a.kernel, a.models = os.path.abspath(a.bin), a.run.split(), "", "."
    for f in a.model:
        for mode in a.modes.split():
            STEP[0] = 128 if mode == "--exact" else a.fast_step
            for slots in map(int, a.slots.split()):
                a.engine_args, bad = mode + (" --ple " + os.path.abspath(f) + ".ple" if os.path.exists(f + ".ple") else ""), len(st.FAILS)
                run(a, os.path.abspath(f), slots, random.Random(slots))
                print("%s %s %s, --slots %d" % ("ok  " if len(st.FAILS) == bad else "FAIL", os.path.basename(f), mode, slots), flush=True)
    print("keep: %s" % ("%d failed" % len(st.FAILS) if st.FAILS else "all passed"))
    return 1 if st.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
