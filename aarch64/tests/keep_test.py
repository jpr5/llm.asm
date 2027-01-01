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
  keyed   an owner that is a prompt_cache_key (KEYED): a prompt goes on from the end of a message that the last one has too, 32 tokens or
          more behind the last such place or multiple of 128, and from the end of the last one's last message whatever its place; an
          owner that isn't a key, from a multiple alone
  answer  in fast mode with several slots a key's answer stays, too: its next prompt goes on from its end if it has all of it, else
          as if the answer weren't there.  Without a key only the prompt stays.  Written rows have other arithmetic than those that are read in pieces, so the answers behind
          them are compared in a run whose prompts are read token by token (--no-batch-prompt): there they are the same, byte for byte
  state   a model with a running state (--state) goes on from the copies that the engine took of it: as many tokens as the rules
          of keep_state.inc give, written down here a second time (Copies); chats with the same first message

  keep_test.py --bin ENGINE --model FILE [FILE ..] [--state] [--modes "--exact --fast"] [--run RUNNER] [--every N]
               [--slots "1 4"] [--fast-step N] [--near P] [--jobs N]
  --near: a GPU in fast mode rounds by the chunk, so there the answer is near that of the whole prompt, not the same bytes: every
  likely token's probability within P of it, and the same tokens until two are as likely as that
  FILE.ple beside a Qwen4 FILE is its table (--ple)
"""
import argparse, copy, math, multiprocessing, os, random, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import slots_test as st
from slots_test import SlotWorker, check
from gguf_to_asmbin import GGUF
from worker_test import (frame, generate_payload, score_payload, point_payload, seg_tokens, seg_text, T_GENERATE, T_CANCEL, T_SCORE, T_POINT,
                         T_TOKEN, T_LOGPROBS, T_DONE, T_ERROR, T_SCORED, T_HIDDEN, S_CANCEL)

F_OWNER, F_KEYED, F_SHARE, FEAT_KEEPS, FEAT_KEYED, FEAT_SHARES = 128, 256, 1024, 2, 32, 16
PIECE = 128             # KP_STEP (shared/keep_rules.inc): the pieces that kp_fit and kc_best go by, whatever the step
STEP = [PIECE]          # a request goes on from a multiple of so many tokens (--fast-step: another number in fast mode)
ALONE = [False]         # prompts are read token by token
MOST = [0.0]            # the farthest answer that was near enough or not
NEAR = [0.0]            # --near, in fast mode
APART = 32              # and a key's from the end of a message, so many behind the last such place
ME, YOU, KEY = b"M" * 32, b"M" * 31 + b"Y", b"K" * 32


def ends_message(w):
    """the token that ends a message: the one that ends an answer, but for gpt-oss and Inkling 2, whose template has another"""
    kind = struct.unpack("<I", w.ready[36:40])[0] if len(w.ready) >= 64 else 0
    return struct.unpack("<I", w.ready[48:52] if kind in (13, 22) else w.ready[20:24])[0]


def message_end(ids, eom):
    """behind the last message's end in a prompt, but for its last token; 0: there is none"""
    return next((i for i in range(len(ids) - 1, 0, -1) if ids[i - 1] == eom), 0)


def mark(ids, same, eom, last_end):
    """kp_mark: the last place that a prompt may go on from, if that many tokens are the last one's; last_end: None for an owner that is no
    key, else where the last one's last message ends, 0: nowhere"""
    at = same // STEP[0] * STEP[0]
    if last_end is not None:
        for i in range(at, same):
            if ids[i] == eom and i + 1 - at >= APART:
                at = i + 1
        if last_end <= same and len(ids) >= last_end + 3:
            at = max(at, last_end)
    return at


def fit(at, n):
    """kp_fit: where the reading of a prompt can go on, up to a token"""
    piece = at // PIECE * PIECE
    at = min(at, min(piece + PIECE, n) - 3)
    return at if at >= piece + 2 else piece


class Copies:
    """what aarch64/keep_state.inc and shared/keep_state.inc keep, over again"""
    MOST = 4

    def __init__(self, eom):
        self.eom, self.at, self.last, self.who, self.keyed = eom, set(), [], None, False

    def drop(self):
        self.at, self.last, self.who = set(), [], None

    def next(self, ids, owner, keyed=False):
        """-> the tokens that this prompt goes on from"""
        n, down = len(ids), lambda x: x // STEP[0] * STEP[0]
        same = 0
        if owner and owner == self.who:
            same = min(next((i for i, (a, b) in enumerate(zip(self.last, ids)) if a != b), min(len(self.last), n)), n - 1)
        self.at = {p for p in self.at if p <= same}
        q = mark(ids, same, self.eom, (message_end(self.last + [0], self.eom) if self.keyed else 0) if keyed else None)
        start = max((p for p in self.at if p <= q and (p % PIECE == 0 or keyed and n >= p + 3)), default=0)
        if not start:           # (kp_drop: a copy at another token goes, too)
            self.at = set()
        if not owner:
            self.drop()
            return None
        end = down(n - 1)
        first = next((i + 1 for i in range(end) if ids[i] == self.eom), end)
        last, part = 0, down(same)
        if keyed:
            last, f = fit(message_end(ids, self.eom), n), fit(q, n)
            last = last if last != start + 1 else 0
            part = f if f != start + 1 and abs(f - last) != 1 else part
        want = {end, last or max(end - STEP[0], 0), part, down(first)} - {0}
        for p in sorted(want - self.at):
            if p > start:
                if len(self.at) == self.MOST:
                    self.at.remove(min(self.at - want))
                self.at.add(p)
        self.last, self.who, self.keyed = ids[:n - 1], owner, keyed
        return start


class Keeper(SlotWorker):
    """had: what each slot's cache holds, where answers stay and a slot has one cache (--keep-mem 0): False: not known"""
    copies = None

    def __init__(self, cfg, model, slots=None, **kw):
        super().__init__(cfg, model, slots=slots, **kw)
        self.stays = "--fast" in cfg.engine_args and self.slots > 1
        self.told, self.had, self.asked = self.stays and "--keep-mem 0" in cfg.engine_args, {}, {}

    def stayed(self, s, r, w):
        """slot s is done: r gets the rule for the tokens it went on from, and whether written rows were among them"""
        if s not in self.asked:                 # SCORE, POINT: its cache was written over
            self.had.pop(s, None)
            return
        ids, owner, keyed = self.asked.pop(s)
        if ids is None:
            self.had[s] = False
            return
        last, eom, n, at = self.had.pop(s, None), ends_message(self), len(ids), 0
        if last is not False and owner:
            if last and last["owner"] == owner:
                same = min(next((i for i, (a, b) in enumerate(zip(last["ids"], ids)) if a != b), min(len(last["ids"]), n)), n - 1)
                whole = keyed and last["keyed"] and same == len(last["ids"])
                same = same if whole else min(same, last["len"] - 1)
                at = same if whole else fit(mark(ids, same, eom, last["end"] if keyed else None), n)
            r["rule"], r["written"] = at, bool(last) and at > last["read"]
        if owner:
            check(w[8] - n in (len(r["ids"]), len(r["ids"]) - 1) or w[0] == S_CANCEL, "DONE's position is %d after %d and %d tokens" % (w[8], n, len(r["ids"])))
            self.had[s] = w[0] != S_CANCEL and dict(ids=ids + r["ids"][:w[8] - n] if keyed else ids[:-1], owner=owner, keyed=keyed, len=n, end=message_end(ids, eom) if keyed else 0,
                                                    read=last["read"] if r.get("written") else n - 1)

    def ask(self, ids, owner=None, slot=0, keyed=False, share=None, segs=None, **kw):
        kw = dict(dict(max_tokens=4, top_n=20), **kw)
        p = bytearray(generate_payload(segs or [seg_tokens(ids)], **kw))
        if owner:
            p[0] |= F_OWNER
            p[1] |= F_KEYED >> 8 if keyed else 0
            p[1] |= F_SHARE >> 8 if share else 0
            p += owner + (share or b"")
        if self.told:
            self.asked[slot] = (None if segs else list(ids), owner, keyed)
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
                if self.told and t == T_DONE:
                    self.stayed(s, out[s], w)
                left.discard(s)
            else:
                raise AssertionError("frame 0x%x" % t)
        return out

    def one(self, ids, owner=None, slot=0, keyed=False, **kw):
        self.ask(ids, owner, slot, keyed, **kw)
        r = self.answers([slot])[slot]
        if self.copies:
            r["rule"] = self.copies.next(ids, owner, keyed)
        return r


class Cold:
    """the same prompts on a worker that no owner is named to, each asked once"""
    def __init__(self, a, model, slots=1):
        self.w, self.had = Keeper(a, model, slots=slots), {}

    def one(self, ids, **kw):
        k = (tuple(ids), tuple(sorted(kw.items())))
        if k not in self.had:
            self.had[k] = self.w.one(ids, **kw)
            check(self.had[k]["kept"] is None, "DONE speaks of kept tokens without an owner")
        return self.had[k]


BEHIND = [0]            # prompts that went on from an answer


def picks(raw):
    """TOKEN and LOGPROBS frames -> a token and the 20 likeliest ones' probabilities each, and what else there is"""
    out, i, top = [], 0, None
    while i < len(raw):
        if raw[i] == T_LOGPROBS:
            n, top = struct.unpack_from("<I", raw, i + 9)[0], {}
            i += 17
            for _ in range(n):
                t, nb, lp = struct.unpack_from("<IId", raw, i)
                top[t], i = math.exp(lp), i + 16 + nb
        elif raw[i] == T_TOKEN:
            t, nb = struct.unpack_from("<II", raw, i + 1)
            out.append((t, top))
            i += 9 + nb
        else:
            raise AssertionError("frame 0x%x" % raw[i])
    return out


def far(got, want):
    """how far two answers are apart: the largest difference of a likely token's probability, as long as they write the same"""
    d = 0.0
    for (t, p), (u, q) in zip(got, want):
        d = max([d] + [abs(p[k] - q[k]) for k in p.keys() & q.keys()] + [abs(p.get(u, 0) - q[u]), abs(q.get(t, 0) - p[t])])
        if t != u:
            return max(d, abs(p[t] - p.get(u, 0)))
    return d if len(got) == len(want) else 1.0


def same(what, got, want, kept):
    kept = got["rule"] if "rule" in got else kept and kept // STEP[0] * STEP[0]
    BEHIND[0] += bool(got.get("written"))
    ok = got["done"] if got.get("written") and not ALONE[0] else got["raw"] == want["raw"] and got["stop"] == want["stop"] and got["done"] and got["n"] == want["n"]
    if not ok and NEAR[0] and got["done"] and want["done"] and got["n"] == want["n"]:
        d = far(picks(got["raw"]), picks(want["raw"]))
        MOST[0], ok = max(MOST[0], d), d <= NEAR[0]
    check(ok, "%s: another answer than from the whole prompt" % what)
    check(got["kept"] == kept, "%s: %r tokens kept, not %r" % (what, got["kept"], kept))


class Keyed:
    """what a keyed owner's prompt goes on from, over again (aarch64/keep.inc, shared/keep.inc), for a model without copies"""
    def __init__(self, w, cold, eom, slot):
        self.w, self.cold, self.eom, self.slot, self.last = w, cold, eom, slot, None

    def one(self, what, ids, keyed=True, **kw):
        last, n = self.last or [], len(ids)
        s = min(next((i for i, (a, b) in enumerate(zip(last, ids)) if a != b), min(len(last), n)), n - 1, max(len(last) - 1, 0))
        r = self.w.one(ids, KEY, self.slot, keyed=keyed, **kw)
        if "rule" not in r:
            r["rule"] = fit(mark(ids, s, self.eom, (message_end(last, self.eom) if self.keyed else 0) if keyed and last else None), n)
        same(what, r, self.cold.one(ids, **kw), None)
        self.last, self.keyed = ids, keyed
        return r


def keyed(a, model, w, cold, ids, ctx, rng):
    eos, slot = ends_message(w), w.slots - 1
    if not check(w.features & FEAT_KEYED, "READY's features %#x: no word of keys" % w.features):
        return
    w.one(ids(5), YOU, slot)
    k, begin = Keyed(w, cold, eos, slot), ids(3)            # (a reply's beginning, which the next prompt has in another form)
    chat, gains = ids(9) + [eos], 0
    for turn in range(9):
        chat += ids(rng.choice((2, 11, 40))) + [eos]
        r = k.one("a key's short chat, turn %d" % turn, chat + begin + ids(2), max_tokens=7)
        gains += turn > 0 and r["kept"] > 0
        chat = (chat + begin[:rng.randrange(4)] + r["ids"] + [eos])[:ctx - 80]
    check(gains == 8, "a key's short chat: %d of 8 next messages found something" % gains)
    whole = ids(70) + [eos] + ids(60) + [eos] + ids(6)
    for c in list(range(1, len(whole) + 1, a.every)) + [70, 71, 72, 130, 131, 132, 133, 137, len(whole) - 1, len(whole)]:
        k.one("a key's prompt", whole, max_tokens=1)
        k.one("a key's prompt cut at %d" % c, whole[:c] + [x if x != y else x % 900 + 1 for x, y in zip(ids(30), (whole + [0] * 30)[c:c + 30])])
    for end in (1, 2, 3, 126, 127, 128, 129, 130, 254, 255, 256, 257):     # pieces of one token, two, .. beside the places where a prompt
        for more in (1, 2, 3, 4, 129):                                    # read whole is cut
            if end + more + 14 < ctx:
                head = ids(end - 1) + [eos]
                k.one("a key's last message ends at %d" % end, head + ids(3), max_tokens=1)
                k.one("and %d tokens after it" % more, head + ids(more), max_tokens=1)
                k.one("and all of that, and more", k.last + ids(5))
    k.one("a key's prompt", whole, max_tokens=1)
    k.one("the same owner, but not as a key", whole + ids(9), keyed=False)
    k.one("and as one again", whole + ids(19))
    open_end = ids(90) + [eos] + [x if x != eos else 0 for x in ids(40)]     # a last question without an end behind it (Mistral, DeepSeek R1):
    told = set()                                                        # how much of a guess at it is right isn't said
    for c in range(91, 131):
        k.one("a question without an end", open_end, max_tokens=1)
        told.add(k.one("a guess at it, %d tokens right" % (c - 91), open_end[:c] + [x % 900 + 1 for x in open_end[c:]] + ids(9), max_tokens=1)["kept"] if c < 128 else 128)
    check(told <= {0, 91, 128} and len(told - {128}) == 1, "guesses at a question without an end kept %s" % sorted(told))
    plain = lambda n: [x if x != eos else 0 for x in ids(n)]
    # another question about the same document, which is a message of its own: from its end.  A model with a state has a copy there once
    # two questions have parted there
    doc, kept = plain(40) + [eos] + plain(170) + [eos], []
    for q in range(4):
        kept.append(k.one("question %d about a document" % q, doc + begin + plain(12 + q) + [eos] + begin, max_tokens=1)["kept"])
    check(kept[2 if w.copies else 1:] == [212] * (2 if w.copies else 3), "questions about a document of 212 tokens kept %s" % kept)
    # messages of a few tokens: a guess that has the first ones right, and errs in the next, hears no more than one that errs at once
    short = sum((plain(9) + [eos] for _ in range(5)), []) + begin
    told = {}
    for c in (3, 9, 10, 12, 19, 20, 25, 30, 31, 33, 39, 40, 45, 49):
        k.one("five short messages", short, max_tokens=1)
        told[c] = k.one("a guess at them, %d tokens right" % c, short[:c] + [x % 900 + 1 if x % 900 + 1 != eos else 7 for x in short[c:]] + plain(9), max_tokens=1)["kept"]
    check(all(told[c] == 0 for c in told if c < 40) and all(told[c] <= 40 for c in told), "guesses at short messages kept %s" % told)   # (30: a copy
    # that the guess before left; whoever hears of it has 40 right)
    # the template's token written by a client in a message is text, and ends none
    text = GGUF(model).kv.get("tokenizer.ggml.tokens", []) if model.endswith(".gguf") else []
    if eos < len(text) and text[eos]:
        head, had = plain(45), w.copies
        w.copies = None
        for end, want in ((seg_tokens([eos]), 46), (seg_text(bytes(text[eos])), 0)):
            w.one(ids(5), YOU, slot)
            for q in range(3):
                r = w.one([], KEY, slot, keyed=True, segs=[seg_tokens(head), end, seg_tokens(plain(30))], max_tokens=1)
            check(r["done"] and r["kept"] == want, "%r in a message, as %s: %d kept" % (text[eos], "text" if want == 0 else "its end", r["kept"]))
        w.one(ids(5), YOU, slot)
        k.last, w.copies = None, had and Copies(eos)
    k.one("a prompt without a message's end", [x for x in ids(100) if x != eos])
    k.one("and what follows it", k.last + ids(30))
    if not w.copies:            # cancelled in its prompt: not all of it was read, and its last message's end says nothing
        big = ids(min(ctx - 60, 1400))
        big[20] = eos
        w.one(ids(5), YOU, slot)
        w.ask(big, KEY, slot, True, max_tokens=50)
        w.send(frame(T_CANCEL, b"", reserved=slot))
        n = w.answers([slot])[slot]["n"]
        r = w.one(big[:n - 3] + ids(30) if n > 40 else big, KEY, slot, keyed=True)
        check(n >= len(big) or r["kept"] % STEP[0] == 0, "after a cancel at %d of %d: %d kept" % (n, len(big), r["kept"]))


def rss(w):
    return sum(int(l.split()[1]) for l in open("/proc/%d/status" % w.p.pid) if l.startswith("RssAnon"))


def run(a, model, slots, rng):
    w = Keeper(a, model, slots=slots)
    cold = Cold(a, model, 1 if "--exact" in a.engine_args else w.slots)     # (an engine with slots may read a prompt in fast mode with other arithmetic than one without)
    if not check(w.features & FEAT_KEEPS, "READY's features %#x: it keeps nothing" % w.features):
        return
    ctx, vocab = struct.unpack("<II", w.ready[8:12] + w.ready[4:8])
    if a.state:
        w.copies = Copies(ends_message(w))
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

    keyed(a, model, w, cold, ids, ctx, rng)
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
        w.copies = Copies(ends_message(w))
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
        eos, chats = w.copies.eom, []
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
    check(not w.told or BEHIND[0], "no prompt went on from an answer")
    check(w.stop() == 0, "exit")
    cold.w.stop()


def task(t):
    a, f, what, one, args = t
    one(a, os.path.abspath(f), *args)
    print("%s %s %s%s%s" % ("FAIL" if st.FAILS else "ok  ", os.path.basename(f), what, ", %d prompts behind answers" % BEHIND[0] if BEHIND[0] else "",
                            ", %.1e from the whole prompt's at most" % MOST[0] if NEAR[0] else ""), flush=True)
    return len(st.FAILS)


def spread(name, a, tasks):
    """(engine_args, file, what to call it, function, its arguments behind a and the file) each in a process of its own, a.jobs at a time"""
    a.bin, a.run, a.kernel, a.models = os.path.abspath(a.bin), a.run.split(), "", "."
    todo = []
    for args, f, *rest in tasks:
        b = copy.copy(a)
        b.engine_args = args + (" --ple " + os.path.abspath(f) + ".ple" if os.path.exists(f + ".ple") else "")
        todo.append((b, f, *rest))
    with multiprocessing.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        bad = sum(pool.imap_unordered(task, todo, 1))
    print("%s: %s" % (name, "%d failed" % bad if bad else "all passed"))
    return 1 if bad else 0


def one(a, f, step, near, slots):
    STEP[0], NEAR[0], ALONE[0] = step, near, "--no-batch-prompt" in a.engine_args
    run(a, f, slots, random.Random(slots))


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
    ap.add_argument("--near", type=float, default=0.0, metavar="P")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--jobs", type=int, default=max((os.cpu_count() or 1) // 4, 1), help="engines pairs at a time, two threads each")
    a = ap.parse_args()
    mem = "" if os.path.basename(a.bin.split()[0]) == "tie-metal" else " --keep-mem 0"         # (a CPU engine's flag)
    todo = [(mode, slots) for mode in a.modes.split() for slots in map(int, a.slots.split())]
    todo += [("--fast --no-batch-prompt", slots) for mode, slots in todo if mode == "--fast" and slots > 1]
    return spread("keep", a, [(mode + mem, f, "%s, --slots %d" % (mode, slots), one, (*((128, 0.0) if mode == "--exact" else (a.fast_step, a.near)), slots))
                              for f in a.model for mode, slots in todo])


if __name__ == "__main__":
    sys.exit(main())
