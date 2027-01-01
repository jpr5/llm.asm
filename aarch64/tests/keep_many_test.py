#!/usr/bin/env python3
"""Several kept prompts (aarch64/keep_many.inc, shared/keep_many.inc): every answer against
the prompt read whole, on a worker that no owner is named to, and how much of it was there.

  turns   the chats of four owners, message by message in turns, and nobody's requests, a SCORE and a POINT in between: each goes on
          from what its own last prompt left
  alike   an owner's second chat with the same long instructions, and then the first one's next message: both find what is theirs
          (the rows are copied)
  many    more owners than there are caches: the ones that waited the longest are gone, the others aren't
  guess   whoever has another owner's prompt, whole or in part, finds nothing
  shares  --keep-shares 3, with a credential for each request: what one does, however much, pushes out none of another one's; one more than
          there are shares has its last prompt until somebody else asks; an idle share goes to the next who needs one, and what was in it
          is gone; each has the same part of the memory
  little  --keep-mem 0: one prompt, as with one cache; --keep-mem N: no more than N MiB, and all answers right
  random  what comes: owners, keys, nobody, cancels
  slots   a model that runs several requests at once: twelve chats on whatever slot is free, four at a time, each goes on from its own last
          prompt; a request never has another running one's cache, even with the same prompt; a busy credential beside another one; a share is
          not taken while a request of its credential runs; and what comes, with SCORE, POINT and cancels

  keep_many_test.py --bin ENGINE --model FILE [FILE ..] [--modes "--exact --fast"] [--run RUNNER] [--rounds N] [--jobs N]
  FILE.ple beside a Qwen4 FILE is its table (--ple); Qwen4 keeps one prompt"""
import argparse, os, random, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import slots_test as st
from slots_test import check
from gguf_to_asmbin import GGUF
from keep_test import Cold, Keeper, ends_message, spread, BEHIND, FEAT_KEEPS, FEAT_KEYED, FEAT_SHARES
from worker_test import frame, score_payload, point_payload, seg_tokens, T_CANCEL, T_SCORE, T_POINT, T_TOKEN, T_LOGPROBS, T_DONE, T_ERROR

MOST = 15           # prompts that wait beside the running one (KM_MAX - 1)
who = lambda i: bytes([1 + i]) * 32


def right(what, got, want, stays=False):
    """stays: written rows stay (a key's, in fast mode with slots), and an answer behind them may have other bytes, but where prompts are read
    token by token"""
    if stays and got["kept"] and got["done"]:
        BEHIND[0] += 1
        return True
    return check(got["raw"] == want["raw"] and got["stop"] == want["stop"] and got["done"] and got["n"] == want["n"], "%s: another answer than from the whole prompt" % what)


def rss(w):
    return sum(int(l.split()[1]) for l in open("/proc/%d/status" % w.p.pid) if l.startswith("RssAnon")) / 1024


def rowbytes(model):
    """bytes that a token takes in a cache of 16-bit floats; 0: another kind of model than this counts for"""
    kv = GGUF(model).kv
    if kv.get("general.architecture") != b"qwen3":
        return 0
    return 2 * 2 * kv["qwen3.block_count"] * kv["qwen3.attention.head_count_kv"] * kv["qwen3.attention.key_length"]


def several(a, model, rng, w, cold):
    mode, N = a.engine_args, w.slots
    ctx, vocab, eos = struct.unpack("<I", w.ready[8:12])[0], struct.unpack("<I", w.ready[4:8])[0], ends_message(w)
    ids = lambda n: [x if x != eos else 0 for x in (rng.randrange(1, min(vocab, 1000)) for _ in range(n))]
    if not check(w.features & FEAT_SHARES and w.features & FEAT_KEYED, "READY with slots: features %#x" % w.features):
        return

    def together(what, reqs, **kw):
        """[(owner, prompt, credential, tokens that are there, or None: any)], each in a slot, at the same time"""
        slots = rng.sample(range(N), len(reqs))
        send, sent = w.send, []
        w.send = sent.append                    # (in one piece: a small model answers the first one before the last is written)
        for s, (o, p, c, _) in zip(slots, reqs):
            w.ask(p, o, s, keyed=bool(o and o[0] % 2), share=c, **kw)
        w.send = send
        send(b"".join(sent))
        r = w.answers(slots)
        for s, (o, p, c, want) in zip(slots, reqs):
            right("%s, slot %d" % (what, s), r[s], cold.one(p, **kw), w.stays and o and o[0] % 2 and "--no-batch-prompt" not in mode)
            check(want is None or r[s]["kept"] == want, "%s, slot %d: %r kept, not %r" % (what, s, r[s]["kept"], want))
        return [r[s] for s in slots]

    # twelve chats
    chats, had = [ids(rng.randrange(20, 190)) + [eos] + ids(3) for _ in range(12)], [0] * 12
    for turn in range(5):
        order = rng.sample(range(12), 12)
        for four in (order[k:k + N] for k in range(0, 12, N)):
            rs = together("twelve chats, turn %d" % turn, [(who(i), chats[i], None, None) for i in four], max_tokens=rng.randrange(2, 9))
            for i, r in zip(four, rs):
                low = had[i] if i % 2 == 0 else had[i] // 128 * 128             # (who(i) is a key for an even i)
                check(r["kept"] >= low - 3 and (turn > 0 or not r["kept"]), "twelve chats, turn %d: %d kept, %d were alike" % (turn, r["kept"], had[i]))
                had[i] = len(chats[i]) - 3
                chats[i] = (chats[i][:-3] + r["ids"] + ids(rng.choice((2, 30, 70))) + [eos] + ids(3))[:ctx - 20]

    # one prompt of one owner in all slots at once: one goes on in the cache, the others don't see it
    p = ids(300)
    together("a prompt", [(who(50), p, None, 0)])
    rs = together("the same prompt in all slots", [(who(50), p, None, None)] * N, max_tokens=20)
    check(sorted(r["kept"] for r in rs) == [0] * (N - 1) + [256], "the same prompt in all slots: %s kept" % [r["kept"] for r in rs])
    together("and again", [(who(50), p, None, 256)] * N, max_tokens=20)

    # what comes
    known, busy = [[] for _ in range(9)], {}
    for k in range(a.rounds):
        s = rng.choice([s for s in range(N) if s not in busy])
        x = rng.random()
        if x < .1:
            q = seg_tokens(ids(rng.choice((5, 200))))
            w.send(frame(T_SCORE, score_payload([q], [([], [[seg_tokens([7, 8])], [seg_tokens([9])]])]), reserved=s) if x < .05 else
                   frame(T_POINT, point_payload([q], [[[seg_tokens([7, 8])], [seg_tokens([9])]]]), reserved=s))
            busy[s] = None
        else:
            i = rng.randrange(9)
            base = rng.choice(known[i]) if known[i] and rng.random() < .85 else ids(rng.choice((1, 120, 128, 129, 260)))
            p = ((base[:rng.randrange(len(base)) + 1] if rng.random() < .4 else base) + ids(rng.choice((1, 2, 30, 127, 200))) + ([eos] if rng.random() < .5 else []) + ids(2))[:ctx - 20]
            known[i] = (known[i] + [p])[-4:]
            kw = dict(max_tokens=rng.choice((1, 4, 25)))
            w.ask(p, who(60 + i) if i < 8 else None, s, keyed=i % 2 == 1 and i < 8, **kw)
            busy[s] = (k, p, kw, i % 2 == 1)
            if rng.random() < .1:
                w.send(frame(T_CANCEL, b"", reserved=s))
                busy[s] = None
        if len(busy) == N or k == a.rounds - 1:
            for s, r in w.answers(list(busy)).items():
                if busy[s]:
                    right("random %d, slot %d, %d tokens" % (busy[s][0], s, len(busy[s][1])), r, cold.one(busy[s][1], **busy[s][2]), w.stays and busy[s][3] and "--no-batch-prompt" not in mode)
            busy = {}
    check(w.stop() == 0, "exit")

    # shares, with an idle one free for others at once
    a.engine_args = mode + " --keep-shares 3 --keep-idle 0"
    w = Keeper(a, model, slots=N)
    own, cred, prompts = lambda c, i: bytes([2 * c + 2, i]) * 16, lambda c: bytes([200 + c]) * 32, [ids(200) for _ in range(20)]
    one = lambda c, i, want: (own(c, i), prompts[i], cred(c), want)
    for i in range(5):
        together("shares", [one(0, i, 0)], max_tokens=1)
    for i in range(0, 12, 4):
        together("a busy one", [one(1, i + j, 0) for j in range(4)][:N], max_tokens=1)
    together("beside a busy one", [one(0, i, 128) for i in range(4)][:N], max_tokens=1)
    together("beside a busy one", [one(0, 4, 128), one(1, 11, 128)], max_tokens=1)
    together("the third", [one(2, 0, 0)], max_tokens=1)
    # 0's is the oldest from here on; while a request in one of its caches runs, the next newcomer gets 1's
    together("a newer one", [one(1, 11, 128)], max_tokens=1)
    together("a newer one", [one(2, 0, 128)], max_tokens=1)
    long = min(400, ctx - 300)
    w.ask(prompts[1], own(0, 1), 0, share=cred(0), max_tokens=long)
    # (the second one to slot 1 comes when the first has ended, not after so many tokens: those may lie here, read late)
    r = {0: dict(raw=b"", ids=[])}
    got, n = [], 0
    while len(got) < 2 or "done" not in r[0]:
        t, s, p = w.read()
        if s == 0 and t in (T_TOKEN, T_LOGPROBS):
            r[0]["raw"] += bytes([t]) + p
            n += t == T_TOKEN
            if t == T_TOKEN and n == 3:
                w.ask(prompts[7], own(3, 7), 1, share=cred(3), max_tokens=1)
        elif t == T_DONE:
            d = struct.unpack("<11I", p)
            if s == 0:
                r[0].update(done=True, stop=d[0], n=d[2], kept=d[10])
            else:
                got.append(d[10])
                if len(got) == 1:
                    w.ask(prompts[8], own(3, 8), 1, share=cred(3), max_tokens=1)
        elif t == T_ERROR:
            check(False, "slot %d: error %d" % (s, struct.unpack("<I", p[:4])[0]))
            break
    right("the one that ran on", r[0], cold.one(prompts[1], max_tokens=long))
    together("its share is as it was", [one(0, i, 128) for i in range(4)][:N], max_tokens=1)
    together("the newcomer's", [one(3, 7, 128), one(3, 8, 128)], max_tokens=1)
    check(w.stop() == 0, "exit")
    a.engine_args = mode
    cold.w.stop()


def run(a, model):
    mode, rng, a.own_row = a.engine_args, random.Random(a.seed), "gemma" not in model  # (else no copies from one cache to another)
    w, cold = Keeper(a, model, slots=4), Cold(a, model)
    if w.slots > 1:
        if "--exact" not in mode:       # (an engine with slots may read a prompt in fast mode with other arithmetic than one without)
            cold.w.stop()
            cold = Cold(a, model, 4)
        return several(a, model, rng, w, cold)
    if not check(w.features & FEAT_KEEPS, "READY: features %#x" % w.features):
        return
    ctx, vocab, eos = struct.unpack("<I", w.ready[8:12])[0], struct.unpack("<I", w.ready[4:8])[0], ends_message(w)
    ids = lambda n: [x if x != eos else 0 for x in (rng.randrange(1, min(vocab, 1000)) for _ in range(n))]
    many = "qwen4" not in model
    keyed = bool(w.features & FEAT_KEYED)

    # turns.  Nobody's prompt and SCORE have a cache of their own, too
    chats, had = [ids(rng.randrange(150, 190)) + [eos] + ids(3) for _ in range(4)], [0] * 4
    score = lambda: (T_SCORE, score_payload([seg_tokens(ids(5))], [([], [[seg_tokens([7, 8])], [seg_tokens([9])]])]))
    point = lambda: (T_POINT, point_payload([seg_tokens(ids(5))], [[[seg_tokens([7, 8])], [seg_tokens([9])]]]))
    for turn in range(5):
        for i in rng.sample(range(4), 4):
            r = w.one(chats[i], who(i), keyed=keyed and i % 2 == 1)
            right("chat %d of four, turn %d" % (i, turn), r, cold.one(chats[i]))
            check((r["kept"] >= max(had[i] // 128 * 128 - 128, 0) and (turn == 0) == (r["kept"] == 0)) if many else True, "chat %d of four, turn %d: %d kept, %d were alike" % (i, turn, r["kept"], had[i]))
            had[i] = len(chats[i]) - 4
            chats[i] = (chats[i][:-3] + r["ids"] + ids(rng.choice((2, 30, 70))) + [eos] + ids(3))[:ctx - 20]
            if rng.random() < 0.4:
                x = ids(rng.randrange(1, 200))
                right("nobody's in between", w.one(x), cold.one(x))
            if rng.random() < 0.3:
                t, p = rng.choice((score, point))()
                w.send(frame(t, p, reserved=0))
                w.answers([0])

    # alike: a second chat of the same owner; the first one's place is as good as before
    begin = ids(min(400, ctx // 3)) + [eos]
    one, two = begin + ids(200) + [eos] + ids(3), begin + ids(40) + [eos] + ids(3)
    right("a chat with instructions", w.one(one, who(20)), cold.one(one))
    r = w.one(two, who(20))
    right("a second one with the same", r, cold.one(two))
    check(r["kept"] >= (len(begin) - 1) // 128 * 128 - 128, "a second chat with the same %d tokens: %d kept" % (len(begin), r["kept"]))
    for k, c in enumerate((one, two, one, two)):
        c[-3:] = ids(20) + [eos] + ids(3)
        r = w.one(c, who(20))
        right("both chats in turns, %d" % k, r, cold.one(c))
        check(not many or not a.own_row or r["kept"] >= (len(c) - 60) // 128 * 128 - 128, "both chats in turns, %d: %d of %d kept" % (k, r["kept"], len(c)))

    # many: 0 .. 19 came in this order
    prompts = [ids(200) for _ in range(20)]
    for i, p in enumerate(prompts):
        right("owner %d of twenty" % i, w.one(p, who(30 + i), max_tokens=1), cold.one(p, max_tokens=1))
    if many:
        for i, want in ((19, 128), (6, 128), (5, 128), (18, 128), (12, 128), (0, 0), (7, 0), (8, 0), (6, 128)):    # (0 took the place of 7, and that of 8)
            r = w.one(prompts[i], who(30 + i), max_tokens=1)
            right("owner %d of twenty again" % i, r, cold.one(prompts[i], max_tokens=1))
            check(r["kept"] == want, "owner %d of twenty: %d kept, not %d" % (i, r["kept"], want))

    # guess: the prompt of another one
    for n in (200, 150, 129):
        r = w.one(prompts[12][:n], who(90), max_tokens=1)
        right("another one's prompt", r, cold.one(prompts[12][:n], max_tokens=1))
        check(r["kept"] == (0 if n == 200 else 128), "%d tokens of another one's prompt: %d kept" % (n, r["kept"]))
    r = w.one(prompts[12], who(42), max_tokens=1)
    check(r["kept"] == 128 or not many, "and it is still there: %d kept" % r["kept"])

    # random: every answer is the prompt's own
    known = [[] for _ in range(6)]
    for k in range(a.rounds):
        i = rng.randrange(7)
        if i == 6:
            p = ids(rng.choice((1, 2, 40, 130, 300)))
            right("random %d, nobody's" % k, w.one(p), cold.one(p))
            continue
        old = known[i]
        base = rng.choice(old) if old and rng.random() < .85 else ids(rng.choice((1, 120, 128, 129, 260)))
        p = (base[:rng.randrange(len(base)) + 1] if rng.random() < .4 else base) + ids(rng.choice((1, 2, 30, 127, 200))) + ([eos] if rng.random() < .5 else []) + ids(2)
        p = p[:ctx - 20]
        known[i] = (old + [p])[-4:]
        if rng.random() < .15:
            w.ask(p, who(60 + i), 0, keyed and i % 2 == 1, max_tokens=30)
            w.send(frame(T_CANCEL, b"", reserved=0))
            w.answers([0])
        else:
            right("random %d, owner %d, %d tokens" % (k, i, len(p)), w.one(p, who(60 + i), keyed=keyed and i % 2 == 1), cold.one(p))
    check(w.stop() == 0, "exit")

    # shares
    check(bool(w.features & FEAT_SHARES) == many, "READY: features %#x" % w.features)
    if many:
        a.engine_args = mode + " --keep-shares 3"           # (one is idle after ten minutes: none is here)
        w, cred = Keeper(a, model, slots=4), lambda c: bytes([200 + c]) * 32

        def asks(c, i, want, what):
            r = w.one(prompts[i], bytes([200 + c, i]) * 16, share=cred(c), max_tokens=1)
            right("%s: credential %d, prompt %d" % (what, c, i), r, cold.one(prompts[i], max_tokens=1))
            check(r["kept"] == want, "%s: credential %d, prompt %d: %d kept, not %d" % (what, c, i, r["kept"], want))
        for i in range(5):
            asks(0, i, 0, "first")
        for i in range(12):
            asks(1, i, 0, "a busy one")
        for i in range(5):
            asks(0, i, 128, "beside a busy one")
        for i in (11, 7, 8, 9, 10):
            asks(1, i, 128, "the busy one's own")
        asks(1, 6, 0, "the busy one's own")
        asks(2, 0, 0, "the third")
        asks(3, 0, 0, "one too many")
        asks(3, 0, 128, "one too many, again")
        asks(0, 0, 128, "somebody else")
        asks(3, 0, 0, "one too many, after somebody else")
        asks(2, 0, 128, "the third")
        x = ids(30)
        right("nobody's", w.one(x), cold.one(x))
        for i in range(5):
            asks(0, i, 128, "after them all")
        check(w.stop() == 0, "exit")
        a.engine_args = mode + " --keep-shares 3 --keep-idle 0"     # and here each is at once
        w = Keeper(a, model, slots=4)
        for c, i in ((1, 0), (1, 1), (0, 0), (0, 1), (2, 0)):
            asks(c, i, 0, "three")
        asks(3, 1, 0, "takes an idle one")         # 1's: the longest without a request
        asks(3, 1, 128, "it is its own now")
        for c, i in ((0, 0), (0, 1), (2, 0)):
            asks(c, i, 128, "the others' are as they were")
        asks(1, 0, 0, "whose it was")              # and takes 3's
        asks(1, 1, 0, "whose it was")
        for c, i in ((0, 0), (0, 1), (2, 0), (1, 0), (1, 1)):
            asks(c, i, 128, "the others' are as they were")
        check(w.stop() == 0, "exit")
        # the memory: each has its part of it, and no more
        row = rowbytes(model)
        if row:
            mib = (2 * 450 * row >> 20) + 1
            most = (mib << 20) // 2 // row // 202            # prompts of 200 tokens in a share (201 are written)
            if check(2 <= most < 9, "a model for this has %d prompts in a share of %d MiB" % (most, mib)):
                a.engine_args = "%s --kv f16 --keep-shares 2 --keep-mem %d" % (mode, mib)
                w, cold16 = Keeper(a, model, slots=4), cold
                cold = Cold(a, model)
                asks(0, 0, 0, "memory")
                for i in range(1, 12):
                    asks(1, i, 0, "memory")
                asks(0, 0, 128, "memory, beside a busy one")
                asks(1, 12 - most, 128, "memory, the last %d" % most)
                asks(1, 11 - most, 0, "memory, one before the last %d" % most)
                check(w.stop() == 0, "exit")
                cold.w.stop()
                cold = cold16
        a.engine_args = mode

    # little: one cache; and a limit in MiB
    for limit in (0, 2):
        a.engine_args = "%s --keep-mem %d" % (mode, limit)
        w = Keeper(a, model, slots=4)
        most = []
        for turn in range(2):
            for i in range(8):
                p = prompts[i]
                r = w.one(p, who(i), max_tokens=1)
                right("--keep-mem %d, owner %d" % (limit, i), r, cold.one(p, max_tokens=1))
                most.append(r["kept"])
        check(limit or not any(most), "--keep-mem 0 kept %s" % most)
        r = w.one(prompts[7], who(7), max_tokens=1)
        check(r["kept"] == 128, "--keep-mem %d: the last prompt again: %d kept" % (limit, r["kept"]))
        check(w.stop() == 0, "exit")
    a.engine_args = mode
    cold.w.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--run", default="")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--jobs", type=int, default=max((os.cpu_count() or 1) // 4, 1))
    a = ap.parse_args()
    modes = a.modes.split() + ["--fast --no-batch-prompt"] * ("--fast" in a.modes.split())
    return spread("keep_many", a, [(mode, f, mode, run, ()) for f in a.model for mode in modes])


if __name__ == "__main__":
    sys.exit(main())
