#!/usr/bin/env python3
"""Guess-ahead changes no answer: requests to a CPU engine, or to the GPU container's (tie-gpu), with --guess 1, 4, 15 and auto against --guess off.

Every frame has to be the same, byte for byte (but for DONE's times): tokens, their texts, probabilities, stop
reasons, positions.  Texts with pieces that come again, so there is something to copy; greedy, drawn with a seed,
with LOGPROBS, a bias and a grammar; answers that end at max_tokens, at the end token and at a full context;
over the position where Qwen4's attention begins to pick its cells; alone, and four at a time with new requests joining; and then alone in each slot, one slot after the other.  And an outline behind the prompt (a NAMED segment without a text, then what
the answer may be) changes nothing but how many guesses are right.

--guess also takes N+L or auto+L: with --guess-layer L, the model's own guessing layer (a file that has one).

--plant FUNCTION: the engine (with its symbols: mk/ways.mk) against a copy of it whose FUNCTION returns at once: answers have to differ with every --guess.

  test_engine.py --bin ENGINE --models DIR [--run "qemu-aarch64 -cpu max"] [--engine-args=--fast] [--only NAME,...]
"""
import argparse, os, random, shlex, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../aarch64/tests"))
sys.path.insert(1, os.path.join(HERE, "../../scripts"))
import fuzz_gguf  # noqa: E402
from worker_test import (frame, generate_payload, seg_chat, seg_text, seg_tokens, T_GENERATE, T_CANCEL, T_READY, ready_more,
                         T_DONE, T_ERROR, T_TOKEN)

SCHEMA = b'{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"}},"b":{"type":"boolean"}},"required":["a","b"]}'


def first_pick(path):
    """Qwen4: the first position whose attention reads what the indexer picks and not every cell (top_k + a block - 1); 0: no such thing"""
    if not path.endswith(".gguf"):
        return 0
    g = fuzz_gguf.Gguf(path)
    top, block = (fuzz_gguf.number(dict(g.kv), g.arch, "attention." + n) for n in ("indexer.top_k", "compress_ratios"))
    return top + block - 1 if top and block else 0


def requests(vocab, ctx, pick=0):
    rnd = random.Random(5)
    low = min(1000, vocab // 4)
    words = [rnd.randrange(low, min(vocab, 40000)) for _ in range(12)]
    loop = seg_tokens(words * 5)
    again = seg_tokens([rnd.choice(words) for _ in range(90)])
    out = []
    for i, seg in enumerate([loop, again, seg_text(b"one two three, one two three, one two " * 4), seg_chat(b"Say it again. " * 6)]):
        for kw in (dict(), dict(temp=0.7, top_p=0.9, seed=11 + i), dict(temp=0.15, seed=3), dict(top_n=5),
                   dict(temp=0.5, seed=4, top_n=3), dict(bias=[(words[0], 6.0), (words[1], 5.5), (words[2], -4.0)]),
                   dict(grammar=(1, SCHEMA)), dict(temp=0.9, seed=9, grammar=(1, SCHEMA), top_n=2)):
            out.append(generate_payload([seg], max_tokens=[60, 1, 2, 33, 48, 17, 60, 60][len(out) % 8], prompt_ids=i == 1, **kw))
    for n in range(max(pick - 16, 1), pick):                           # passes with guesses before that position, over it and behind it
        out.append(generate_payload([seg_tokens((words[:3] * pick)[:n])], max_tokens=24))
    few = seg_tokens((words * 60)[:ctx - 9])                           # the context ends in the middle of a guess
    out += [generate_payload([few], max_tokens=60), generate_payload([few], max_tokens=60, temp=0.3, seed=2)]
    few = seg_tokens((words * 60)[:ctx - 40])
    out += [generate_payload([few], max_tokens=39, bias=[(w, 30.0) for w in words[:3]])]
    return out


def own_text(a, model):
    """A request's guesses come from its own text: two one after the other in the same slot have as many as each alone, also
    when the second goes on behind what was kept of the first (OWNER), and when it is another owner's, who gets nothing of it"""
    rnd = random.Random(8)
    e = Engine(a, model, "off", 1)
    low, top = min(1000, e.vocab // 4), min(30000, e.vocab)
    e.close()
    same = [rnd.randrange(low, top) for _ in range(150)]
    few = [rnd.randrange(low, top) for _ in range(5)]
    one, two = same + [rnd.choice(few) for _ in range(60)], same + [rnd.choice(few) for _ in range(12)]
    bad = 0
    for slots in (1, 4):
        for who, owners in (("", (b"", b"")), (", the same owner", (b"o" * 32, b"o" * 32)), (", two owners", (b"o" * 32, b"p" * 32))):
            reqs = []
            for ids, owner in zip((one, two), owners):
                p = generate_payload([seg_tokens(ids)], max_tokens=30, temp=0.9, seed=5, bias=[(t, 30.0) for t in few]) + owner
                reqs.append(struct.pack("<I", struct.unpack_from("<I", p)[0] | (128 if owner else 0)) + p[4:])
            n, last = [], []
            for some in (reqs[:1], reqs[1:], reqs):
                e = Engine(a, model, "4", slots, ["--slots", "1"])
                if slots > e.slots:
                    e.close()
                    break
                for r in some:                          # (each alone, so in slot 0)
                    last = e.run([r])[0]
                n.append(e.close())
            if len(n) < 3:
                break
            done = last[-1][1]                          # of the second one, behind the first
            kept = struct.unpack_from("<I", done, 24)[0] if owners[1] and len(done) == 28 else 0
            name = "%-14s %d slots%s" % (model.split(".")[0], slots, who)
            if owners[0] and owners[0] == owners[1] and not kept:
                print("%s: keeps no prompts" % name)
                continue
            ok = n[2] == (n[0][0] + n[1][0], n[0][1] + n[1][1]) and n[1][1] > 0 and (owners[0] == owners[1] or not kept)
            print("%s: guesses from a request's own text, %d tokens of its prompt kept: %s" % (name, kept, "ok" if ok else "NO: %r" % n))
            bad += not ok
    return bad


OUTLINE = struct.pack("<II", 7, 0)      # NAMED without a text: the prompt ends here


def outline(a, model, slots, alone=False):
    """Requests with an outline behind their prompt: the answer itself, something else, one without room, broken ones"""
    rnd = random.Random(6)
    e = Engine(a, model, "off", slots)
    if slots > e.slots:
        e.close()
        return 0
    low, top = min(1000, e.vocab // 4), min(30000, e.vocab)
    ask = lambda few, ids, more=(): generate_payload([seg_tokens(ids)] + list(more), max_tokens=24, temp=100.0, seed=5, bias=[(t, 1.0) for t in few])
    draw = lambda n: [rnd.randrange(low, top) for _ in range(n)]
    asks = [(draw(5), draw(40)) for _ in range(6)]          # (at such a temperature nothing comes again by itself)
    want = e.run([ask(*x) for x in asks])
    e.close()
    ids = [[struct.unpack_from("<I", p)[0] for t, p in f if t == T_TOKEN] for f in want]
    room = e.ctx - 40
    cases = [("the answer", lambda i: [OUTLINE, seg_tokens(ids[i])]), ("something else", lambda i: [OUTLINE, seg_tokens(draw(50)), seg_text(b"one two three")]),
             ("nothing", lambda i: [OUTLINE]), ("as much as there is room", lambda i: [OUTLINE, seg_tokens((ids[i] * 99)[:room])]),
             ("more than there is room", lambda i: [OUTLINE, seg_tokens(ids[i]), seg_tokens((ids[i] * 9999)[:60000]), seg_text(b"one two three")])]
    bad, right = 0, {}
    for g in ("auto", "4"):
        for what, more in [("none", lambda i: [])] + cases:
            e = Engine(a, model, g, slots)
            reqs = [ask(*x, more=more(i)) for i, x in enumerate(asks)]
            got = [e.run([q])[0] for q in reqs] if alone else e.run(reqs)
            right[g, what] = e.close()[0]
            if got != want:
                print("  an outline, %s, --guess %s: DIFFERENT %r" % (what, g, [i for i in range(len(asks)) if got[i] != want[i]]))
                bad += 1
    e = Engine(a, model, "auto", slots)
    refused = [e.run([p])[0][-1] for p in (ask(*asks[0], more=[OUTLINE, OUTLINE]), ask(*asks[0], more=[OUTLINE, struct.pack("<II", 1, 1 << 20)]),
                                           ask(asks[0][0], draw(e.ctx + 1), more=[OUTLINE, seg_tokens(ids[0])]))]
    last = e.run([ask(*asks[0])])[0]
    e.close()
    codes = [struct.unpack_from("<I", p)[0] if t == T_ERROR else 0 for t, p in refused]
    if codes != [6, 6, 8] or last != want[0]:
        print("  broken outlines: errors %r, then %s" % (codes, "the same answer" if last == want[0] else "ANOTHER ANSWER"))
        bad += 1
    if slots > 1 and not alone and not bad and right["4", "the answer"] < 40:  # a running state goes back from a copy of one request's: guesses for one alone
        return outline(a, model, slots, True)
    few = [right["4", w] for w in ("none", "the answer", "more than there is room")]
    ok = few[1] >= few[0] + 40 and few[2] == few[0]
    print("%-14s %d at a time, an outline behind the prompt: %d guesses right with it, %d without (auto: %d and %d)%s" % (
        model.split(".")[0], slots, few[1], few[0], right["auto", "the answer"], right["auto", "none"], "" if ok and not bad else ": NO %r" % few))
    return bad + (not ok)


def plant(a, model):
    """What a wrong guess leaves behind shows in the answers: the engine without FUNCTION gives other ones"""
    import planted_engine as P
    with tempfile.TemporaryDirectory(prefix="plant-") as tmp:
        dumb = argparse.Namespace(**vars(a))
        dumb.bin = P.planted(a.bin, P.symbols(a.nm, a.bin)[a.plant], os.path.join(tmp, "engine"))
        e = Engine(a, model, "off", 1)
        reqs = requests(e.vocab, e.ctx, first_pick(os.path.join(a.models, model)))
        want = e.run(reqs)
        e.close()
        bad = 0
        for g in a.guess.split(","):
            e = Engine(dumb, model, g, 1)
            got = e.run(reqs)
            e.close()
            n = sum(x != y for x, y in zip(want, got))
            print("%-14s --guess %-4s without %s: %d of %d answers are others%s" % (model.split(".")[0], g, a.plant, n, len(reqs), "" if n else ": NO, this test sees nothing"))
            bad += not n
    return bad


class Engine:
    def __init__(self, a, model, guess, slots, more=[]):
        self.err = tempfile.TemporaryFile()
        cmd = shlex.split(a.run) + [a.bin, "-m", os.path.join(a.models, model), "-t", "3", "-c", str(a.ctx), "--worker", "--guess"] + guess.replace("+", " --guess-layer ").split()
        self.p = subprocess.Popen(cmd + shlex.split(a.engine_args) + (["--slots", str(slots)] if slots > 1 else more),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        t, _, p = self.read()
        if t != T_READY:
            raise SystemExit("no READY")
        self.vocab, self.ctx = struct.unpack_from("<4x2I", p)
        # READY: 36, 64 or 76 bytes, by what a template needs; then the slots, then a word of features (aarch64/DESIGN.md)
        self.slots, self.features = ready_more(p)
        if self.slots > 16:
            raise SystemExit("READY of %d bytes: %d slots" % (len(p), self.slots))

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            self.err.seek(0)
            raise SystemExit("the engine has ended: %r" % self.err.read()[-300:])
        n, _, t, slot = struct.unpack("<IBBH", h)
        return t, slot, self.p.stdout.read(n)

    def run(self, reqs, cancel=None, slots=None):
        """all of them, as many at a time as there are slots (or in these); the next one joins when a slot is free -> frames by request"""
        got, busy, todo = [[] for _ in reqs], {}, list(range(len(reqs)))

        def start(slot):
            if todo:
                busy[slot] = todo.pop(0)
                self.p.stdin.write(frame(T_GENERATE, reqs[busy[slot]], reserved=slot))
                self.p.stdin.flush()

        for s in slots or range(self.slots):
            start(s)
        while busy:
            t, slot, p = self.read()
            f = got[busy[slot]]
            f.append((t, p[:16] + p[32:] if t == T_DONE else p))
            if t in (T_DONE, T_ERROR):
                del busy[slot]
                start(slot)
            elif cancel and t == T_TOKEN and sum(x[0] == T_TOKEN for x in f) == cancel:
                self.p.stdin.write(frame(T_CANCEL, reserved=slot))
                self.p.stdin.flush()
        return got

    def close(self):
        """-> (guesses right, guesses)"""
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise SystemExit("exit status %d" % self.p.returncode)
        self.err.seek(0)
        for l in self.err.read().decode(errors="replace").splitlines():
            if "guess-ahead: " in l:
                w = l.split("guess-ahead: ")[1].split()
                return int(w[0]), int(w[2])
        return 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--guess", default="1,4,15,auto")
    ap.add_argument("--at", default="1,4", help="requests at a time")
    ap.add_argument("--only", default="synth-s1-v2,synth-q1-q4k,synth-q1-mixk")
    ap.add_argument("--none-is-fine", action="store_true", help="an engine that runs no guesses with these switches is right, too: only the answers count")
    ap.add_argument("--plant", metavar="FUNCTION")
    ap.add_argument("--nm", default="nm")
    a = ap.parse_args()
    bad = 0
    for m in a.only.split(","):
        model = m if "." in m else m + ".asmbin"
        if a.plant:
            bad += plant(a, model)
            continue
        if "1" in a.at.split(","):
            bad += 0 if a.none_is_fine else own_text(a, model)
        for slots in map(int, a.at.split(",")):
            bad += 0 if a.none_is_fine else outline(a, model, slots)
            e = Engine(a, model, "off", slots)
            if slots > 1 and e.slots == 1:
                print("%s: one request at a time only" % m)
                e.close()
                continue
            reqs = requests(e.vocab, e.ctx, first_pick(os.path.join(a.models, model)))
            want, (_, none) = e.run(reqs), e.close()
            told = [x[-1][1][8:].decode(errors="replace") for x in want if x[-1][0] == T_ERROR]
            if len(told) > len(reqs) // 3:              # (some files have no token for the schema)
                print("  this proves nothing: %d of %d requests end with an error: %s" % (len(told), len(reqs), set(told)))
                bad += 1
            for g in a.guess.split(","):
                e = Engine(a, model, g, slots)
                got = e.run(reqs)
                first = [i for i in range(len(reqs)) if got[i] != want[i]]
                part = e.run(reqs[:1], cancel=9)[0]             # a cancel in the middle, then the same request again
                n = len([1 for t, _ in part if t == T_TOKEN])
                toks = [f for f in want[0] if f[0] == T_TOKEN]
                ok = [f for f in part if f[0] == T_TOKEN] == toks[:n] and e.run(reqs[:1])[0] == want[0]
                # one that writes alone, in each slot: its guesses are taken back in the state of the slot that it is in
                lone = [(s, i) for i in (0, len(reqs) - 1) for s in reversed(range(e.slots)) if [f[:1] + (f[1][:4],) for f in e.run([reqs[i]], slots=[s])[0] if f[0] == T_TOKEN] !=
                        [f[:1] + (f[1][:4],) for f in want[i] if f[0] == T_TOKEN]]
                right, all_ = e.close()
                print("%-14s %d at a time, --guess %-4s %d requests, %d of %d guesses right%s%s%s" % (
                    m, slots, g, len(reqs), right, all_, "" if not first else ": DIFFERENT %r" % first, "" if ok else ": CANCEL",
                    "" if not lone else ": ALONE (slot, request) %r" % lone))
                bad += bool(first) or not ok or bool(lone)
                if g != "auto" and not a.none_is_fine and (not right or right == all_):
                    print("  this proves nothing: guesses have to be right and wrong")
                    bad += 1
            if none:
                print("  --guess off had guesses")
                bad += 1
    if bad:
        raise SystemExit("%d FAILED" % bad)


if __name__ == "__main__":
    main()
