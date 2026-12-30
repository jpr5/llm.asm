#!/usr/bin/env python3
"""Guess-ahead changes no answer: requests to a CPU engine, or to the GPU container's (tie-gpu), with --guess 1, 4, 15 and auto against --guess off.

Every frame has to be the same, byte for byte (but for DONE's times): tokens, their texts, probabilities, stop
reasons, positions.  Texts with pieces that come again, so there is something to copy; greedy, drawn with a seed,
with LOGPROBS, a bias and a grammar; answers that end at max_tokens, at the end token and at a full context;
alone, and four at a time with new requests joining.

  test_engine.py --bin ENGINE --models DIR [--run "qemu-aarch64 -cpu max"] [--engine-args=--fast] [--only NAME,...]
"""
import argparse, os, random, shlex, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../aarch64/tests"))
from worker_test import (frame, generate_payload, seg_chat, seg_text, seg_tokens, T_GENERATE, T_CANCEL, T_READY,
                         T_DONE, T_ERROR, T_TOKEN)

SCHEMA = b'{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"}},"b":{"type":"boolean"}},"required":["a","b"]}'


def requests(vocab, ctx):
    rnd = random.Random(5)
    words = [rnd.randrange(1000, min(vocab, 40000)) for _ in range(12)]
    loop = seg_tokens(words * 5)
    again = seg_tokens([rnd.choice(words) for _ in range(90)])
    out = []
    for i, seg in enumerate([loop, again, seg_text(b"one two three, one two three, one two " * 4), seg_chat(b"Say it again. " * 6)]):
        for kw in (dict(), dict(temp=0.7, top_p=0.9, seed=11 + i), dict(temp=0.15, seed=3), dict(top_n=5),
                   dict(temp=0.5, seed=4, top_n=3), dict(bias=[(words[0], 6.0), (words[1], 5.5), (words[2], -4.0)]),
                   dict(grammar=(1, SCHEMA)), dict(temp=0.9, seed=9, grammar=(1, SCHEMA), top_n=2)):
            out.append(generate_payload([seg], max_tokens=[60, 1, 2, 33, 48, 17, 60, 60][len(out) % 8], prompt_ids=i == 1, **kw))
    few = seg_tokens((words * 60)[:ctx - 9])                           # the context ends in the middle of a guess
    out += [generate_payload([few], max_tokens=60), generate_payload([few], max_tokens=60, temp=0.3, seed=2)]
    few = seg_tokens((words * 60)[:ctx - 40])
    out += [generate_payload([few], max_tokens=39, bias=[(w, 30.0) for w in words[:3]])]
    return out


def own_text(a, model):
    """A request's guesses come from its own text: two one after the other in the same slot have as many as each alone, also
    when the second goes on behind what was kept of the first (OWNER), and when it is another owner's, who gets nothing of it"""
    rnd = random.Random(8)
    same = [rnd.randrange(1000, 30000) for _ in range(150)]
    few = [rnd.randrange(1000, 30000) for _ in range(5)]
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


class Engine:
    def __init__(self, a, model, guess, slots, more=[]):
        self.err = tempfile.TemporaryFile()
        cmd = shlex.split(a.run) + [a.bin, "-m", os.path.join(a.models, model), "-t", "3", "-c", str(a.ctx), "--worker", "--guess", guess]
        self.p = subprocess.Popen(cmd + shlex.split(a.engine_args) + (["--slots", str(slots)] if slots > 1 else more),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        t, _, p = self.read()
        if t != T_READY:
            raise SystemExit("no READY")
        self.vocab, self.ctx = struct.unpack_from("<4x2I", p)
        # READY: 36, 64 or 76 bytes, by what a template needs; then the slots, then a word of features (aarch64/DESIGN.md)
        self.slots = struct.unpack_from("<I", p, max(b for b in (36, 64, 76) if b < len(p)))[0] if slots > 1 and len(p) > 36 else 1
        if self.slots > 16:
            raise SystemExit("READY of %d bytes: %d slots" % (len(p), self.slots))

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            self.err.seek(0)
            raise SystemExit("the engine has ended: %r" % self.err.read()[-300:])
        n, _, t, slot = struct.unpack("<IBBH", h)
        return t, slot, self.p.stdout.read(n)

    def run(self, reqs, cancel=None):
        """all of them, as many at a time as there are slots; the next one joins when a slot is free -> frames by request"""
        got, busy, todo = [[] for _ in reqs], {}, list(range(len(reqs)))

        def start(slot):
            if todo:
                busy[slot] = todo.pop(0)
                self.p.stdin.write(frame(T_GENERATE, reqs[busy[slot]], reserved=slot))
                self.p.stdin.flush()

        for s in range(self.slots):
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
    a = ap.parse_args()
    bad = 0
    for m in a.only.split(","):
        model = m if "." in m else m + ".asmbin"
        if "1" in a.at.split(","):
            bad += own_text(a, model)
        for slots in map(int, a.at.split(",")):
            e = Engine(a, model, "off", slots)
            if slots > 1 and e.slots == 1:
                print("%s: one request at a time only" % m)
                e.close()
                continue
            reqs = requests(e.vocab, e.ctx)
            want, (_, none) = e.run(reqs), e.close()
            told = [x[-1][1][8:].decode(errors="replace") for x in want if x[-1][0] == T_ERROR]
            if len(told) > len(reqs) // 4:              # (some files have no token for the schema)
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
                right, all_ = e.close()
                print("%-14s %d at a time, --guess %-4s %d requests, %d of %d guesses right%s%s" % (
                    m, slots, g, len(reqs), right, all_, "" if not first else ": DIFFERENT %r" % first, "" if ok else ": CANCEL"))
                bad += bool(first) or not ok
                if g != "auto" and (not right or right == all_):
                    print("  this proves nothing: guesses have to be right and wrong")
                    bad += 1
            if none:
                print("  --guess off had guesses")
                bad += 1
    if bad:
        raise SystemExit("%d FAILED" % bad)


if __name__ == "__main__":
    main()
