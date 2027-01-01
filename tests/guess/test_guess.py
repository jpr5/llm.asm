#!/usr/bin/env python3
"""The guessers of the two CPU engines (shared/guess.asm, aarch64/guess.s) against tests/guess/ref.py: random
requests of random texts, every answer and every record the same.

  test_guess.py BINARY [--run "qemu-aarch64 -cpu max"] [--steps 20000] [--seed 1] [--fixed]     (--fixed: a guesser that can go by constants, too)
"""
import argparse, os, random, shlex, struct, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref

BEGIN, SEEN, ASK, TOLD, MAY, PLAIN, RAN, FIX, LAYER = range(9)
HOLE = 7                # the token that the test programs tell gs_show of


def sure(seed, i):
    """how sure the test programs' layer is of its guess number i"""
    return (seed * (2 * i + 1) * 0x9E3779B1 & 0xFFFFFFFF) >> 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--run", default="")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fixed", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    p = subprocess.Popen(shlex.split(a.run) + [a.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    costs, reqs, took, guessed, calls, layers, deep, fewer = ref.Costs(0), {}, 0, 0, 0, 0, 0, 0
    if a.fixed:
        costs.sure()

    def call(op, r, *v, ids=()):
        p.stdin.write(struct.pack("<6I", op, r, *(v + (0,) * (4 - len(v)))) + struct.pack("<%dI" % len(ids), *ids))
        p.stdin.flush()
        b = p.stdout.read(8 + 376)
        if len(b) != 384:
            raise SystemExit("the test binary has ended (call %d)" % op)
        b += bytes(60)                          # (the layer's guesses are fewer)
        x, y, n, cap, acct, used, k, cls, pn = struct.unpack_from("<IIQQqQIII", b)
        pi, at, lost, on, pcost, pt, worth = struct.unpack_from("<4I24xqqq", b, 8 + 152)
        call, inn = struct.unpack_from("<II", b, 8 + 176)
        return (x, y), (n, acct, used, k, cls, worth, call, inn, pn and (pn, pi, pcost, pt), at and (at, lost, on),
                        list(struct.unpack_from("<11I", b, 8 + 44)), struct.unpack_from("<I", b, 8 + 228)[0], list(struct.unpack_from("<12I", b, 8 + 280)),
                        struct.unpack_from("<4I", b, 8 + 356), struct.unpack_from("<I", b, 8 + 260)[0], struct.unpack_from("<I", b, 8 + 268)[0],
                        struct.unpack_from("<q", b, 8 + 272)[0]), list(struct.unpack_from("<15I", b, 8 + (struct.unpack_from("<I", b, 8 + 224)[0] or 112) - 24))

    def text(n):
        """of few different tokens, with pieces that come again"""
        t, few = [], rnd.choice([3, 8, 40, 100000])
        while len(t) < n:
            if t and rnd.random() < 0.4:
                at = rnd.randrange(len(t))
                t += t[at:at + rnd.randrange(1, 60)]
            else:
                t.append(rnd.randrange(few))
        return t[:n]

    for step in range(a.steps):
        r = rnd.randrange(4)
        g = reqs.get(r)
        op = rnd.choice([SEEN] * 6 + [ASK] * 6 + [TOLD] * 4 + [MAY, PLAIN, RAN, RAN] + [LAYER] + [FIX] * 3 * a.fixed) if g else BEGIN
        if rnd.random() < 0.004:
            op = BEGIN
        if op == BEGIN:
            if rnd.random() < 0.3 or not reqs:
                costs.mode = rnd.choice([0, 1, 4, 15, 255, 255, 255, 255])
                costs.redo = rnd.randrange(2)
            if costs.mode == 0:                 # (the records of a run without guesses say nothing)
                costs.mode = 255
            ids = text(rnd.choice([0, 1, 2, 5, 300, 1500, 1024 + ref.GR_SHOWS]))
            shown = [HOLE if i and rnd.random() < 0.1 else t for i, t in enumerate(text(rnd.choice([0, 0, 0, 1, 60, 60, 400, 400, ref.GR_SHOWS + 1])))]
            g = g or ref.Guess(costs, 1024)
            g.begin(ids, [ref.GR_HOLE if t == HOLE else t for t in shown])
            reqs[r] = g
            got, want = call(BEGIN, r, len(ids), 1024, costs.mode, costs.redo + 2 * len(shown), ids=ids + shown), (0, 0)
        elif op == SEEN:
            t = g.find()
            t = g.ids[t[0]] if t[0] and rnd.random() < 0.7 else rnd.randrange(50)
            if g.hi and rnd.random() < (0.02 if g.call else 0.5):
                t = g.ids[g.lo]                 # a call begins
            if g.pn and rnd.random() < 0.8:
                t = g.out[g.pi]
            if g.li < g.lm and rnd.random() < 0.7:
                t = g.lout[g.li]                # the layer is right
            t = HOLE if t == ref.GR_HOLE else t     # (that is no token's id)
            calls += g.call and g.inn > 1
            g.seen(t)
            got, want = call(SEEN, r, t), (0, 0)
        elif op == ASK:
            most, rows, expect = rnd.choice([-1, 0, 1, 3, 15, 100]), rnd.randrange(1, 17), rnd.randrange(65536, 16 * 65536)
            plain = rnd.randrange(1, min(rows, 4) + 1)
            out, new = g.ask(most, rows, expect, plain)
            got, want = call(ASK, r, most & 0xFFFFFFFF, rows, expect, plain), (len(out), new)
            if got[2][:len(out)] != out:
                raise SystemExit("step %d: guesses %r, the reference's %r" % (step, got[2], out))
            took += len(out) > 0
            layers += g.lk > 0
            deep += g.lk > 3
            fewer += 0 < g.lk < g.lm
            guessed += len(out)
        elif op == TOLD:
            right, ns, plain = rnd.randrange(g.k + 1), rnd.randrange(1, 1 << 31), rnd.randrange(1, 5)
            g.told(right, ns, plain)
            got, want = call(TOLD, r, right, ns, plain), (0, 0)
        elif op == MAY:
            plain = rnd.randrange(1, 5)
            g.may(plain)
            got, want = call(MAY, r, plain), (0, 0)
        elif op == PLAIN:
            rows = rnd.randrange(1, 5)
            got, want = call(PLAIN, r, rows), (costs.plain(rows), 0)
        elif op == LAYER:
            first, each, seed = 10 ** 6 * rnd.randrange(1, 40), 10 ** 6 * rnd.randrange(0, 20), rnd.randrange(1 << 24)
            costs.layer = rnd.choice([None] + [lambda i, a=first, b=each, s=seed: (1000 + i, sure(s, i), b if i else a)] * 3)
            costs.lmode, costs.keep = rnd.choice([0, 1, 3, 7] + [255] * 8), rnd.choice([0, 3, 16, 16])
            got, want = call(LAYER, r, first if costs.layer else 0, each, costs.lmode, costs.keep + (seed << 8)), (0, 0)
        elif op == FIX:
            table = [(rnd.randrange(10 ** 6, 3 * 10 ** 7), rnd.randrange(5000)) for _ in range(5)]
            table = sorted(table) if rnd.random() < 0.9 else table
            n, rows = rnd.choice([0, 1, len(g.ids), 200000]), rnd.randrange(1, 17)
            costs.fix(table, n)
            got, want = call(FIX, r, n, rows, ids=sum(table, ())), ((costs.ns[rows] if rows > 1 else costs.plain_ns[1]) & 0xFFFFFFFF, 0)
        else:
            plain = rnd.randrange(1, 5)
            rows = plain if rnd.random() < 0.4 else rnd.randrange(plain + 1, 17)
            ns = rnd.choice([0, 1, 10 ** 7 * (4 + rows), 10 ** 7 * (4 + rows), rnd.randrange(1 << 31)])
            costs.ran(rows, ns, plain)
            got, want = call(RAN, r, rows, ns, plain), (0, 0)
        rec = (len(g.ids), g.acct, g.used, g.k, g.cls, g.worth, g.call, g.inn, g.pn and (g.pn, g.pi, g.pcost, g.pt), g.at and (g.at, g.lost, g.on), g.p,
               g.lk, g.lq, (g.lnext, g.lrate, g.li, g.lm), g.lrest, g.lwait, g.lns)
        if got[0] != want or got[1] != rec:
            raise SystemExit("step %d, call %d: %r %r\nthe reference: %r %r" % (step, op, got[0], got[1], want, rec))
    p.stdin.close()
    if not (took > a.steps // 100 and layers > a.steps // 200 and min(deep, fewer) > a.steps // 4000 and calls > a.steps // 1000 and p.wait() == 0):
        raise SystemExit("only %d calls gave guesses, %d of the layer (%d more than three, %d fewer than it had made), and %d were in a value" % (
            took, layers, deep, fewer, calls))
    print("guess-ahead's guesser: %d calls as the reference, %d with guesses (%d the layer's), %d tokens" % (a.steps, took, layers, guessed))


if __name__ == "__main__":
    main()
