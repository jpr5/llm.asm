#!/usr/bin/env python3
"""The guessers of the two CPU engines (shared/guess.asm, aarch64/guess.s) against tests/guess/ref.py: random
requests of random texts, every answer and every record the same.

  test_guess.py BINARY [--run "qemu-aarch64 -cpu max"] [--steps 20000] [--seed 1]
"""
import argparse, os, random, shlex, struct, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref

BEGIN, SEEN, ASK, TOLD, MAY, PLAIN, RAN = range(7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--run", default="")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    p = subprocess.Popen(shlex.split(a.run) + [a.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    costs, reqs, took, guessed = ref.Costs(0), {}, 0, 0

    def call(op, r, *v, ids=()):
        p.stdin.write(struct.pack("<6I", op, r, *(v + (0,) * (4 - len(v)))) + struct.pack("<%dI" % len(ids), *ids))
        p.stdin.flush()
        b = p.stdout.read(8 + 184)
        if len(b) != 192:
            raise SystemExit("the test binary has ended (call %d)" % op)
        x, y, n, cap, acct, used, k, cls, pn = struct.unpack_from("<IIQQqQIII", b)
        pi, at, lost, on, pcost, pt, worth = struct.unpack_from("<4Iqqq", b, 8 + 144)
        return (x, y), (n, acct, used, k, cls, worth, pn and (pn, pi, pcost, pt), at and (at, lost, on),
                        list(struct.unpack_from("<9I", b, 8 + 44))), list(struct.unpack_from("<15I", b, 8 + 80))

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
        op = rnd.choice([SEEN] * 6 + [ASK] * 6 + [TOLD] * 4 + [MAY, PLAIN, RAN, RAN]) if g else BEGIN
        if rnd.random() < 0.004:
            op = BEGIN
        if op == BEGIN:
            if rnd.random() < 0.3 or not reqs:
                costs.mode = rnd.choice([0, 1, 4, 15, 255, 255, 255, 255])
            if costs.mode == 0:                 # (the records of a run without guesses say nothing)
                costs.mode = 255
            ids = text(rnd.choice([0, 1, 2, 5, 300, 1500]))
            g = g or ref.Guess(costs, 1024)
            g.begin(ids)
            reqs[r] = g
            got, want = call(BEGIN, r, len(ids), 1024, costs.mode, ids=ids), (0, 0)
        elif op == SEEN:
            t = g.find()
            t = g.ids[t[0]] if t[0] and rnd.random() < 0.7 else rnd.randrange(50)
            if g.pn and rnd.random() < 0.8:
                t = g.out[g.pi]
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
            guessed += len(out)
        elif op == TOLD:
            right, ns, plain = rnd.randrange(g.k + 1), rnd.randrange(1, 1 << 31), rnd.randrange(1, 5)
            g.told(right, ns, plain)
            got, want = call(TOLD, r, right, ns, plain), (0, 0)
        elif op == MAY:
            plain = rnd.randrange(1, 5)
            got, want = call(MAY, r, plain), (g.may(plain), 0)
        elif op == PLAIN:
            rows = rnd.randrange(1, 5)
            got, want = call(PLAIN, r, rows), (costs.plain(rows), 0)
        else:
            plain = rnd.randrange(1, 5)
            rows = plain if rnd.random() < 0.4 else rnd.randrange(plain + 1, 17)
            ns = rnd.choice([0, 1, 10 ** 7 * (4 + rows), 10 ** 7 * (4 + rows), rnd.randrange(1 << 31)])
            costs.ran(rows, ns, plain)
            got, want = call(RAN, r, rows, ns, plain), (0, 0)
        rec = (len(g.ids), g.acct, g.used, g.k, g.cls, g.worth, g.pn and (g.pn, g.pi, g.pcost, g.pt), g.at and (g.at, g.lost, g.on), g.p)
        if got[0] != want or got[1] != rec:
            raise SystemExit("step %d, call %d: %r %r\nthe reference: %r %r" % (step, op, got[0], got[1], want, rec))
    p.stdin.close()
    if not (took > a.steps // 100 and p.wait() == 0):
        raise SystemExit("only %d calls gave guesses" % took)
    print("guess-ahead's guesser: %d calls as the reference, %d with guesses, %d tokens" % (a.steps, took, guessed))


if __name__ == "__main__":
    main()
