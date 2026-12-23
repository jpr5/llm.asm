#!/usr/bin/env python3
"""server_ref.py -- the server's own arithmetic by the contract (docs/EXACT.md,
"What the server computes"): embeddings, rerank scores, /v1/decide's
probabilities, Kev's logits, probabilities and confidences.

  server_ref.py --out FILE               write the records
  server_ref.py --out FILE --same FILE2  and require FILE2 to be the same bytes

tests/exact/server.txt is that file; server/exact_test.go runs the server's
functions on every line. A line is KIND, the arguments, "=", the results: whole
numbers in decimal, values as the hexadecimal digits of their bits (8 digits
binary32, 16 binary64).

Integers and binary64 +, -, *, / and sqrt only; a fused multiply-add is computed
exactly (fractions) and rounded once, so no libm and no compiler has a say.
"""
import argparse, math, struct, sys
from fractions import Fraction


def fma(a, b, c):
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def unbits(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def exp(x):
    """exp_f64: FDLIBM's reduction and polynomial with fused multiply-adds."""
    if x != x:
        return x
    if x > unbits(0x40862E42FEFA39EF):
        return math.inf
    if x < unbits(0xC0874910D52D3051):   # -745.1332191019411
        return 0.0
    if abs(x) < 2.0 ** -28:
        return 1 + x
    log2e, hi2, lo2 = unbits(0x3FF71547652B82FE), unbits(0x3FE62E42FEE00000), unbits(0x3DEA39EF35793C76)
    p1, p2, p3, p4, p5 = (unbits(b) for b in (0x3FC5555555555555, 0xBF66C16C16BEBD93, 0x3F11566AAF25DE2C, 0xBEBBBD41C5D26BF1, 0x3E66376972BEA4D0))
    k = int(fma(log2e, x, -0.5 if x < 0 else 0.5))      # towards 0
    hi = fma(-hi2, float(k), x)
    lo = float(k) * lo2
    r = hi - lo
    t = r * r
    c = fma(t, p5, p4)
    for p in (p3, p2, p1):
        c = fma(t, c, p)
    c = fma(-t, c, r)
    y = 1 - ((lo - (r * c) / (2 - c)) - hi)
    z = Fraction(y) * Fraction(2) ** k                  # exact but for a subnormal result, which is rounded once
    return float(z) if z >= Fraction(2) ** -1074 else 0.0


def embedding(v, n):
    """The hidden vector's first n values over their length."""
    ss = 0.0
    for x in v[:n]:
        ss = fma(x, x, ss)
    if ss == 0:
        return [0.0] * n
    inv = 1 / math.sqrt(ss)
    return [f32(x * inv) for x in v[:n]]


def rerank(yes, no):
    return 1 / (1 + exp(no - yes))


def decide(lps):
    """(index, the options' probabilities, option_mass)."""
    m = max(lps)
    total = 0.0
    for x in lps:
        total += exp(x - m)
    return lps.index(m), [exp(x - m) / total for x in lps], min(1.0, exp(m) * total)


def project(w, bias, v):
    out = []
    for i, b in enumerate(bias):
        acc = 0.0
        for x, y in zip(w[i * len(v):], v):
            acc = fma(x, y, acc)
        out.append(acc + b)
    return out


def kev_logits(qw, qb, kw, kb, scale, options, decision):
    q, out = project(qw, qb, decision), []
    for o in options:
        acc = 0.0
        for x, y in zip(project(kw, kb, o), q):
            acc = fma(x, y, acc)
        out.append(acc * scale)
    return out


def kev_probs(z, t):
    m, total, p = max(z), 0.0, []
    for x in z:
        p.append(exp((x - m) / t))
        total += p[-1]
    return [x / total for x in p]


def share(p):
    t = 0.0
    for x in p:
        t += x
    return [x / t for x in p]


def choice_confidence(p):
    k = float(len(p))
    return 1.0 if len(p) == 1 else (max(share(p)) - 1 / k) / (1 - 1 / k)


def score_confidence(p):
    n = len(p)
    if n == 1:
        return 1.0
    p = share(p)
    mode, d, e = p.index(max(p)), 0.0, 0.0
    for i in range(n):
        d += abs(i - (n - 1) / 2)
        e = fma(p[i], abs(float(i - mode)), e)
    return max(0.0, 1 - e / (d / n))


def score(p):
    s = 0.0
    for i, x in enumerate(p):
        s = fma(float(i), x, s)
    return s


class Rng:
    """xorshift64."""

    def __init__(self, seed):
        self.s = seed

    def next(self):
        s = self.s
        s ^= s << 13 & 0xFFFFFFFFFFFFFFFF
        s ^= s >> 7
        s ^= s << 17 & 0xFFFFFFFFFFFFFFFF
        self.s = s
        return s

    def f(self, scale=1.0):
        """A binary32 value in [-scale, scale), scale a power of two."""
        return ((self.next() >> 40) - (1 << 23)) / (1 << 23) * scale

    def d(self, lo, hi):
        """A binary64 value in [lo, hi)."""
        return lo + (hi - lo) * ((self.next() >> 11) / (1 << 53))


def h4(v):
    return " ".join("%08x" % struct.unpack("<I", struct.pack("<f", x))[0] for x in v)


def h8(v):
    return " ".join("%016x" % bits(x) for x in v)


def records():
    r = Rng(88172645463325252)
    xs = [0.0, -0.0, 1.0, -1.0, 2.0 ** -28, -2.0 ** -29, 0.34657359027997264, -0.34657359027997264, 709.782712893384, 709.7827128933841, -708.4, -740.0,
          -745.1332191019411, -745.1332191019412, -math.inf]
    for x in xs + [r.d(-40, 5) for _ in range(200)] + [r.d(-745, -700) for _ in range(40)] + [r.d(-700, 709) for _ in range(40)] + [r.d(-1, 1) for _ in range(40)]:
        yield "exp %s = %s" % (h8([x]), h8([exp(x)]))
    for n, cut, scale in ((8, 8, 1), (33, 33, 16), (256, 32, 4), (1024, 1024, 8), (128, 100, 2.0 ** -70), (128, 128, 2.0 ** 60), (16, 16, 0)):
        v = [r.f(scale) for _ in range(n)]
        yield "embed %d %s = %s" % (cut, h4(v), h4(embedding(v, cut)))
    v = [r.f(1) for _ in range(48)]             # one value large, the others lost beside it
    v[5] = 2.0 ** 40
    yield "embed %d %s = %s" % (48, h4(v), h4(embedding(v, 48)))
    for i in range(80):
        yes, no = (-r.d(0, 30), -r.d(0, 30)) if i % 2 else (-r.d(0, 1), -r.d(0, 1))
        yield "rerank %s = %s" % (h8([yes, no]), h8([rerank(yes, no)]))
    for yes, no in ((-1.5, -1.5), (0.0, -800.0), (-800.0, 0.0), (-math.inf, -1.0), (-1.0, -math.inf)):
        yield "rerank %s = %s" % (h8([yes, no]), h8([rerank(yes, no)]))
    for i in range(80):
        lps = [-r.d(0, (2, 12, 60)[i % 3]) for _ in range(2 + i % 7)]
        if i % 5 == 0:
            lps[-1] = lps[0]                    # a tie: the first one
        if i % 16 == 3:
            lps[1] = -math.inf
        if i % 16 == 4:
            lps = [-r.d(0, 0.5) for _ in lps]   # more than 1 in all: cut to 1
        best, p, mass = decide(lps)
        yield "decide %d %s = %d %s" % (len(lps), h8(lps), best, h8(p + [mass]))
    for dim, hd, k, scale, temp in ((64, 16, 5, 0.25, 1.3), (32, 8, 2, 0.35355339059327373, 1.0), (96, 4, 3, 0.5, 0.7371), (40, 8, 11, 0.35355339059327373, 2.5), (32, 1, 1, 1.0, 1.3)):
        head = [[r.f(0.5) for _ in range(n)] for n in (dim * hd, hd, dim * hd, hd)]
        vecs = [[r.f(4) for _ in range(dim)] for _ in range(k + 1)]
        z = kev_logits(*head, scale, vecs[1:], vecs[0])
        yield "kev %d %d %d %s %s = %s" % (dim, hd, k, h8([scale]), " ".join(h4(x) for x in head + vecs), h8(z))
        yield "kev-probs %d %s = %s" % (k, h8([temp] + z), h8(kev_probs(z, temp)))
    for i in range(80):
        k = 1 + i % 8
        z, temp = [r.d(-6, 6) if i % 4 else r.d(-400, 400) for _ in range(k)], r.d(0.3, 3)
        p = kev_probs(z, temp)
        yield "kev-probs %d %s = %s" % (k, h8([temp] + z), h8(p))
        want = [score(p), choice_confidence(p), score_confidence(p)]
        yield "kev-confidence %d %s = %s %s" % (k, h8(p), h8(want), h8(round(x, 4) for x in want))
    for x in (0.00005, 0.00015, 0.12345, 0.5, 0.99995, 2.00005, 0.03125, 0.09375, 1e-9):     # 4 decimals of the exact value, ties to even
        yield "round4 %s = %s" % (h8([x]), h8([round(x, 4)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--same")
    a = ap.parse_args()
    text = "".join(l + "\n" for l in records())
    with open(a.out, "w") as f:
        f.write(text)
    if a.same:
        with open(a.same) as f:
            if f.read() != text:
                print("server_ref.py: %s is not what the reference writes (%s)" % (a.same, a.out), file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
