"""Guess-ahead's reference: what shared/guess.asm and aarch64/guess.s do, in Python (tests/guess/test_guess.py holds
the two against it).  Integers only, so all three give the same.  The numbers are in shared/guess_rules.inc."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
for _l in open(os.path.join(HERE, "../../shared/guess_rules.inc")):
    _m = re.match(r"GR_NUM (\w+),\s*(\w+)", _l)
    if _m:
        globals()[_m.group(1)] = int(_m.group(2), 0)
M64 = (1 << 64) - 1
MORE = [0] + [globals()["GR_C%d" % i] for i in range(1, GR_ROWS)]
SURE = [globals()["GR_LE%d" % i] for i in range(1, GR_LCLASSES)]
LQ = [globals()["GR_LQ%d" % i] for i in range(GR_LCLASSES)]


def place(a, b):
    return (((a * GR_MUL1) ^ (b * GR_MUL2)) & 0xFFFFFFFF) >> (32 - GR_HBITS)


class Costs:
    """what a pass takes, one for the engine: plain ones by their rows (one a request), and with guesses by all their rows"""
    def __init__(self, mode):
        n = GR_ROWS + 1
        self.mode, self.passes, self.left = mode, 0, 0
        self.layer = None       # the model's own guessing layer: its guess number i (0: the first) -> (token, how sure, ns); None: there is none
        self.lmode, self.keep, self.lns = GR_AUTO, 0, [0, 0]    # as gs_lmode, gs_keep; and what it took so far
        self.redo = 0           # 1: a pass whose guesses aren't all right is followed by another for those that were
        self.proof, self.go, self.gain, self.all = GR_PROOF, GR_GO, GR_GAIN, None      # (a guesser that can go by constants: sure())
        self.plain_ns, self.plain_at = [0] * n, [-GR_OLD] * n
        self.ns, self.at, self.of, self.then = [0] * n, [0] * n, [0] * n, [0] * n     # of, then: beside which plain pass

    def ran(self, rows, ns, plain):
        self.passes += 1
        ns = max(ns, 1)
        if rows == plain:
            old = self.plain_ns[rows]
            self.plain_ns[rows] = ns if self.stale(rows) else max(old + ((ns - old) >> GR_WEIGH), 1)
            self.plain_at[rows] = self.passes
            return
        old = self.known(rows, plain)
        self.ns[rows] = max(old + ((ns - old) >> GR_WEIGH), 1) if old else ns
        self.at[rows], self.of[rows], self.then[rows] = self.passes, plain, self.plain_ns[plain]

    def sure(self):
        self.proof, self.go, self.gain, self.all = GR_SURE, GR_SUREGO, GR_SUREGAIN, GR_SUREALL

    def fix(self, costs, n):
        """instead of ran(): what one request's passes take in a text of n tokens, from {ns, ns a token} for 1, 2, 4, 8 and 16 rows"""
        t = [a + b * n for a, b in costs]
        self.plain_ns[1], self.plain_at[1] = t[0], self.passes
        for k in range(1, len(t)):
            for i in range(1, (1 << (k - 1)) + 1):
                r = (1 << (k - 1)) + i
                self.ns[r], self.at[r], self.of[r], self.then[r] = t[k - 1] + ((t[k] - t[k - 1]) * i >> (k - 1)), self.passes, 1, t[0]

    def stale(self, plain):
        return self.passes - self.plain_at[plain] >= GR_OLD or not self.plain_ns[plain]

    def plain(self, rows):
        """1: guesses can be weighed against a plain pass of so many rows (then may() of each request in it)"""
        if self.mode != GR_AUTO:
            return int(self.mode != 0)
        self.left = (1 << 63) - 1
        return int(not self.stale(rows))

    def known(self, rows, plain):
        """what a pass of so many rows took, 0: not known.  A plain pass takes longer now than it did then by the longer texts,
        whose keys and values each row reads for itself: so much more for each row"""
        if not self.ns[rows] or self.passes - self.at[rows] >= GR_OLDER or self.of[rows] != plain:
            return 0
        t = self.plain_ns[plain]
        return max(self.ns[rows] + (t - self.then[rows]) * rows // plain, t)

    def time(self, rows, plain):
        if rows == plain:
            return self.plain_ns[plain]
        t = self.known(rows, plain)
        if t:
            return t
        r = rows - 1
        while r > plain and not self.known(r, plain):
            r -= 1
        t = self.known(r, plain) if r > plain else self.plain_ns[plain]
        return t + (self.plain_ns[plain] // plain * (MORE[rows - plain] - MORE[r - plain]) >> 6)


class Guess:
    """one request"""
    def __init__(self, costs, cap):
        self.c, self.cap = costs, cap + GR_SHOWS
        self.begin([])

    def begin(self, ids, shown=()):
        """shown: what the answer may look like, seen behind the prompt (the calls of a request's functions)"""
        self.c.passes += GR_OLD                 # a request more, or another: plain passes are timed anew
        self.ids, self.prev, self.tab, self.tab1, self.one = [], [], {}, {}, 0
        self.p = [GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8, GR_P9, GR_P10]
        self.acct = self.used = self.k = self.cls = self.worth = self.sum = 0
        self.at = self.lost = self.on = 0       # the place that goes along (0: none), tokens in a row that fitted nowhere, 1: the last one was there
        self.pn = self.pi = self.pt = self.pcost = 0        # guesses that no pass ran: how many, how many were right so far
        self.out = [0] * (GR_ROWS - 1)
        self.lo = self.hi = 0                   # the outline: the tokens before it, and those up to its end
        self.call = self.inn = 0                # 1: the text is a call; and so many tokens of a value
        self.pk = self.lns = self.lk = 0        # how many self.pn was; what the layer took for the pass, and so many of its guesses are the layer's
        self.lout, self.lc = [0] * GR_LMOST, [0] * GR_LMOST     # what the layer guessed, and the classes of how sure it was
        self.li = self.lm = 0                   # of so many, so many have had their tokens
        self.lbegin()
        self.lwait = GR_LREST
        for t in ids:
            self.seen(t)
        self.shown = int(0 < len(shown) <= GR_SHOWS)         # 1: no place in it was found so far
        if self.shown:
            self.lo = len(self.ids)
            for t in shown:
                self.seen(t)
            self.hi = len(self.ids) if len(self.ids) > self.lo else 0        # (0: there was no room for it)

    def lbegin(self):
        self.lq, self.lnext, self.lrate, self.lrest = list(LQ), GR_LNEXT, GR_LSTART, 0

    def learn(self, right):
        p = self.p[self.cls]
        self.p[self.cls] = p + ((GR_ONE - p) >> GR_LEARN) if right else p - (p >> GR_LEARN)

    def value(self, won, plain):
        """guesses won (or lost) so much time against plain passes of so much"""
        won = min(max(won, -(plain << GR_CLAMP)), plain << GR_CLAMP)
        self.sum += won
        self.worth += won - (self.worth >> GR_FADE)

    def seen(self, t):
        if self.li < self.lm:                   # the layer's guess for this place: right or not?
            one, c = GR_ONE if self.lout[self.li] == t else 0, self.lc[self.li]
            self.lq[c] += (one - self.lq[c]) >> GR_LLEARN
            if self.li:
                self.lnext += (one - self.lnext) >> GR_LLEARN
            self.li = self.li + 1 if one else self.lm
        if self.pn:                             # guesses that no pass ran: right or not?
            right = self.out[self.pi] == t
            self.learn(right)
            self.pi += right
            if not right or self.pi == self.pn:
                self.pn = 0
                if self.pcost >= 0:
                    self.value((self.pi + 1) * self.pt - self.pcost - (0 if right or self.pk <= self.c.keep else self.pt * self.c.redo), self.pt)
        if len(self.ids) >= self.cap:
            return
        self.along(t)
        self.ids.append(t)
        n = len(self.ids)
        h = place(t, 0)
        self.one, self.tab1[h] = self.tab1.get(h, 0), n
        if n < GR_GRAM:
            self.prev.append(0)
            return
        h = place(self.ids[-2], t)
        self.prev.append(self.tab.get(h, 0))
        self.tab[h] = n

    def along(self, t):
        """the place goes along with the text, whose next token is this one"""
        at, i = self.at, self.ids
        if self.hi and t == i[self.lo]:         # a call begins as the outline does
            self.at, self.lost, self.on, self.call, self.inn = self.lo + 1, 0, 1, 1, 0
            return
        if not at:
            return
        if self.call and i[at] == GR_HOLE:      # a value stands there, until what the outline has behind it
            if self.inn and at + 1 < len(i) and i[at + 1] == t:
                self.at, self.lost, self.on, self.inn = at + 2, 0, 1, 0
                return
            self.lost, self.on, self.inn = 1, 0, self.inn + 1
            if self.inn > GR_VALUE:
                self.at = self.call = self.inn = 0
            return
        self.inn = 0
        self.on = int(i[at] == t)
        near = [0] + [d for k in range(1, GR_AHEAD + 1) for d in ((k, -k) if k <= GR_BACK else (k,))]
        for d in near:
            if 0 <= at + d < len(i) and i[at + d] == t:
                self.at, self.lost = at + d + 1, 0
                return
        self.at, self.lost = at + 1, self.lost + 1
        if self.lost > GR_LOST:
            self.at = self.call = 0

    def find(self):
        """-> the place, the class of guesses from there"""
        at = self.at
        if self.call and self.lo < at < self.hi and (self.inn or not self.lost):      # in a call no other place counts
            if self.ids[at] != GR_HOLE:
                return at, GR_OUTLINE
            return (at + 1, GR_ENDS) if self.inn and at + 1 < len(self.ids) else (0, 0)
        at, cls = self.look()
        return at, GR_OUTLINE if self.call and cls not in (0, GR_INSTEAD) and self.lo < at < self.hi else cls

    def look(self):
        n, best, at = len(self.ids), GR_GRAM - 1, 0
        c = self.prev[n - 1] if n else 0
        for _ in range(GR_WALK):
            if not c:
                break
            m = 0
            while m < GR_LONG and m < c and self.ids[c - 1 - m] == self.ids[n - 1 - m]:
                m += 1
            if m > best:
                best, at = m, c
            c = self.prev[c - 1]
        if not at and self.at:
            return self.at, GR_INSTEAD if self.lost else GR_ON if self.on else GR_FOUND
        if not at and self.one and self.ids[self.one - 1] == self.ids[-1]:
            at, best = self.one, 1
        return at, best.bit_length() - 1

    def ask(self, most, rows, expect, plain):
        """guesses for the next pass, which has so many rows, plain ones without guesses, and expects so many tokens (of 65536)
        -> (guesses, expected)"""
        self.lk = self.li = self.lm = self.lns = 0
        out, new, bt, bs = self.text(most, rows, expect, plain)
        most = min(most, GR_ROWS - rows, GR_LMOST, self.c.keep if self.c.redo else GR_LMOST)      # (its guesses never cost a second pass)
        if not self.c.layer or most <= 0 or not self.c.lmode:
            return out, new
        if self.c.lmode != GR_AUTO:             # always so many where the text has none
            if out:
                return out, new
            k, e = min(most, self.c.lmode), expect
            for i in range(k):
                self.make(i)
        elif self.c.mode != GR_AUTO:            # (always so many of the text's)
            return out, new
        else:
            if self.lrest:
                self.lrest -= 1
                if self.lrest:
                    return out, new
                self.lq, self.lnext, self.lrate = [a + b >> 1 for a, b in zip(self.lq, LQ)], self.lnext + GR_LNEXT >> 1, GR_LWAKE
                if plain == 1:                                          # (of several that write each has its rests: the times that all go by stay)
                    self.c.lns = [0, 0]
                    for i in range(1, most + 1):
                        self.c.ns[rows + i] = 0
            t0 = self.c.time(rows, plain)
            if not t0 or out and (expect * self.lrate >> 16) * bt <= bs * t0:
                return out, new
            x, k, e = self.weigh(most, rows, expect, plain, t0)
            if not k or out and x[0] * bt <= bs * x[1]:
                return out, new
        self.k = self.lk = k
        return self.lout[:k], e

    def make(self, i):
        """the layer's guess number i, and what it took"""
        self.lout[i], sure, ns = self.c.layer(i)
        self.lc[i] = sum(sure >= e for e in SURE)
        self.lm = i + 1
        self.lns += ns
        old = self.c.lns[i > 0]
        self.c.lns[i > 0] = max(old + ((ns - old) >> GR_WEIGH) if old else ns, 1)

    def weigh(self, most, rows, expect, plain, t0):
        """the layer guesses, for as long as it may pay -> ((tokens, time) of the best, how many of them a pass should check, tokens to expect)"""
        first = self.c.lns[0] or t0 >> GR_LTIME
        each = self.c.lns[1] or first
        x, t = [expect + (expect >> GR_LGAIN)], [t0]    # tokens and time of a pass with so many of them, without what the layer takes: d
        one, e, k, d, n = GR_ONE, expect, 0, 0, 0
        while n < most:
            if n:                               # would so many more be better still?  (a row more can take much, and the next one little)
                more, y, z, m = min(self.lnext + (self.lnext >> GR_LMORE), GR_ONE), one, e, n
                while m < most:
                    m += 1
                    y = y * more >> 16
                    z += y
                    if z * (t[k] + d) > x[k] * (self.c.time(rows + m, plain) + d + (m - n) * each):
                        break
                else:
                    break
            self.make(n)
            d += each if n else first
            n += 1
            one = one * self.lq[self.lc[n - 1]] >> 16
            e += one
            x.append(e)
            t.append(self.c.time(rows + n, plain))
            for j in range(k + 1, n + 1):
                if x[j] * (t[k] + d) > x[k] * (t[j] + d):
                    k = j
        e = x[k] if k else expect
        self.lrate += (min((e << 16) // expect * t0 // (t[k] + d), 4 * GR_ONE) - self.lrate) >> GR_LRATE
        if self.lrate <= GR_ONE:
            self.lrest, self.lwait = self.lwait, min(2 * self.lwait, GR_LRESTS)
        return (x[k], t[k] + d), k, e

    def text(self, most, rows, expect, plain):
        """the same for the guesses of the text alone -> also the time of a pass with them, and the tokens to expect of it"""
        self.k, bt, bs = 0, 0, 0
        if self.c.mode == 0 or self.pn:
            return [], expect, 0, 0
        at, cls = self.find()
        if not at:
            return [], expect, 0, 0
        n = len(self.ids)
        out = [self.ids[at + i % (n - at)] for i in range(GR_ROWS - 1)]
        whole = (out + [GR_HOLE]).index(GR_HOLE)            # so many up to a value's place, which is no token
        if not whole:
            return [], expect, 0, 0
        if at != self.at and cls != GR_ENDS:
            self.at, self.lost, self.on = at, 0, 1
        self.cls, self.out = cls, out
        most = min(most, GR_ROWS - rows, whole)
        k, new, best, wt, ws = 0, expect, 0, 0, 0             # best: as many as pay, k: as many of them as may be wrong
        if most > 0 and self.c.mode != GR_AUTO:
            k = min(most, self.c.mode)
        elif most > 0:
            t0, redo = self.c.time(rows, plain), self.c.plain_ns[plain] * self.c.redo
            raw = 0
            gain = GR_SUREMORE if self.c.all is not None and (cls == GR_OUTLINE or self.acct >= GR_SUREWON * self.c.plain_ns[plain]) else self.c.gain
            bt, bs = t0, expect + (expect >> gain)       # the best so far: time and tokens, a plain pass made better by GAIN
            p, e, one = self.p[self.cls], expect, GR_ONE
            if t0:
                for i in range(1, most + 1):
                    one = one * p >> 16
                    e += one
                    r = self.c.time(rows + i, plain)
                    again = redo if i > self.c.keep else 0
                    t = r + (again * (GR_ONE - one) >> 16)
                    if e * bt > bs * t:
                        best, bt, bs, raw = i, t, e, r
                        if r + again - self.c.plain_ns[plain] <= self.c.left:
                            k, new, wt, ws = i, e, t, e
        if self.c.mode == GR_AUTO:
            t = self.c.plain_ns[plain]
            if self.shown and t and cls == GR_OUTLINE:          # the first place there: guesses from it are worth a try
                self.shown, self.worth, self.sum = 0, max(self.worth, t << GR_SHOWN), max(self.sum, GR_SUREALL * t << GR_SHOWN)
            if not k or self.worth << self.c.go < t or self.c.all is not None and self.sum < self.c.all * t:            # they are looked at when their tokens come
                self.pn, self.pi, self.pt, self.pcost = max(best, 1), 0, t, raw if best else -1
                self.pk = self.pn
                return [], expect, 0, 0
        self.k = k
        return out[:k], new, wt, ws

    def told(self, right, ns, plain):
        """after the pass: so many guesses were right; a plain pass has so many rows"""
        t = self.c.plain_ns[plain]
        text = not self.lk
        if self.lk:                             # the layer's: they are learned from as their tokens come (seen)
            self.k = self.lk = 0
        for i in range(min(right + 1, self.k)):
            self.learn(i < right)
        if self.k:
            self.value((right + 1) * t - ns, t)
        self.k = 0
        self.used = (self.used + ns + self.lns) & M64
        self.lns = 0
        if text:                                # (what the layer wins or loses says nothing about the text's guesses)
            self.acct = min(self.acct + (right + 1) * t - ns, t << GR_SAVE)

    def may(self, plain):
        """how much time this request can still lose in a pass that it is in: no pass risks more than the least of them can"""
        if self.c.mode == GR_AUTO:
            room = self.acct + (self.used >> GR_SPARE) + (self.c.plain_ns[plain] >> GR_FIRST) + (max(self.worth, 0) >> self.c.proof)
            self.c.left = min(self.c.left, room)
