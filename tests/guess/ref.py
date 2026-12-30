"""Guess-ahead's reference: what shared/guess.asm and aarch64/guess.s do, in Python (tests/guess/test_guess.py holds
the two against it).  Integers only, so all three give the same.  The numbers are in shared/guess_rules.inc."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
for _l in open(os.path.join(HERE, "../../shared/guess_rules.inc")):
    _m = re.match(r"GR_NUM (\w+),\s*(\w+)", _l)
    if _m:
        globals()[_m.group(1)] = int(_m.group(2), 0)
M64 = (1 << 64) - 1


def place(a, b):
    return (((a * GR_MUL1) ^ (b * GR_MUL2)) & 0xFFFFFFFF) >> (32 - GR_HBITS)


class Costs:
    """what a pass takes, one for the engine: plain ones by their rows (one a request), and with guesses by all their rows"""
    def __init__(self, mode):
        n = GR_ROWS + 1
        self.mode, self.passes, self.left = mode, 0, 0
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
        return t + ((self.plain_ns[plain] // plain) >> GR_SLOPE) * (rows - r)


class Guess:
    """one request"""
    def __init__(self, costs, cap):
        self.c, self.cap = costs, cap
        self.begin([])

    def begin(self, ids):
        self.c.passes += GR_OLD                 # a request more, or another: plain passes are timed anew
        self.ids, self.prev, self.tab, self.tab1, self.one = [], [], {}, {}, 0
        self.p = [GR_P0, GR_P1, GR_P2, GR_P3, GR_P4, GR_P5, GR_P6, GR_P7, GR_P8]
        self.acct = self.used = self.k = self.cls = self.worth = 0
        self.at = self.lost = self.on = 0       # the place that goes along (0: none), tokens in a row that fitted nowhere, 1: the last one was there
        self.pn = self.pi = self.pt = self.pcost = 0        # guesses that no pass ran: how many, how many were right so far
        self.out = [0] * (GR_ROWS - 1)
        for t in ids:
            self.seen(t)

    def learn(self, right):
        p = self.p[self.cls]
        self.p[self.cls] = p + ((GR_ONE - p) >> GR_LEARN) if right else p - (p >> GR_LEARN)

    def value(self, won, plain):
        """guesses won (or lost) so much time against plain passes of so much"""
        self.worth += min(max(won, -(plain << GR_CLAMP)), plain << GR_CLAMP) - (self.worth >> GR_FADE)

    def seen(self, t):
        if self.pn:                             # guesses that no pass ran: right or not?
            right = self.out[self.pi] == t
            self.learn(right)
            self.pi += right
            if not right or self.pi == self.pn:
                self.pn = 0
                if self.pcost >= 0:
                    self.value((self.pi + 1) * self.pt - self.pcost, self.pt)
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
        if not at:
            return
        self.on = int(i[at] == t)
        near = [0] + [d for k in range(1, GR_AHEAD + 1) for d in ((k, -k) if k <= GR_BACK else (k,))]
        for d in near:
            if 0 <= at + d < len(i) and i[at + d] == t:
                self.at, self.lost = at + d + 1, 0
                return
        self.at, self.lost = at + 1, self.lost + 1
        if self.lost > GR_LOST:
            self.at = 0

    def find(self):
        """-> the place, the class of guesses from there"""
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
        self.k = 0
        if self.c.mode == 0 or self.pn:
            return [], expect
        at, cls = self.find()
        if not at:
            return [], expect
        if at != self.at:
            self.at, self.lost, self.on = at, 0, 1
        self.cls = cls
        most = min(most, GR_ROWS - rows, GR_ROWS - 1)
        n = len(self.ids)
        self.out = out = [self.ids[at + i % (n - at)] for i in range(GR_ROWS - 1)]
        k, new = 0, expect
        if most > 0 and self.c.mode != GR_AUTO:
            k = min(most, self.c.mode)
        elif most > 0:
            t0 = self.c.time(rows, plain)
            bt, bs = t0, expect + (expect >> GR_GAIN)       # the best so far: time and tokens, a plain pass made better by GAIN
            p, e, one = self.p[self.cls], expect, GR_ONE
            if t0:
                for i in range(1, most + 1):
                    one = one * p >> 16
                    e += one
                    t = self.c.time(rows + i, plain)
                    if t - self.c.plain_ns[plain] > self.c.left:
                        break
                    if e * bt > bs * t:
                        k, new, bt, bs = i, e, t, e
        if self.c.mode == GR_AUTO:
            t = self.c.plain_ns[plain]
            if not k or self.worth << GR_GO < t:            # they are looked at when their tokens come
                self.pn, self.pi, self.pt, self.pcost = max(k, 1), 0, t, bt if k else -1
                return [], expect
        self.k = k
        return out[:k], new

    def told(self, right, ns, plain):
        """after the pass: so many guesses were right; a plain pass has so many rows"""
        for i in range(min(right + 1, self.k)):
            self.learn(i < right)
        t = self.c.plain_ns[plain]
        if self.k:
            self.value((right + 1) * t - ns, t)
        self.k = 0
        self.used = (self.used + ns) & M64
        self.acct = min(self.acct + (right + 1) * t - ns, t << GR_SAVE)

    def may(self, plain):
        """1: this request can still lose time, so guesses can run in a pass that it is in; no more than the least of them can"""
        if self.c.mode != GR_AUTO:
            return 1
        room = self.acct + (self.used >> GR_SPARE) + (self.c.plain_ns[plain] >> GR_FIRST)
        self.c.left = min(self.c.left, room)
        return int(room >= 0)
