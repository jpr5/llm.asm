#!/usr/bin/env python3
"""Reference model of the engine's structured-output grammar (aarch64/jgram.s,
shared/jgram.asm): a JSON Schema subset compiled into a byte matcher, and the
token mask it gives over a vocabulary. Same rules, limits and error messages
as the assembly; scripts/test_jgram.py runs both and compares.

The matcher is a stack of frames, one per JSON value being written. A byte
moves the top frame on, pushes a child (a value starts), pops the top (a
value ends; numbers and bare literals end at the byte after them, which then
goes to the parent), or is refused. A token is allowed when every one of its
bytes is accepted in turn. See docs/STRUCTURED.md.
"""

import functools
import re
import sys

# ---- limits (as the assembly) ----
MAX_SCHEMA = 131072         # schema bytes
MAX_DOM_DEPTH = 32          # nesting of the schema document
MAX_DEPTH = 64              # frames: nesting of the JSON written
WS_INDENT = 20              # whitespace in a gap of the JSON: nothing, one
                            # space, or a newline and up to 20 spaces / tabs
MAX_PROPS = 64
MAX_ENUM = 1024
MAX_BRANCH = 16
MAX_POS = 64                # pattern character positions
MAX_RXDEPTH = 32            # pattern groups inside each other
MAX_PATTERNS = 64           # "pattern" and "format" in one schema
MAX_NEST = 64               # schemas inside each other, across "$ref"
MAX_AGAIN = 0x80000         # bytes of schemas that one compile takes a second time
MAX_DEFER = 64              # anyOf nodes with a branch in recursion
MAX_DEFS = 128              # definitions, the root included
MAX_TOKLEN = 255
NUM_FRAC = 6                # "number": decimals
NUM_INT = 12                # "number": integer digits
INT_DIG = 18                # "integer": digits
MAXMAG = 10 ** 18 - 1
NOLIMIT = 0xFFFFFFFF

# node kinds
K_OBJ, K_ARR, K_STR, K_NUM, K_LIT, K_ANYOF, K_REF = 1, 2, 3, 4, 5, 6, 7
K_STATE = 8                 # a state of a tools program (below)
K_XOBJ, K_XSTR, K_XLIT, K_XANY = 9, 10, 11, 12     # arguments written as <parameter=NAME> VALUE </parameter> (below)
# first-byte classes
C_OBJ, C_ARR, C_STR, C_NUM, C_TRUE, C_FALSE, C_NULL = 1, 2, 4, 8, 16, 32, 64
C_ALL = 127

WS = b" \t\n\r"
QUOTE = 0xFF        # the token that stands around a text in Gemma 4's calls, to the matcher: a byte that no text has


def byte_class(b):
    if b == 0x7B:
        return C_OBJ
    if b == 0x5B:
        return C_ARR
    if b == 0x22 or b == QUOTE:
        return C_STR
    if b == 0x2D or 0x30 <= b <= 0x39:
        return C_NUM
    if b == 0x74:
        return C_TRUE
    if b == 0x66:
        return C_FALSE
    if b == 0x6E:
        return C_NULL
    return 0


class SchemaError(Exception):
    pass


class Fatal(SchemaError):
    """refused even where a schema's unknown parts are let through"""


# ============================================================================
# The schema text: strict JSON, raw spans kept
# ============================================================================
D_OBJ, D_ARR, D_STR, D_NUM, D_TRUE, D_FALSE, D_NULL = 1, 2, 3, 4, 5, 6, 7


class Dom:
    __slots__ = ("t", "start", "end", "kids", "keys")

    def __init__(self, t, start):
        self.t, self.start, self.end, self.kids, self.keys = t, start, start, [], []


def is_hex(c):
    return 0x30 <= c <= 0x39 or 0x41 <= c <= 0x46 or 0x61 <= c <= 0x66


def parse_json(src):
    n = len(src)
    pos = [0]
    bad = SchemaError("schema is not valid JSON")

    def ws():
        while pos[0] < n and src[pos[0]] in WS:
            pos[0] += 1

    def string():
        i = pos[0]
        if i >= n or src[i] != 0x22:
            raise bad
        i += 1
        while True:
            if i >= n:
                raise bad
            c = src[i]
            i += 1
            if c == 0x22:
                break
            if c < 0x20:
                raise bad
            if c >= 0x80:                       # UTF-8, as JSON has it
                more, low, high = utf8_lead(c) or (0, 0, 0)
                if not more:
                    raise bad
                while more:
                    if i >= n or not low <= src[i] <= high:
                        raise bad
                    i, more, low, high = i + 1, more - 1, 0x80, 0xBF
            if c == 0x5C:
                if i >= n:
                    raise bad
                e = src[i]
                i += 1
                if e == 0x75:
                    for _ in range(4):
                        if i >= n or not is_hex(src[i]):
                            raise bad
                        i += 1
                elif e not in b'"\\/bfnrt':
                    raise bad
        d = Dom(D_STR, pos[0])
        pos[0] = i
        d.end = i
        return d

    def digits():
        i = pos[0]
        if i >= n or not (0x30 <= src[i] <= 0x39):
            raise bad
        while i < n and 0x30 <= src[i] <= 0x39:
            i += 1
        pos[0] = i

    def number():
        d = Dom(D_NUM, pos[0])
        if pos[0] < n and src[pos[0]] == 0x2D:
            pos[0] += 1
        if pos[0] >= n:
            raise bad
        if src[pos[0]] == 0x30:
            pos[0] += 1
        else:
            digits()
        if pos[0] < n and src[pos[0]] == 0x2E:
            pos[0] += 1
            digits()
        if pos[0] < n and src[pos[0]] in b"eE":
            pos[0] += 1
            if pos[0] >= n:
                raise bad
            if src[pos[0]] in b"+-":
                pos[0] += 1
            digits()
        d.end = pos[0]
        return d

    def word(w, t):
        if src[pos[0]:pos[0] + len(w)] != w:
            raise bad
        d = Dom(t, pos[0])
        pos[0] += len(w)
        d.end = pos[0]
        return d

    def value(depth):
        if depth > MAX_DOM_DEPTH:
            raise SchemaError("schema nested too deeply")
        ws()
        if pos[0] >= n:
            raise bad
        c = src[pos[0]]
        if c == 0x7B or c == 0x5B:
            d = Dom(D_OBJ if c == 0x7B else D_ARR, pos[0])
            close = 0x7D if c == 0x7B else 0x5D
            pos[0] += 1
            ws()
            if pos[0] < n and src[pos[0]] == close:
                pos[0] += 1
                d.end = pos[0]
                return d
            while True:
                if c == 0x7B:
                    ws()
                    k = string()
                    ws()
                    if pos[0] >= n or src[pos[0]] != 0x3A:
                        raise bad
                    pos[0] += 1
                    v = value(depth + 1)
                    d.keys.append(k)
                    d.kids.append(v)
                else:
                    d.kids.append(value(depth + 1))
                ws()
                if pos[0] >= n:
                    raise bad
                x = src[pos[0]]
                pos[0] += 1
                if x == 0x2C:
                    continue
                if x == close:
                    break
                raise bad
            d.end = pos[0]
            return d
        if c == 0x22:
            return string()
        if c == 0x2D or 0x30 <= c <= 0x39:
            return number()
        if c == 0x74:
            return word(b"true", D_TRUE)
        if c == 0x66:
            return word(b"false", D_FALSE)
        if c == 0x6E:
            return word(b"null", D_NULL)
        raise bad

    d = value(1)
    ws()
    if pos[0] != n:
        raise bad
    return d


def unescape(raw):
    """JSON string token (quotes included) -> bytes; a \\u escape above 0x7F
    gives 0x80 (the patterns take ASCII alone)"""
    out = bytearray()
    i = 1
    while i < len(raw) - 1:
        c = raw[i]
        if c == 0x5C:
            e = raw[i + 1]
            if e == 0x75:
                v = int(raw[i + 2:i + 6], 16)
                out.append(v if v < 0x80 else 0x80)
                i += 6
                continue
            out.append({0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}.get(e, e))
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out)


# ============================================================================
# Patterns ("pattern", "format"): Glushkov automaton over at most 64
# character positions. A position's class: 128 ASCII bits + "non-ASCII".
# ============================================================================
CHARSET_OK = (sum(1 << c for c in range(0x20, 0x80)) & ~(1 << 0x22) & ~(1 << 0x5C))
ALL128 = (1 << 128) - 1
CL_DIGIT = sum(1 << c for c in range(0x30, 0x3A))
CL_WORD = CL_DIGIT | sum(1 << c for c in range(0x41, 0x5B)) | sum(1 << c for c in range(0x61, 0x7B)) | (1 << 0x5F)
CL_SPACE = sum(1 << c for c in (0x20, 0x09, 0x0A, 0x0B, 0x0C, 0x0D))

FORMATS = {
    b"date": rb"^\d{4}-\d{2}-\d{2}$",
    b"time": rb"^\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})?$",
    b"date-time": rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})$",
    b"uuid": rb"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
    b"email": rb"^[^@\s]+@[^@\s]+\.[^@\s]+$",
}


class Regex:
    def __init__(self):
        self.npos = 0
        self.cls = []
        self.nonascii = 0
        self.follow = []
        self.first = 0
        self.last = 0
        self.nullable = False


def compile_pattern(p):
    def err(msg):
        raise SchemaError("pattern: " + msg)

    for c in p:
        if c >= 0x80:
            err("only ASCII characters are supported")
    rx = Regex()
    n = len(p)
    i0, n0 = 0, n
    anc_s = n > 0 and p[0] == 0x5E
    if anc_s:
        i0 = 1
    anc_e = False
    if n0 > i0 and p[n0 - 1] == 0x24:
        k, bs = n0 - 2, 0
        while k >= i0 and p[k] == 0x5C:
            bs += 1
            k -= 1
        if bs % 2 == 0:
            anc_e = True
            n0 -= 1

    def bad(at):
        err("unsupported syntax at offset %d" % at)

    def newpos(cl, nonascii):
        if rx.npos >= MAX_POS:
            err("too complex (at most 64 character positions)")
        if (cl & CHARSET_OK) == 0 and not nonascii:
            err("matches no character a JSON string can hold")
        k = rx.npos
        rx.npos += 1
        rx.cls.append(cl & CHARSET_OK)
        rx.follow.append(0)
        if nonascii:
            rx.nonascii |= 1 << k
        b = 1 << k
        return (b, b, False)

    def link(lastset, firstset):
        k = 0
        while lastset:
            if lastset & 1:
                rx.follow[k] |= firstset
            lastset >>= 1
            k += 1

    def concat(a, b):
        link(a[1], b[0])
        return (a[0] | (b[0] if a[2] else 0), b[1] | (a[1] if b[2] else 0), a[2] and b[2])

    EMPTY = (0, 0, True)

    def esc_class(e):
        if e == 0x64:
            return CL_DIGIT, False
        if e == 0x44:
            return ALL128 & ~CL_DIGIT, True
        if e == 0x77:
            return CL_WORD, False
        if e == 0x57:
            return ALL128 & ~CL_WORD, True
        if e == 0x73:
            return CL_SPACE, False
        if e == 0x53:
            return ALL128 & ~CL_SPACE, True
        return None

    def esc_char(e, at):
        m = {0x6E: 10, 0x72: 13, 0x74: 9, 0x66: 12, 0x76: 11}
        if e in m:
            return m[e]
        if (0x21 <= e <= 0x2F) or (0x3A <= e <= 0x40) or (0x5B <= e <= 0x60) or (0x7B <= e <= 0x7E):
            return e
        bad(at)

    def parse_class(i):
        neg = False
        if i < n0 and p[i] == 0x5E:
            neg = True
            i += 1
        cl = 0
        other = False                               # characters that aren't ASCII
        first = True
        while True:
            if i >= n0:
                bad(i)
            c = p[i]
            if c == 0x5D and not first:
                i += 1
                break
            first = False
            if c == 0x5C:
                if i + 1 >= n0:
                    bad(i)
                e = p[i + 1]
                ec = esc_class(e)
                if ec is not None:
                    cl |= ec[0]
                    other |= ec[1]
                    i += 2
                    continue
                lo = esc_char(e, i)
                i += 2
            else:
                lo = c
                i += 1
            if i + 1 < n0 and p[i] == 0x2D and p[i + 1] != 0x5D:
                c2 = p[i + 1]
                if c2 == 0x5C:
                    if i + 2 >= n0:
                        bad(i)
                    if esc_class(p[i + 2]) is not None:
                        bad(i)
                    hi = esc_char(p[i + 2], i + 1)
                    i += 3
                else:
                    hi = c2
                    i += 2
                if hi < lo:
                    bad(i)
                for ch in range(lo, hi + 1):
                    cl |= 1 << ch
            else:
                cl |= 1 << lo
        if neg:
            return (ALL128 & ~cl), not other, i
        return cl, other, i

    depth = [0]

    def parse_atom(i):
        c = p[i]
        if c == 0x28:
            j = i + 1
            if j + 1 < n0 and p[j] == 0x3F and p[j + 1] == 0x3A:
                j += 2
            elif j < n0 and p[j] == 0x3F:
                bad(j)
            depth[0] += 1
            if depth[0] > MAX_RXDEPTH:
                err("groups nested too deeply (at most %d)" % MAX_RXDEPTH)
            f, j = parse_alt(j)
            depth[0] -= 1
            if j >= n0 or p[j] != 0x29:
                bad(j)
            return f, j + 1
        if c == 0x5B:
            cl, na, j = parse_class(i + 1)
            return newpos(cl, na), j
        if c == 0x2E:
            return newpos(ALL128, True), i + 1
        if c == 0x5C:
            if i + 1 >= n0:
                bad(i)
            e = p[i + 1]
            ec = esc_class(e)
            if ec is not None:
                return newpos(ec[0], ec[1]), i + 2
            return newpos(1 << esc_char(e, i), False), i + 2
        if c in b")*+?{}|^$]":
            bad(i)
        return newpos(1 << c, False), i + 1

    def read_int(i):
        v, s = 0, i
        while i < n0 and 0x30 <= p[i] <= 0x39:
            v = v * 10 + p[i] - 0x30
            if v > 1000:
                bad(s)
            i += 1
        if i == s:
            return None, i
        return v, i

    def parse_seq(i):
        f = EMPTY
        while i < n0 and p[i] not in b"|)":
            s = i
            np0 = rx.npos
            a, j = parse_atom(i)
            if j < n0 and p[j] in b"*+?{":
                q = p[j]
                if q == 0x7B:
                    lo, k = read_int(j + 1)
                    if lo is None:
                        bad(j)
                    hi = lo
                    if k < n0 and p[k] == 0x2C:
                        hi, k = read_int(k + 1)
                        if hi is None:
                            hi = -1
                        elif hi < lo:
                            bad(j)
                    if k >= n0 or p[k] != 0x7D:
                        bad(j)
                    j = k + 1
                elif q == 0x2A:
                    lo, hi = 0, -1
                    j += 1
                elif q == 0x2B:
                    lo, hi = 1, -1
                    j += 1
                else:
                    lo, hi = 0, 1
                    j += 1
                if j < n0 and p[j] == 0x3F:      # lazy: the same language
                    j += 1
                if j < n0 and p[j] in b"*+{":
                    bad(j)
                # lo copies (the last one looping when unbounded), then
                # hi - lo optional copies, or one starred copy for {0,}. A
                # copy after the first is the atom parsed again (fresh
                # positions); {0}: the first copy's positions stay unreachable.
                # An atom without positions (an empty group) matches only the
                # empty text however often it repeats: it stays as it is, so
                # every copy costs at least one of the 64 positions.
                if rx.npos == np0:
                    f = concat(f, a)
                    i = j
                    continue
                if hi == -1:
                    total = lo if lo > 0 else 1
                else:
                    total = hi
                frag = EMPTY
                for c in range(total):
                    x = a if c == 0 else parse_atom(s)[0]
                    if c < lo:
                        if hi == -1 and c == lo - 1:
                            link(x[1], x[0])
                        frag = concat(frag, x)
                    else:
                        if hi == -1:
                            link(x[1], x[0])
                        frag = concat(frag, (x[0], x[1], True))
                a = frag
            f = concat(f, a)
            i = j
        return f, i

    def parse_alt(i):
        f, i = parse_seq(i)
        while i < n0 and p[i] == 0x7C:
            g, i = parse_seq(i + 1)
            f = (f[0] | g[0], f[1] | g[1], f[2] or g[2])
        return f, i

    pre = None
    if not anc_s:
        pre = newpos(ALL128, True)
        link(pre[1], pre[0])
        pre = (pre[0], pre[1], True)
    f, i = parse_alt(i0)
    if i != n0:
        bad(i)
    if pre is not None:
        f = concat(pre, f)
    if not anc_e:
        post = newpos(ALL128, True)
        link(post[1], post[0])
        f = concat(f, (post[0], post[1], True))
    rx.first, rx.last, rx.nullable = f[0], f[1], f[2]
    return rx


def rx_step(rx, state, ch):
    """ch: an ASCII byte, or 0x80 for a non-ASCII character -> next state, 0: refused"""
    if state == 0:
        cand = rx.first
    else:
        cand = 0
        s, k = state, 0
        while s:
            if s & 1:
                cand |= rx.follow[k]
            s >>= 1
            k += 1
    out, k = 0, 0
    while cand:
        if cand & 1:
            if ch >= 0x80:
                if (rx.nonascii >> k) & 1:
                    out |= 1 << k
            elif (rx.cls[k] >> ch) & 1:
                out |= 1 << k
        cand >>= 1
        k += 1
    return out


MAX_ROOM = 256              # texts that still need so many characters are told apart


def name_points(raw):
    """the characters of a JSON string: two spellings of a name are one name"""
    out, i, u = [], 1, lambda i: int(raw[i + 2:i + 6], 16)
    while i < len(raw) - 1:
        b = raw[i]
        if b != 0x5C:
            n = 1 if b < 0x80 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            c = b if n == 1 else b & (0x7F >> n)
            for x in raw[i + 1:i + n]:
                c = c << 6 | x & 0x3F
            i += n
        elif raw[i + 1] == 0x75:
            c = u(i)
            i += 6
            if 0xD800 <= c < 0xDC00 and raw[i:i + 2] == b"\\u" and 0xDC00 <= u(i) < 0xE000:
                c = 0x10000 + (c - 0xD800 << 10) + u(i) - 0xDC00
                i += 6
        else:
            c = b'"\\/\b\f\n\r\t'[b'"\\/bfnrt'.index(raw[i + 1])]
            i += 2
        out.append(c)
    return out


def pointer(points):
    """a URI's fragment, as characters -> the names that it leads through (RFC 6901, 6), or None: it is malformed.  First each %XX
    is taken back, bytes of UTF-8, and then ~1 and ~0 in each name"""
    plain, i = [], 0
    while i < len(points):
        c, i = points[i], i + 1
        if c == 0x25:
            raw = bytearray()
            while True:
                two = "".join(chr(x) for x in points[i:i + 2])
                if not re.fullmatch("[0-9A-Fa-f]{2}", two):
                    return None
                raw.append(int(two, 16))
                i += 2
                n = 1 if raw[0] < 0x80 else 2 if raw[0] < 0xE0 else 3 if raw[0] < 0xF0 else 4
                if len(raw) == n:
                    break
                if points[i:i + 1] != [0x25]:
                    return None
                i += 1
            try:
                c = ord(raw.decode("utf-8"))
            except UnicodeDecodeError:
                return None
        plain.append(c)
    if not plain:
        return []
    if plain[0] != 0x2F:
        return None
    out = []
    for i, c in enumerate(plain):
        if c == 0x2F:
            out.append([])
        elif i and plain[i - 1] == 0x7E and c in (0x30, 0x31):      # (~01 is ~1: what a ~ is followed by is no ~)
            out[-1][-1] = 0x7E if c == 0x30 else 0x2F
        elif c == 0x7E and plain[i + 1:i + 2] not in ([0x30], [0x31]):
            return None
        else:
            out[-1].append(c)
    return out


def is_whole(r):
    """is a JSON number an integer, whichever way it's written?"""
    mant, _, e = r.lstrip(b"-").lower().partition(b"e")
    ip, _, fp = mant.partition(b".")
    d = ip + fp
    if not d.strip(b"0"):
        return True
    e = int(e or b"0")
    return max(-10 ** 6, min(10 ** 6, e)) - len(fp) + len(d) - len(d.rstrip(b"0")) >= 0


def takes(node, raw):
    """is the text a value of the node, as the matcher sees it?"""
    m = Matcher(node)
    return m.feed_bytes(raw) == len(raw) and (m.done or m.can_finish())


class Room:
    """What minLength and maxLength leave of a pattern: which positions can still reach its end.
    U[q]: in at most q more characters (63 are as good as any number: no way to the end is longer that goes through no
    position twice).  V[r]: in r of them at least, and maxLength - minLength more at most; V[r + 1] follows from V[r], so
    once one comes again the rest go round from there (loop)."""

    def __init__(self, rx, mn, mx):
        def before(x):
            return sum(1 << p for p in range(rx.npos) if rx.follow[p] & x)

        self.mn, self.mx = mn, mx
        self.U = [rx.last]
        while len(self.U) < 64:
            self.U.append(rx.last | before(self.U[-1]))
        self.V, self.loop = [self.U[min(mx - mn, 63)]], 0
        while len(self.V) <= mn:
            x = before(self.V[-1])
            if x in self.V:
                self.loop = self.V.index(x)
                break
            if len(self.V) == MAX_ROOM:
                raise SchemaError("pattern: too complex for its lengths")
            self.V.append(x)

    def at(self, n):
        """the positions a text of n characters may stand at"""
        if n >= self.mn:
            return self.U[min(self.mx - n, 63)]
        r = self.mn - n
        if r >= len(self.V):
            r = self.loop + (r - self.loop) % (len(self.V) - self.loop)
        return self.V[r]


def rx_accepts(rx, state):
    return rx.nullable if state == 0 else (state & rx.last) != 0


# ============================================================================
# Compiler
# ============================================================================
class Node:
    pass


def mk(kind, **kw):
    n = Node()
    n.kind = kind
    n.cls = 0
    for k, v in kw.items():
        setattr(n, k, v)
    return n


ANNOT = {b"description", b"title", b"$schema", b"$id", b"$comment", b"default", b"examples",
         b"deprecated", b"readOnly", b"writeOnly"}
HANDLED = {b"type", b"properties", b"required", b"additionalProperties", b"items", b"minItems",
           b"maxItems", b"minLength", b"maxLength", b"pattern", b"format", b"enum", b"const",
           b"minimum", b"maximum", b"exclusiveMinimum", b"exclusiveMaximum", b"anyOf", b"oneOf",
           b"allOf", b"$ref", b"$defs", b"definitions", b"uniqueItems"}
STR_LIMITS = (b"minLength", b"maxLength", b"pattern", b"format")
NUM_LIMITS = (b"minimum", b"maximum", b"exclusiveMinimum", b"exclusiveMaximum")
LIMITS = STR_LIMITS + NUM_LIMITS + (b"minItems", b"maxItems", b"uniqueItems", b"required", b"additionalProperties")
TYPES = [b"object", b"array", b"string", b"number", b"integer", b"boolean", b"null"]


def lit_cls(lits):
    c = 0
    for l in lits:
        c |= byte_class(l[0])
    return c


class Compiler:
    def __init__(self, src):
        self.src = src
        self.path = []
        self.defs = {}       # (kind, name) or None -> [dom, node or None]
        self.anynode = None
        self.deferred = []   # anyOf nodes with a branch in recursion
        self.nest = 0        # compile() calls open
        self.npat = 0        # patterns compiled
        self.gemma = False   # names and values as Gemma 4 writes them
        self.nodes = []      # what values lie inside of: objects, arrays and choices, those inside first
        self.loose = False   # a tool without "strict": see compile()
        self.notes = []
        self.again = [MAX_AGAIN]     # (of all the tools of a program together)

    def raw(self, d):
        return self.src[d.start:d.end]

    def err(self, msg):
        p = b"schema"
        for seg in self.path:
            p += b"/" + seg
        raise SchemaError(p.decode("latin1") + ": " + msg)

    def note(self, msg):
        try:
            self.err(msg)
        except SchemaError as e:
            self.notes.append(str(e))

    def any_node(self):
        if self.anynode is None:
            a = mk(K_ANYOF, br=[])
            self.anynode = a
            gstr = mk(K_STR, minlen=0, maxlen=NOLIMIT, rx=None)
            gstr.cls = C_STR
            gobj = mk(K_OBJ, anykeys=True, props=[], req=0, keynode=gstr, valnode=a)
            gobj.cls = C_OBJ
            garr = mk(K_ARR, item=a, mn=0, mx=NOLIMIT)
            garr.cls = C_ARR
            gnum = mk(K_NUM, isint=False, cap=NUM_INT, F=NUM_FRAC, lo=-MAXMAG, hi=MAXMAG)
            gnum.cls = C_NUM
            glit = mk(K_LIT, lits=[b"false", b"null", b"true"])
            glit.cls = lit_cls(glit.lits)
            a.br = [gobj, garr, gstr, gnum, glit]
            a.cls = C_ALL
            a.need = garr.need = 1
        return self.anynode

    def gobj(self):
        return self.any_node().br[0]

    def nonneg(self, d, name):
        r = self.raw(d) if d.t == D_NUM else b""
        if d.t != D_NUM or not r.isdigit() or (len(r) > 1 and r[0] == 0x30) or len(r) > 10 \
                or int(r) > 0xFFFFFFFE:
            self.err('"%s" must be a non-negative integer' % name)
        return int(r)

    def compile(self, d):
        """Loose: an error gives way.  A schema that is refused is compiled again from its "type", "properties",
        "required" and "items" alone, and if that is refused too it is any value of its type, or any value.  Each
        time the message is noted: what is written there still is JSON, but not held to all of the schema.  All that is
        compiled a second time is MAX_AGAIN bytes of text at most: past them it's any value of its type at once."""
        self.nest += 1
        if self.nest > MAX_NEST:
            if self.loose:
                self.nest -= 1
                self.notes.append("schema nested too deeply")
                return self.any_node()
            raise SchemaError("schema nested too deeply")
        if self.loose:
            saved = (list(self.path), self.nest, len(self.notes))
            for bare in (False, True):
                try:
                    r = self.compile1(d, bare)
                    break
                except Fatal:
                    raise
                except SchemaError as e:
                    self.path, self.nest = list(saved[0]), saved[1]
                    del self.notes[saved[2] + bare:]
                    if not bare:
                        self.notes.append(str(e))
                        if d.end - d.start > self.again[0]:
                            r = self.of_type(d)
                            break
                        self.again[0] -= d.end - d.start
            else:
                r = self.of_type(d)
        else:
            r = self.compile1(d)
        self.nest -= 1
        return r

    def of_type(self, d):
        """any value of the schema's "type", if it names one, or any value"""
        a = self.any_node()
        if d.t == D_OBJ:
            for k, v in zip(d.keys, d.kids):
                if self.raw(k) == b'"type"' and v.t == D_STR:
                    t = self.raw(v)[1:-1]
                    if t in TYPES[:4]:
                        return a.br[TYPES.index(t)]
        return a

    def compile1(self, d, bare=False):
        if d.t != D_OBJ:
            self.err("schemas must be objects")
        kw = {}
        for k, v in zip(d.keys, d.kids):
            name = self.raw(k)[1:-1]
            if name in ANNOT:
                continue
            if name not in HANDLED:
                if self.loose:
                    if not bare:
                        self.note('unsupported keyword "%s"' % name.decode("latin1"))
                    continue
                self.err('unsupported keyword "%s"' % name.decode("latin1"))
            kw[name] = v
        if self.loose:
            if b"uniqueItems" in kw and kw[b"uniqueItems"].t != D_FALSE:
                if not bare:
                    self.note('"uniqueItems" is not supported')
                del kw[b"uniqueItems"]
            if b"additionalProperties" in kw and b"properties" in kw and kw[b"properties"].t == D_OBJ and kw[b"properties"].kids:
                del kw[b"additionalProperties"]         # the names in "properties" alone: an object of the schema all the same
            if bare:
                kw = {k: v for k, v in kw.items() if k in (b"type", b"properties", b"required", b"items")}
        others = len([k for k in kw if k not in (b"$defs", b"definitions")])

        if b"$ref" in kw:
            if others > 1:
                self.err('keywords next to "$ref" are not supported')
            return self.ref(kw[b"$ref"])
        if b"allOf" in kw:
            v = kw[b"allOf"]
            if others > 1 or v.t != D_ARR or len(v.kids) != 1:
                self.err('"allOf" is supported with one schema and nothing next to it')
            self.path += [b"allOf", b"0"]
            r = self.compile(v.kids[0])
            del self.path[-2:]
            return r
        for key in (b"anyOf", b"oneOf"):
            if key in kw:
                if others > 1:
                    self.err('keywords next to "%s" are not supported' % key.decode())
                v = kw[key]
                if v.t != D_ARR or not (1 <= len(v.kids) <= MAX_BRANCH):
                    self.err('"%s" must be an array of 1 to %d schemas' % (key.decode(), MAX_BRANCH))
                br = []
                for i, b in enumerate(v.kids):
                    self.path += [key, str(i).encode()]
                    br.append(self.compile(b))
                    del self.path[-2:]
                return self.anyof(br)
        if b"enum" in kw or b"const" in kw:
            if b"enum" in kw and b"const" in kw:
                self.err('use "enum" or "const", not both')
            if b"enum" in kw:
                v = kw[b"enum"]
                if v.t != D_ARR or not (1 <= len(v.kids) <= MAX_ENUM):
                    self.err('"enum" must be an array of 1 to %d values' % MAX_ENUM)
                vals, name = v.kids, "enum"
            else:
                vals, name = [kw[b"const"]], "const"
            # what "type" and the limits beside it don't allow is no value of the schema.  A limit's judge is the matcher; a
            # value that it couldn't write even without limits, such as 1e3, isn't dropped but refused
            types = self.types(kw[b"type"]) if b"type" in kw else TYPES
            lits, judge = [], {}
            for x in vals:
                if x.t in (D_OBJ, D_ARR):
                    self.err('"%s" values must be strings, numbers, booleans or null' % name)
                r = self.raw(x)
                if x.t == D_NUM:
                    ok = b"number" in types or b"integer" in types and is_whole(r)
                else:
                    ok = {D_STR: b"string", D_TRUE: b"boolean", D_FALSE: b"boolean"}.get(x.t, b"null") in types
                for t, limits, dt in ((b"string", STR_LIMITS, D_STR), (b"number", NUM_LIMITS, D_NUM)):
                    if ok and x.t == dt and any(k in kw for k in limits):
                        if t not in judge:
                            judge[t] = self.typed(t, kw)
                        if t == b"number" and r[:1] == b"-" and not r.strip(b"-0."):
                            r = r[1:]           # (-0 is 0)
                        if not takes(self.any_node().br[2 if t == b"string" else 3], r) or t == b"string" and judge[t].rx and b"\\" in r:
                            self.err('a value of "%s" can\'t be checked against the keywords beside it' % name)
                        ok = takes(judge[t], r)
                if ok:
                    lits.append(self.written(self.raw(x)))
            if not lits:
                self.err('no value of "%s" is allowed by the keywords beside it' % name)
            lits.sort()
            n = mk(K_LIT, lits=lits)
            n.cls = lit_cls(lits)
            return n
        if b"type" in kw:
            types = self.types(kw[b"type"])
        elif b"properties" in kw:
            types = [b"object"]
        elif b"items" in kw:
            types = [b"array"]
        elif any(k in kw for k in LIMITS):      # they hold for the values that they concern; any other is free
            types = [t for t in TYPES if t != b"integer"]
        else:
            return self.any_node()
        br = [self.typed(t, kw) for t in types]
        if len(br) == 1:
            return br[0]
        return self.anyof(br)

    def written(self, raw):
        """a value of "enum" as the answer has it"""
        if not self.gemma or raw[:1] != b'"':
            return raw
        t = xml_text(raw, GEMMA_WORDS) if len(raw) <= MAX_XTEXT else None
        if t is None or any(c < 0x20 and c not in (9, 10, 13) for c in t):
            raise SchemaError("schema: a value of \"enum\" or \"const\" doesn't fit this model's calls")
        return bytes([QUOTE]) + t + bytes([QUOTE])

    def types(self, v):
        if v.t == D_STR:
            types = [self.raw(v)[1:-1]]
        elif v.t == D_ARR and 1 <= len(v.kids) <= len(TYPES) and all(k.t == D_STR for k in v.kids):
            types = [self.raw(k)[1:-1] for k in v.kids]
        else:
            self.err('"type" must be a type name or an array of them')
        for t in types:
            if t not in TYPES:
                self.err('unsupported type "%s"' % t.decode("latin1"))
        return types

    def anyof(self, br):
        """the branches must differ in the first byte of the value. A branch
        that is a $ref still being compiled (recursion) has no classes yet: the
        check then waits for the end (reported at the root)."""
        if len(br) == 1:
            return br[0]
        n = mk(K_ANYOF, br=br, need=0)
        self.nodes.append(n)
        seen = 0
        defer = False
        for b in br:
            if b.kind == K_REF and b.target is None:
                defer = True
                continue
            c = node_cls(b)
            if c & seen:
                self.err("anyOf branches must start with different JSON types")
            seen |= c
        n.cls = seen
        if defer:
            if len(self.deferred) >= MAX_DEFER:
                self.err("too many anyOf with a branch in recursion (at most %d)" % MAX_DEFER)
            self.deferred.append(n)
        return n

    def typed(self, t, kw):
        if t == b"object":
            props = kw.get(b"properties")
            ap = kw.get(b"additionalProperties")
            if props is not None and props.t != D_OBJ:
                self.err('"properties" must be an object')
            if ap is not None and ap.t not in (D_TRUE, D_FALSE, D_OBJ):
                self.err('"additionalProperties" must be a boolean or a schema')
            if props is None or not props.kids:
                if ap is not None and ap.t == D_FALSE:
                    if b"required" in kw:
                        self.check_required(kw[b"required"], [])
                    n = mk(K_OBJ, anykeys=False, props=[], req=0, need=1)
                    n.cls = C_OBJ
                    return n
                if b"required" in kw:
                    self.check_required(kw[b"required"], [])
                if ap is not None and ap.t == D_OBJ:        # a map: any names, and this for each value
                    self.path.append(b"additionalProperties")
                    child = self.compile(ap)
                    self.path.pop()
                    n = mk(K_OBJ, anykeys=True, props=[], req=0, keynode=self.any_node().br[2], valnode=child)
                    n.cls = C_OBJ
                    return n
                return self.gobj()
            if ap is not None and ap.t != D_FALSE:
                self.err('"additionalProperties" must be false')
            if len(props.kids) > MAX_PROPS:
                self.err("too many properties (at most %d)" % MAX_PROPS)
            names = [self.raw(k) for k in props.keys]
            points = [name_points(x) for x in names]
            for i, x in enumerate(points):
                if x in points[:i]:             # (readers of JSON take the last of two members with one name, and the text has both)
                    self.err('"properties" has the name %s twice' % names[i].decode("latin1"))
            req = 0
            if b"required" in kw:
                req = self.check_required(kw[b"required"], names)
            plist = []
            for k, v in zip(props.keys, props.kids):
                name = self.raw(k)
                if self.gemma:
                    name = xml_text(name, GEMMA_WORDS) if len(name) <= MAX_XTEXT else None
                    if not name or min(name) < 0x20 or set(name) & set(GEMMA_WORDS.no):
                        raise SchemaError("schema: a name in \"properties\" doesn't fit this model's calls")
                    name += b":"
                self.path += [b"properties", self.raw(k)[1:-1]]
                child = self.compile(v)
                del self.path[-2:]
                plist.append((name, child))
            if self.gemma:                      # (in the order that the template gives them)
                order = sorted(range(len(plist)), key=lambda i: bytes(c + 32 if 0x41 <= c <= 0x5A else c for c in plist[i][0][:-1]))
                plist, req = [plist[i] for i in order], sum(1 << j for j, i in enumerate(order) if req >> i & 1)
            n = mk(K_OBJ, anykeys=False, props=plist, req=req, need=0)
            self.nodes.append(n)
            n.cls = C_OBJ
            return n
        if t == b"array":
            mn = self.nonneg(kw[b"minItems"], "minItems") if b"minItems" in kw else 0
            mx = self.nonneg(kw[b"maxItems"], "maxItems") if b"maxItems" in kw else NOLIMIT
            if mn > mx:
                self.err("minItems is greater than maxItems")
            it = kw.get(b"items")
            if it is None:
                item = self.any_node()
            else:
                if it.t != D_OBJ:
                    self.err('"items" must be a schema')
                self.path.append(b"items")
                item = self.compile(it)
                self.path.pop()
            u = kw.get(b"uniqueItems")
            if u is not None and u.t != D_FALSE:
                self.err('"uniqueItems" is not supported')
            n = mk(K_ARR, item=item, mn=mn, mx=mx, need=0)
            self.nodes.append(n)
            n.cls = C_ARR
            return n
        if t == b"string":
            mn = self.nonneg(kw[b"minLength"], "minLength") if b"minLength" in kw else 0
            mx = self.nonneg(kw[b"maxLength"], "maxLength") if b"maxLength" in kw else NOLIMIT
            if mn > mx:
                self.err("minLength is greater than maxLength")
            rx = None
            if b"pattern" in kw and b"format" in kw:
                self.err('use "pattern" or "format", not both')
            if b"pattern" in kw:
                v = kw[b"pattern"]
                if v.t != D_STR:
                    self.err('"pattern" must be a string')
                self.count_pattern()
                try:
                    rx = compile_pattern(unescape(self.raw(v)))
                except SchemaError as e:
                    self.err(str(e))
            if b"format" in kw:
                v = kw[b"format"]
                if v.t != D_STR:
                    self.err('"format" must be a string')
                f = self.raw(v)[1:-1]
                if f not in FORMATS:
                    self.err('unsupported format "%s"' % f.decode("latin1"))
                self.count_pattern()
                rx = compile_pattern(FORMATS[f])
            n = mk(K_STR, minlen=mn, maxlen=mx, rx=rx, room=None)
            n.cls = C_STR
            if rx is not None and (mn or mx != NOLIMIT):
                try:
                    n.room = Room(rx, mn, mx)
                except SchemaError as e:
                    self.err(str(e))
                if not (rx.nullable and mn == 0) and not (mx and rx.first & n.room.at(1)):
                    self.err("no string of this length matches the pattern")
            return n
        if t in (b"number", b"integer"):
            isint = t == b"integer"
            F = 0 if isint else NUM_FRAC
            cap = INT_DIG if isint else NUM_INT
            lo, hi = -MAXMAG, MAXMAG
            exmin = kw.get(b"exclusiveMinimum")
            exmax = kw.get(b"exclusiveMaximum")
            for key, ex in ((b"exclusiveMinimum", exmin), (b"exclusiveMaximum", exmax)):
                if ex is not None and ex.t not in (D_NUM, D_TRUE, D_FALSE):
                    self.err('"%s" must be a number' % key.decode())
            bmin = exmin is not None and exmin.t == D_TRUE
            bmax = exmax is not None and exmax.t == D_TRUE
            if b"minimum" in kw:
                lo = max(lo, self.bound(kw[b"minimum"], "minimum", F, True, bmin))
            if b"maximum" in kw:
                hi = min(hi, self.bound(kw[b"maximum"], "maximum", F, False, bmax))
            if exmin is not None and exmin.t == D_NUM:
                lo = max(lo, self.bound(exmin, "exclusiveMinimum", F, True, True))
            if exmax is not None and exmax.t == D_NUM:
                hi = min(hi, self.bound(exmax, "exclusiveMaximum", F, False, True))
            if lo > hi:
                self.err("no number satisfies the bounds")
            n = mk(K_NUM, isint=isint, cap=cap, F=F, lo=lo, hi=hi)
            n.cls = C_NUM
            return n
        if t == b"boolean":
            n = mk(K_LIT, lits=[b"false", b"true"])
        else:
            n = mk(K_LIT, lits=[self.written(b"null")])
        n.cls = lit_cls(n.lits)
        return n

    def count_pattern(self):
        self.npat += 1
        if self.npat > MAX_PATTERNS:
            self.err("too many patterns (at most %d)" % MAX_PATTERNS)

    def check_required(self, v, names):
        if v.t != D_ARR or any(k.t != D_STR for k in v.kids):
            self.err('"required" must be an array of strings')
        mask, names = 0, [name_points(n) for n in names]
        for k in v.kids:
            r = self.raw(k)
            if name_points(r) not in names:
                m = 'required property %s is not in "properties"' % r.decode("latin1")
                if self.loose:
                    self.note(m)
                    continue
                self.err(m)
            mask |= 1 << names.index(name_points(r))
        return mask

    def bound(self, d, name, F, low, excl):
        """the bound as an integer count of 10^-F, rounded inward (exact for
        the numbers the matcher writes)"""
        if d.t != D_NUM:
            self.err('"%s" must be a number' % name)
        r = self.raw(d)
        neg = r[0] == 0x2D
        if neg:
            r = r[1:]
        mant, exp = r, 0
        for ch in (b"e", b"E"):
            if ch in mant:
                mant, e = mant.split(ch)
                if len(e.lstrip(b"+-")) > 3:
                    self.err('"%s" is out of range' % name)
                exp = int(e)
        if b"." in mant:
            ip, fp = mant.split(b".")
        else:
            ip, fp = mant, b""
        digits = (ip + fp).lstrip(b"0")
        if len(digits) > 18:
            self.err('"%s" has too many digits' % name)
        D = int(digits) if digits else 0
        t = exp - len(fp) + F
        BEY = MAXMAG + 1
        if D == 0:
            q, rem = 0, 0
        elif t >= 0:
            if t > 18 or D > MAXMAG // (10 ** t):
                q, rem = BEY, 0
            else:
                q, rem = D * 10 ** t, 0
        elif -t > 18:
            q, rem = 0, D
        else:
            q, rem = divmod(D, 10 ** (-t))
        up = 1 if rem else 0
        if low:
            if not excl:      # ceil(x)
                v = -q if neg else q + up
            else:             # floor(x) + 1
                v = (-(q + up) + 1) if neg else q + 1
        else:
            if not excl:      # floor(x)
                v = -(q + up) if neg else q
            else:             # ceil(x) - 1
                v = (-q - 1) if neg else q + up - 1
        return max(-BEY, min(BEY, v))

    def ref(self, d):
        if d.t != D_STR:
            self.err('"$ref" must be a string')
        r = self.raw(d)[1:-1]
        points = name_points(self.raw(d))
        at = pointer(points[1:]) if points[:1] == [0x23] else None
        name = None
        if at and len(at) == 2 and at[1] and bytes(c if c < 0x80 else 0 for c in at[0]) in (b"$defs", b"definitions"):
            name = (bytes(at[0]), tuple(at[1]))
        elif at != []:
            self.err('"$ref" must be "#", "#/$defs/NAME" or "#/definitions/NAME"')
        if name not in self.defs:
            self.err('unknown "$ref": %s' % r.decode("latin1"))
        ent = self.defs[name]
        if ent[1] is None:
            node = mk(K_REF, target=None)
            ent[1] = node
            saved = self.path
            self.path = [] if name is None else [name[0], ent[2]]
            node.target = self.compile(ent[0])
            self.path = saved
        return ent[1]


def node_cls(n, depth=0):
    if n.kind == K_REF:
        if n.target is None or depth > 64:
            return C_ALL
        return node_cls(n.target, depth + 1)
    return n.cls


def resolve(n):
    k = 0
    while n.kind == K_REF:
        n = n.target
        k += 1
        if n is None or k > 64:
            raise SchemaError('schema: "$ref" cycle')
    return n


# ---- levels ----
# The JSON written nests at most MAX_DEPTH levels.  A node's need is how many of them its shallowest value takes, 0 if
# none ends within MAX_DEPTH: what a schema requires may lead back to itself.  A value starts only where its need fits,
# and so does whatever leads to one, a name or a comma: an answer never comes to a place where nothing may follow.
def need(n):
    n = resolve(n)
    if n.kind == K_XANY and n.str is None:
        return need(n.obj)
    if n.kind in (K_ANYOF, K_ARR) or n.kind in (K_OBJ, K_XOBJ) and not n.anykeys:
        return n.need
    return 1


def need_now(n):
    """a node's need by those of the values inside it, as far as they are known"""
    if n.kind == K_ANYOF:
        return min([k for k in map(need, n.br) if k], default=0)
    if n.kind == K_ARR:
        inner = [need(n.item)] if n.mn else []
    else:
        inner = [need(child) for i, (_, child) in enumerate(n.props) if n.req >> i & 1]
    if 0 in inner:
        return 0
    k = 1 + max(inner, default=0)
    return k if k <= MAX_DEPTH else 0


def set_needs(nodes):
    again = True
    while again:
        again = False
        for n in nodes:
            k = need_now(n)
            if k != n.need:
                n.need, again = k, True


def fits(n, used):
    """has a value of the node room above the levels used?"""
    return 0 < need(n) <= MAX_DEPTH - used


def compile_schema(kind, src):
    """kind 1: any JSON object; kind 2: JSON Schema text -> root node"""
    if kind == 1:
        return Compiler(b"").gobj()
    if len(src) > MAX_SCHEMA:
        raise SchemaError("schema too large (at most %d bytes)" % MAX_SCHEMA)
    return compile_doc(Compiler(src), src)


def compile_doc(c, src, used=0):
    d = parse_json(src)
    c.defs[None] = [d, None]
    if d.t == D_OBJ:
        for k, v in zip(d.keys, d.kids):
            kn = c.raw(k)[1:-1]
            if kn in (b"$defs", b"definitions"):
                if kn in [c.raw(x)[1:-1] for x in d.keys[:d.keys.index(k)]]:
                    c.err('"%s" comes twice' % kn.decode())
                if v.t != D_OBJ:
                    c.err('"%s" must be an object' % kn.decode())
                for dk, dv in zip(v.keys, v.kids):
                    key = (kn, tuple(name_points(c.raw(dk))))
                    if key in c.defs:           # (readers of JSON take the last of two, and which one a "$ref" means must not depend on the reader)
                        c.err("%s comes twice" % c.raw(dk).decode("latin1"))
                    if len(c.defs) >= MAX_DEFS:
                        c.err("too many definitions (at most %d)" % (MAX_DEFS - 1))
                    c.defs[key] = [dv, None, c.raw(dk)[1:-1]]
    root = c.compile(d)
    for name, ent in c.defs.items():
        if ent[1] is not None:
            resolve(ent[1])
    for n in c.deferred:
        seen = 0
        for b in n.br:
            k = node_cls(b)
            if k & seen:
                raise SchemaError("schema: anyOf branches must start with different JSON types")
            seen |= k
        n.cls = seen
    set_needs(c.nodes)
    if not fits(root, used):
        raise SchemaError("schema: no value of it ends within %d levels" % MAX_DEPTH)
    return root


# ============================================================================
# Tools: a program of states around the tools' schemas (docs/STRUCTURED.md, "Tools").  The front end writes it (one form
# a model family), the engine checks it.  In a state the model writes free text, or one of a few fixed texts, or a
# control token that leads on.  A fixed text with a tool's name in it chooses the tool, and there or further on its
# arguments start: a value of that tool's schema, after which the program goes on in the next state.
# A state of free text may have fixed texts too.  What it begins with is one of them, or it is free text from the first byte on
# that none of them has: so a model without a token for it can begin a call.  With S_LINES that holds for every line of the text,
# where a line begins after a token whose last byte is a newline.
#
#   u32 version = 1, states, texts, tokens, values, string bytes, first state, 0
#   states   {u32 flags, first text, texts, first token, tokens}
#   texts    {u32 offset, length, next state, T_START | value + 1 or 0}   sorted by bytes in a state, none the start of another
#   tokens   {u32 offset, length, next state, T_START or 0}               a token of the vocabulary, by its text
#   values   {u32 offset, length, flags}                           a schema; flags 1: strict, 2: V_XML, 4: V_ATEM or 16: V_DSML beside it, 8: V_GEMMA
#   the strings
# ============================================================================
S_FREE, S_END1, S_END2 = 1, 2, 4        # free text; the first / second end-of-text id may come
S_LINES = 8                             # free text: every line may begin with one of the state's texts, not only the first
T_START = 1 << 31                       # the chosen tool's arguments start here
S_OUT = 8                               # shift: what the state's text is, 0 structure, 1 content, 2 reasoning
MAX_STATES, MAX_TEXTS, MAX_NAMED, MAX_VALUES, MAX_TEXTLEN = 384, 1024, 256, 128, 1024
MAX_NOTES = 1000
E_OUT, E_CALL, E_ARGS, E_END = 1, 2, 3, 4


class Program:
    def __init__(self, first, controls, values, notes, quote=None, tag=None):
        self.first, self.controls, self.values, self.notes, self.quote, self.tag = first, controls, values, notes, quote, tag


# ---- arguments as XML ----
# Qwen3.5 and those after it write a call's arguments one by one, <parameter=NAME>\nVALUE\n</parameter>\n, and
# </function> after the last.  A VALUE is JSON, but a text stands there as it is, without quotes or escapes, and ends
# where END_PAR first comes.  What the engine tells of the arguments (E_ARGS) is the JSON object that they are.
#   A choice between a text and something else: { and [ begin an object and an array if the schema has one there, null alone is null
#   if it may be, and everything else is a text.
#   Muse Glimmer writes them the same way in other words, <atem:parameter name="NAME">VALUE</atem:parameter>\n and </atem:invoke>:
# a VALUE has no newlines of the form's around it.  One program's tools are all written the same way.
#   DeepSeek V4.1 writes <|DSML| parameter name="NAME" string="true">TEXT</|DSML| parameter>\n (with a wide |), and string="false" before
# anything that isn't a text, which is JSON: so a text and something else are never mistaken for each other.  After the last one comes
# </|DSML| invoke>, and an empty line stands there if there is none.  |DSML| is a token of the vocabulary: between calls a control token
# like others, and among the arguments QUOTE to the matcher, so that no text has it.
V_XML, V_ATEM, V_DSML = 2, 4, 16
DSML_TOKEN = "\uff5cDSML\uff5c".encode()
# ---- arguments as Gemma 4 writes them ----
# {NAME:VALUE,NAME:VALUE}, and objects inside alike: names stand without quotes and in order, whatever their capitals; a text
# stands as it is between two tokens <|"|>, and there is no white space around anything.  The program's text
# before the arguments ends with their {.
V_GEMMA = 8
QUOTE_TOKEN = b'<|"|>'


class Words:
    """the form's: before a name, after it (two bytes), after a value, after the last; no: what a name can't have; typed: each says
    whether it is a text"""
    def __init__(self, open_par, named, end_par, close_fn, no, typed=False):
        self.open_par, self.named, self.end_par, self.close_fn, self.no, self.typed = open_par, named, end_par, close_fn, no, typed


XML_WORDS = Words(b"<parameter=", b">\n", b"\n</parameter>", b"</function>", b">")
GEMMA_WORDS = Words(b"", b"", bytes([QUOTE]), b"", b":,{}[]")
ATEM_WORDS = Words(b'<atem:parameter name="', b'">', b"</atem:parameter>", b"</atem:invoke>", b"\"&'<>")
DSML_WORDS = Words(b'<\xff parameter name="', b'" ', b"</\xff parameter>", b"</\xff invoke>", b'"', True)
MAX_XTEXT = 1024            # bytes of a name or a value of "enum", as the schema has it


def xml_text(raw, w):
    """a string of the schema as the text that stands for it, or None: it can't"""
    try:
        t = json_text(raw)
    except UnicodeError:
        return None
    return t if w.end_par not in t else None


def json_text(raw):
    """a JSON string token -> its text in UTF-8 (UnicodeError: half a pair of \\u escapes)"""
    out, i = bytearray(), 1
    while i < len(raw) - 1:
        c = raw[i]
        i += 1
        if c != 0x5C:
            out.append(c)
            continue
        e = raw[i]
        i += 1
        if e != 0x75:
            out.append({0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}.get(e, e))
            continue
        v = int(raw[i:i + 4], 16)
        i += 4
        if 0xD800 <= v < 0xDC00 and raw[i:i + 2] == b"\\u" and 0xDC00 <= int(raw[i + 2:i + 6], 16) < 0xE000:
            v = 0x10000 + ((v - 0xD800) << 10) + int(raw[i + 2:i + 6], 16) - 0xDC00
            i += 6
        out += chr(v).encode("utf-8")
    return bytes(out)


def xml_object(o, w):
    if o.anykeys:
        return mk(K_XOBJ, anykeys=True, props=[], req=0, valnode=xml_value(o.valnode, w), w=w)
    props = []
    for name, child in o.props:
        t = xml_text(name, w) if len(name) <= MAX_XTEXT else None
        if not t or min(t) < 0x20 or set(t) & set(w.no):
            raise SchemaError("schema: a name in \"properties\" doesn't fit this model's calls")
        props.append((t, name, xml_value(child, w)))
    return mk(K_XOBJ, anykeys=False, props=props, req=o.req, need=o.need, w=w)       # (its values need no more than as JSON)


def xml_value(n, w):
    def leaf(n, c):
        """the branch that takes values of this class, or None"""
        n = resolve(n)
        while n.kind == K_ANYOF:
            br = [b for b in n.br if node_cls(b) & c]
            if not br:
                return None
            n = resolve(br[0])
        return n if n.cls & c else None

    n = resolve(n)
    s = leaf(n, C_STR)
    if w.typed:                         # str: its text, obj: its JSON
        if s is None:
            return mk(K_XANY, obj=n, arr=None, str=None)
        other = any(x and fits(x, 2) for x in (leaf(n, c) for c in (C_OBJ, C_ARR, C_NUM, C_TRUE, C_FALSE, C_NULL)))
    elif s is None:
        return n
    null = not w.typed and leaf(n, C_NULL) is not None
    if s.kind == K_STR:
        # a text with a pattern never has the byte that END_PAR begins with: one whose pattern can only go on with it has no way out
        if s.rx is not None and any(c == 1 << w.end_par[0] and not s.rx.nonascii >> i & 1 for i, c in enumerate(s.rx.cls)):
            raise SchemaError("schema: a \"pattern\" doesn't fit this model's calls")
        x = mk(K_XSTR, minlen=s.minlen, maxlen=s.maxlen, rx=s.rx, room=getattr(s, "room", None), null=null, w=w)
    else:
        lits = []
        for l in [l for l in s.lits if not w.typed or l[:1] == b'"'] + ([b"null"] if null and b"null" not in s.lits else []):
            t = xml_text(l, w) if l[:1] == b'"' else l
            if t is None or len(l) > MAX_XTEXT:
                raise SchemaError("schema: a value of \"enum\" or \"const\" doesn't fit this model's calls")
            if t + w.end_par not in [x[0] for x in lits]:
                lits.append((t + w.end_par, l))
        x = mk(K_XLIT, lits=sorted(lits, key=lambda x: x[0]))
    if w.typed:
        return mk(K_XANY, obj=n if other else None, arr=None, str=x)
    # what starts on the third level and has no room to end there isn't offered: { and [ begin a text then
    o, a = (x if x and fits(x, 2) else None for x in (leaf(n, C_OBJ), leaf(n, C_ARR)))
    return mk(K_XANY, obj=o, arr=a, str=x) if o or a else x


def compile_tools(src, toks):
    """the program's text -> Program (its notes: what a schema that isn't strict had to give up)"""
    import struct
    bad = SchemaError("tools: not a program")
    if len(src) < 32:
        raise bad
    ver, ns, nl, nt, nv, nstr, first, zero = struct.unpack_from("<8I", src)
    if ver != 1 or zero or not 1 <= ns <= MAX_STATES or nl > MAX_TEXTS or nt > MAX_NAMED or nv > MAX_VALUES or first >= ns:
        raise bad
    at = [32, 32 + 20 * ns]
    at += [at[1] + 16 * nl]
    at += [at[2] + 16 * nt]
    at += [at[3] + 12 * nv]
    if at[4] + nstr != len(src):
        raise bad

    def string(off, n):
        if off > nstr or n > nstr - off:
            raise bad
        return src[at[4] + off:at[4] + off + n]

    states = [mk(K_STATE, lits=[], toks={}, flags=0) for _ in range(ns)]
    texts = []
    for i in range(nl):
        off, n, nxt, val = struct.unpack_from("<4I", src, at[1] + 16 * i)
        if not 1 <= n <= MAX_TEXTLEN or nxt >= ns or val & ~T_START > nv:
            raise bad
        texts.append((string(off, n), nxt, val))
    named = []
    for i in range(nt):
        off, n, nxt, go = struct.unpack_from("<4I", src, at[2] + 16 * i)
        if not 1 <= n <= MAX_TOKLEN or nxt >= ns or go & ~T_START:
            raise bad
        named.append((string(off, n), nxt, go))
    for i, st in enumerate(states):
        fl, l0, ln, t0, tn = struct.unpack_from("<5I", src, 32 + 20 * i)
        if fl & ~0x30F or fl >> S_OUT > 2 or l0 > nl or ln > nl - l0 or t0 > nt or tn > nt - t0:
            raise bad
        for a, b in zip(texts[l0:l0 + ln], texts[l0 + 1:l0 + ln]):
            if a[0] >= b[0] or b[0].startswith(a[0]):
                raise bad
        st.flags, st.lits, st.toks = fl, texts[l0:l0 + ln], named[t0:t0 + tn]
    ids = []
    for name, _, _ in named:
        if name not in toks:
            raise SchemaError("tools: no token %s" % name.split(b"\0")[0].decode("latin1"))      # (the engine's messages end at a zero)
        ids.append(toks.index(name))
    values, notes, quote, tag, again = [], [], None, None, [MAX_AGAIN]
    for i in range(nv):
        off, n, fl = struct.unpack_from("<3I", src, at[3] + 12 * i)
        if fl & ~1 not in (0, V_XML, V_XML | V_ATEM, V_XML | V_DSML, V_GEMMA):
            raise bad
        if i and (fl ^ first_fl) & ~1:
            raise bad
        if fl & V_GEMMA:
            if QUOTE_TOKEN not in toks:
                raise SchemaError("tools: no token %s" % QUOTE_TOKEN.decode())
            quote = toks.index(QUOTE_TOKEN)
        if fl & V_DSML:
            tag = toks.index(DSML_TOKEN) if DSML_TOKEN in toks else None
            if tag not in ids:                   # (the program's states have it)
                raise bad
        first_fl, w = fl, ATEM_WORDS if fl & V_ATEM else DSML_WORDS if fl & V_DSML else XML_WORDS
        text = string(off, n)
        c = Compiler(text)
        c.loose, c.gemma, c.again = not fl & 1, fl & V_GEMMA != 0, again
        try:
            if n > MAX_SCHEMA:
                raise SchemaError("schema too large (at most %d bytes)" % MAX_SCHEMA)
            root = resolve(compile_doc(c, text, 1))      # (the program's state is the first level)
            if root.kind != K_OBJ:
                raise SchemaError("schema: the arguments must be an object")
            if fl & V_XML:
                root = xml_object(root, w)
        except Fatal:
            raise
        except SchemaError as e:
            if fl & 1:
                raise SchemaError("tool %d: %s" % (i, e))
            c.notes = [str(e)]
            root = xml_object(c.gobj(), w) if fl & V_XML else c.gobj()
        values.append(root)
        notes += ["tool %d: %s" % (i, x) for x in c.notes]
    for st in states:
        st.lits = [(t, states[nxt], val & ~T_START, val & T_START) for t, nxt, val in st.lits]
        st.toks = {ids[named.index(x)]: (states[x[1]], x[2]) for x in reversed(st.toks)}
    return Program(states[first], set(ids), values, "\n".join(notes).encode("latin1")[:MAX_NOTES], quote, tag)


def pack_program(states, values, more=()):
    """states: (flags, [(text, next, tool or None, start)], [(token, next, start)]); values: (schema, strict); more: control
    tokens that no state takes.  -> the program's text"""
    import struct
    strings, where = bytearray(), {}

    def put(x):
        if x not in where:
            where[x] = len(strings)
            strings.extend(x)
        return where[x]

    st, tx, tk, vl, nt, nk = b"", b"", b"", b"", 0, 0
    for flags, texts, toks in states:
        st += struct.pack("<5I", flags, nt, len(texts), nk, len(toks))
        for text, nxt, tool, start in sorted(texts, key=lambda x: x[0]):
            tx += struct.pack("<4I", put(text), len(text), nxt, (0 if tool is None else tool + 1) | (T_START if start else 0))
            nt += 1
        for name, nxt, start in toks:
            tk += struct.pack("<4I", put(name), len(name), nxt, T_START if start else 0)
            nk += 1
    for name in more:
        tk += struct.pack("<4I", put(name), len(name), 0, 0)
        nk += 1
    for schema, strict in values:
        vl += struct.pack("<3I", put(schema), len(schema), strict)
    return struct.pack("<8I", 1, len(states), nt, nk, len(values), len(strings), 0, 0) + st + tx + tk + vl + bytes(strings)


# What an answer may be.  tools: (name, schema, strict); choice: "auto", "none", "required" or a tool's number
O_TEXT, O_WHY = 1 << S_OUT, 2 << S_OUT
ENDS = S_END1 | S_END2


def form_json(tools, choice, parallel, think):
    """form_qwen3 for a model without thoughts (Qwen2.5, Qwen3-Next, Granite 4.0 and 4.1): neither <think> nor its states"""
    call, end = b"<tool_call>", b"</tool_call>"
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    go = (0, [], [(call, 1, 0)])
    states = [go if forced else (S_FREE | ENDS | O_TEXT, [], [(call, 1, 0)] if choice != "none" else []),
              (0, [(b'\n{"name": "' + tools[i][0] + b'", "arguments": ', 2, i, 1) for i in some], []),
              (0, [(b"}\n", 3, None, 0)], []),
              (0, [], [(end, 4, 0)]),
              (ENDS, [(b"\n", 5, None, 0)] if parallel and type(choice) is str else [], []),
              go]
    return pack_program(states, [(x[1], x[2]) for x in tools], [end, call])


def form_list(tools, choice, parallel, think, call=b"<|tool_call|>", tags=(b"<tool_call>",), lead=b"", tail=b"", end=None, why=False):
    """A model that writes its calls as one list, [{"name": NAME, "arguments": {...}}, ...], which ends the answer: after the token
    call, or after one of the texts tags if an answer begins with it.  lead, tail: what stands before and after the list; end: a token
    after it; why: the model may think first, between <think> and </think>, and with think the prompt has left the thoughts open.
    Granite 3.0 and 3.1 as it stands; Mistral, Phi-4-mini, and TIE's own form (server/toolcalls.go)"""
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    head = lambda i: b'{"name": "' + tools[i][0] + b'", "arguments": '
    texts, toks = [(t, 1, None, 0) for t in tags] if choice != "none" else [], [(call, 1, 0)] if call and choice != "none" else []
    start = 0 if forced else S_FREE | ENDS | O_TEXT | (S_LINES if texts else 0)
    states = [(start, texts, toks),
              (0, [(lead + b"[" + head(i), 2, i, 1) for i in some], []),
              (0, [(b"}]" + tail, 3, None, 0)] + ([(b"}, " + head(i), 2, i, 1) for i in some] if parallel and type(choice) is str else []), []),
              (0, [], [(end, 4, 0)]) if end else (ENDS, [], [])] + ([(ENDS, [], [])] if end else [])
    more = [x for x in (call, end) if x]
    if why:
        n, t0, t1 = len(states), b"<think>", b"</think>"
        thoughts = (S_FREE | O_WHY | (0 if forced else ENDS), [], [(t1, n, 0)])
        states += [states[0], thoughts]
        states[0] = thoughts if think else (start, texts, toks + [(t0, n + 1, 0)])
        more += [t0, t1]
    return pack_program(states, [(x[1], x[2]) for x in tools], more)


form_mistral = functools.partial(form_list, call=b"[TOOL_CALLS]", tags=(), lead=b" ")
form_phi = functools.partial(form_list, tags=(), end=b"<|/tool_call|>")
form_own = functools.partial(form_list, call=None, tail=b"</tool_call>")
form_r1 = functools.partial(form_list, call=None, tags=(b"<tool_call>", b"\n<tool_call>", b"\n\n<tool_call>"), tail=b"</tool_call>", why=True)


def form_llama(tools, choice, parallel, think, tag=b"<|python_tag|>"):
    """Llama 3.1 to 3.3: an answer that begins with {"name": "NAME", and goes on with "parameters": {...}} is a call, the only one.
    Before it the token tag may stand"""
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    heads = [(b'{"name": "' + tools[i][0] + b'"', 1, i, 0) for i in some]
    states = [(0 if forced else S_FREE | ENDS | O_TEXT | (S_LINES if heads else 0), heads, [(tag, 4, 0)] if choice != "none" else []),
              (0, [(b', "parameters": ', 2, None, 1)], []),
              (0, [(b"}", 3, None, 0)], []),
              (ENDS, [], []),
              (0, heads, [])]
    return pack_program(states, [(x[1], x[2]) for x in tools], [tag])


def form_qwen3(tools, choice, parallel, think):
    """<tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>, one or more, after text and thoughts"""
    call, end, t0, t1 = b"<tool_call>", b"</tool_call>", b"<think>", b"</think>"
    more, some = [end, t0, t1, call], [i for i in range(len(tools)) if choice in ("auto", "required", i)]
    forced = choice not in ("auto", "none")
    # 0 the answer's text, 1 a call's head, 2 its tail, 3 its end, 4 after a call, 5 before the next, 6 thoughts, 7 after them
    states = [(S_FREE | ENDS | O_TEXT, [], [(t0, 6, 0), (t1, 0, 0)] + ([(call, 1, 0)] if choice != "none" else [])),
              (0, [(b'\n{"name": "' + tools[i][0] + b'", "arguments": ', 2, i, 1) for i in some], []),
              (0, [(b"}\n", 3, None, 0)], []),
              (0, [], [(end, 4, 0)]),
              (ENDS, [(b"\n", 5, None, 0)] if parallel and type(choice) is str else [], []),
              (0, [], [(call, 1, 0)]),
              (S_FREE | O_WHY | (0 if forced else ENDS), [], [(t1, 7 if forced else 0, 0)]),
              (0, [(b"\n\n", 5, None, 0)], [])]
    if forced:
        states[0] = (0, [], [(t0, 6, 0)] if think else [(call, 1, 0)])
    return pack_program(states, [(x[1], x[2]) for x in tools], more)


def form_inkling(tools, choice, parallel, think):
    """Inkling 2: messages, each <|message_model|>HEAD TEXT<|end_message|>.  HEAD is <|content_thinking|>, <|content_text|>, or for a call
    NAME<|content_invoke_tool_json|>, with {"name":NAME,"args":{...}} as the text.  After a call only more of them"""
    model, text, why, end, invoke = b"<|message_model|>", b"<|content_text|>", b"<|content_thinking|>", b"<|end_message|>", b"<|content_invoke_tool_json|>"
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    # 0 a message begins, 1 its head, 2 thoughts, 3 a text, 4 a message has ended, 5 a call's end, 6 the next call's name, 7 after a
    # call, 8 a call's tail; the calls' texts and the names follow
    states = [(0, [], [(model, 1, 0)]), None, (S_FREE | O_WHY, [], [(end, 4, 0)]), (S_FREE | O_TEXT, [], [(end, 4, 0)]),
              (0 if forced else ENDS, [], [(model, 1, 0)]), (0, [], [(end, 7, 0)]), None,
              (ENDS, [], [(model, 6, 0)] if parallel and type(choice) is str else []), (0, [(b"}", 5, None, 0)], [])]
    calls = {}
    for i in some:
        calls[tools[i][0]] = len(states)
        states.append((0, [(b'{"name":"' + tools[i][0] + b'","args":', 8, i, 1)], []))

    def names(at):
        texts = []
        for x in sorted(x for x in calls if x != at and x.startswith(at)):
            if not texts or not x.startswith(texts[-1]):
                texts.append(x)
        out = []
        for x in texts:
            s = (0, names(x), [(invoke, calls[x], 0)])
            if s not in states:
                states.append(s)
            out.append((x[len(at):], states.index(s), None, 0))
        return out
    first = names(b"")
    states[1], states[6] = (0, first, [(why, 2, 0)] + ([] if forced else [(text, 3, 0)])), (0, first, [])
    return pack_program(states, [(x[1], x[2]) for x in tools])


def form_xml(tools, choice, parallel, think, family):
    """<tool_call>\\n<function=NAME>\\n ARGUMENTS </function>\\n</tool_call>.  Thinking on: the prompt has left the thoughts open.
    family: "qwen35" (3.5, 3.6, 3.8), "qwen4", "nemotron" (Nemotron 3.5 Lightning: a newline before the first call, also where the
    prompt has closed the thoughts, and one after every call), "coder" (Qwen3-Coder: 3.5's without thoughts, and an answer that begins
    with <function=NAME> is a call too)"""
    call, end, t0, t1 = b"<tool_call>", b"</tool_call>", b"<think>", b"</think>"
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    more = parallel and type(choice) is str
    # 0 the start, 1 a call's head, 2 its tail, 3 its end, 4 after a call, 5 before the next, 6 the answer's text, 7 thoughts, 8 after
    # them in an answer that must call
    bare = [(b"<function=" + tools[i][0] + b">\n", 2, i, 1) for i in some] if family == "coder" else []
    text = (S_FREE | ENDS | O_TEXT | (S_LINES if bare else 0), bare, [(t0, 7, 0), (t1, 6, 0)] + ([(call, 1, 0)] if choice != "none" else []))
    why = (S_FREE | O_WHY | (0 if forced else ENDS), [], [(t1, 8 if forced else 6, 0)])
    go = (0, [], [(call, 1, 0)])
    gap = {"qwen35": b"\n\n", "coder": b"\n\n", "qwen4": None, "nemotron": b"\n"}[family]
    before = (0, [(gap, 9, None, 0)] if gap else [], [] if gap else [(call, 1, 0)])
    states = [why if think else text if not forced else before if family == "nemotron" else go,
              (0, [(b"\n<function=" + tools[i][0] + b">\n", 2, i, 1) for i in some], []),
              (0, [(b"\n", 3, None, 0)], []),
              (0, [], [(end, 4, 0)]),
              (ENDS, [(b"\n", 5, None, 0)] if family == "nemotron" or more and family in ("qwen35", "coder") else [], [(call, 1, 0)] if more and family == "qwen4" else []),
              (ENDS if family == "nemotron" else 0, [], [(call, 1, 0)] if family != "nemotron" or more else []),
              text, why,
              before,
              go]
    return pack_program(states, [(x[1], x[2] | V_XML) for x in tools], [end, t0, t1, call])


def form_dsml(tools, choice, parallel, think):
    """DeepSeek V4.1: \\n\\n<|DSML| calls>\\n and for each call <|DSML| invoke name="NAME">\\n ARGUMENTS, </|DSML| invoke>\\n; then
    </|DSML| calls> ends the answer.  Thinking on: the prompt has left the thoughts open; otherwise it has closed them.  The "<" in
    front of the first |DSML| is free text yet"""
    tag, t0, t1 = DSML_TOKEN, b"<think>", b"</think>"
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    # 0 the start, 1 the calls' head, 2, 3 a call's, 4 after a call, 5 another or the end, 6 to 8 the end, 9 the answer's text, 10 thoughts,
    # 11 after them in an answer that must call, 12 before the calls' head
    text = (S_FREE | ENDS | O_TEXT, [], [(t0, 10, 0), (t1, 9, 0)] + ([(tag, 1, 0)] if choice != "none" else []))
    why = (S_FREE | O_WHY | (0 if forced else ENDS), [], [(t1, 11 if forced else 9, 0)])
    before = (0, [(b"\n\n<", 12, None, 0)], [])
    states = [why if think else before if forced else text,
              (0, [(b" calls>\n<", 2, None, 0)], []),
              (0, [], [(tag, 3, 0)]),
              (0, [(b' invoke name="' + tools[i][0] + b'">\n', 4, i, 1) for i in some], []),
              (0, [(b"\n<", 5, None, 0)], []),
              (0, [(b"/", 6, None, 0)], [(tag, 3, 0)] if parallel and type(choice) is str else []),
              (0, [], [(tag, 7, 0)]),
              (0, [(b" calls>", 8, None, 0)], []),
              (ENDS, [], []),
              text, why, before,
              (0, [], [(tag, 1, 0)])]
    return pack_program(states, [(x[1], x[2] | V_XML | V_DSML) for x in tools], [t0, t1, tag])


def form_harmony(tools, choice, parallel, think):
    """gpt-oss: messages, each <|channel|>HEADER<|message|>TEXT.  A call is one to functions.NAME in the commentary channel, and ends the answer"""
    ch, msg, end, start, con = b"<|channel|>", b"<|message|>", b"<|end|>", b"<|start|>", b"<|constrain|>"
    some = [i for i in range(len(tools)) if choice in ("auto", "required", i)]
    free = choice in ("auto", "none")
    # 0 a message begins, 1 its channel, 2 analysis, 3 commentary, 4 final, 5 to a function, 6 its type, 7 before the
    # arguments, 8 after them, 9 thoughts, 10 a message has ended, 11 the next one's role, 12 the answer, 13 a word before a call
    states = [(0, [], [(ch, 1, 0)]),
              (0, [(b"analysis", 2, None, 0)] + ([(b"commentary", 3, None, 0)] if choice != "none" else []) + ([(b"final", 4, None, 0)] if free else []), []),
              (0, [], [(msg, 9, 0)]),
              (0, [(b" to=functions." + tools[i][0] + b" ", 5, i, 0) for i in some], [(msg, 13, 0)] if free else []),
              (0, [], [(msg, 12, 0)]),
              (0, [(b"json", 7, None, 0)], [(con, 6, 0)]),
              (0, [(b"json", 7, None, 0)], []),
              (0, [], [(msg, 8, 1)]),
              (S_END2, [], []),
              (S_FREE | O_WHY, [], [(end, 10, 0)]),
              (0, [], [(start, 11, 0)]),
              (0, [(b"assistant", 0, None, 0)], []),
              (S_FREE | S_END1 | O_TEXT, [], []),
              (S_FREE | O_TEXT, [], [(end, 10, 0)])]
    return pack_program(states, [(x[1], x[2]) for x in tools])


def form_gemma(tools, choice, parallel, think, within=False):
    """Gemma 4: <|tool_call>call:NAME{ARGUMENTS}<tool_call|>, one directly after the other, after text and thoughts.  After the last
    one the model writes <|tool_response>, where its result would stand; that ends the answer too.  within: the prompt has opened the
    thoughts, as it does behind results with thinking on"""
    call, end, wait, t0, t1 = b"<|tool_call>", b"<tool_call|>", b"<|tool_response>", b"<|channel>", b"<channel|>"
    some, forced = [i for i in range(len(tools)) if choice in ("auto", "required", i)], choice not in ("auto", "none")
    # 0 the answer's text, 1 a call's head, 2 its end, 3 after a call, 4 the model waits for results, 5 thoughts' head, 6 thoughts,
    # 7 after them, in an answer that must call; within: 0 those thoughts, 8 the text
    text = (0, [], [(call, 1, 0), (t0, 5, 0)]) if forced else (S_FREE | ENDS | O_TEXT, [], [(t0, 5, 0)] + ([(call, 1, 0)] if choice != "none" else []))
    why = (S_FREE | O_WHY | (0 if forced else ENDS), [], [(t1, 7 if forced else 8 if within else 0, 0)])
    states = [why if within else text,
              (0, [(b"call:" + tools[i][0] + b"{", 2, i, 1) for i in some], []),
              (0, [], [(end, 3, 0)]),
              (ENDS, [], [(wait, 4, 0)] + ([(call, 1, 0)] if parallel and type(choice) is str else [])),
              (ENDS, [], []),
              (0, [(b"thought\n", 6, None, 0)], []),
              why,
              (0, [], [(call, 1, 0)])] + [text] * within
    return pack_program(states, [(x[1], x[2] | V_GEMMA) for x in tools],
                        [end, wait, b"<tool_response|>", t0, t1, call, b"<|turn>", b"<|tool>", b"<tool|>"])


def form_muse(tools, choice, parallel, think):
    """Muse Glimmer: messages, each to=NAME<|message|>TEXT, and the prompt ends before the first one's " to=".  "self" are thoughts,
    "commentary" a word before a call, "user" the answer.  A call is a message to the function: <atem:function_calls>\\n
    <atem:invoke name="NAME">\\n ARGUMENTS </atem:invoke>\\n</atem:function_calls>.  After one, only more of them"""
    msg, start, eom = b"<|message|>", b"<|start|>", b"<|eom|>"
    some = [i for i in range(len(tools)) if choice in ("auto", "required", i)]
    more = parallel and type(choice) is str
    # 0 before a name, 1 thoughts, 2 a word before a call, 3 the answer, 4, 5 a message has ended, 6 a call's tail, 7 after it, 8 to 10
    # before the next call; the names and the calls' heads follow
    states = [None, (S_FREE | O_WHY, [], [(eom, 4, 0)]), (S_FREE | O_TEXT, [], [(eom, 4, 0)]), (S_FREE | S_END1 | O_TEXT, [], []),
              (0, [], [(start, 5, 0)]), (0, [(b"assistant", 0, None, 0)], []),
              (0, [(b"\n</atem:function_calls>", 7, None, 0)], []), (S_END1, [], [(eom, 8, 0)] if more else []),
              (0, [], [(start, 9, 0)]), (0, [(b"assistant", 10, None, 0)], []), None]
    to = {b"self": 1, b"commentary": 2}
    if choice in ("auto", "none"):
        to[b"user"] = 3
    calls = {}
    for i in some:
        calls[tools[i][0]] = len(states)
        states.append((0, [(b'<atem:function_calls>\n<atem:invoke name="' + tools[i][0] + b'">\n', 6, i, 1)], []))

    def names(at, whole, words):
        """the state after the text at: the names that go on from it, none the start of another, and <|message|> if it is a name"""
        rest = sorted(x for x in words if x != at and x.startswith(at))
        texts = []
        for x in rest:
            if texts and x.startswith(texts[-1]):
                continue
            texts.append(x)
        s = (0, [((b"" if whole else b" to=") + x[len(at):], names(x, 1, words), None, 0) for x in texts], [(msg, words[at], 0)] if whole else [])
        if not whole:
            return s
        if s not in states:
            states.append(s)
        return states.index(s)
    states[0] = names(b"", 0, {**to, **calls})
    states[10] = names(b"", 0, calls)
    return pack_program(states, [(x[1], x[2] | V_XML | V_ATEM) for x in tools])


# ============================================================================
# Matcher
# ============================================================================
OK, REJECT, POP_DONE, POP_REDO, PUSH_REDO = 0, 1, 2, 3, 4


class Frame:
    __slots__ = ("node", "st", "ws", "a", "b", "c", "d")

    def __init__(self, node):
        self.node, self.st, self.ws, self.a, self.b, self.c, self.d = node, 0, 0, 0, 0, 0, 0

    def copy(self):
        f = Frame(self.node)
        f.st, f.ws, f.a, f.b, f.c, f.d = self.st, self.ws, self.a, self.b, self.c, self.d
        return f


X_START, X_OPEN, X_NAME, X_NL, X_END, X_AFTER, X_CLOSE, X_ANYNAME, X_DONE, X_KIND, X_TRUE, X_FALSE = range(12)
X_SAYS = {X_KIND: b'string="', X_TRUE: b'true">', X_FALSE: b'false">'}       # (V_DSML)


def utf8_first(f, b):
    if b < 0x80:
        return OK
    u = utf8_lead(b)
    if u is None:
        return REJECT
    f.b = (u[0] << 4) | (u[1] << 8) | (u[2] << 16)
    return OK


def utf8_next(f, b):
    left = f.b >> 4 & 3
    if not f.b >> 8 & 0xFF <= b <= f.b >> 16 & 0xFF:
        return REJECT
    f.b = 0 if left == 1 else (left - 1) << 4 | 0x80 << 8 | 0xBF << 16
    return OK


def narrow(texts, f, b):
    """of texts[f.a:f.b], which start with what is written (f.c bytes), those with b next: from, to"""
    lo, hi, p = (f.a, f.b, f.c) if f.st else (0, len(texts), 0)
    while lo < hi and texts[lo][p] < b:
        lo += 1
    j = lo
    while j < hi and texts[j][p] == b:
        j += 1
    return lo, j


def escaped(t):
    return b"".join({0x22: b'\\"', 0x5C: b"\\\\", 9: b"\\t", 10: b"\\n", 13: b"\\r"}.get(c, bytes([c])) for c in t)


def xml_piece(m, pre, b):
    """what a byte of the arguments adds to their JSON; pre: the top frame before it"""
    n = pre.node
    if n.kind == K_XANY:
        n = (n.obj if b == 0x7B else n.arr if b == 0x5B else None) or n.str
    ended = len(m.stack) == 2 and pre is not None and n.kind != K_XOBJ
    if n.kind == K_XOBJ:
        first = b"{" if not pre.ws else b", "
        if pre.st == X_NL:
            return b": " if n.anykeys else first + n.props[pre.b][1] + b": "
        if pre.st == X_ANYNAME:
            if b == n.w.named[0] and not pre.b >> 4 & 3:
                return b'"'
            return (b"" if pre.d else first + b'"') + escaped(bytes([b]))
        return (b"}" if pre.ws else b"{}") if len(m.stack) == 1 else b""
    if n.kind == K_XLIT:
        i, _ = narrow([x[0] for x in n.lits], pre, b)
        return n.lits[i][1] if ended else b""
    if n.kind == K_XSTR:
        if pre.b >> 4 & 3:
            return bytes([b])
        k = pre.ws
        start = b"" if pre.st == 1 else b'"' + b"null"[:pre.a]
        if ended:
            return b"null" if n.null and pre.st != 1 and pre.a == 4 else start + b'"'
        f = m.stack[-1]
        end = n.w.end_par
        if f.st != 1 or b == end[k]:            # it may be null yet, or END_PAR
            return b""
        return start + escaped(end[:k]) + (b"" if b == end[0] else escaped(bytes([b])))
    if ended and m.stack[-1].d == 1:            # (a number: this byte is END_PAR's)
        return b""
    return bytes([b])


def gemma_piece(m, pre, b):
    """what a byte of Gemma 4's arguments is in their JSON; pre: the top frame before it"""
    k, st = pre.node.kind, pre.st
    if k == K_OBJ and (st in (1, 6) and b != 0x7D or st in (2, 8)):
        if b == 0x3A:
            return b'":'
        return (b'"' if st in (1, 6) else b"") + escaped(bytes([b]))
    if b == QUOTE:
        return b'"'
    return escaped(bytes([b]))


def allowed_keys(n, a, used):
    """the property indices that may come next (from index a), with so many levels used"""
    cnt = len(n.props)
    if a >= cnt:
        return 0
    req = n.req >> a
    j = a + (req & -req).bit_length() - 1 if req else cnt - 1
    return sum(1 << i for i in range(a, j + 1) if fits(n.props[i][-1], used))


def can_close(n, a):
    return n.anykeys or (n.req >> a) == 0


def num_feasible(n, f):
    """can the number written so far still end inside the bounds?"""
    neg = f.a & 1
    S = 10 ** n.F
    ni = (f.a >> 8) & 0xFF
    nf = (f.a >> 16) & 0xFF
    I = f.c
    ivals = []
    if f.st == 1:
        ivals.append((0, 10 ** n.cap * S - 1))
    elif f.st == 2:
        if f.a & 4:
            ivals.append((0, S - 1))
        else:
            for k in range(0, n.cap - ni + 1):
                p = 10 ** k
                ivals.append((I * p * S, (I + 1) * p * S - 1))
    elif f.st == 3:
        ivals.append((I * S, I * S + S - 1))
    else:
        u = 10 ** (n.F - nf)
        M = I * S + f.d * u
        ivals.append((M, M + u - 1))
    for (ml, mh) in ivals:
        lo, hi = (-mh, -ml) if neg else (ml, mh)
        if lo <= n.hi and hi >= n.lo:
            return True
    return False


def num_can_end(n, f):
    if f.st not in (2, 4):
        return False
    S = 10 ** n.F
    nf = (f.a >> 16) & 0xFF
    M = f.c * S + (f.d * 10 ** (n.F - nf) if f.st == 4 else 0)
    v = -M if f.a & 1 else M
    return n.lo <= v <= n.hi


def utf8_lead(b):
    """-> (continuation bytes, lowest, highest next byte) or None"""
    if 0xC2 <= b <= 0xDF:
        return 1, 0x80, 0xBF
    if b == 0xE0:
        return 2, 0xA0, 0xBF
    if 0xE1 <= b <= 0xEC or 0xEE <= b <= 0xEF:
        return 2, 0x80, 0xBF
    if b == 0xED:
        return 2, 0x80, 0x9F
    if b == 0xF0:
        return 3, 0x90, 0xBF
    if 0xF1 <= b <= 0xF3:
        return 3, 0x80, 0xBF
    if b == 0xF4:
        return 3, 0x80, 0x8F
    return None


class Matcher:
    def __init__(self, root):
        self.prog = root if isinstance(root, Program) else None
        self.gemma = self.prog is not None and self.prog.quote is not None
        self.quote = self.prog and (self.prog.quote if self.gemma else self.prog.tag)       # the token that is QUOTE among the arguments
        self.root = root.first if self.prog else resolve(root)
        self.reset()

    def reset(self):
        self.out = 0                # what the text is, as last told
        self.events = []
        self.stack = [Frame(self.root)]
        self.done = False
        self.dead = False

    def snapshot(self):
        return ([f.copy() for f in self.stack], self.done)

    def restore(self, s):
        self.stack = [f.copy() for f in s[0]]
        self.done = s[1]

    def push(self, node):
        if not fits(node, len(self.stack)):
            return False
        self.stack.append(Frame(resolve(node)))
        return True

    def arguments(self):
        """the chosen tool's arguments start"""
        if not self.stack[0].d:
            return False
        self.push(self.prog.values[self.stack[0].d - 1])
        if self.gemma:                          # (their { stands in the program's text)
            self.stack[-1].st = 1
        return True

    def child_done(self):
        if not self.stack:
            self.done = True
            return
        p = self.stack[-1]
        if p.node.kind in (K_STATE, K_XOBJ):    # it moved on when the value started
            return
        if p.node.kind == K_OBJ:
            if p.st == 4:
                p.st = 5
                p.a = p.b + 1
            else:            # 7: the key of a generic object
                p.st = 3
        else:
            p.st = 3
            p.a += 1

    def feed(self, b):
        if self.done:
            return False
        while True:
            f = self.stack[-1]
            n = f.node
            if f.st == 0 and n.kind < K_STATE:
                if b == 0x22 and len(self.stack) == 3 and self.prog and self.prog.tag is not None:
                    return False                # (string="false")
                if b in WS and self.gemma:
                    return False
                if b in WS:
                    return self.gap_ws(f, b) == OK
                if n.kind == K_ANYOF:
                    c = byte_class(b)
                    for br in n.br:
                        if node_cls(br) & c:
                            if not fits(br, len(self.stack) - 1):
                                return False
                            f.node = resolve(br)
                            break
                    else:
                        return False
                    continue
            r = self.step(f, n, b)
            if r == OK:
                return True
            if r == REJECT:
                return False
            if r == PUSH_REDO:
                continue          # the child just pushed takes the byte
            self.stack.pop()
            self.child_done()
            if r == POP_DONE:
                return True
            if not self.stack:
                return False      # a byte after the root value
            # POP_REDO: the parent takes the byte

    @staticmethod
    def gap_ws(f, b):
        """whitespace in a gap: nothing, one space, or a newline and up to
        WS_INDENT spaces / tabs (ws: 0 none, 0xFF a space, 1 + indent after
        a newline)"""
        if b == 0x0A:
            if f.ws:
                return REJECT
            f.ws = 1
            return OK
        if b == 0x20 and f.ws == 0:
            f.ws = 0xFF
            return OK
        if b == 0x0D or not (1 <= f.ws <= WS_INDENT):
            return REJECT
        f.ws += 1
        return OK

    def step(self, f, n, b):
        k = n.kind
        if k == K_XOBJ:
            return self.x_object(f, n, b)
        if k == K_XSTR:
            return self.x_text(f, n, b)
        if k == K_XLIT:
            i, j = narrow([x[0] for x in n.lits], f, b)
            if i == j:
                return REJECT
            f.a, f.b, f.c, f.st = i, j, f.c + 1, 1
            return POP_DONE if len(n.lits[i][0]) == f.c else OK
        if k == K_XANY:
            c = n.obj if b == 0x7B else n.arr if b == 0x5B else None
            if c:                       # JSON: END_PAR is the object's to read
                self.stack[-2].st = X_END
            f.node = c or n.str
            return PUSH_REDO
        if k == K_STATE:
            if n.flags & S_FREE and (f.st == 2 or not n.lits):
                return OK
            if f.st == 0:
                f.st, f.a, f.b, f.c = 1, 0, len(n.lits), 0
            lits, hi, p, i = n.lits, f.b, f.c, f.a
            while i < hi and lits[i][0][p] < b:
                i += 1
            j = i
            while j < hi and lits[j][0][p] == b:
                j += 1
            if i == j and n.flags & S_FREE:     # (free text it is)
                f.st = 2
                return OK
            if i == j:
                return REJECT
            f.a, f.b, f.c = i, j, p + 1
            if len(lits[i][0]) == p + 1:        # (none is the start of another: it is the only one left)
                _, nxt, tool, start = lits[i]
                f.node, f.st, f.a, f.b, f.c = nxt, 0, 0, 0, 0
                if tool:
                    f.d = tool
                if start and not self.arguments():
                    return REJECT
            return OK
        if self.gemma and k in (K_OBJ, K_ARR, K_STR):
            r = self.gemma_step(f, n, b)
            if r is not None:
                return r
        if k == K_OBJ:
            st = f.st
            if st == 0:
                if b != 0x7B:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            if st in (1, 6):
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x7D and st == 1 and can_close(n, f.a):
                    return POP_DONE
                if b != 0x22:
                    return REJECT
                f.ws = 0
                if n.anykeys:
                    if not fits(n.valnode, len(self.stack)):
                        return REJECT
                    f.st = 7
                    if not self.push(n.keynode):
                        return REJECT
                    return PUSH_REDO     # the quote opens the key's string
                m = allowed_keys(n, f.a, len(self.stack))
                if not m:
                    return REJECT
                f.c, f.d, f.st = m, 1, 2
                return OK
            if st == 2:
                m, out, full, i = f.c, 0, -1, 0
                while m:
                    if m & 1:
                        key = n.props[i][0]
                        if f.d < len(key) and key[f.d] == b:
                            out |= 1 << i
                            if f.d + 1 == len(key):
                                full = i
                    m >>= 1
                    i += 1
                if not out:
                    return REJECT
                f.d += 1
                if full >= 0:
                    f.b, f.st = full, 3
                else:
                    f.c = out
                return OK
            if st == 3:
                if b in WS:
                    return self.gap_ws(f, b)
                if b != 0x3A:
                    return REJECT
                f.ws, f.st = 0, 4
                child = n.valnode if n.anykeys else n.props[f.b][1]
                return OK if self.push(child) else REJECT
            if st == 5:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x2C:
                    if fits(n.valnode, len(self.stack)) if n.anykeys else allowed_keys(n, f.a, len(self.stack)):
                        f.ws, f.st = 0, 6
                        return OK
                    return REJECT
                if b == 0x7D and can_close(n, f.a):
                    return POP_DONE
                return REJECT
            return REJECT
        if k == K_ARR:
            st = f.st
            if st == 0:
                if b != 0x5B:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            if st == 1:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x5D:
                    return POP_DONE if n.mn == 0 else REJECT
                if n.mx == 0:
                    return REJECT
                f.st, f.ws = 2, 0
                return PUSH_REDO if self.push(n.item) else REJECT
            if st == 3:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x2C:
                    if f.a >= n.mx:
                        return REJECT
                    f.st, f.ws = 2, 0
                    return OK if self.push(n.item) else REJECT
                if b == 0x5D and f.a >= n.mn:
                    return POP_DONE
                return REJECT
            return REJECT
        if k == K_STR:
            if f.st == 0:
                if b != 0x22:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            rem = (f.b >> 4) & 3
            if rem:
                if not ((f.b >> 8) & 0xFF <= b <= (f.b >> 16) & 0xFF):
                    return REJECT
                f.b = ((rem - 1) << 4) | (0x80 << 8) | (0xBF << 16)
                return OK
            esc = f.b & 7
            if esc == 1:
                if b == 0x75:
                    f.b = 2
                    return OK
                if b in b'"\\/bfnrt':
                    f.b = 0
                    return OK
                return REJECT
            if esc >= 2:
                if esc == 7:                    # the first half of a character, \uD800 to \uDBFF, wants the second, \uDC00 to \uDFFF
                    k = f.b >> 8
                    if not (is_hex(b) if k <= 2 else b in (b"\\", b"u", b"dD", b"cdefCDEF")[k - 3]):
                        return REJECT
                    f.b = 4 if k == 6 else k + 1 << 8 | 7
                    return OK
                if not is_hex(b):
                    return REJECT
                if esc == 2 and b in b"dD":
                    f.b = 6
                elif esc == 6:
                    if b in b"cdefCDEF":        # (a second half alone)
                        return REJECT
                    f.b = 4 if b in b"01234567" else 1 << 8 | 7
                else:
                    f.b = 0 if esc == 5 else esc + 1
                return OK
            if b == 0x22:
                if f.a < n.minlen:
                    return REJECT
                if n.rx is not None and not rx_accepts(n.rx, f.c):
                    return REJECT
                return POP_DONE
            if b < 0x20:
                return REJECT
            if f.a >= n.maxlen:          # a character starts
                return REJECT
            if b == 0x5C:
                if n.rx is not None:
                    return REJECT
                f.a += 1
                f.b = 1
                return OK
            if b >= 0x80:
                u = utf8_lead(b)
                if u is None:
                    return REJECT
                if n.rx is not None:
                    s = rx_step(n.rx, f.c, 0x80)
                    if not s or n.room and not s & n.room.at(f.a + 1):
                        return REJECT
                    f.c = s
                f.a += 1
                f.b = (u[0] << 4) | (u[1] << 8) | (u[2] << 16)
                return OK
            if n.rx is not None:
                s = rx_step(n.rx, f.c, b)
                if not s or n.room and not s & n.room.at(f.a + 1):
                    return REJECT
                f.c = s
            f.a += 1
            return OK
        if k == K_NUM:
            st = f.st
            isdig = 0x30 <= b <= 0x39
            if st == 0:
                if b == 0x2D:
                    if n.lo >= 0:
                        return REJECT
                    f.a, f.st, f.ws = 1, 1, 0
                    return OK if num_feasible(n, f) else REJECT
                if not isdig:
                    return REJECT
                f.ws = 0
                st = f.st = 1
            if st in (1, 2):
                if isdig:
                    ni = (f.a >> 8) & 0xFF
                    if ni >= 1 and f.a & 4:
                        return REJECT
                    if ni >= n.cap:
                        return REJECT
                    if ni == 0 and b == 0x30:
                        f.a |= 4
                    f.c = f.c * 10 + (b - 0x30)
                    f.a += 1 << 8
                    f.st = 2
                    return OK if num_feasible(n, f) else REJECT
                if st == 2 and b == 0x2E and n.F > 0:
                    f.st = 3
                    f.a |= 2
                    return OK if num_feasible(n, f) else REJECT
                if st == 2 and num_can_end(n, f):
                    return POP_REDO
                return REJECT
            if isdig:                     # 3, 4: decimals
                nf = (f.a >> 16) & 0xFF
                if nf >= n.F:
                    return REJECT
                f.d = f.d * 10 + (b - 0x30)
                f.a += 1 << 16
                f.st = 4
                return OK if num_feasible(n, f) else REJECT
            if st == 4 and num_can_end(n, f):
                return POP_REDO
            return REJECT
        if k == K_LIT:
            lits = n.lits
            if f.st == 0:
                f.st, f.ws, f.a, f.b, f.c = 1, 0, 0, len(lits), 0
            lo, hi, p = f.a, f.b, f.c
            i = lo
            while i < hi and len(lits[i]) <= p:
                i += 1
            while i < hi and lits[i][p] < b:
                i += 1
            j = i
            while j < hi and lits[j][p] == b:
                j += 1
            if i == j:
                return POP_REDO if len(lits[lo]) == p else REJECT
            f.a, f.b, f.c = i, j, p + 1
            if j - i == 1 and len(lits[i]) == p + 1:
                return POP_DONE
            return OK
        return REJECT

    def gemma_step(self, f, n, b):
        """what Gemma 4 writes otherwise, or None.  An object's state 8: a name that may be any, b = the UTF-8 bytes to come,
        d: it has begun"""
        if n.kind == K_STR:
            if f.st == 0:
                if b != QUOTE:
                    return REJECT
                f.st = 1
                return OK
            if f.b >> 4 & 3:
                return None
            if b == QUOTE:
                return POP_DONE if f.a >= n.minlen and (n.rx is None or rx_accepts(n.rx, f.c)) else REJECT
            if b < 0x20 and b not in (9, 10, 13) or f.a >= n.maxlen:
                return REJECT
            if n.rx is not None:
                s = rx_step(n.rx, f.c, min(b, 0x80))
                if not s or n.room and not s & n.room.at(f.a + 1):
                    return REJECT
                f.c = s
            f.a += 1
            return utf8_first(f, b)
        if n.kind == K_ARR or f.st in (0, 5):
            return REJECT if b in WS else None
        if f.st in (1, 6):
            if b == 0x7D:
                return None if f.st == 1 else REJECT
            if n.anykeys:
                if not fits(n.valnode, len(self.stack)):
                    return REJECT
                f.st = 8
            else:
                f.c = allowed_keys(n, f.a, len(self.stack))
                f.st = 2
                if not f.c:
                    return REJECT
            f.b = f.d = 0
        if f.st == 8:
            if f.b >> 4 & 3:
                return utf8_next(f, b)
            if b == 0x3A and f.d:
                f.st = 4
                return OK if self.push(n.valnode) else REJECT
            if b < 0x20 or b in GEMMA_WORDS.no:
                return REJECT
            f.d = 1
            return utf8_first(f, b)
        if f.st == 2:
            c = sum(1 << i for i, (t, _) in enumerate(n.props) if f.c >> i & 1 and t[f.d] == b)
            f.c, f.d = c, f.d + 1
            if b != 0x3A or not c:              # (no name has a colon: this one ends it)
                return OK if c else REJECT
            f.b, f.st = c.bit_length() - 1, 4
            return OK if self.push(n.props[f.b][1]) else REJECT
        return None

    def x_object(self, f, n, b):
        """a = the next property, b = the one being written, c = those its name may be of, d = position, ws: one was written"""
        w = n.w

        def follow(text, st):
            if text[f.d] != b:
                return REJECT
            f.d += 1
            if f.d == len(text):
                f.st, f.d = st, 0
            return OK

        def value(v, st):
            f.a, f.ws, f.d = 0 if n.anykeys else f.b + 1, 1, 0
            f.st, f.b = st, 0
            return OK if self.push(v) else REJECT

        if f.st == X_START:             # a parameter, or the end
            may = fits(n.valnode, len(self.stack)) if n.anykeys else allowed_keys(n, f.a, len(self.stack)) != 0
            if f.d == 0 and w.typed and not f.ws:       # the first, or none
                if b == 0x0A and can_close(n, f.a):
                    f.st = X_CLOSE
                    return OK
                if not may:
                    return REJECT
            if f.d == 0:
                if b != 0x3C:
                    return REJECT
                f.d = 1
                return OK
            if b == w.open_par[1] and may:
                f.st, f.d = X_OPEN, 2
                return OK
            if b == 0x2F and can_close(n, f.a) and (f.ws or not w.typed):
                f.st, f.d = X_CLOSE, 2
                return OK
            return REJECT
        if f.st == X_OPEN:
            r = follow(w.open_par, X_ANYNAME if n.anykeys else X_NAME)
            if f.st == X_NAME:
                f.c = allowed_keys(n, f.a, len(self.stack))
            return r
        if f.st == X_NAME:
            c = 0
            for i, (t, _, _) in enumerate(n.props):
                if f.c >> i & 1:
                    if len(t) == f.d and b == w.named[0]:
                        f.b, f.st, f.d = i, X_NL, 0
                        return OK
                    if f.d < len(t) and t[f.d] == b:
                        c |= 1 << i
            f.c, f.d = c, f.d + 1
            return OK if c else REJECT
        if f.st == X_ANYNAME:           # b = the UTF-8 bytes to come, as in a string
            if f.b >> 4 & 3:
                return utf8_next(f, b)
            if b == w.named[0] and f.d:
                f.st, f.d = X_NL, 0
                return OK
            if b < 0x20 or b in w.no:
                return REJECT
            f.d = 1
            return utf8_first(f, b)
        if f.st == X_NL:
            if b != w.named[1]:
                return REJECT
            v = n.valnode if n.anykeys else n.props[f.b][2]
            if w.typed:
                f.st, f.d = X_KIND, 0
                return OK
            return value(v, X_AFTER if v.kind >= K_XSTR else X_END)
        if f.st in X_SAYS:
            v, says = n.valnode if n.anykeys else n.props[f.b][2], X_SAYS[f.st]
            if f.st == X_KIND and f.d == len(says):
                f.st, f.d = X_TRUE if b == 0x74 else X_FALSE, 1
                return OK if b == 0x74 and v.str or b == 0x66 and v.obj else REJECT
            if b != says[f.d]:
                return REJECT
            f.d += 1
            if f.st == X_KIND or f.d < len(says):
                return OK
            return value(v.str, X_AFTER) if f.st == X_TRUE else value(v.obj, X_END)
        if f.st == X_END:
            return follow(w.end_par, X_AFTER)
        if f.st == X_AFTER:
            f.st = X_START
            return OK if b == 0x0A else REJECT
        r = follow(w.close_fn, X_DONE)    # X_CLOSE
        return POP_DONE if f.st == X_DONE else r

    def x_text(self, f, n, b):
        """a = characters, b = UTF-8 bytes to come, c = pattern state, ws = how much of END_PAR may have been written, st 0: so far
        it's the start of null, and may be that; 2: it can only be null; 1: a text"""
        if f.b >> 4 & 3:
            return utf8_next(f, b)
        k, cnt, end = f.ws, f.a, n.w.end_par
        ends = f.st < 2 and cnt >= n.minlen and (n.rx is None or rx_accepts(n.rx, f.c))
        ends = ends or n.null and f.st != 1 and cnt == 4
        if b == end[k]:
            if k == len(end) - 1:
                return POP_DONE if ends else REJECT
            if ends or b != QUOTE and f.st < 2 and n.rx is None and cnt + k + 1 <= n.maxlen:
                f.ws = k + 1
                return OK
            return REJECT
        null = n.null and f.st != 1 and k == 0 and cnt < 4 and b == b"null"[cnt]
        if f.st == 2:
            f.a = cnt + 1
            return OK if null else REJECT
        if QUOTE in end[:k]:            # (it is END_PAR, then)
            return REJECT
        cnt += k                        # it was text after all (no pattern takes what END_PAR begins with)
        if k and n.rx or cnt > n.maxlen:
            return REJECT
        if b == end[0]:
            if not (cnt >= n.minlen or cnt < n.maxlen):
                return REJECT
            f.a, f.ws, f.st = cnt, 1, 1
            return OK
        if b < 0x20 and b not in (9, 10, 13):
            return REJECT
        s = 1
        if cnt >= n.maxlen:
            s = 0
        elif n.rx is not None:
            s = rx_step(n.rx, f.c, min(b, 0x80))
            if n.room:
                s = s if s & n.room.at(cnt + 1) else 0
        if not s:
            f.st, f.a = 2, cnt + 1
            return OK if null else REJECT
        g = f.copy()
        if utf8_first(g, b) == REJECT:
            return REJECT
        if n.rx is not None:
            f.c = s
        f.st = 0 if null else 1
        f.a, f.b, f.ws = cnt + 1, g.b, 0
        return OK

    def can_finish(self):
        if self.done:
            return True
        if len(self.stack) != 1:
            return False
        f = self.stack[0]
        n = f.node
        if n.kind == K_STATE:
            return (f.st == 0 or n.flags & S_FREE) and (n.flags & (S_END1 | S_END2)) != 0
        if n.kind == K_NUM:
            return num_can_end(n, f)
        if n.kind == K_LIT:
            return f.st == 1 and len(n.lits[f.a]) == f.c
        return False

    def feed_bytes(self, bs):
        """feed until a byte is refused; the state stays before that byte"""
        for i, b in enumerate(bs):
            s = self.snapshot()
            if not self.feed(b):
                self.restore(s)
                return i
        return len(bs)


# ============================================================================
# Vocabulary and masks
# ============================================================================
class Vocab:
    def __init__(self, toks, sample_n, eos1, eos2, extra=()):
        self.toks = toks
        self.sample_n = sample_n
        self.eos = (eos1, eos2)
        m = min(eos1, eos2)
        lim = m if m >= len(toks) // 2 else len(toks)
        ex = set(extra) | {eos1, eos2}
        self.elig = []
        for i, t in enumerate(toks):
            if i >= sample_n or i >= lim or i in ex:
                continue
            if not (1 <= len(t) <= MAX_TOKLEN) or QUOTE in t:
                continue
            if len(t) >= 4 and t[:2] == b"<|" and t[-2:] == b"|>":
                continue
            self.elig.append(i)
        self.elig_set = set(self.elig)


def between(m):
    """the state of a tools program, where a control token may come, or None"""
    if m.prog and not m.dead and len(m.stack) == 1 and (m.stack[0].st == 0 or m.stack[0].node.flags & S_FREE):
        return m.stack[0].node
    return None


def ends(m, voc):
    """the end-of-text ids that may come"""
    n = between(m)
    if n is not None:
        return {e for e, f in zip(voc.eos, (S_END1, S_END2)) if n.flags & f}
    return set(voc.eos) if not m.dead and m.can_finish() else set()


def quote_fits(m):
    if m.quote is None or m.dead or len(m.stack) == 1:
        return False
    s = m.snapshot()
    ok = m.feed(QUOTE)
    m.restore(s)
    return ok


def mask_brute(m, voc):
    """the ids allowed next, and whether the end of text may come"""
    out = set()
    if not m.dead:
        s = m.snapshot()
        for i in voc.elig:
            ok = True
            for b in voc.toks[i]:
                if not m.feed(b):
                    ok = False
                    break
            m.restore(s)
            if ok:
                out.add(i)
    if m.prog:
        out -= m.prog.controls
        if quote_fits(m) and m.quote < voc.sample_n:
            out.add(m.quote)
        if between(m) is not None:
            out |= {i for i in between(m).toks if i < voc.sample_n}
    fin = (not m.dead) and m.can_finish()
    for e in ends(m, voc) if fin else voc.eos if not out else ():
        if e < voc.sample_n:
            out.add(e)
    return out, fin


def check_token(m, voc, tid):
    if m.dead:
        return False
    if tid in voc.eos:
        return tid in ends(m, voc)
    if m.prog and tid == m.quote and len(m.stack) > 1:
        return quote_fits(m)
    if m.prog and tid in m.prog.controls:
        return between(m) is not None and tid in between(m).toks
    if m.gemma and tid == m.quote:
        return False
    if tid not in voc.elig_set:
        return False
    s = m.snapshot()
    ok = m.feed_bytes(voc.toks[tid]) == len(voc.toks[tid])
    m.restore(s)
    return ok


def accept_token(m, voc, tid):
    """the token is written.  A tools program tells what it was (m.events): (E_OUT, what the text is from here on),
    (E_CALL, a tool's number), (E_ARGS, bytes of its arguments), (E_END, 0)"""
    m.events = ev = []
    if tid in voc.eos:
        return True
    if m.dead or not voc.toks[tid]:
        m.dead = True
        return False

    def told():
        out = m.stack[0].node.flags >> S_OUT
        if out != m.out:
            ev.append((E_OUT, out))
            m.out = out

    if m.prog:
        told()                          # (before the first token: what the first state is)
        if tid in m.prog.controls and (tid != m.quote or len(m.stack) == 1):
            n = between(m)
            if n is None or tid not in n.toks:
                m.dead = True
                return False
            f = m.stack[0]
            f.node, start = n.toks[tid]
            f.st = f.a = f.b = f.c = 0
            told()
            if start:
                if not m.arguments():
                    m.dead = True
                    return False
                ev.append((E_CALL, m.stack[0].d - 1))
                if m.gemma:
                    ev.append((E_ARGS, b"{"))
            return True
    if m.gemma and tid == m.prog.quote and len(m.stack) == 1:
        m.dead = True
        return False
    for b in bytes([QUOTE]) if m.prog and tid == m.quote else voc.toks[tid]:
        depth = len(m.stack)
        gap = depth == 2 and m.stack[1].st == 0 and b in WS
        xml = depth > 1 and m.stack[1].node.kind == K_XOBJ
        pre = m.stack[-1].copy()
        if not m.feed(b):
            m.dead = True
            return False
        if not m.prog:
            continue
        piece = b"" if depth == 1 else xml_piece(m, pre, b) if xml else gemma_piece(m, pre, b) if m.gemma else b"" if gap else bytes([b])
        if piece:
            if ev and ev[-1][0] == E_ARGS:
                ev[-1] = (E_ARGS, ev[-1][1] + piece)
            else:
                ev.append((E_ARGS, piece))
        if depth == 1 and len(m.stack) == 2:
            told()
            ev.append((E_CALL, m.stack[0].d - 1))
            if m.gemma:
                ev.append((E_ARGS, b"{"))
        elif depth > 1 and len(m.stack) == 1:
            ev.append((E_END, 0))
        told()
    if m.prog and len(m.stack) == 1 and voc.toks[tid][-1] == 0x0A:
        f = m.stack[0]
        if f.st == 2 and f.node.flags & S_LINES:
            f.st = f.a = f.b = f.c = 0
    return True


if __name__ == "__main__":
    try:
        root = compile_schema(2, sys.argv[1].encode())
    except SchemaError as e:
        print("ERR", e)
        sys.exit(1)
    m = Matcher(root)
    data = sys.argv[2].encode() if len(sys.argv) > 2 else b""
    k = m.feed_bytes(data)
    print("accepted %d/%d done=%s finish=%s" % (k, len(data), m.done, m.can_finish()))
