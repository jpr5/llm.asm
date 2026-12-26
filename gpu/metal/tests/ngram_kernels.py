#!/usr/bin/env python3
"""ngram_kernels.py -- the rows that Metal's kernels take from Qwen4's n-gram table (PLE), without a Mac.

Compiles k_ple_rows and k_ple_tok, as they stand in kernels.metal, and exact mode's xp_rows of kernels_exact.metal
as C++ for the CPU, with a table whose rows say their own number, and compares each row with docs/EXACT.md, "The
n-gram layer": n-grams of 2, 3 and 4 tokens, eight tokens cut into runs in every way there is, with an end of text at
every subset of the places, after another text has left its tokens in the state.
A C++ compiler (CXX, else c++) and python3.  make test-metal-ngram-kernels; the logits on a Mac: ngram_test.py."""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

SHIM = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
typedef uint64_t ulong_; typedef uint32_t uint_; typedef unsigned char uchar;
#define ulong ulong_
#define uint uint_
#define half _Float16
#define device
#define constant static const
#define kernel static
#define threadgroup_barrier(x)
static inline float h2f(uint16_t h) { half v; memcpy(&v, &h, 2); return float(v); }
#define ushort uint16_t
"""

MAIN = r"""
static const int KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static const ulong M[4] = {23703573157769ull, 20109073645365ull, 8052911324071ull, 31415926535897ull};
enum { PER = 2, LEN = 8, EOS = 77, ROWS = 4096, LDW = 72 };
alignas(16) static uchar W[ROWS * LDW + 1024], A[65536];

// docs/EXACT.md: c_0 the token, c_i the token i back; from the start on, and after a c_i (i >= 1) that is the end of
// text, end of text.  Head h of the n-grams of g tokens: row (c_0 k_0 xor .. xor c_{g-1} k_{g-1}) mod vocab_h + offset_h
static ulong want(const uint *text, int at, int g, int h, const ulong *voc, const ulong *off) {
    ulong m = text[at] * M[0];
    bool over = false;
    for (int i = 1; i < g; i++) {
        over = over || at < i || text[at - i] == EOS;
        m ^= ulong(over ? uint(EOS) : text[at - i]) * M[i];
    }
    return m % voc[h] + off[h];
}

template <typename Args, typename F> static long check(const char *name, F rows) {
    long bad = 0, all = 0;
    for (uint n = 2; n <= 4; n++) {
        const uint nh = (n - 1) * PER;
        ulong voc[8], off[8], o = 0;
        for (uint h = 0; h < nh; h++) { voc[h] = 501 + 10 * h; off[h] = o; o += voc[h]; }
        for (int r = 0; r < ROWS; r++)                      // row r: 1.0 times the values of r's four digits, base 16
            for (int k = 0; k < 4; k++) {
                uchar *b = W + r * LDW + k * 18;
                const half one = 1;
                memcpy(b, &one, 2);
                for (int i = 0; i < 16; i++) b[2 + i] = (r >> (4 * (i & 3))) & 15;
            }
        Args a;
        memset(&a, 0, sizeof a);
        a.mul = ROWS * LDW; a.off = a.mul + 64; a.voc = a.off + 128;
        memcpy(W + a.mul, M, sizeof M); memcpy(W + a.off, off, sizeof off); memcpy(W + a.voc, voc, sizeof voc);
        a.ids = 64; a.st = 0; a.y = 1024;
        a.n = n; a.per = PER; a.eos = EOS; a.pd = 128; a.ldy = nh * 128; a.ldw = LDW;
        long wrong = 0, seen = 0;
        for (int ends = 0; ends < 1 << LEN; ends++)
            for (int cuts = 0; cuts < 1 << (LEN - 1); cuts++) {
                uint text[LEN], *st = (uint *)A;
                for (int i = 0; i < LEN; i++) text[i] = (ends >> i) & 1 ? uint(EOS) : 1000 + 7919 * i;
                st[0] = 5; st[1] = 6; st[2] = 7;            // another text's
                for (int at = 0, to; at < LEN; at = to) {
                    for (to = at + 1; to < LEN && !((cuts >> (to - 1)) & 1); to++) {}
                    a.sp = at; a.B = to - at;
                    memcpy(A + a.ids, text + at, 4 * a.B);
                    for (uint b = 0; b < a.B; b++) {
                        for (uint t = 0; t < 16; t++) rows(W, A, a, b, t % 8);     // (twice: up to the barrier, after it; 8 threads)
                        for (uint h = 0; h < nh; h++) {
                            const float *y = (const float *)(A + a.y) + b * a.ldy + h * 128;
                            ulong got = 0;
                            for (int i = 0; i < 4; i++) for (int q = 0; q < 16; q++) if (y[i] == KV[q]) got |= ulong(q) << (4 * i);
                            const ulong w = want(text, at + b, h / PER + 2, h, voc, off);
                            seen++;
                            if (got != w && !wrong++)
                                printf("  token %d of a text cut into runs (%02x), its %d-gram: row %lu, not %lu\n", at + int(b), cuts, h / PER + 2,
                                       (unsigned long)got, (unsigned long)w);
                        }
                    }
                    PleArgs p;
                    static_assert(sizeof p == sizeof a, "one layout");
                    memcpy(&p, &a, sizeof p);
                    for (uint t = 0; t < 32; t++) k_ple_tok(W, A, p, t);
                }
            }
        printf("%s %s, n-grams of 2 to %u tokens: %ld of %ld rows are wrong\n", wrong ? "FAIL" : "ok  ", name, n, wrong, seen);
        bad += wrong; all += seen;
    }
    return bad;
}

int main() {
    long bad = check<PleArgs>("k_ple_rows", k_ple_rows);
    bad += check<XplArgs>("xp_rows", xp_rows);
    return bad != 0;
}
"""


def cut(name, first, last):
    """The text of a kernel file from one struct to the next, as C++."""
    with open(os.path.join(HERE, "..", name)) as f:
        s = f.read()
    s = s[s.index(first):s.index(last)]
    s = re.sub(r"\[\[.*?\]\]", "", s)
    s = re.sub(r"\bthreadgroup (\w+ \w+\[)", r"static \1", s)
    return re.sub(r"\bconstant (\w+) &", r"const \1 &", s)


def main():
    src = SHIM + cut("kernels.metal", "struct PleArgs", "struct PmArgs") + cut("kernels_exact.metal", "struct XplArgs", "struct XpmArgs") + MAIN
    with tempfile.TemporaryDirectory() as d:
        c, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
        with open(c, "w") as f:
            f.write(src)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fno-strict-aliasing", "-w", "-o", exe, c], check=True)
        rc = subprocess.run([exe]).returncode
    print("ngram_kernels: %s" % ("FAILED" if rc else "ok"))
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
