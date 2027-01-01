#!/usr/bin/env python3
"""test_attnkv.py -- the prompt attention of gpu/bm/kernels/sm86/attn_kv.inc
on xemu against upstream's k_causal_gqa_hmma_batch_f16, bit for bit.

  static     no fixed-latency result read too soon, no scoreboard waited on
             too soon, on every path of the image (audit_exact.py's pass)
  k_atk_q8   the int8 rows and their scales
  k_atk_f16p the FP16 rows
  k_atk_f32  the FP32 rows, against k_causal_gqa_hmma_batch_f16_outf32 of
             upstream's Qwen3-MoE engine
             for chunks that end inside a tile of 16 rows and start anywhere,
             K/V heads with 1, 2, 3, 4, 7 and 8 heads, CTAs in either order.
             The cache holds NaN past the chunk's last token: a lane that
             read it would show.

1 / x and 2^x are within 2 units in the last place here, by a rule that
depends on x alone, so that both kernels see the same function, as on a GPU.
Any hazard fails. Needs nasm, numpy; exit status 1 on a failure."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
os.environ.setdefault("XEMU_COLLECT", "1")
import xemu  # noqa: E402

SM86 = os.path.join(ROOT, "00-engine", "kernels", "sm86")
PREFILL = [os.path.join(SM86, d, "kernels_prefill_sm86.asm") for d in ("dense", "multi-arch/base_kernels")]
NAMES = ("k_atk_q8", "k_atk_f16p", "k_atk_f32")
MINE = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86", "attn_kv.inc")
HD = 128


def mufu(self, w, a, g):
    x = self.F(w, a[3]).astype(np.float64)
    x = np.where((np.abs(x) < 2.0 ** -126) & (x != 0), np.copysign(0.0, x), x)
    with np.errstate(all="ignore"):
        y = {4: lambda v: 1.0 / v, 2: np.exp2}[a[1]](x).astype(np.float32)
    ulp = ((self.R(w, a[3]).astype(np.uint64) * 2654435761 >> 13) % 5).astype(np.int32) - 2
    self.setr(w, a[2], (y.view(np.int32) + np.where(np.isfinite(y) & (y != 0), ulp, 0)).view(np.uint32), g)


xemu.Cta.xS_MUFU = mufu


def upstream(path):
    """upstream's batched tensor-core attention, cut out of its file"""
    s = open(path).read()
    addr = s[s.index("%macro HMMA_B_ADDRESS 6"):] if "%macro HMMA_B_ADDRESS 6" in s else "%endmacro"
    a = s.index("%define F32_NEG_1E20")
    b = s.index("; PREFILL KERNEL 8")
    text = ("%define F32_127 0x42fe0000\n%define F32_INV_127 0x3c010204\n%define F32_ZERO 0\n%define F32_LOG2E 0x3fb8aa3b\n"
            "%macro S_PAD_256 0\nalign 256\n%endmacro\n" + (addr[:addr.index("%endmacro") + 10] if len(addr) > 9 else "") + s[a:s.rindex("%endrep", a, b) + 8])
    code, syms = xemu.assemble(text)
    return xemu.Kernels(code, syms, xemu.MACRO_FILES + [path])


def mine():
    code, syms = xemu.assemble('%%include "%s"\n' % MINE)
    return code, syms, xemu.Kernels(code, syms, xemu.MACRO_FILES + [MINE])


def case(old, new, B, start, nkv, g, form):
    """one chunk through both -> the same bytes?"""
    old, half = old[form == 2], int(form > 0)
    r = np.random.default_rng(1000 * B + start)
    nh, seq, Bp = nkv * g, (start + B + 31) // 16 * 16, (B + 63) // 64 * 64
    mem = xemu.Memory()
    cache = r.standard_normal((2, nkv, seq, HD)).astype(np.float16)
    cache[:, :, start + B:] = np.nan
    qkvd = (nh + 2 * nkv) * HD
    qkv = mem.put((r.standard_normal((B, qkvd)) * 3).astype(np.float32))
    K, V = mem.put(cache[0]), mem.put(cache[1])
    st = np.zeros(16, np.uint32)
    st[4], st[5] = B, start
    state, out, c = mem.put(st), [], (g + 1) // 2
    pair = 1 if g & 1 else 2
    size = Bp * nh * HD * (1, 2, 4)[form]
    for k, name, grid in ((old, "k_causal_gqa_hmma_batch_f16" + ("", "_outf16", "_outf32")[form], nh // pair),
                          (new, NAMES[form], nkv * c)):
        rows, scales = mem.zeros(size, 0x55), mem.zeros(Bp * nh * HD // 8, 0x55)
        p = (xemu.Params().q(0x160, rows).q(0x168, 0 if half else scales).q(0x170, qkv).q(0x178, K).q(0x180, V)
             .q(0x188, state).d(0x190, qkvd).d(0x194, nh * HD).d(0x198, seq * HD * 2).d(0x19c, (65535 + g) // g)
             .f(0x1a0, HD ** -0.5).d(0x1a4, pair).d(0x1a8, (65535 + c) // c).d(0x1ac, c).d(0x1b0, g))
        ctas = [(x, y, 0) for y in range((B + 15) // 16) for x in range(grid)]
        k.launch(name, (grid, (B + 15) // 16, 1), 64, p.bytes(), mem, shmem=0x4000,
                 ctas=ctas[::-1] if k is new else ctas, audit=k is new)
        out.append(bytes(mem.read(rows, size)) + bytes(mem.read(scales, Bp * nh * HD // 8)))
    ok = out[0] == out[1] and len(set(out[0])) > 200
    print("%s %-10s B %2d from %3d, %d K/V head%s with %d: bit for bit" % (
        "PASS" if ok else "FAIL", NAMES[form], B, start, nkv, "s" * (nkv > 1), g), flush=True)
    return ok


def static():
    sys.path[:0] = [HERE, os.path.join(ROOT, "00-engine", "tools", "sass-toolchain")]
    import sm86_emu as emu
    import audit_exact
    emu.INT_LAT = 6
    emu.INT_OPS = tuple(emu.INT_OPS) + ("S_FMAX", "S_FMIN")
    code, syms = xemu.assemble('%%include "%s"\n' % MINE)
    k = emu.Kernels(code, syms, emu.MACRO_FILES + [MINE], collect=True)
    bad = sorted(set(audit_exact.static(k) + audit_exact.static_ctrl(k)))
    for _, line in bad:
        print("STATIC", line)
    print("%s static: %d instructions, %d faults" % ("PASS" if not bad else "FAIL", len(k.code), len(bad)))
    return not bad


def main():
    ok = static()
    old, new = [upstream(p) for p in PREFILL], mine()[2]
    for B, start, nkv, g, form in ((33, 0, 2, 2, 0), (48, 100, 1, 4, 0), (40, 70, 2, 7, 0), (47, 5, 1, 3, 0), (33, 17, 1, 1, 0),
                                   (64, 210, 1, 8, 0), (50, 31, 1, 2, 1), (35, 64, 1, 7, 1),
                                   (33, 0, 1, 8, 2), (46, 21, 2, 4, 2), (40, 9, 1, 3, 2), (33, 3, 1, 2, 1), (34, 16, 1, 4, 1), (51, 2, 1, 2, 1)):
        ok &= case(old, new, B, start, nkv, g, form)
    hazards = sorted(str(v) for v in xemu.HAZARDS.values())
    for h in hazards[:20]:
        print("HAZARD", h)
    print("test_attnkv: " + ("ok" if ok and not hazards else "FAIL"))
    return 0 if ok and not hazards else 1


if __name__ == "__main__":
    sys.exit(main())
