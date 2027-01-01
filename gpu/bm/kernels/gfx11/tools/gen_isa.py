#!/usr/bin/env python3
"""Write kernels/gfx11/isa_ops.inc: one NASM macro per RDNA3 instruction the
gfx11 kernels use, named as LLVM spells it, from the table below.

Each macro emits the instruction through isa.inc's format macros and, under
-DISA_LIST, a record (offset, LLVM mnemonic, typed operands) to the section
.lst. tests/isa_check.py renders the records as LLVM assembly and compares
llvm-mc's bytes (gfx1100, gfx1101) with NASM's; tests/emu.py runs them.

The opcodes are the RDNA3 ISA guide's, checked by isa_check.py against
llvm-mc for every instruction of every kernel and of tests/isa_selftest.inc.
The builds and the tests run it (scripts/gpu/ops_gfx11.sh, tests/isarec.py): isa_ops.inc is in no commit.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "isa_ops.inc")

macros = []
samples = []


def sample(*lines):
    samples.extend(lines)


def rec(mn, items):
    body = ["%ifdef ISA_LIST", "    [section .lst]", "    dd %%p",
            '    db "%s", 0' % mn]
    body += ["    " + it for it in items]
    body += ["    db 0", "    __SECT__", "%endif"]
    return body


def macro(name, nargs, enc, mn, items, defaults=None):
    head = "%%macro %s %s" % (name, nargs)
    if defaults:
        head += " " + ", ".join(defaults)
    lines = [head, "%%p:"] + ["    " + e for e in enc] + rec(mn, items) + ["%endmacro"]
    macros.append("\n".join(lines))


def KV(a, w=1):
    return "_K 1, %s, %d, 0" % (a, w)


def KS(a, w=1):
    return "_K 2, %s, %d, 0" % (a, w)


def KSRC(a, w=1, mods="0"):
    return "_K 3, %s, %d, %s" % (a, w, mods)


def KI(a):
    return "_K 4, %s, 0, 0" % a


def KT(t):
    return '_KT "%s"' % t


def mods(neg, ab, i):
    """record modifiers of source i from the neg / abs masks"""
    return "((((%s) >> %d) & 1) | ((((%s) >> %d) & 1) << 1))" % (neg, i, ab, i)


# ------------------------------------------------------------------ SOP
def sop1(name, op, dw=1, sw=1):
    sample("%s s(4), s(6)" % name, "%s s(%d), k(3)" % (name, 8 if dw == 2 else 7))
    macro(name, 2, ["_SOP1 0x%02x, %%1, %%2" % op], name, [KS("%1", dw), KSRC("%2", sw)])


def sop2(name, op, dw=1, w0=1, w1=1):
    sample("%s s(4), s(6), s(8)" % name, "%s s(10), lit(0x12345), s(%d)" % (name, 12 if w1 == 2 else 7))
    macro(name, 3, ["_SOP2 0x%02x, %%1, %%2, %%3" % op], name,
          [KS("%1", dw), KSRC("%2", w0), KSRC("%3", w1)])


def sopc(name, op, w=1):
    sample("%s s(4), s(6)" % name, "%s s(%d), k(9)" % (name, 8 if w == 2 else 5))
    macro(name, 2, ["_SOPC 0x%02x, %%1, %%2" % op], name, [KSRC("%1", w), KSRC("%2", w)])


def sopk(name, op):
    sample("%s s(4), 0x1234" % name)
    macro(name, 2, ["_SOPK 0x%02x, %%1, %%2" % op], name, [KS("%1"), KI("((%2) & 0xffff)")])


def sopp(name, op, arg=None):
    sample({None: name, "imm": name + " 3", "br": name + " st_top"}[arg])
    if arg is None:
        macro(name, 0, ["_SOPP 0x%02x, 0" % op], name, [])
    elif arg == "imm":
        macro(name, 1, ["_SOPP 0x%02x, %%1" % op], name, [KI("%1")])
    elif arg == "br":
        macro(name, 1, ["_SOPP_BR 0x%02x, %%1" % op], name, ["_K 7, %1, 0, 0"])


def smem(name, op, dw):
    sample("%s s(16), s(0), 0x40" % name, "%s s(16), s(2), 0x4, 1" % name)
    macro(name, "3-4", ["_SMEM 0x%02x, %%1, %%2, %%3, %%4" % op], name,
          [KS("%1", dw), KS("%2", 2), KI("%3"), "%if %4", KT("glc"), "%endif"], ["0"])


# ------------------------------------------------------------------ VOP1/2/C
def vop1(name, op, dw=1, sw=1, sdst=False):
    if sdst:
        sample("%s s(4), v(2)" % name)
    else:
        sample("%s v(1), v(2)" % name, "%s v(3), s(4)" % name, "%s v(5), k(7)" % name)
    macro(name, 2, ["_VOP1 0x%02x, %%1, %%2" % op], name + "_e32",
          [(KS if sdst else KV)("%1", dw), KSRC("%2", sw)])


def vop2(name, op):
    sample("%s v(1), v(2), v(3)" % name, "%s v(4), s(5), v(6)" % name, "%s v(7), k(5), v(8)" % name,
           "%s v(9), lit(0x12345), v(10)" % name)
    macro(name, 3, ["_VOP2 0x%02x, %%1, %%2, %%3" % op], name + "_e32",
          [KV("%1"), KSRC("%2"), KV("%3")])


def vopc(name, op, w=1):
    sample("%s v(2), v(%d)" % (name, 3 if w == 1 else 6), "%s s(4), v(5)" % name)
    # writes VCC_LO (v_cmp) or EXEC_LO (v_cmpx)
    items = [KSRC("%1", w), KV("%2", w)]
    if not name.startswith("v_cmpx"):
        items = [KS("VCC")] + items
    macro(name, 2, ["_VOPC 0x%02x, %%1, %%2" % op], name + "_e32", items)


def vop3(name, op, nsrc, dw=1, sws=(1, 1, 1), mn=None, sdst=False):
    """VOP3: vdst, src0..src(n-1), [neg mask, abs mask, clamp]"""
    n = 1 + nsrc
    d = "s(4)" if sdst else ("v(2)" if dw == 2 else "v(1)")
    args = ["v(%d)" % (6 + 2 * i) for i in range(nsrc)]
    if name in ("v_writelane_b32",):
        args = ["s(5)", "k(3)"]
    if name in ("v_readlane_b32",):
        args = ["v(6)", "s(5)"]
    if name in ("v_permlane16_b32", "v_permlanex16_b32"):
        args = ["v(6)", "s(5)", "s(7)"]
    if name == "v_cndmask_b32_e64":
        args = ["v(6)", "v(8)", "s(5)"]
    sample("%s %s, %s" % (name, d, ", ".join(args)))
    if name in ("v_add_f64", "v_mul_f64", "v_fma_f64"):
        sample("%s %s, %s, 1, 2" % (name, d, ", ".join(args)), "%s %s, %s, 1" % (name, d, ", ".join(["s(4)"] + args[1:])))
    if "f32" in name and "cvt_i32" not in name and "class" not in name and "dpp" not in name and "frexp" not in name and name not in ("v_cvt_f32_i32_e64", "v_ldexp_f32"):
        sample("%s %s, %s, 1, %d" % (name, d, ", ".join(args), 1 if nsrc == 1 else 2))
    srcs = ["%%%d" % (i + 2) for i in range(nsrc)] + ["k(0)"] * (3 - nsrc)
    neg, ab, cl = "%%%d" % (n + 1), "%%%d" % (n + 2), "%%%d" % (n + 3)
    enc = ["_VOP3 0x%03x, %%1, %s, %s, %s, %s, %s, %s, 0" % (op, srcs[0], srcs[1], srcs[2], neg, ab, cl)]
    items = [(KS if sdst else KV)("%1", dw)]
    for i in range(nsrc):
        items.append(KSRC(srcs[i], sws[i], mods(neg, ab, i)))
    items += ["%%if %s" % cl, KT("clamp"), "%endif"]
    m = name if mn is None else mn
    macros.append("\n".join(["%%macro %s %d-%d 0, 0, 0" % (name, n, n + 3), "%%p:"]
                            + ["    " + e for e in enc] + rec(m, items) + ["%endmacro"]))


def vop3b(name, op, nsrc, dw=1, sws=(1, 1, 1)):
    """VOP3B: vdst, sdst, src0.., [neg]"""
    sample({"v_div_scale_f32": "v_div_scale_f32 v(1), VCC, v(2), v(2), v(3)",
            "v_add_co_u32": "v_add_co_u32 v(1), s(4), v(2), v(3)",
            "v_sub_co_u32": "v_sub_co_u32 v(1), VCC, v(2), s(3)",
            "v_mad_u64_u32": "v_mad_u64_u32 v(2), NUL, v(4), s(5), v(2)",
            "v_add_co_ci_u32_e64": "v_add_co_ci_u32_e64 v(1), s(4), v(2), k(0), s(5)"}[name])
    srcs = ["%%%d" % (i + 3) for i in range(nsrc)] + ["k(0)"] * (3 - nsrc)
    neg = "%%%d" % (nsrc + 3)
    enc = ["_VOP3B 0x%03x, %%1, %%2, %s, %s, %s, %s" % (op, srcs[0], srcs[1], srcs[2], neg)]
    items = [KV("%1", dw), KS("%2")]
    for i in range(nsrc):
        items.append(KSRC(srcs[i], sws[i], mods(neg, "0", i)))
    macros.append("\n".join(["%%macro %s %d-%d 0" % (name, nsrc + 2, nsrc + 3), "%%p:"]
                            + ["    " + e for e in enc] + rec(name, items) + ["%endmacro"]))


def vop3p(name, op, ws, opsel_hi=7):
    """VOP3P: vdst, src0, src1, src2, [neg_lo mask]"""
    if ws[0] == 8:
        sample("%s v(32), v(8), v(%d), v(32)%s" % (name, 8 + 8 * (ws[1] // 4 if ws[1] > 4 else 1), ", 3" if "iu8" in name else ""))
    else:
        sample("%s v(1), v(2), v(3), v(4)" % name)
        if "iu8" in name:
            sample("%s v(1), v(2), v(3), v(4), 1" % name)
    enc = ["_VOP3P 0x%02x, %%1, %%2, %%3, %%4, %%5, 0, 0, %d, 0" % (op, opsel_hi)]
    items = [KV("%1", ws[0]), KSRC("%2", ws[1]), KSRC("%3", ws[2]), KSRC("%4", ws[3]),
             "_K 8, %5, 0, 0"]
    macros.append("\n".join(["%%macro %s 4-5 0" % name, "%%p:"]
                            + ["    " + e for e in enc] + rec(name, items) + ["%endmacro"]))


def vop1_dpp(name, op):
    """name_dpp vdst, src0 (VGPR), ctrl, [flags]"""
    sample("%s_dpp v(1), v(2), DPP_ROW_XMASK(1)" % name, "%s_dpp v(1), v(2), DPP_QUAD(1, 0, 3, 2), DPP_BC" % name,
           "%s_dpp v(1), v(2), DPP_ROW_SHR(3), DPP_BC | DPP_FI" % name)
    enc = ["_VOP1_DPP 0x%02x, %%1" % op, "_DPPW %2, %3, %4, 0"]
    items = [KV("%1"), KV("%2"), "_K 9, %3, 0, %4"]
    macros.append("\n".join(["%%macro %s_dpp 3-4 0" % name, "%%p:"]
                            + ["    " + e for e in enc] + rec(name + "_dpp", items) + ["%endmacro"]))


def vop2_dpp(name, op):
    """name_dpp vdst, src0 (VGPR), vsrc1, ctrl, [flags]"""
    sample("%s_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)" % name, "%s_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC" % name)
    enc = ["_VOP2_DPP 0x%02x, %%1, %%3" % op, "_DPPW %2, %4, %5, 0"]
    items = [KV("%1"), KV("%2"), KV("%3"), "_K 9, %4, 0, %5"]
    macros.append("\n".join(["%%macro %s_dpp 4-5 0" % name, "%%p:"]
                            + ["    " + e for e in enc] + rec(name + "_dpp", items) + ["%endmacro"]))


def vop3_dpp(name, op, nsrc):
    """name_e64_dpp vdst, src0 (VGPR), src1.., ctrl, [neg mask, flags]"""
    sample("%s_e64_dpp v(1), %s, DPP_ROW_SHARE(2)" % (name, ", ".join("v(%d)" % (2 + i) for i in range(nsrc))),
           "%s_e64_dpp v(1), %s, DPP_ROW_XMASK(4), 1" % (name, ", ".join("v(%d)" % (2 + i) for i in range(nsrc))))
    srcs = ["%%%d" % (i + 2) for i in range(nsrc)] + ["k(0)"] * (3 - nsrc)
    ctrl = "%%%d" % (nsrc + 2)
    neg, fl = "%%%d" % (nsrc + 3), "%%%d" % (nsrc + 4)
    enc = ["_VOP3 0x%03x, %%1, 0xFA, %s, %s, %s, 0, 0, 0" % (op, srcs[1], srcs[2], neg),
           "_DPPW %%2, %s, %s, 0" % (ctrl, fl)]
    items = [KV("%1"), "_K 1, %2, 1, " + mods(neg, "0", 0)]
    for i in range(1, nsrc):
        items.append(KSRC(srcs[i], 1, mods(neg, "0", i)))
    items.append("_K 9, %s, 0, %s" % (ctrl, fl))
    macros.append("\n".join(["%%macro %s_e64_dpp %d-%d 0, 0" % (name, nsrc + 2, nsrc + 4), "%%p:"]
                            + ["    " + e for e in enc] + rec(name + "_e64_dpp", items) + ["%endmacro"]))


# ------------------------------------------------------------------ memory
def ds_load(name, op, w):
    sample("%s v(4), v(2), 64" % name, "%s v(4), v(2)" % name)
    macro(name, "2-3", ["_DS 0x%02x, %%1, %%2, 0, 0, (%%3) & 0xff, (%%3) >> 8" % op], name,
          [KV("%1", w), KV("%2"), "_K 6, %3, 0, 0"], ["0"])


def ds_store(name, op, w):
    sample("%s v(2), v(4), 8" % name, "%s v(2), v(4)" % name)
    macro(name, "2-3", ["_DS 0x%02x, 0, %%1, %%2, 0, (%%3) & 0xff, (%%3) >> 8" % op], name,
          [KV("%1"), KV("%2", w), "_K 6, %3, 0, 0"], ["0"])


def ds_load2(name, op, w):
    sample("%s v(4), v(2), 1, 2" % name)
    macro(name, 4, ["_DS 0x%02x, %%1, %%2, 0, 0, %%3, %%4" % op], name,
          [KV("%1", 2 * w), KV("%2"), "_K 10, %3, 0, 0", "_K 11, %4, 0, 0"])


def ds_store2(name, op, w):
    sample("%s v(2), v(4), v(5), 1, 2" % name)
    macro(name, 5, ["_DS 0x%02x, 0, %%1, %%2, %%3, %%4, %%5" % op], name,
          [KV("%1"), KV("%2", w), KV("%3", w), "_K 10, %4, 0, 0", "_K 11, %5, 0, 0"])


def ds_rtn2(name, op):
    """vdst, addr, data, [offset] (ds_bpermute_b32, ds_add_rtn_u32)"""
    sample("%s v(1), v(2), v(3)" % name)
    macro(name, "3-4", ["_DS 0x%02x, %%1, %%2, %%3, 0, (%%4) & 0xff, (%%4) >> 8" % op], name,
          [KV("%1"), KV("%2"), KV("%3"), "_K 6, %4, 0, 0"], ["0"])


def gload(name, op, w):
    """vdst, vaddr, saddr (NUL: vaddr is 64-bit), [offset, glc]"""
    sample("%s v(4), v(2), s(2), 16" % name, "%s v(4), v(2), NUL, -8" % name, "%s v(4), v(2), s(2), 0, 1" % name)
    macro(name, "3-5", ["_GLOBAL 0x%02x, %%1, %%2, 0, %%3, %%4, %%5" % op], name,
          [KV("%1", w), "%if (%3) == NUL", KV("%2", 2), KT("off"), "%else", KV("%2"), KS("%3", 2),
           "%endif", "_K 6, %4, 0, 0", "%if %5", KT("glc"), "%endif"], ["0", "0"])


def gstore(name, op, w):
    """vaddr, vdata, saddr (NUL: vaddr is 64-bit), [offset]"""
    sample("%s v(2), v(4), s(2), 4" % name, "%s v(2), v(4), NUL" % name)
    macro(name, "3-4", ["_GLOBAL 0x%02x, 0, %%1, %%2, %%3, %%4, 0" % op], name,
          ["%if (%3) == NUL", KV("%1", 2), KV("%2", w), KT("off"), "%else", KV("%1"), KV("%2", w),
           KS("%3", 2), "%endif", "_K 6, %4, 0, 0"], ["0"])


# =================================================================== table
for n, op in [("s_mov_b32", 0x00), ("s_not_b32", 0x1e), ("s_brev_b32", 0x04),
              ("s_and_saveexec_b32", 0x20), ("s_or_saveexec_b32", 0x22), ("s_bcnt1_i32_b32", 0x18)]:
    sop1(n, op)
sop1("s_mov_b64", 0x01, 2, 2)
for n, op in [("s_add_u32", 0x00), ("s_sub_u32", 0x01), ("s_add_i32", 0x02), ("s_sub_i32", 0x03),
              ("s_addc_u32", 0x04), ("s_subb_u32", 0x05), ("s_lshl_b32", 0x08), ("s_lshr_b32", 0x0a),
              ("s_ashr_i32", 0x0c), ("s_min_i32", 0x12), ("s_min_u32", 0x13), ("s_max_i32", 0x14),
              ("s_max_u32", 0x15), ("s_and_b32", 0x16), ("s_or_b32", 0x18), ("s_xor_b32", 0x1a),
              ("s_bfe_u32", 0x26), ("s_bfe_i32", 0x27), ("s_mul_i32", 0x2c), ("s_mul_hi_u32", 0x2d),
              ("s_cselect_b32", 0x30), ("s_lshl2_add_u32", 0x0f), ("s_lshl3_add_u32", 0x10),
              ("s_lshl4_add_u32", 0x11)]:
    sop2(n, op)
sop2("s_lshl_b64", 0x09, 2, 2, 1)
sop2("s_lshr_b64", 0x0b, 2, 2, 1)
sop2("s_cselect_b64", 0x31, 2, 2, 2)
sop2("s_and_b64", 0x17, 2, 2, 2)
for n, op in [("s_cmp_eq_i32", 0x00), ("s_cmp_lg_i32", 0x01), ("s_cmp_gt_i32", 0x02),
              ("s_cmp_ge_i32", 0x03), ("s_cmp_lt_i32", 0x04), ("s_cmp_le_i32", 0x05),
              ("s_cmp_eq_u32", 0x06), ("s_cmp_lg_u32", 0x07), ("s_cmp_gt_u32", 0x08),
              ("s_cmp_ge_u32", 0x09), ("s_cmp_lt_u32", 0x0a), ("s_cmp_le_u32", 0x0b),
              ("s_bitcmp0_b32", 0x0c), ("s_bitcmp1_b32", 0x0d)]:
    sopc(n, op)
sopc("s_cmp_eq_u64", 0x10, 2)
sopc("s_cmp_lg_u64", 0x11, 2)
sopk("s_movk_i32", 0x00)
sopp("s_endpgm", 0x30)
sopp("s_barrier", 0x3d)
sopp("s_nop", 0x00, "imm")
sopp("s_waitcnt", 0x09, "imm")
sopp("s_sleep", 0x03, "imm")
for n, op in [("s_branch", 0x20), ("s_cbranch_scc0", 0x21), ("s_cbranch_scc1", 0x22),
              ("s_cbranch_vccz", 0x23), ("s_cbranch_vccnz", 0x24), ("s_cbranch_execz", 0x25),
              ("s_cbranch_execnz", 0x26)]:
    sopp(n, op, "br")
for n, op, w in [("s_load_b32", 0, 1), ("s_load_b64", 1, 2), ("s_load_b128", 2, 4),
                 ("s_load_b256", 3, 8), ("s_load_b512", 4, 16)]:
    smem(n, op, w)

for n, op in [("v_nop", 0x00)]:
    macro(n, 0, ["dd 0x7E000000"], "v_nop", [])
for n, op in [("v_mov_b32", 0x01), ("v_cvt_f32_i32", 0x05), ("v_cvt_f32_u32", 0x06),
              ("v_cvt_u32_f32", 0x07), ("v_cvt_i32_f32", 0x08), ("v_cvt_f16_f32", 0x0a),
              ("v_cvt_f32_f16", 0x0b), ("v_cvt_f32_ubyte0", 0x11), ("v_cvt_f32_ubyte1", 0x12),
              ("v_cvt_f32_ubyte2", 0x13), ("v_cvt_f32_ubyte3", 0x14), ("v_fract_f32", 0x20),
              ("v_trunc_f32", 0x21), ("v_ceil_f32", 0x22), ("v_rndne_f32", 0x23),
              ("v_floor_f32", 0x24), ("v_exp_f32", 0x25), ("v_log_f32", 0x27), ("v_rcp_f32", 0x2a),
              ("v_rsq_f32", 0x2e), ("v_sqrt_f32", 0x33), ("v_not_b32", 0x37), ("v_bfrev_b32", 0x38),
              ("v_frexp_exp_i32_f32", 0x3f), ("v_frexp_mant_f32", 0x40)]:
    vop1(n, op)
vop1("v_readfirstlane_b32", 0x02, sdst=True)
for n, op in [("v_add_f32", 0x03), ("v_sub_f32", 0x04), ("v_subrev_f32", 0x05), ("v_mul_f32", 0x08),
              ("v_mul_i32_i24", 0x09), ("v_mul_u32_u24", 0x0b), ("v_min_f32", 0x0f),
              ("v_max_f32", 0x10), ("v_min_i32", 0x11), ("v_max_i32", 0x12), ("v_min_u32", 0x13),
              ("v_max_u32", 0x14), ("v_lshlrev_b32", 0x18), ("v_lshrrev_b32", 0x19),
              ("v_ashrrev_i32", 0x1a), ("v_and_b32", 0x1b), ("v_or_b32", 0x1c), ("v_xor_b32", 0x1d),
              ("v_add_nc_u32", 0x25), ("v_sub_nc_u32", 0x26), ("v_subrev_nc_u32", 0x27),
              ("v_fmac_f32", 0x2b), ("v_cvt_pk_rtz_f16_f32", 0x2f)]:
    vop2(n, op)
# v_cndmask_b32 vdst, src0, vsrc1: vcc ? vsrc1 : src0
macro("v_cndmask_b32", 3, ["_VOP2 0x01, %1, %2, %3"], "v_cndmask_b32_e32",
      [KV("%1"), KSRC("%2"), KV("%3"), KS("VCC")])
# v_add_co_ci_u32 vdst, src0, vsrc1 (carry in and out: vcc)
macro("v_add_co_ci_u32", 3, ["_VOP2 0x20, %1, %2, %3"], "v_add_co_ci_u32_e32",
      [KV("%1"), KS("VCC"), KSRC("%2"), KV("%3"), KS("VCC")])
macro("v_fmamk_f32", 4, ["_VOP2 0x2c, %1, %2, %4", "dd (%3) & 0xffffffff"], "v_fmamk_f32",
      [KV("%1"), KSRC("%2"), KI("((%3) & 0xffffffff)"), KV("%4")])
macro("v_fmaak_f32", 4, ["_VOP2 0x2d, %1, %2, %3", "dd (%4) & 0xffffffff"], "v_fmaak_f32",
      [KV("%1"), KSRC("%2"), KV("%3"), KI("((%4) & 0xffffffff)")])

CMP = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "lg": 5, "ge": 6, "o": 7, "u": 8, "nge": 9, "nlg": 10,
       "ngt": 11, "nle": 12, "neq": 13, "nlt": 14}
ICMP = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "ne": 5, "ge": 6}
for c, o in CMP.items():
    vopc("v_cmp_%s_f32" % c, 0x10 + o)
    vopc("v_cmpx_%s_f32" % c, 0x90 + o)
    vop3("v_cmp_%s_f32_e64" % c, 0x10 + o, 2, sdst=True)
for c, o in ICMP.items():
    for t, base in [("i32", 0x40), ("u32", 0x48)]:
        vopc("v_cmp_%s_%s" % (c, t), base + o)
        vopc("v_cmpx_%s_%s" % (c, t), 0x80 + base + o)
        vop3("v_cmp_%s_%s_e64" % (c, t), base + o, 2, sdst=True)
vopc("v_cmp_class_f32", 0x7e)
vop3("v_cmp_class_f32_e64", 0x07e, 2, sdst=True)

# binary64 (register pairs; an inline constant is a 64-bit one, a literal a value's high word)
for n, op, dw, sw in [("v_cvt_i32_f64", 0x03, 1, 2), ("v_cvt_f64_i32", 0x04, 2, 1), ("v_cvt_f32_f64", 0x0f, 1, 2),
                      ("v_cvt_f64_f32", 0x10, 2, 1), ("v_rndne_f64", 0x19, 2, 2), ("v_rcp_f64", 0x2f, 2, 2)]:
    vop1(n, op, dw, sw)
for n, op, ns in [("v_fma_f64", 0x214, 3), ("v_add_f64", 0x327, 2), ("v_mul_f64", 0x328, 2)]:
    vop3(n, op, ns, 2, (2, 2, 2))
vop3("v_ldexp_f64", 0x32b, 2, 2, (2, 1, 1))
for c, o in CMP.items():
    vopc("v_cmp_%s_f64" % c, 0x20 + o, 2)
    vop3("v_cmp_%s_f64_e64" % c, 0x20 + o, 2, 1, (2, 2, 1), sdst=True)

# VOP3 forms of VOP1 / VOP2 (modifiers, SGPR second operands)
for n, op in [("v_add_f32", 0x03), ("v_sub_f32", 0x04), ("v_mul_f32", 0x08), ("v_min_f32", 0x0f),
              ("v_max_f32", 0x10), ("v_min_i32", 0x11), ("v_max_i32", 0x12), ("v_lshlrev_b32", 0x18),
              ("v_lshrrev_b32", 0x19), ("v_and_b32", 0x1b), ("v_add_nc_u32", 0x25),
              ("v_sub_nc_u32", 0x26), ("v_mul_u32_u24", 0x0b)]:
    vop3(n + "_e64", 0x100 + op, 2)
vop3("v_cndmask_b32_e64", 0x101, 3)
for n, op in [("v_mov_b32", 0x01), ("v_cvt_f32_i32", 0x05), ("v_rndne_f32", 0x23),
              ("v_cvt_i32_f32", 0x08), ("v_rcp_f32", 0x2a), ("v_sqrt_f32", 0x33),
              ("v_cvt_f32_f16", 0x0b), ("v_cvt_f16_f32", 0x0a), ("v_exp_f32", 0x25)]:
    vop3(n + "_e64", 0x180 + op, 1)
for n, op, ns in [("v_fma_f32", 0x213, 3), ("v_bfe_u32", 0x210, 3), ("v_bfe_i32", 0x211, 3),
                  ("v_bfi_b32", 0x212, 3), ("v_alignbit_b32", 0x216, 3), ("v_alignbyte_b32", 0x217, 3),
                  ("v_min3_f32", 0x219, 3), ("v_min3_i32", 0x21a, 3), ("v_max3_f32", 0x21c, 3),
                  ("v_max3_i32", 0x21d, 3), ("v_med3_f32", 0x21f, 3), ("v_med3_i32", 0x220, 3),
                  ("v_div_fixup_f32", 0x227, 3), ("v_div_fmas_f32", 0x237, 3),
                  ("v_xor3_b32", 0x240, 3), ("v_perm_b32", 0x244, 3), ("v_lshl_add_u32", 0x246, 3),
                  ("v_add_lshl_u32", 0x247, 3), ("v_add3_u32", 0x255, 3), ("v_lshl_or_b32", 0x256, 3),
                  ("v_and_or_b32", 0x257, 3), ("v_or3_b32", 0x258, 3), ("v_mad_u32_u24", 0x20b, 3),
                  ("v_mad_i32_i24", 0x20a, 3), ("v_mul_lo_u32", 0x32c, 2), ("v_mul_hi_u32", 0x32d, 2),
                  ("v_ldexp_f32", 0x31c, 2), ("v_mbcnt_lo_u32_b32", 0x31f, 2),
                  ("v_bcnt_u32_b32", 0x31e, 2), ("v_permlane16_b32", 0x25b, 3),
                  ("v_permlanex16_b32", 0x25c, 3), ("v_pack_b32_f16", 0x311, 2)]:
    vop3(n, op, ns)
vop3("v_readlane_b32", 0x360, 2, sdst=True)
vop3("v_writelane_b32", 0x361, 2)
vop3("v_lshlrev_b64", 0x33c, 2, dw=2, sws=(1, 2, 1))
vop3b("v_div_scale_f32", 0x2fc, 3)
vop3b("v_add_co_u32", 0x300, 2)
vop3b("v_sub_co_u32", 0x301, 2)
vop3b("v_mad_u64_u32", 0x2fe, 3, dw=2, sws=(1, 1, 2))
# v_add_co_ci_u32_e64 vdst, sdst (carry out), src0, src1, src2 (carry in)
vop3b("v_add_co_ci_u32_e64", 0x120, 3)

vop3p("v_dot4_i32_iu8", 0x16, (1, 1, 1, 1))
vop3p("v_dot4_u32_u8", 0x17, (1, 1, 1, 1))
vop3p("v_dot2_f32_f16", 0x13, (1, 1, 1, 1))
vop3p("v_wmma_i32_16x16x16_iu8", 0x44, (8, 4, 4, 8))
vop3p("v_wmma_f32_16x16x16_f16", 0x40, (8, 8, 8, 8))

vop1_dpp("v_mov_b32", 0x01)
for n, op in [("v_add_f32", 0x03), ("v_mul_f32", 0x08), ("v_max_f32", 0x10), ("v_min_f32", 0x0f),
              ("v_max_i32", 0x12), ("v_max_u32", 0x14), ("v_add_nc_u32", 0x25),
              ("v_min_u32", 0x13), ("v_cndmask_b32", 0x01)]:
    vop2_dpp(n, op)
vop3_dpp("v_fma_f32", 0x213, 3)
vop3_dpp("v_mul_f32", 0x108, 2)

for n, op, w in [("ds_load_b32", 0x36, 1), ("ds_load_b64", 0x76, 2), ("ds_load_b128", 0xff, 4),
                 ("ds_load_u8", 0x3a, 1), ("ds_load_i8", 0x39, 1), ("ds_load_u16", 0x3c, 1)]:
    ds_load(n, op, w)
for n, op, w in [("ds_store_b32", 0x0d, 1), ("ds_store_b64", 0x4d, 2), ("ds_store_b128", 0xdf, 4),
                 ("ds_store_b8", 0x1e, 1), ("ds_store_b16", 0x1f, 1), ("ds_add_u32", 0x00, 1),
                 ("ds_add_f32", 0x15, 1)]:
    ds_store(n, op, w)
ds_load2("ds_load_2addr_b32", 0x37, 1)
ds_store2("ds_store_2addr_b32", 0x0e, 1)
ds_rtn2("ds_bpermute_b32", 0xb3)
ds_rtn2("ds_add_rtn_u32", 0x20)
ds_load("ds_swizzle_b32", 0x35, 1)
for n, op, w in [("global_load_u8", 0x10, 1), ("global_load_i8", 0x11, 1), ("global_load_u16", 0x12, 1),
                 ("global_load_i16", 0x13, 1), ("global_load_b32", 0x14, 1),
                 ("global_load_b64", 0x15, 2), ("global_load_b96", 0x16, 3),
                 ("global_load_b128", 0x17, 4)]:
    gload(n, op, w)
for n, op, w in [("global_store_b8", 0x18, 1), ("global_store_b16", 0x19, 1),
                 ("global_store_b32", 0x1a, 1), ("global_store_b64", 0x1b, 2),
                 ("global_store_b96", 0x1c, 3), ("global_store_b128", 0x1d, 4),
                 ("global_atomic_add_u32", 0x35, 1)]:
    gstore(n, op, w)

with open(OUT + ".%d" % os.getpid(), "w") as f:
    f.write("; kernels/gfx11/isa_ops.inc - written by tools/gen_isa.py; do not edit.\n")
    f.write("; One macro per instruction (isa.inc explains the operands and records).\n")
    for m in macros:
        f.write(m + "\n")
SELF = os.path.join(HERE, "..", "tests", "isa_selftest.inc")
with open(SELF + ".%d" % os.getpid(), "w") as f:
    f.write("; kernels/gfx11/tests/isa_selftest.inc - written by tools/gen_isa.py: every\n")
    f.write("; instruction macro at least once (tests/isa_check.py compares it with llvm-mc)\n")
    f.write("st_top:\n")
    for ln in samples:
        f.write("    " + ln + "\n")
    f.write("    v_fmamk_f32 v(1), v(2), 0x3f000001, v(3)\n    v_fmaak_f32 v(1), s(2), v(3), 0x3f000001\n")
    f.write("    v_cndmask_b32 v(1), s(2), v(3)\n    v_add_co_ci_u32 v(1), k(0), v(2)\n    v_nop\n")
for p in OUT, SELF:                             # (whole at once: several builds can run side by side)
    os.replace("%s.%d" % (p, os.getpid()), p)
print("wrote %s: %d instructions" % (os.path.relpath(OUT), len(macros)))
