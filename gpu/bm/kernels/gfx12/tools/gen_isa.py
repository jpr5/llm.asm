#!/usr/bin/env python3
"""Write kernels/gfx12/isa_ops.inc: one NASM macro per RDNA4 (gfx12:
gfx1201) instruction the gfx12 pack uses, with the gfx11 pack's macro names
and operand forms, so kernels written for gfx11 that use only what both have
assemble for gfx12 unchanged. (The generator is gfx10's, tools/gen_isa.py
there, with gfx12's opcodes; isa.inc's _HZ_* hooks are empty on gfx12.)

Each macro emits gfx12 machine code through isa.inc's formats and under
-DISA_LIST writes a record in gfx11's spelling (so kernels/gfx11/tests/emu.py
runs it). tests/isa_check.py renders the records in gfx12's spelling and
compares llvm-mc -mcpu=gfx1201's bytes with NASM's.

OP maps each record's mnemonic to its gfx12 opcode in that format (read off
llvm-mc -mcpu=gfx1201 for every macro; most are gfx11's; checked by
isa_check.py for every instruction of every kernel and the self-test).
The builds and the tests run it (scripts/gpu/ops_gfx12.sh, tests/isarec12.py): isa_ops.inc is in no commit.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "isa_ops.inc")

OP = {
    "s_mov_b32": 0x0, "s_not_b32": 0x1e, "s_brev_b32": 0x4, "s_and_saveexec_b32": 0x20,
    "s_or_saveexec_b32": 0x22, "s_bcnt1_i32_b32": 0x18, "s_mov_b64": 0x1, "s_add_u32": 0x0,
    "s_sub_u32": 0x1, "s_add_i32": 0x2, "s_sub_i32": 0x3, "s_addc_u32": 0x4, "s_subb_u32": 0x5,
    "s_lshl_b32": 0x8, "s_lshr_b32": 0xa, "s_ashr_i32": 0xc, "s_min_i32": 0x12, "s_min_u32": 0x13,
    "s_max_i32": 0x14, "s_max_u32": 0x15, "s_and_b32": 0x16, "s_or_b32": 0x18, "s_xor_b32": 0x1a,
    "s_bfe_u32": 0x26, "s_bfe_i32": 0x27, "s_mul_i32": 0x2c, "s_mul_hi_u32": 0x2d, "s_cselect_b32": 0x30,
    "s_lshl2_add_u32": 0xf, "s_lshl3_add_u32": 0x10, "s_lshl4_add_u32": 0x11, "s_lshl_b64": 0x9,
    "s_lshr_b64": 0xb, "s_cselect_b64": 0x31, "s_and_b64": 0x17, "s_cmp_eq_i32": 0x0, "s_cmp_lg_i32": 0x1,
    "s_cmp_gt_i32": 0x2, "s_cmp_ge_i32": 0x3, "s_cmp_lt_i32": 0x4, "s_cmp_le_i32": 0x5,
    "s_cmp_eq_u32": 0x6, "s_cmp_lg_u32": 0x7, "s_cmp_gt_u32": 0x8, "s_cmp_ge_u32": 0x9,
    "s_cmp_lt_u32": 0xa, "s_cmp_le_u32": 0xb, "s_bitcmp0_b32": 0xc, "s_bitcmp1_b32": 0xd,
    "s_cmp_eq_u64": 0x10, "s_cmp_lg_u64": 0x11, "s_movk_i32": 0x0, "s_endpgm": 0x30, "s_nop": 0x0,
    "s_waitcnt": 0x9, "s_sleep": 0x3, "s_branch": 0x20, "s_cbranch_scc0": 0x21, "s_cbranch_scc1": 0x22,
    "s_cbranch_vccz": 0x23, "s_cbranch_vccnz": 0x24, "s_cbranch_execz": 0x25, "s_cbranch_execnz": 0x26,
    "s_load_b32": 0x0, "s_load_b64": 0x0, "s_load_b128": 0x0, "s_load_b256": 0x0, "s_load_b512": 0x0,
    "v_mov_b32_e32": 0x1, "v_cvt_f32_i32_e32": 0x5, "v_cvt_f32_u32_e32": 0x6, "v_cvt_u32_f32_e32": 0x7,
    "v_cvt_i32_f32_e32": 0x8, "v_cvt_f32_ubyte0_e32": 0x11, "v_cvt_f32_ubyte1_e32": 0x12,
    "v_cvt_f32_ubyte2_e32": 0x13, "v_cvt_f32_ubyte3_e32": 0x14, "v_fract_f32_e32": 0x20,
    "v_trunc_f32_e32": 0x21, "v_ceil_f32_e32": 0x22, "v_rndne_f32_e32": 0x23, "v_floor_f32_e32": 0x24,
    "v_exp_f32_e32": 0x25, "v_log_f32_e32": 0x27, "v_rcp_f32_e32": 0x2a, "v_rsq_f32_e32": 0x2e,
    "v_sqrt_f32_e32": 0x33, "v_not_b32_e32": 0x37, "v_bfrev_b32_e32": 0x38,
    "v_frexp_exp_i32_f32_e32": 0x3f, "v_frexp_mant_f32_e32": 0x40, "v_readfirstlane_b32_e32": 0x2,
    "v_add_f32_e32": 0x3, "v_sub_f32_e32": 0x4, "v_subrev_f32_e32": 0x5, "v_mul_f32_e32": 0x8,
    "v_mul_i32_i24_e32": 0x9, "v_mul_u32_u24_e32": 0xb, "v_min_f32_e32": 0x15, "v_max_f32_e32": 0x16,
    "v_min_i32_e32": 0x11, "v_max_i32_e32": 0x12, "v_min_u32_e32": 0x13, "v_max_u32_e32": 0x14,
    "v_lshlrev_b32_e32": 0x18, "v_lshrrev_b32_e32": 0x19, "v_ashrrev_i32_e32": 0x1a, "v_and_b32_e32": 0x1b,
    "v_or_b32_e32": 0x1c, "v_xor_b32_e32": 0x1d, "v_add_nc_u32_e32": 0x25, "v_sub_nc_u32_e32": 0x26,
    "v_subrev_nc_u32_e32": 0x27, "v_fmac_f32_e32": 0x2b, "v_cvt_pk_rtz_f16_f32_e32": 0x2f,
    "v_cmp_lt_f32_e32": 0x11, "v_cmpx_lt_f32_e32": 0x91, "v_cmp_lt_f32_e64": 0x11,
    "v_cmp_eq_f32_e32": 0x12, "v_cmpx_eq_f32_e32": 0x92, "v_cmp_eq_f32_e64": 0x12,
    "v_cmp_le_f32_e32": 0x13, "v_cmpx_le_f32_e32": 0x93, "v_cmp_le_f32_e64": 0x13,
    "v_cmp_gt_f32_e32": 0x14, "v_cmpx_gt_f32_e32": 0x94, "v_cmp_gt_f32_e64": 0x14,
    "v_cmp_lg_f32_e32": 0x15, "v_cmpx_lg_f32_e32": 0x95, "v_cmp_lg_f32_e64": 0x15,
    "v_cmp_ge_f32_e32": 0x16, "v_cmpx_ge_f32_e32": 0x96, "v_cmp_ge_f32_e64": 0x16, "v_cmp_o_f32_e32": 0x17,
    "v_cmpx_o_f32_e32": 0x97, "v_cmp_o_f32_e64": 0x17, "v_cmp_u_f32_e32": 0x18, "v_cmpx_u_f32_e32": 0x98,
    "v_cmp_u_f32_e64": 0x18, "v_cmp_nge_f32_e32": 0x19, "v_cmpx_nge_f32_e32": 0x99,
    "v_cmp_nge_f32_e64": 0x19, "v_cmp_nlg_f32_e32": 0x1a, "v_cmpx_nlg_f32_e32": 0x9a,
    "v_cmp_nlg_f32_e64": 0x1a, "v_cmp_ngt_f32_e32": 0x1b, "v_cmpx_ngt_f32_e32": 0x9b,
    "v_cmp_ngt_f32_e64": 0x1b, "v_cmp_nle_f32_e32": 0x1c, "v_cmpx_nle_f32_e32": 0x9c,
    "v_cmp_nle_f32_e64": 0x1c, "v_cmp_neq_f32_e32": 0x1d, "v_cmpx_neq_f32_e32": 0x9d,
    "v_cmp_neq_f32_e64": 0x1d, "v_cmp_nlt_f32_e32": 0x1e, "v_cmpx_nlt_f32_e32": 0x9e,
    "v_cmp_nlt_f32_e64": 0x1e, "v_cmp_lt_i32_e32": 0x41, "v_cmpx_lt_i32_e32": 0xc1,
    "v_cmp_lt_i32_e64": 0x41, "v_cmp_lt_u32_e32": 0x49, "v_cmpx_lt_u32_e32": 0xc9,
    "v_cmp_lt_u32_e64": 0x49, "v_cmp_eq_i32_e32": 0x42, "v_cmpx_eq_i32_e32": 0xc2,
    "v_cmp_eq_i32_e64": 0x42, "v_cmp_eq_u32_e32": 0x4a, "v_cmpx_eq_u32_e32": 0xca,
    "v_cmp_eq_u32_e64": 0x4a, "v_cmp_le_i32_e32": 0x43, "v_cmpx_le_i32_e32": 0xc3,
    "v_cmp_le_i32_e64": 0x43, "v_cmp_le_u32_e32": 0x4b, "v_cmpx_le_u32_e32": 0xcb,
    "v_cmp_le_u32_e64": 0x4b, "v_cmp_gt_i32_e32": 0x44, "v_cmpx_gt_i32_e32": 0xc4,
    "v_cmp_gt_i32_e64": 0x44, "v_cmp_gt_u32_e32": 0x4c, "v_cmpx_gt_u32_e32": 0xcc,
    "v_cmp_gt_u32_e64": 0x4c, "v_cmp_ne_i32_e32": 0x45, "v_cmpx_ne_i32_e32": 0xc5,
    "v_cmp_ne_i32_e64": 0x45, "v_cmp_ne_u32_e32": 0x4d, "v_cmpx_ne_u32_e32": 0xcd,
    "v_cmp_ne_u32_e64": 0x4d, "v_cmp_ge_i32_e32": 0x46, "v_cmpx_ge_i32_e32": 0xc6,
    "v_cmp_ge_i32_e64": 0x46, "v_cmp_ge_u32_e32": 0x4e, "v_cmpx_ge_u32_e32": 0xce,
    "v_cmp_ge_u32_e64": 0x4e, "v_cmp_class_f32_e32": 0x7e, "v_cmp_class_f32_e64": 0x7e,
    "v_add_f32_e64": 0x103, "v_sub_f32_e64": 0x104, "v_mul_f32_e64": 0x108, "v_min_f32_e64": 0x115,
    "v_max_f32_e64": 0x116, "v_min_i32_e64": 0x111, "v_max_i32_e64": 0x112, "v_lshlrev_b32_e64": 0x118,
    "v_lshrrev_b32_e64": 0x119, "v_and_b32_e64": 0x11b, "v_add_nc_u32_e64": 0x125,
    "v_sub_nc_u32_e64": 0x126, "v_mul_u32_u24_e64": 0x10b, "v_cndmask_b32_e64": 0x101,
    "v_mov_b32_e64": 0x181, "v_cvt_f32_i32_e64": 0x185, "v_rndne_f32_e64": 0x1a3,
    "v_cvt_i32_f32_e64": 0x188, "v_rcp_f32_e64": 0x1aa, "v_sqrt_f32_e64": 0x1b3, "v_exp_f32_e64": 0x1a5,
    "v_fma_f32": 0x213, "v_bfe_u32": 0x210, "v_bfe_i32": 0x211, "v_bfi_b32": 0x212,
    "v_alignbit_b32": 0x216, "v_alignbyte_b32": 0x217, "v_min3_f32": 0x229, "v_min3_i32": 0x21a,
    "v_max3_f32": 0x22a, "v_max3_i32": 0x21d, "v_med3_f32": 0x231, "v_med3_i32": 0x220,
    "v_div_fixup_f32": 0x227, "v_div_fmas_f32": 0x237, "v_xor3_b32": 0x240, "v_perm_b32": 0x244,
    "v_lshl_add_u32": 0x246, "v_add_lshl_u32": 0x247, "v_add3_u32": 0x255, "v_lshl_or_b32": 0x256,
    "v_and_or_b32": 0x257, "v_or3_b32": 0x258, "v_mad_u32_u24": 0x20b, "v_mad_i32_i24": 0x20a,
    "v_mul_lo_u32": 0x32c, "v_mul_hi_u32": 0x32d, "v_ldexp_f32": 0x31c, "v_mbcnt_lo_u32_b32": 0x31f,
    "v_bcnt_u32_b32": 0x31e, "v_permlane16_b32": 0x25b, "v_permlanex16_b32": 0x25c,
    "v_pack_b32_f16": 0x311, "v_readlane_b32": 0x360, "v_writelane_b32": 0x361, "v_lshlrev_b64": 0x11f,
    "v_div_scale_f32": 0x2fc, "v_add_co_u32": 0x300, "v_sub_co_u32": 0x301, "v_mad_u64_u32": 0x2fe,
    "v_add_co_ci_u32_e64": 0x120, "v_dot4_i32_iu8": 0x16, "v_dot4_u32_u8": 0x17, "v_dot2_f32_f16": 0x13,
    "v_mov_b32_dpp": 0x1, "v_add_f32_dpp": 0x3, "v_mul_f32_dpp": 0x8, "v_max_f32_dpp": 0x16,
    "v_min_f32_dpp": 0x15, "v_max_i32_dpp": 0x12, "v_max_u32_dpp": 0x14, "v_add_nc_u32_dpp": 0x25,
    "v_min_u32_dpp": 0x13, "v_cndmask_b32_dpp": 0x1, "v_fma_f32_e64_dpp": 0x213,
    "v_mul_f32_e64_dpp": 0x108, "ds_load_b32": 0x36, "ds_load_b64": 0x76, "ds_load_b128": 0xff,
    "ds_load_u8": 0x3a, "ds_load_i8": 0x39, "ds_load_u16": 0x3c, "ds_store_b32": 0xd, "ds_store_b64": 0x4d,
    "ds_store_b128": 0xdf, "ds_store_b8": 0x1e, "ds_store_b16": 0x1f, "ds_add_u32": 0x0,
    "ds_add_f32": 0x15, "ds_load_2addr_b32": 0x37, "ds_store_2addr_b32": 0xe, "ds_bpermute_b32": 0xb3,
    "ds_swizzle_b32": 0x35, "global_load_u8": 0x0, "global_load_i8": 0x0, "global_load_u16": 0x0,
    "global_load_i16": 0x0, "global_load_b32": 0x0, "global_load_b64": 0x0, "global_load_b96": 0x0,
    "global_load_b128": 0x0, "global_store_b8": 0x0, "global_store_b16": 0x0, "global_store_b32": 0x0,
    "global_store_b64": 0x0, "global_store_b96": 0x0, "global_store_b128": 0x0,
    "global_atomic_add_u32": 0x0, "v_fmamk_f32": 0x2c, "v_fmaak_f32": 0x2d, "v_cndmask_b32_e32": 0x1,
    "v_add_co_ci_u32_e32": 0x20, "v_nop": 0x0, "v_cvt_f16_f32_e32": 0xa, "v_cvt_f32_f16_e32": 0xb,
    "v_cvt_f32_f16_e64": 0x18b,
}
for n, o in [("s_load_b32", 0), ("s_load_b64", 1), ("s_load_b128", 2), ("s_load_b256", 3), ("s_load_b512", 4),
             ("global_load_u8", 0x10), ("global_load_i8", 0x11), ("global_load_u16", 0x12), ("global_load_i16", 0x13),
             ("global_load_b32", 0x14), ("global_load_b64", 0x15), ("global_load_b96", 0x16), ("global_load_b128", 0x17),
             ("global_store_b8", 0x18), ("global_store_b16", 0x19), ("global_store_b32", 0x1a), ("global_store_b64", 0x1b),
             ("global_store_b96", 0x1c), ("global_store_b128", 0x1d), ("global_atomic_add_u32", 0x35),
             ("v_fmac_f32_dpp", 0x2b)]:
    OP[n] = o                       # SMEM, VGLOBAL (formats changed, opcodes gfx11's); v_fmac_f32's DPP form
CMP = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "lg": 5, "ge": 6, "o": 7, "u": 8, "nge": 9, "nlg": 10,
       "ngt": 11, "nle": 12, "neq": 13, "nlt": 14}
ICMP = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "ne": 5, "ge": 6}

macros = []
samples = []


def sample(*lines):
    samples.extend(lines)


def rec(mn, items):
    body = ["%ifdef ISA_LIST", "    [section .lst]", "    dd %%p", '    db "%s", 0' % mn]
    body += ["    " + it for it in items]
    body += ["    db 0", "    __SECT__", "%endif"]
    return body


def macro(name, nargs, enc, mn, items, defaults=None, pre=(), post=()):
    head = "%%macro %s %s" % (name, nargs)
    if defaults:
        head += " " + ", ".join(defaults)
    lines = [head] + ["    " + p for p in pre] + ["%%p:"] + ["    " + e for e in enc] + rec(mn, items)
    lines += ["    " + p for p in post] + ["%endmacro"]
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
    return "((((%s) >> %d) & 1) | ((((%s) >> %d) & 1) << 1))" % (neg, i, ab, i)


def op(mn):
    return OP[mn]


EXEC_READERS = ("s_and_saveexec_b32", "s_or_saveexec_b32")


# ------------------------------------------------------------------ SOP
def sop1(name, dw=1, sw=1):
    sample("%s s(4), s(6)" % name, "%s s(%d), k(3)" % (name, 8 if dw == 2 else 7))
    rex = "1" if name in EXEC_READERS else "((%2) == EXEC)"
    macro(name, 2, ["_SOP1 0x%02x, %%1, %%2" % op(name)], name, [KS("%1", dw), KSRC("%2", sw)],
          pre=["_HZ_SALU %%1, %d, %s" % (dw, rex)])


def sop2(name, dw=1, w0=1, w1=1):
    sample("%s s(4), s(6), s(8)" % name, "%s s(10), lit(0x12345), s(%d)" % (name, 12 if w1 == 2 else 7))
    macro(name, 3, ["_SOP2 0x%02x, %%1, %%2, %%3" % op(name)], name,
          [KS("%1", dw), KSRC("%2", w0), KSRC("%3", w1)],
          pre=["_HZ_SALU %%1, %d, ((%%2) == EXEC || (%%3) == EXEC)" % dw])


def sopc(name, w=1):
    sample("%s s(4), s(6)" % name, "%s s(%d), k(9)" % (name, 8 if w == 2 else 5))
    macro(name, 2, ["_SOPC 0x%02x, %%1, %%2" % op(name)], name, [KSRC("%1", w), KSRC("%2", w)],
          pre=["_HZ_SALU -1, 0, ((%1) == EXEC || (%2) == EXEC)"])


def sopk(name):
    sample("%s s(4), 0x1234" % name)
    macro(name, 2, ["_SOPK 0x%02x, %%1, %%2" % op(name)], name, [KS("%1"), KI("((%2) & 0xffff)")],
          pre=["_HZ_SALU %1, 1, 0"])


def sopp(name, arg=None):
    sample({None: name, "imm": name + " 3", "br": name + " st_top"}[arg])
    o = op(name)
    if arg is None:
        macro(name, 0, ["_SOPP 0x%02x, 0" % o], name, [])
    elif arg == "imm":
        macro(name, 1, ["_SOPP 0x%02x, %%1" % o], name, [KI("%1")])
    elif arg == "br":
        macro(name, 1, ["_SOPP_BR 0x%02x, %%1" % o], name, ["_K 7, %1, 0, 0"], pre=["_HZ_BR"])


def smem(name, dw):
    sample("%s s(16), s(0), 0x40" % name, "%s s(16), s(2), 0x4, 1" % name)
    macro(name, "3-4", ["_SMEM 0x%02x, %%1, %%2, %%3, %%4" % op(name)], name,
          [KS("%1", dw), KS("%2", 2), KI("%3"), "%if %4", KT("glc"), "%endif"], ["0"],
          pre=["_HZ_SMEM %%1, %d, %%2" % dw])


# ------------------------------------------------------------------ VOP1/2/C
def vop1(name, dw=1, sw=1, sdst=False):
    if sdst:
        sample("%s s(4), v(2)" % name)
    else:
        sample("%s v(1), v(2)" % name, "%s v(3), s(4)" % name, "%s v(5), k(7)" % name)
    macro(name, 2, ["_VOP1 0x%02x, %%1, %%2" % op(name + "_e32")], name + "_e32",
          [(KS if sdst else KV)("%1", dw), KSRC("%2", sw)],
          pre=["_HZ_VALU %s, 1" % ("%1" if sdst else "-1")])


def vop2(name):
    sample("%s v(1), v(2), v(3)" % name, "%s v(4), s(5), v(6)" % name, "%s v(7), k(5), v(8)" % name,
           "%s v(9), lit(0x12345), v(10)" % name)
    macro(name, 3, ["_VOP2 0x%02x, %%1, %%2, %%3" % op(name + "_e32")], name + "_e32",
          [KV("%1"), KSRC("%2"), KV("%3")], pre=["_HZ_VALU -1, 0"])


def vopc(name):
    sample("%s v(2), v(3)" % name, "%s s(4), v(5)" % name)
    items = [KSRC("%1"), KV("%2")]
    if name.startswith("v_cmpx"):
        pre, post = ["_HZ_CMPX_PRE", "_HZ_VALU -1, 0"], ["_HZ_CMPX_POST"]
    else:
        items = [KS("VCC")] + items
        pre, post = ["_HZ_VALU VCC, 1"], []
    macro(name, 2, ["_VOPC 0x%02x, %%1, %%2" % op(name + "_e32")], name + "_e32", items, pre=pre, post=post)


def vop3(name, nsrc, dw=1, sws=(1, 1, 1), mn=None, sdst=False):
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
    if "f32" in name and "cvt_i32" not in name and "class" not in name and "frexp" not in name \
            and name not in ("v_cvt_f32_i32_e64", "v_ldexp_f32"):
        sample("%s %s, %s, 1, %d" % (name, d, ", ".join(args), 1 if nsrc == 1 else 2))
    srcs = ["%%%d" % (i + 2) for i in range(nsrc)] + ["k(0)"] * (3 - nsrc)
    neg, ab, cl = "%%%d" % (n + 1), "%%%d" % (n + 2), "%%%d" % (n + 3)
    m = name if mn is None else mn
    enc = ["_VOP3 0x%03x, %%1, %s, %s, %s, %s, %s, %s, 0" % (op(m), srcs[0], srcs[1], srcs[2], neg, ab, cl)]
    items = [(KS if sdst else KV)("%1", dw)]
    for i in range(nsrc):
        items.append(KSRC(srcs[i], sws[i], mods(neg, ab, i)))
    items += ["%%if %s" % cl, KT("clamp"), "%endif"]
    pre = ["_HZ_VALU %s, 1" % ("%1" if sdst else "-1")]
    if "permlane" in name:
        pre = ["_HZ_PERM"] + pre
    macros.append("\n".join(["%%macro %s %d-%d 0, 0, 0" % (name, n, n + 3)] + ["    " + p for p in pre]
                            + ["%%p:"] + ["    " + e for e in enc] + rec(m, items) + ["%endmacro"]))


def vop3b(name, nsrc, dw=1, sws=(1, 1, 1)):
    sample({"v_div_scale_f32": "v_div_scale_f32 v(1), VCC, v(2), v(2), v(3)",
            "v_add_co_u32": "v_add_co_u32 v(1), s(4), v(2), v(3)",
            "v_sub_co_u32": "v_sub_co_u32 v(1), VCC, v(2), s(3)",
            "v_mad_u64_u32": "v_mad_u64_u32 v(2), NUL, v(4), s(5), v(2)",
            "v_add_co_ci_u32_e64": "v_add_co_ci_u32_e64 v(1), s(4), v(2), k(0), s(5)"}[name])
    srcs = ["%%%d" % (i + 3) for i in range(nsrc)] + ["k(0)"] * (3 - nsrc)
    neg = "%%%d" % (nsrc + 3)
    enc = ["_VOP3B 0x%03x, %%1, %%2, %s, %s, %s, %s" % (op(name), srcs[0], srcs[1], srcs[2], neg)]
    items = [KV("%1", dw), KS("%2")]
    for i in range(nsrc):
        items.append(KSRC(srcs[i], sws[i], mods(neg, "0", i)))
    macros.append("\n".join(["%%macro %s %d-%d 0" % (name, nsrc + 2, nsrc + 3), "    _HZ_VALU %2, 1", "%%p:"]
                            + ["    " + e for e in enc] + rec(name, items) + ["%endmacro"]))


def vop3p(name, ws, opsel_hi=7):
    """VOP3P: vdst, src0, src1, src2, [neg_lo mask] (v_dot4_i32_iu8: the
    operands' signedness, as gfx11)"""
    sample("%s v(1), v(2), v(3), v(4)" % name)
    if "iu8" in name:
        sample("%s v(1), v(2), v(3), v(4), 1" % name)
    recneg = "_K 8, %5, 0, 0"
    enc = ["_VOP3P 0x%02x, %%1, %%2, %%3, %%4, %%5, 0, 0, %d, 0" % (op(name), opsel_hi)]
    items = [KV("%1", ws[0]), KSRC("%2", ws[1]), KSRC("%3", ws[2]), KSRC("%4", ws[3]), recneg]
    macros.append("\n".join(["%%macro %s 4-5 0" % name, "    _HZ_VALU -1, 0", "%%p:"]
                            + ["    " + e for e in enc] + rec(name, items) + ["%endmacro"]))


def vop1_dpp(name):
    sample("%s_dpp v(1), v(2), DPP_ROW_XMASK(1)" % name, "%s_dpp v(1), v(2), DPP_QUAD(1, 0, 3, 2), DPP_BC" % name,
           "%s_dpp v(1), v(2), DPP_ROW_SHR(3), DPP_BC | DPP_FI" % name)
    enc = ["_VOP1_DPP 0x%02x, %%1" % op(name + "_dpp"), "_DPPW %2, %3, %4, 0"]
    items = [KV("%1"), KV("%2"), "_K 9, %3, 0, %4"]
    macros.append("\n".join(["%%macro %s_dpp 3-4 0" % name, "    _HZ_VALU -1, 0", "%%p:"]
                            + ["    " + e for e in enc] + rec(name + "_dpp", items) + ["%endmacro"]))


def vop2_dpp(name):
    sample("%s_dpp v(1), v(2), v(3), DPP_ROW_SHARE(3)" % name, "%s_dpp v(1), v(2), v(3), DPP_ROW_XMASK(8), DPP_BC" % name)
    enc = ["_VOP2_DPP 0x%02x, %%1, %%3" % op(name + "_dpp"), "_DPPW %2, %4, %5, 0"]
    items = [KV("%1"), KV("%2"), KV("%3"), "_K 9, %4, 0, %5"]
    macros.append("\n".join(["%%macro %s_dpp 4-5 0" % name, "    _HZ_VALU -1, 0", "%%p:"]
                            + ["    " + e for e in enc] + rec(name + "_dpp", items) + ["%endmacro"]))


# ------------------------------------------------------------------ memory
def ds_load(name, w):
    sample("%s v(4), v(2), 64" % name, "%s v(4), v(2)" % name)
    macro(name, "2-3", ["_DS 0x%02x, %%1, %%2, 0, 0, (%%3) & 0xff, (%%3) >> 8" % op(name)], name,
          [KV("%1", w), KV("%2"), "_K 6, %3, 0, 0"], ["0"], pre=["_HZ_LDS"])


def ds_store(name, w):
    sample("%s v(2), v(4), 8" % name, "%s v(2), v(4)" % name)
    macro(name, "2-3", ["_DS 0x%02x, 0, %%1, %%2, 0, (%%3) & 0xff, (%%3) >> 8" % op(name)], name,
          [KV("%1"), KV("%2", w), "_K 6, %3, 0, 0"], ["0"], pre=["_HZ_LDS"])


def ds_load2(name, w):
    sample("%s v(4), v(2), 1, 2" % name)
    macro(name, 4, ["_DS 0x%02x, %%1, %%2, 0, 0, %%3, %%4" % op(name)], name,
          [KV("%1", 2 * w), KV("%2"), "_K 10, %3, 0, 0", "_K 11, %4, 0, 0"], pre=["_HZ_LDS"])


def ds_store2(name, w):
    sample("%s v(2), v(4), v(5), 1, 2" % name)
    macro(name, 5, ["_DS 0x%02x, 0, %%1, %%2, %%3, %%4, %%5" % op(name)], name,
          [KV("%1"), KV("%2", w), KV("%3", w), "_K 10, %4, 0, 0", "_K 11, %5, 0, 0"], pre=["_HZ_LDS"])


def ds_rtn2(name):
    sample("%s v(1), v(2), v(3)" % name)
    macro(name, "3-4", ["_DS 0x%02x, %%1, %%2, %%3, 0, (%%4) & 0xff, (%%4) >> 8" % op(name)], name,
          [KV("%1"), KV("%2"), KV("%3"), "_K 6, %4, 0, 0"], ["0"], pre=["_HZ_LDS"])


def gload(name, w):
    sample("%s v(4), v(2), s(2), 16" % name, "%s v(4), v(2), NUL, -8" % name, "%s v(4), v(2), s(2), 0, 1" % name)
    macro(name, "3-5", ["_GLOBAL 0x%02x, %%1, %%2, 0, %%3, %%4, %%5" % op(name)], name,
          [KV("%1", w), "%if (%3) == NUL", KV("%2", 2), KT("off"), "%else", KV("%2"), KS("%3", 2),
           "%endif", "_K 6, %4, 0, 0", "%if %5", KT("glc"), "%endif"], ["0", "0"], pre=["_HZ_VMEM %3"])


def gstore(name, w):
    sample("%s v(2), v(4), s(2), 4" % name, "%s v(2), v(4), NUL" % name)
    macro(name, "3-4", ["_GLOBAL 0x%02x, 0, %%1, %%2, %%3, %%4, 0" % op(name)], name,
          ["%if (%3) == NUL", KV("%1", 2), KV("%2", w), KT("off"), "%else", KV("%1"), KV("%2", w),
           KS("%3", 2), "%endif", "_K 6, %4, 0, 0"], ["0"], pre=["_HZ_VMEM %3"])


# =================================================================== table
for n in ["s_mov_b32", "s_not_b32", "s_brev_b32", "s_and_saveexec_b32", "s_or_saveexec_b32", "s_bcnt1_i32_b32"]:
    sop1(n)
sop1("s_mov_b64", 2, 2)
for n in ["s_add_u32", "s_sub_u32", "s_add_i32", "s_sub_i32", "s_addc_u32", "s_subb_u32", "s_lshl_b32",
          "s_lshr_b32", "s_ashr_i32", "s_min_i32", "s_min_u32", "s_max_i32", "s_max_u32", "s_and_b32",
          "s_or_b32", "s_xor_b32", "s_bfe_u32", "s_bfe_i32", "s_mul_i32", "s_mul_hi_u32", "s_cselect_b32",
          "s_lshl2_add_u32", "s_lshl3_add_u32", "s_lshl4_add_u32"]:
    sop2(n)
sop2("s_lshl_b64", 2, 2, 1)
sop2("s_lshr_b64", 2, 2, 1)
sop2("s_cselect_b64", 2, 2, 2)
sop2("s_and_b64", 2, 2, 2)
for n in ["s_cmp_eq_i32", "s_cmp_lg_i32", "s_cmp_gt_i32", "s_cmp_ge_i32", "s_cmp_lt_i32", "s_cmp_le_i32",
          "s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_gt_u32", "s_cmp_ge_u32", "s_cmp_lt_u32", "s_cmp_le_u32",
          "s_bitcmp0_b32", "s_bitcmp1_b32"]:
    sopc(n)
sopc("s_cmp_eq_u64", 2)
sopc("s_cmp_lg_u64", 2)
sopk("s_movk_i32")
sopp("s_endpgm")
sopp("s_nop", "imm")
sopp("s_sleep", "imm")
for n in ["s_branch", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccz", "s_cbranch_vccnz",
          "s_cbranch_execz", "s_cbranch_execnz"]:
    sopp(n, "br")
for n, w in [("s_load_b32", 1), ("s_load_b64", 2), ("s_load_b128", 4), ("s_load_b256", 8), ("s_load_b512", 16)]:
    smem(n, w)

macro("v_nop", 0, ["dd 0x7E000000"], "v_nop", [], pre=["_HZ_VALU -1, 0"])
for n in ["v_mov_b32", "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_u32_f32", "v_cvt_i32_f32", "v_cvt_f16_f32",
          "v_cvt_f32_f16", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2", "v_cvt_f32_ubyte3",
          "v_fract_f32", "v_trunc_f32", "v_ceil_f32", "v_rndne_f32", "v_floor_f32", "v_exp_f32", "v_log_f32",
          "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_not_b32", "v_bfrev_b32", "v_frexp_exp_i32_f32",
          "v_frexp_mant_f32"]:
    vop1(n)
vop1("v_readfirstlane_b32", sdst=True)
for n in ["v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_i32_i24", "v_mul_u32_u24", "v_min_f32",
          "v_max_f32", "v_min_i32", "v_max_i32", "v_min_u32", "v_max_u32", "v_lshlrev_b32", "v_lshrrev_b32",
          "v_ashrrev_i32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_add_nc_u32", "v_sub_nc_u32",
          "v_subrev_nc_u32", "v_fmac_f32", "v_cvt_pk_rtz_f16_f32"]:
    vop2(n)
macro("v_cndmask_b32", 3, ["_VOP2 0x%02x, %%1, %%2, %%3" % op("v_cndmask_b32_e32")], "v_cndmask_b32_e32",
      [KV("%1"), KSRC("%2"), KV("%3"), KS("VCC")], pre=["_HZ_VALU -1, 0"])
macro("v_add_co_ci_u32", 3, ["_VOP2 0x%02x, %%1, %%2, %%3" % op("v_add_co_ci_u32_e32")], "v_add_co_ci_u32_e32",
      [KV("%1"), KS("VCC"), KSRC("%2"), KV("%3"), KS("VCC")], pre=["_HZ_VALU VCC, 1"])
macro("v_fmamk_f32", 4, ["_VOP2 0x%02x, %%1, %%2, %%4" % op("v_fmamk_f32"), "dd (%3) & 0xffffffff"], "v_fmamk_f32",
      [KV("%1"), KSRC("%2"), KI("((%3) & 0xffffffff)"), KV("%4")], pre=["_HZ_VALU -1, 0"])
macro("v_fmaak_f32", 4, ["_VOP2 0x%02x, %%1, %%2, %%3" % op("v_fmaak_f32"), "dd (%4) & 0xffffffff"], "v_fmaak_f32",
      [KV("%1"), KSRC("%2"), KV("%3"), KI("((%4) & 0xffffffff)")], pre=["_HZ_VALU -1, 0"])

for c in CMP:
    vopc("v_cmp_%s_f32" % c)
    vopc("v_cmpx_%s_f32" % c)
    vop3("v_cmp_%s_f32_e64" % c, 2, sdst=True)
for c in ICMP:
    for t in ("i32", "u32"):
        vopc("v_cmp_%s_%s" % (c, t))
        vopc("v_cmpx_%s_%s" % (c, t))
        vop3("v_cmp_%s_%s_e64" % (c, t), 2, sdst=True)
vopc("v_cmp_class_f32")
vop3("v_cmp_class_f32_e64", 2, sdst=True)

for n in ["v_add_f32", "v_sub_f32", "v_mul_f32", "v_min_f32", "v_max_f32", "v_min_i32", "v_max_i32",
          "v_lshlrev_b32", "v_lshrrev_b32", "v_and_b32", "v_add_nc_u32", "v_sub_nc_u32", "v_mul_u32_u24"]:
    vop3(n + "_e64", 2)
vop3("v_cndmask_b32_e64", 3)
for n in ["v_mov_b32", "v_cvt_f32_i32", "v_rndne_f32", "v_cvt_i32_f32", "v_rcp_f32", "v_sqrt_f32",
          "v_cvt_f32_f16", "v_exp_f32"]:
    vop3(n + "_e64", 1)
for n, ns in [("v_fma_f32", 3), ("v_bfe_u32", 3), ("v_bfe_i32", 3), ("v_bfi_b32", 3), ("v_alignbit_b32", 3),
              ("v_alignbyte_b32", 3), ("v_min3_f32", 3), ("v_min3_i32", 3), ("v_max3_f32", 3),
              ("v_max3_i32", 3), ("v_med3_f32", 3), ("v_med3_i32", 3), ("v_div_fixup_f32", 3),
              ("v_div_fmas_f32", 3), ("v_xor3_b32", 3), ("v_perm_b32", 3), ("v_lshl_add_u32", 3),
              ("v_add_lshl_u32", 3), ("v_add3_u32", 3), ("v_lshl_or_b32", 3), ("v_and_or_b32", 3),
              ("v_or3_b32", 3), ("v_mad_u32_u24", 3), ("v_mad_i32_i24", 3), ("v_mul_lo_u32", 2),
              ("v_mul_hi_u32", 2), ("v_ldexp_f32", 2), ("v_mbcnt_lo_u32_b32", 2), ("v_bcnt_u32_b32", 2),
              ("v_permlane16_b32", 3), ("v_permlanex16_b32", 3), ("v_pack_b32_f16", 2)]:
    vop3(n, ns)
vop3("v_readlane_b32", 2, sdst=True)
vop3("v_writelane_b32", 2)
vop3("v_lshlrev_b64", 2, dw=2, sws=(1, 2, 1))
vop3b("v_div_scale_f32", 3)
vop3b("v_add_co_u32", 2)
vop3b("v_sub_co_u32", 2)
vop3b("v_mad_u64_u32", 3, dw=2, sws=(1, 1, 2))
vop3b("v_add_co_ci_u32_e64", 3)

vop3p("v_dot4_i32_iu8", (1, 1, 1, 1))
vop3p("v_dot4_u32_u8", (1, 1, 1, 1))
vop3p("v_dot2_f32_f16", (1, 1, 1, 1))

vop1_dpp("v_mov_b32")
for n in ["v_add_f32", "v_mul_f32", "v_max_f32", "v_min_f32", "v_max_i32", "v_max_u32", "v_add_nc_u32",
          "v_min_u32", "v_cndmask_b32", "v_fmac_f32"]:
    vop2_dpp(n)

for n, w in [("ds_load_b32", 1), ("ds_load_b64", 2), ("ds_load_b128", 4), ("ds_load_u8", 1),
             ("ds_load_i8", 1), ("ds_load_u16", 1)]:
    ds_load(n, w)
for n, w in [("ds_store_b32", 1), ("ds_store_b64", 2), ("ds_store_b128", 4), ("ds_store_b8", 1),
             ("ds_store_b16", 1), ("ds_add_u32", 1), ("ds_add_f32", 1)]:
    ds_store(n, w)
ds_load2("ds_load_2addr_b32", 1)
ds_store2("ds_store_2addr_b32", 1)
ds_rtn2("ds_bpermute_b32")
ds_load("ds_swizzle_b32", 1)
for n, w in [("global_load_u8", 1), ("global_load_i8", 1), ("global_load_u16", 1), ("global_load_i16", 1),
             ("global_load_b32", 1), ("global_load_b64", 2), ("global_load_b96", 3), ("global_load_b128", 4)]:
    gload(n, w)
for n, w in [("global_store_b8", 1), ("global_store_b16", 1), ("global_store_b32", 1), ("global_store_b64", 2),
             ("global_store_b96", 3), ("global_store_b128", 4), ("global_atomic_add_u32", 1)]:
    gstore(n, w)

with open(OUT + ".%d" % os.getpid(), "w") as f:
    f.write("; kernels/gfx12/isa_ops.inc - written by tools/gen_isa.py; do not edit.\n")
    f.write("; One macro per instruction (isa.inc explains the operands, records and hazards).\n")
    for m in macros:
        f.write(m + "\n")
SELF = os.path.join(HERE, "..", "tests", "isa_selftest.inc")
with open(SELF + ".%d" % os.getpid(), "w") as f:
    f.write("; kernels/gfx12/tests/isa_selftest.inc - written by tools/gen_isa.py: every\n")
    f.write("; instruction macro at least once (tests/isa_check.py compares it with llvm-mc)\n")
    f.write("st_top:\n")
    for ln in samples:
        f.write("    " + ln + "\n")
    f.write("    v_fmamk_f32 v(1), v(2), 0x3f000001, v(3)\n    v_fmaak_f32 v(1), s(2), v(3), 0x3f000001\n")
    f.write("    v_cndmask_b32 v(1), s(2), v(3)\n    v_add_co_ci_u32 v(1), k(0), v(2)\n    v_nop\n")
    f.write("    s_waitcnt WAIT_ALL\n    s_waitcnt WAIT(4, 7, 63)\n    s_waitcnt WAIT(63, 7, 3)\n    s_barrier\n")
for p in OUT, SELF:                             # (whole at once: several builds can run side by side)
    os.replace("%s.%d" % (p, os.getpid()), p)
print("wrote %s: %d instructions" % (os.path.relpath(OUT), len(macros)))
