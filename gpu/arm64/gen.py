#!/usr/bin/env python3
"""gen.py -- the parts of the ARM64 engine for NVIDIA GPUs that come from the
x86-64 one's sources, so that both have one pack: an ARM64 machine that builds
the engine needs as, ld and python3, no NASM.  They are checked in:

  ops.inc        the op interface's numbers (gpu/bm/runtime/ops/ops.inc), a graph
                 program's (prog.asm, as X_PH_* and X_K_*: prog_nv.inc compares them
                 with the runner's) and the slots each op writes (graph.asm)
  rows120.s      the pack's exact-mode rows for sm_120 as the x86-64 build has
                 them (gpu/bm/kernels/sm86/ops_pack.asm, -DSASS_SM120), with
                 the argument writers of pack.s, and where each kernel starts;
                 and its fast-mode rows for the files that fast.s knows
  pack120.xz     that build's exact kernels, the fast ones that those rows
                 take from upstream's, and the graph programs

    python3 gpu/arm64/gen.py            writes them (needs nasm)
    python3 gpu/arm64/gen.py --check    says whether they are what the sources give
    python3 gpu/arm64/gen.py --names    says whether the engine has every function that rows120.s names (needs nothing built)
    python3 gpu/arm64/gen.py --unpack DIR    pack120.xz's files and chips.s, for a build
"""
import hashlib
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OPS = os.path.join(ROOT, "gpu", "bm", "runtime", "ops")
PACK = os.path.join(ROOT, "gpu", "bm", "kernels", "sm86")
NASM = os.environ.get("NASM", "nasm")
FAMILIES = (0, 1, 2)                    # rows of any family, and of the dense Qwen3 and Qwen3.5 ones
# family 2's rows that no file takes here (all matrices but the experts' are read from the rows made at load, its heads
# are 256 wide; the experts have newer rows, moe120_rows.inc): pack.s has no writers for them
OTHERS = {"a_xgm", "q_xgm6", "a_xwv", "x_mg", "a_x35_glu1q8", "a_x35_glubq8", "a_x_rope35", "a_x_attn35", "a_x4_mg",
          "a_x4_idx", "a_x4_att", "a_x4_att_c", "a_q4_att", "a_q4_att_p"}         # (Qwen4 past 2,048 positions)
# rows that this engine has no use for: those that make Gemma 4 12B and 31B faster (gemma120_rows.inc: the same bytes without), steering's, and one token
# after a long prompt with its positions shared out (long120_rows.inc, qwen35_rows.inc), which it has no writers for; and those for the heads of 64 of
# Llama, Granite, Qwen2.5 and SmolLM2 (heads120_rows.inc), whose files it doesn't serve; and mixtures in more mixes of types than its moe.s reads
# (mixes_rows.inc): it refuses those files
NOT_HERE = ("p_gm_mix_120", "p_gm_mixn_120", "p_gm_mix_168", "p_gm_mixn_168", "p_gm_att1_512_16", "p_x_steer",
            "p_hl_pair", "p_hl_pair_b", "p_gl_512", "p_hl_256_4", "p_hl_256_2",
            # of files that it doesn't serve: Nemotron's Q8_0 experts, E2B's and E4B's per-layer inputs
            "p_nh_ml_few", "p_nh_ml_glu", "a_gm_ple_in", "a_gm_ple_gate",
            "p_h_rope_b_d", "p_h_rope_p_d", "p_h_att_b_d", "p_h_att_t_d", "p_h_att_c_d", "p_h_att_d64", "p_h_k128_d", "p_h_mm_d", "p_k256_d",
            "p_mix", "p_mix_grp", "p_mix_ge")
PROGRAMS = ["qwen3", "qwen35", "gptoss", "qwen35moe", "qwen4", "nemotronmoe", "nemotronh", "gemma4"]
CHIP_FAMILIES = ["qwen3", "qwen35", "gptoss", "qwen35moe", "qwen4", "nemotronmoe", "nemotronh", "gemma4"]        # the bits of chips.s
PM_FAST, PM_EXACT, PM_XTEST, ROW = 1, 2, 4, 96
# fast mode's kernels, upstream's: object -> names, whole or up to a prefix's rest.  A row of the pack that names another
# one is left out: a file that needs it is refused
FAST = {"dense": """k_embed_q4_k k_embed_q6_k k_embed_batch_q4_k k_embed_batch_q6_k k_rmsnorm k_rmsnorm_q8_1 k_quant_q8_1_vec
                    k_matvec_q4_k_q8_1_4w k_matvec_q6_k_q8_1_4w k_fused_qk_rope_gqa_f16 k_swiglu_vec k_rmsnorm_batch_outf16
                    k_gemm_q4_k_hmma_sm86 k_gemm_q6_k_hmma_sm86 k_gemm_q4_k_hmma_64x128 k_gemm_q6_k_hmma_64x128
                    k_qk_norm_rope_kv_batch_f16 k_causal_gqa_batch_f16_outf16 k_causal_gqa_hmma_batch_f16_outf16
                    k_swiglu_batch_outf16 k_copy_last_x""".split(),
        "qwen35": """k_q8_planar k_quant_q8_1_vec k_embed_q4k k_embed_q5k k_embed_q6k k_rmsnorm_256 k_norm_quant256 k_gemv_q8_planar
                     k_matvec_q6_k_q8_1 k_gemm_q4k_hmma_sm86 k_gemm_q5k_hmma_sm86 k_gemm_q6k_hmma_sm86 k_gemv_q4k_1w k_gemv_q5k_1w
                     k_gemv_q5k_b4 k_gemv_q5k_b2 k_gemv_q6k_1w k_gemv_q6k_b4 k_gemv_q6k_b2 k_swiglu_batch_f32 k_conv4_l2_fused
                     k_delta_gates_precompute k_delta128_prefill k_delta_gates_log_precompute k_delta_chunk_prep k_delta_chunk_state k_delta128_fast k_rmsnorm_swiglu_heads k_qk_norm_rope_kv_half
                     k_flash256_half k_attn_gate_256_prefill_half k_attn_gate_256_stripes k_attn_merge_stripes
                     k_attn_gate_256_half k_hc_broadcast k_vram_copy_128""".split()}
# Qwen3.5's Q5_K prompt GEMM once more as KERNEL_t, with the grid's x and y in each other's place: x counts the tiles of
# tokens then, so tiles that start one after the other read the same weights (fast.s, turn)
TURNED = ("k_gemm_q5k_hmma_sm86",)
# Rows of this engine alone, for Qwen3.5: on a DGX Spark Qwen3's kernels read a prompt's Q4_K matrices and all Q6_K ones
# faster than its own.  They want the matrix in the dense pack's rows (LAY_Q4ROWS, prog_nv.inc: mine_rows), a prompt's as packed
# f16 (f16p.asm), a written token's as the dense pack's int8 rows (FMT_Q8XS here: they lie where Qwen3.5's own int8 rows do, in
# another order).  Op, matrix type, what it reads and writes; kernel, registers, shared memory, block; the writer and the
# condition (fast.s); the matrix's layout, one row or many
ANY = 0xFFFFFFFF
MINE = ((2, ANY, 1, 0x21, "k_rmsnorm_q8_1", 40, 0x400, 1024, "q_norm81", 0, ANY, 1),
        (9, ANY, 1, 0x20, "k_quant_q8_1_vec", 32, 0x400, 256, "a_quant_q81", 0, ANY, 1),
        (3, 14, 0x20, 1, "k_matvec_q6_k_q8_1_4w", 48, 0x400, 128, "a_mv_kq", 0, 5, 1),
        (9, ANY, 1, 4, "k_f16p", 48, 0x400, 256, "a_f16p", 0, ANY, 2),
        (3, 12, 4, 1, "k_gemm_q4_k_hmma_sm86", 128, 0x4000, 128, "q_gemm", 0, 5, 2),
        (3, 14, 4, 1, "k_gemm_q6_k_hmma_sm86", 128, 0x4000, 128, "q_gemm", 0, 5, 2),
        (13, 12, 4, 1, "k_gemm_q4_k_hmma_sm86", 128, 0x4000, 128, "q_glu_gemm", "p_glu_same", 5, 2),
        (9, 12, 0, 0, "k_x_cv_q4kg", 72, 0x400, 32, "a_x35_cv", 0, 5, 1))
# And fast mode for Qwen3.5's and Qwen3.6's mixtures of experts: its experts, its Q8_0 matrices and its router on exact
# mode's kernels, whose products are of 8-bit numbers already; the rest is Qwen3.5's fast mode.  MINE's columns
MOE = ((14, 0, 1, 1, "k_x_rdots", 136, 0x400, 128, "a_xmr", "p_xmr", 1, 3),
       (15, 12, 0x40, 1, "k_x_gr_q4kg", 96, 0x400, 128, "x_mgr", "p_xmg_few", 1, 3),
       (15, 12, 0x40, 1, "k_x_bucket", 48, 0x400, 128, "x_mg_grp", "p_xmg_grp", 1, 2),
       (15, 12, 0x40, 1, "k_x_gr_q4kg", 96, 0x400, 128, "x_mgr", "p_xmg", 1, 3),
       (16, 0, 1, 1, "k_x_gate_add", 104, 0x400, 256, "a_x35_ga", "p_x35_ga", 1, 3),
       (3, 0, 1, 1, "k_x_dot_f32f", 72, 0x400, 32, "a_x35_dot", "p_x35_dotf", 1, 3),
       (3, 0, 1, 1, "k_x_dot_f32g", 32, 0x400, 32, "a_x35_dot", "p_x35_dot", 1, 3),
       (3, 12, 1, 1, "k_x_dot_q4kg", 48, 0x400, 32, "a_x35_dot", "p_x35_dot", 1, 3),
       (9, ANY, 1, 0x40, "k_x_quant", 56, 0x400, 256, "a_x_quant", 0, ANY, 3),
       (9, 30, 0, 0, "k_x_cv_bf16", 72, 0x400, 256, "a_x35_cv", "p_x_k256", 3, 1),
       (9, 8, 0, 0, "k_x_ip_q80", 24, 0x2400, 256, "a_x35_ip", "p_x35_ip", 3, 1),
       (1, 8, 0, 1, "k_x_embed_q80", 72, 0x400, 256, "a_x_embed", "p_x_k256", 3, 3),
       (3, 8, 0x40, 1, "k_x_gr_q80", 88, 0x400, 128, "a_xwv", "p_x35_mv", 3, 1),
       (3, 8, 0x40, 1, "k_fx_q80", 244, 0x8000, 128, "a_xgw", "p_fx_mm_q", 3, 2),
       (3, 8, 0x40, 1, "k_x_gs_q80", 240, 0x12000, 256, "a_xgs", "p_x35_mm", 3, 2),
       (13, 8, 0x40, 0x40, "k_x_gr_q80", 88, 0x400, 128, "a_x35_glu1q8r", "p_x35_glu1", 3, 1),
       (13, 8, 0x40, 0x40, "k_x_gs_q80", 240, 0x12000, 256, "a_x35_glubq8s", "p_x35_glub", 3, 2))
# And fast mode for the Nemotrons: their Q8_0 matrices, norms and experts on exact mode's kernels, for the same reason; the
# attention of a prompt on the FP16 cache by Muse Glimmer's kernel.  MINE's columns
NEMO = ((2, ANY, 1, 1, "k_x_norm", 56, 0x400, 32, "a_x_norm", "p_nh_norm", ANY, 3),
        (9, ANY, 1, 0x40, "k_x_quant", 56, 0x400, 256, "a_x_quant", "p_nh", ANY, 3),
        (3, 8, 0x40, 1, "k_x_gd_q80", 254, 0x12000, 256, "a_xgs", "p_nh_gs", 0, 2),
        (5, ANY, 1, 1, "k_g_attn_128", 128, 0xC000, 256, "a_gm_attnf", "p_nh_attf", ANY, 2))
# And for Gemma 4 26B-A4B in Unsloth's types: all but RoPE and attention, which are the x86-64 engine's on the FP16 cache.  Its
# Q4_K matrices, and the Q6_K ones that upstream's tiles of 128 rows don't fit, on exact mode's kernels too, as in gemma120_rows.inc
# MINE's columns, the op that a row does as well; the last four rows of the attention: what takes a window, too (PM_WINDOW)
GEMMA = (*((*r, 0, 1, 1) for r in (
             (1, 8, 0, 1, "k_x_embed_q80", 72, 0x400, 256, "a_x_embed", "p_gm_k256", 0, 3),
             (2, ANY, 1, 1, "k_x_norm", 56, 0x400, 32, "a_x_norm", "p_gm_norm", ANY, 3),
             (9, ANY, 1, 0x40, "k_x_quant", 56, 0x400, 256, "a_x_quant", "p_gm_q8e", ANY, 3),
             (27, ANY, 1, 0x40, "k_x_geglu", 56, 0x400, 256, "a_x_swiglu", "p_gm_glu", ANY, 3),
             (3, 8, 0x40, 1, "k_x_gr_q80", 88, 0x400, 128, "a_xwv", "p_gr_few_g", 0, 3),
             (3, 8, 0x40, 1, "k_fx_q80", 244, 0x8000, 128, "a_xgw", "p_fx_mm_g", 0, 2),
             (3, 8, 0x40, 1, "k_x_gs_q80", 240, 0x12000, 256, "a_xgs", "p_h_gs_g", 0, 2),
             (3, 12, 0x40, 1, "k_x_gs_q4k", 240, 0x12000, 256, "a_xgs", "p_x_mm_g", 0, 2),
             (3, 14, 0x40, 1, "k_x_gr_q6k", 96, 0x400, 128, "a_xwv", "p_x_mm_odd_g", 0, 2))),
         *((39, ANY, 1, 0x4100 if fuse else 0x41, "k_x_norm_mix%d" % n, 104, 0x6400, 512, "a_gm_mix", "p_gm_mix%s%d" % ("n" if fuse else "", n), ANY, 2, fuse, 1, 1)
           for fuse in (2, 0) for n in (2, 1)),
         *((*r, 0, 1, 0x101) for r in (
             (4, ANY, 1, 1, "k_g_rope_256", 136, 0x400, 32, "a_gm_ropef", "p_gm_rope_256_r", ANY, 3),
             (4, ANY, 1, 1, "k_g_rope_512", 136, 0x400, 32, "a_gm_ropef", "p_gm_rope_512_r", ANY, 3),
             (5, ANY, 1, 1, "k_g_attn1_256", 112, 0x4100, 512, "a_gm_attnf1", "p_gm_attf_256", ANY, 1),
             (5, ANY, 1, 1, "k_g_attn1_512", 112, 0x8100, 512, "a_gm_attnf1", "p_gm_attf_512", ANY, 1),
             (5, ANY, 1, 1, "k_g_attn_256", 128, 0x10000, 256, "a_gm_attnf", "p_gm_attf_256", ANY, 2),
             (5, ANY, 1, 1, "k_g_attn_512", 128, 0x18000, 256, "a_gm_attnf", "p_gm_attf_512", ANY, 2))))
# Prompt GEMMs on int8 tensor cores (gpu/bm/kernels/sm86/kq128.inc) and what makes their int8 rows (upstream's
# q4k/kernels_kq_imma_sm86.inc): a DGX Spark ran them right (gpu/spark/gemm.py), and INT8's rows take most of them.
# k_kq4_imma_128r: once more with the operand reuse marks that SM86 has
TILES = """k_quant_q8_xs_batch k_swiglu_quant_q8_xs_batch k_kq4_imma_128 k_kq4_glu_128 k_kq4g_imma_128 k_kq5g_imma_128 k_kq6_imma_128
           k_kq6_glu_128 k_kq6g_imma_128 k_kq_fixup_128 k_kq_fixup_128w k_kq_fixup_128e""".split()
# The rows that take them (g_int8, main.s: ops_mode has PM_FTEST then), ahead of all others: MINE's columns, then the op that a
# row does as well, its family, and its mode.  What it writes: for two ops the first one's form, then the second's
FTEST = 8
INT8 = ((9, ANY, 1, 0x18, "k_quant_q8_xs_batch", 48, 0x400, 256, "i_quant", 0, ANY, 2, 0, 0),
        (9, ANY, 1, 4, "k_f16p", 48, 0x400, 256, "a_f16p", 0, ANY, 2, 0, 1),       # (for g_few6, fast.s: pi_gemm)
        *((3, wt, 0x10, 0x1800, "k_kq%d_glu_128" % n, regs, shared, 256, "i_glu", "pi_glu", 0, 2, 6, 1) for wt, n, regs, shared in ((12, 4, 232, 0xD000), (14, 6, 248, 0xD400))),
        (13, 12, 0x10, 0x18, "k_kq4_glu_128", 232, 0xD000, 256, "i_glu35", "pi_glu35", 5, 2, 0, 2),
        *((3, wt, 0x10, 1, "k_kq%s_imma_128" % n, regs, shared, 256, "i_gemm", "pi_gemm", layout, 2, 0, fam) for wt, n, regs, shared, layout, fam in (
            (12, "4", 232, 0xD000, 0, 1), (14, "6", 248, 0xD400, 0, 1), (12, "4", 232, 0xD000, 5, 2), (14, "6", 248, 0xD400, 5, 2), (13, "5g", 248, 0xD000, 1, 2))),
        (5, ANY, 1, 1, "k_att128f", 154, 0x4400, 256, "i_att", "p_head_128", ANY, 2, 0, 1))
# One written token of Qwen's mixtures in fast mode (g_one, moe.s: ONE_TOKEN), ahead of the others; exact mode's of these are the
# x86-64 pack's (p_*_nw).  MINE's columns
ONE = ((15, 23, 0x40, 1, "k_fx_ge_iq4xs", 108, 0x400, 128, "x_mgre", "p_x4_mg_gr_nw", 1, 3),
       (15, 12, 0x40, 1, "k_x_ge_q4kg", 96, 0x400, 128, "x_mgre", "p_xmg_few_nw", 1, 3),
       (14, 0, 1, 1, "k_x_rdots_1", 136, 0x400, 64, "a_gm_route_1", "p_xmr_1_nw", 1, 1),
       (16, 0, 1, 1, "k_x_gate_add1", 192, 0x400, 256, "a_x35_ga", "p_x35_ga1_nw", 1, 1),
       (3, 8, 0x40, 1, "k_x_ge_q80", 88, 0x400, 128, "a_xwv_ev", "p_x35_mv_nw", 3, 1),
       (13, 8, 0x40, 0x40, "k_x_ge_q80", 88, 0x400, 128, "a_x35_glu1e", "p_x35_glu1_nw", 3, 1),
       (3, 14, 0x40, 1, "k_x_ge_q6k", 96, 0x400, 128, "a_xwv_ev6", "p_q6_short_nw", 5, 1))
# A prompt of Qwen's mixtures in fast mode (g_tiles, moe.s: IN_TILES): the router, F32 ssm_alpha and ssm_beta and the 8-bit rows
# by kernels that read a row once for many products or have 32 values a lane; exact mode's rows are the x86-64 pack's (p_*_nb).  MINE's columns
TILED = ((14, 0, 1, 1, "k_x_rdots_c", 240, 0x400, 128, "a_gm_route_c", "p_xmr_c_nb", 1, 2),
         (3, 0, 1, 1, "k_x_rdots_c", 240, 0x400, 128, "a_x35_dotc", "p_x35_dotc_nb", 1, 2),
         (9, ANY, 1, 0x40, "k_x_quant_l", 126, 0x400, 128, "a_xe_quant", "p_xe_quant_nb", ANY, 2))
# What says that a program's branches run side by side (serves(lane); no launch is made with it), for both modes
LANE = (40, ANY, 1, 1, "k_x_quant", 56, 0x400, 256, "a_x_quant", "p_lanes", ANY, 3, 0, 2, 3)
NOT_FAST = ("q_rows_", "q_sgu_", "q4_") # those kernels' other writers: a file with experts, Qwen4
FAST_ALSO = ("k_x_argmax_p1",)          # exact mode's, in fast rows too
UNDER_TEST = ("k_x_attn_p",)       # kernels whose rows are taken along though they are only under test (new120_rows.inc)


def ops_inc():
    o = ["// ops.inc -- written by gen.py from gpu/bm/runtime/ops/ops.inc; do not edit."]
    seen = set()
    with open(os.path.join(OPS, "ops.inc")) as f:
        for l in f:
            m = re.match(r"%define\s+(\w+)\s+([^;]*?)\s*(;.*)?$", l)
            if m and m.group(2) and m.group(1) not in seen:
                seen.add(m.group(1))
                o.append("        .equ    %s, %s" % (m.group(1), m.group(2)))
    with open(os.path.join(OPS, "prog.asm")) as f:
        o += ["        .equ    X_%s, %s" % m for m in re.findall(r"^%define\s+((?:PH|K)_\w+)\s+(\d+)\b", f.read(), re.M)]
    with open(os.path.join(OPS, "graph.asm")) as f:
        t = f.read()
    rows = re.match(r"(?:\s*db [^;\n]*(?:;.*)?\n(?:\s*;.*\n)*)+", t[t.index("\nout_slots:\n") + 12:]).group(0)
    o += [".macro  OUT_SLOTS                               // bit n: the op writes slot n (0 IN, 1 IN2, 2 OUT, 3 .. A3 ..)"]
    o += ["        .byte   " + m for m in re.findall(r"^\s*db ([^;\n]*?)\s*(?:;.*)?$", rows, re.M)]
    o += ["        .skip   OP_COUNT - (. - out_slots)      // (graph.asm's times: the numbers no op has yet)", ".endm"]
    return "\n".join(o) + "\n"


class Obj:
    """An ELF64 object of NASM's: sections, symbols, relocations"""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.b = b = f.read()
        off, = struct.unpack_from("<Q", b, 40)
        size, n, sn = struct.unpack_from("<HHH", b, 58)
        self.sec = [struct.unpack_from("<IIQQQQIIQQ", b, off + i * size) for i in range(n)]
        names = self.data(sn)
        self.name = [names[s[0]:names.index(b"\0", s[0])].decode() for s in self.sec]
        i = self.name.index(".symtab")
        st, strs = self.data(i), self.data(self.sec[i][6])
        self.syms = []                  # name, section, value
        for k in range(0, len(st), 24):
            a, _, _, shn, v, _ = struct.unpack_from("<IBBHQQ", st, k)
            self.syms.append((strs[a:strs.index(b"\0", a)].decode(), shn, v))
        self.at = {}
        for s, shn, v in self.syms:
            if s and 0 < shn < 0xFF00 and not s.startswith(".") and "." not in s:
                self.at.setdefault((shn, v), []).append(s)

    def data(self, i):
        return self.b[self.sec[i][4]:self.sec[i][4] + self.sec[i][5]]

    def index(self, name):
        return next((s[1], s[2]) for s in self.syms if s[0] == name)

    def relocs(self, section):
        """offset -> name of what it points to"""
        d, out = self.data(self.name.index(".rela" + section)), {}
        for k in range(0, len(d), 24):
            off, info, add = struct.unpack_from("<QQq", d, k)
            s, shn, v = self.syms[info >> 32]
            if shn and add + v or shn and not s:
                shn = shn if shn < 0xFF00 else 0
                out[off] = min(self.at[shn, v + add], key=lambda s: s.startswith("pack_"))
            else:
                out[off] = s
        return out


def turned(code):
    """A kernel that takes the grid's x for y and y for x: its reads of them (S2R, SR_CTAID.X 0x25, .Y 0x26) swapped"""
    b, seen = bytearray(code), set()
    for i in range(0, len(b), 16):
        if struct.unpack_from("<H", b, i)[0] & 0xFFF == 0x919 and b[i + 9] in (0x25, 0x26):
            seen.add(b[i + 9])
            b[i + 9] ^= 3
    if seen != {0x25, 0x26}:
        raise SystemExit("gen.py: a kernel to turn doesn't read both the grid's x and its y")
    return bytes(b)


def fast_kernels():
    """name (qwen35's with q35_) -> bytes: upstream's kernels as scripts/gpu/ops_sm120.sh builds them"""
    out = {}
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(os.path.join(ROOT, "00-engine", "kernels", "sm86"), os.path.join(d, "00-engine", "kernels", "sm86"))
        shutil.copytree(os.path.join(ROOT, "gpu", "upstream", "shared"), os.path.join(d, "shared"))
        for part, folder, name, pre in (("dense", "dense", "kernels_sm86.o", ""), ("qwen35", "qwen35-moe", "kernels.o", "q35_")):
            at = os.path.join(d, "00-engine", "kernels", "sm86", folder)
            if pre:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "kv_group.py"), at], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["make", "-s", "-C", at, "NASM=" + NASM, "SASS_DEFINES=-DSASS_SM120 -DWY_MASK_TAIL", "build/" + name], check=True, stdout=subprocess.DEVNULL)
            x = Obj(os.path.join(at, "build", name))
            if any(s.startswith(".rela") for s in x.name):
                raise SystemExit("gen.py: upstream's kernels have relocations")
            for n in FAST[part]:
                sec, v = x.index(n)
                end = min([a for s, a in x.at if s == sec and a > v] + [x.sec[sec][5]])
                out[pre + n] = x.data(sec)[v:end]
    for n in TURNED:
        out["q35_" + n.replace("_sm86", "_t")] = turned(out["q35_" + n])
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([NASM, "-f", "bin", "-DSASS_SM120", "-I" + os.path.join(ROOT, "00-engine/kernels/sm86/dense/"), "-o", os.path.join(d, "k"),
                        os.path.join(HERE, "f16p.asm")], check=True)
        with open(os.path.join(d, "k"), "rb") as f:
            out["k_f16p"] = f.read()
        for n, what in (("128", "128"), ("256", "256"), ("128f", "1280")):       # a prompt's attention, under test (HOW_NEXT, HOW_INT8)
            subprocess.run([NASM, "-f", "bin", "-DSASS_SM120", "-DATT_ONLY=" + what, *("-I" + os.path.join(ROOT, "00-engine/kernels/sm86", p) for p in ("dense/", "qwen35-moe/")),
                            "-o", os.path.join(d, "k"), os.path.join(HERE, "att.asm")], check=True)
            with open(os.path.join(d, "k"), "rb") as f:
                out["k_att" + n] = f.read()
    return out


def tiles():
    """TILES' bytes, by name"""
    out, dense = {}, os.path.join(ROOT, "00-engine/kernels/sm86/dense/")
    for names, more, tail in ((TILES, [], ""), (["k_kq4_imma_128"], ["-DRUB=(1 << 59)"], "r")):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "t.asm"), "w") as f:
                f.write("section .rodata\nalign 256\n%macro S_PAD_256 0\nalign 256\n%endmacro\n" + "".join('%%include "%s"\n' % n for n in (
                    "sass_sm86.inc", "q4k/sass_q4k_ext.inc", "q4k/kernels_kq_imma_sm86.inc", "kq128.inc")))
            subprocess.run([NASM, "-f", "elf64", "-DSASS_SM120", "-DF32_ZERO=0", *more, "-I" + dense, "-I" + PACK + "/", "-o", os.path.join(d, "t.o"),
                            os.path.join(d, "t.asm")], check=True, cwd=d)
            x = Obj(os.path.join(d, "t.o"))
        if any(s.startswith(".rela") for s in x.name):
            raise SystemExit("gen.py: the int8 kernels have relocations")
        for n in names:
            sec, v = x.index(n)
            end = min([a for (s, a), k in x.at.items() if s == sec and a > v and any(k_.startswith("k_") for k_ in k)] + [x.sec[sec][5]])
            out[n + tail] = x.data(sec)[v:end]
    return out


def pack():
    """-> rows120.s, the kernels' image"""
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "p.o")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gpu", "kq_macros.py"), os.path.join(ROOT, "00-engine/kernels/sm86/dense"),
                        os.path.join(d, "kq_macros.inc")], check=True)
        inc = ["-I%s/" % d] + ["-I%s/" % p for p in (OPS, PACK, os.path.join(ROOT, "00-engine/kernels/sm86/dense"),
                                     os.path.join(ROOT, "00-engine/kernels/sm86/qwen35-moe"), os.path.join(ROOT, "gpu/upstream/shared"))]
        subprocess.run([NASM, "-Werror", "-f", "elf64", "-DSASS_SM120", "-DOPS_MTP", *inc, "-o", o, os.path.join(PACK, "ops_pack.asm")], check=True, cwd=d)
        x = Obj(o)
    (sec, a), (_, b) = x.index("pack_code_start"), x.index("pack_code_end")
    image = x.data(sec)[a:b]
    if any(s.startswith(".rela.rodata") for s in x.name):
        raise SystemExit("gen.py: the kernels have relocations")
    kernels = {n: v - a for (s, v), names in x.at.items() if s == sec and a <= v < b for n in names if n.startswith("k_")}
    fast = fast_kernels()
    for n, b in fast.items():               # after exact mode's, which stay where they are
        image += bytes(-len(image) % 256)
        kernels[n] = len(image)
        image += b
    for n, b in tiles().items():
        image += bytes(-len(image) % 256)
        kernels[n] = len(image)
        image += b
    dsec, t = x.index("pack_table")
    end = x.index("pack_table_end")[1]
    table, rel = x.data(dsec), x.relocs(".data")
    first, rows, used, numbers = [], [], set(), {}
    q5 = 0
    for r in range(t, end, ROW):
        f = struct.unpack_from("<6IQ4IQQQ6I", table, r)
        mode, fam = f[4], f[17]
        kernel, args, shape, pred = (rel.get(r + k) for k in (24, 48, 56, 64))
        if (pred, kernel) == ("p_mix", "k_x_gv_q5kg") and f[0] == 15:  # (mixes_rows.inc: OP_MOE_GLU in Q5_K, as many tokens as come; here for one)
            f, pred, q5 = (*f[:16], 1, *f[17:]), "p_x5_mg", q5 + 1
        if pred in NOT_HERE or args in NOT_HERE:
            continue
        if (pred or "").endswith(("_nb", "_nb_g", "_g_nw", "p_gm_gr_nw", "p_lanes_nw")) and pred not in {r[9] for r in TILED}:     # for cards that have run them (x_newb), and a Spark's GPU never takes them
            continue                        # (p_*_nw: g_one, TILED's: g_tiles)
        if (pred or "").endswith("_n"):     # for the GPUs that have run the kernel (x_new, exact_moe_args.inc): a Spark's has
            pred = pred[:-2]
        if kernel == "k_x_dot_f32g" and mode == PM_XTEST:       # f32 alpha and beta: the x86-64 pack's under test alone, as no
            mode = PM_EXACT | PM_XTEST                          # card of its has read such a file; here in exact mode
        if pred == "p_x5_mg":                                   # experts in Q5_K, one token: the guessing layer of Unsloth's Qwen4 files.
            mode, args = PM_EXACT, "x_mgr"                      # (a prompt's rows have no such kernel, so no model's own layers run by it)
        four = args not in OTHERS and ((args or "").startswith(("a_x4_", "q4_")) or (pred or "").startswith("p_x4_"))
        if mode & PM_EXACT and four:        # Qwen4's streams, table and experts: fast mode takes exact mode's kernels
            mode |= PM_FAST
        exact, mine = mode & PM_EXACT, kernel in fast or kernel in FAST_ALSO
        if exact and mode & PM_FAST and not kernel in FAST_ALSO and fam in FAMILIES:
            pass                            # a row of both modes
        elif mode & PM_FAST and not exact and mine and fam in FAMILIES and not (args or "").startswith(NOT_FAST):
            pass
        elif mode & PM_FAST and not exact and (pred or "").endswith(("_o", "p_oss")):        # gpt-oss's (moe120_rows.inc)
            pass
        elif not exact and not (mode & PM_XTEST and (kernel or "").startswith(UNDER_TEST)) or fam not in FAMILIES or fam == 2 and (args in OTHERS or kernel in ("k_x_attn_b", "k_x_attn_c")):
            continue
        if kernel not in kernels:
            raise SystemExit("gen.py: %s is not one of the exact image's kernels" % kernel)
        (first if four else rows).append("        .word   %d, 0x%x, 0x%x, 0x%x, 0x%x, %d\n        .quad   KO_%s\n        .word   %d, 0x%x, %d, %d\n"
                    "        .quad   %s, %s, %s\n        .word   %d, 0x%x, 0x%x, %d, %d, %d" % (
                        *f[:4], mode, f[5], kernel, *f[7:11], args, shape or 0, pred or 0, *f[14:20]))
        used |= {n for n in (args, shape, pred) if n}
        numbers.setdefault(kernel, f[7:10])
    if q5 != 1:                             # (without it the guessing layer of Unsloth's Qwen4 files is left out, and a start says so in a line alone)
        raise SystemExit("gen.py: %d rows for a token's experts in Q5_K (p_x5_mg), not one: what do mixes_rows.inc's rows name now?" % q5)
    ahead, one = [], {r[8:10] for r in (*ONE, *TILED, LANE)}
    numbers["k_fx_ge_q5kg"] = 100, 0x400, 128                   # (x_mgre's own launch)
    for op, wt, reads, writes, kernel, regs, shared, block, args, pred, layout, many, *more in INT8 + (LANE,) + tuple((*r, 0, 2, 1) for r in ONE + TILED) + MINE + MOE + tuple((*r, 0, 1, 1) for r in NEMO) + GEMMA:
        fuse, fam, mode = (*more, FTEST)[:3] if more else (0, 2, 1)
        split = 17 if kernel.startswith("k_fx_") else 26 if kernel.startswith(("k_x_gs_", "k_x_gd_", "k_g_attn_", "k_g_attn1_512", "k_x_norm_mix")) else 0
        (ahead if (args, pred) in one else rows if mode == 1 and fam == 2 else first if mode & 1 else ahead).append("        .word   %d, 0x%x, 0x%x, 0x%x, 0x%x, 0\n        .quad   KO_%s\n        .word   %d, 0x%x, %d, 1\n"
                    "        .quad   %s, 0, %s\n        .word   %d, 0x%x, 0x%x, %d, %d, 0" % (
                        op, wt, reads, writes, mode, kernel, regs, shared, block, args, pred, fuse, layout, many, fam, split))
    hsec, h = x.index("pack_hold_ops")
    lay = x.index("pack_layouts")[1], x.index("pack_layouts_end")[1]
    o = ["// rows120.s -- written by gen.py; do not edit.  The pack's exact-mode rows for",
         "// sm_120 (PE_*, ops.inc): kernel an offset in the image, then its functions in pack.s.",
         '        .include "kernels120.inc"', "        .section .rodata", "        .balign 8",
         "        .globl  pack_table, pack_table_end, pack_layouts, pack_layouts_end, pack_hold_ops", "pack_table:", *ahead, *first, *rows, "pack_table_end:",
         "// weight layouts (PL_*)", "pack_layouts:"]
    for r in range(lay[0], lay[1], 32):
        if rel[r + 24] == "cv_bf16q":       # Gemma 4 E2B's and E4B's alone, which this engine has no rows for
            continue
        o.append("        .word   %d, %d, %d, %d, %d, %d\n        .quad   %s" % (*struct.unpack_from("<6I", table, r), rel[r + 24]))
    o += ["pack_layouts_end:", "        .balign 8\npack_hold_ops:  .quad 0x%x" % struct.unpack_from("<Q", x.data(hsec), h)[0], *cards(), *look_cards(),
          '        .section .note.GNU-stack, "", %progbits']
    k = ["// kernels120.inc -- written by gen.py; do not edit.  Where each kernel starts in the image."]
    k += ["        .equ    KO_%s, 0x%x" % (n, v) for n, v in sorted(kernels.items(), key=lambda p: p[1])]
    # what the writers start themselves (QNEW): registers, shared memory, block, as the row or the x86-64 writer has them
    for name in ("exact_args.inc", "exact_q35_args.inc", "exact_moe_args.inc", "moe_lists_args.inc", "heads_args.inc", "exact_q4_args.inc",
                 "mamba_args.inc", "nmoe_args.inc", "gemma_args.inc", "moe_fast_args.inc"):
        with open(os.path.join(PACK, name)) as f:
            for n, *v in re.findall(r"^(?:\.\w+:)?\s*QNEW (k_(?:x|fx)_\w+|k_gm_tiles), *(\d+), *(\w+), *(\d+), *\w+, *0", f.read(), re.M):
                numbers.setdefault(n, [int(x, 0) for x in v])
    k += ["// Their registers, shared memory and block"]
    k += ["        .equ    KR_%s, %d\n        .equ    KS_%s, 0x%x\n        .equ    KB_%s, %d" % (n, v[0], n, v[1], n, v[2]) for n, v in sorted(numbers.items())]
    return "\n".join(o) + "\n", "\n".join(k) + "\n", image


def missing(rows):
    """the functions that rows120.s names and no source of the engine has: with one, the engine doesn't link.  (Some come from a
    macro that is given the name, or the name without its _nw or _nb)"""
    words = set()
    for name in os.listdir(HERE):
        if name.endswith(".s") and name != "rows120.s":
            with open(os.path.join(HERE, name)) as f:
                words |= set(re.findall(r"\w+", re.sub(r"//.*", "", f.read())))
    names = {n for line in re.findall(r"^\s*\.quad\s(.*)", rows, re.M) for n in re.findall(r"\b[a-zA-Z_]\w*", line) if not n.startswith("KO_")}
    return sorted(n for n in names if n not in words and re.sub("_n[wb]$", "", n) not in words)


def cards():
    """cards120: runtime/ops/cards120.inc's rows; cards_known: cards.inc's, which say which card this is"""
    with open(os.path.join(OPS, "cards120.inc")) as f:
        rows = re.findall(r"^    dd (\d+), (\d+), (\w[\w |]*?) *(?:; (.*))?$", f.read(), re.M)
    if not rows or rows[-1][:3] != ("0", "0", "0"):
        raise SystemExit("gen.py: cards120.inc's rows don't end with zeros")
    with open(os.path.join(OPS, "cards.inc")) as f:
        text = f.read()
    names = dict(re.findall(r"^%define (CARD_\w+) +(\d+)$", text, re.M))
    known = [r for r in re.findall(r"^    %1 (CARD_\w+), +(0x\w+), (\d+), +(\d+)", text, re.M) if r[0] in names]       # (a V100's name isn't a plain number: no Blackwell)
    if "CARD_SPARK" not in [r[0] for r in known]:
        raise SystemExit("gen.py: cards.inc has no DGX Spark")
    return ["// Blackwell's cards (cards120.inc): the card (cards.inc), tokens of a mixture's prompt at once, CARD_*", "        .include \"ops.inc\"", "        .balign 4", "        .globl  cards120", "cards120:"] + [
        "        .word   %s, %s, %s%s" % (*r[:3], "          // " + r[3] if r[3] else "") for r in rows] + [
        "// which card this is (cards.inc): its name, the chip, its SMs, MiB of memory at least", "        .globl  cards_known", "cards_known:"] + [
        "        .word   %s, %s, %s, %s" % (names[r[0]], *r[1:]) for r in known] + ["        .word   0"]


def look_cards():
    """look_cards: runtime/ops/look_cards.inc's lines for Blackwell's cards that say 1"""
    with open(os.path.join(OPS, "look_cards.inc")) as f:
        rows = re.findall(r"^    dd '(....)', (\d+), ([01]) +; (.*)$", f.read(), re.M)
    if len(rows) < 2 or not any(r[0] == "sm12" for r in rows):
        raise SystemExit("gen.py: look_cards.inc has other lines than this reads")
    return ["// Blackwell's cards that look at a prompt's rows (look_cards.inc, cards.inc)", "        .globl  look_cards", "look_cards:"] + [
        "        .word   %s          // %s" % (n, name) for pack, n, on, name in rows if pack == "sm12" and on == "1"] + ["        .word   0"]


def program(name):
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "p")
        subprocess.run([NASM, "-f", "bin", "-I", OPS + "/", "-I", os.path.join(OPS, "families") + "/", "-o", o, os.path.join(OPS, "families", name + ".asm")], check=True, cwd=d)
        with open(o, "rb") as f:
            return f.read()


def parts():
    """What unpack() writes, by name"""
    rows, kernels, image = pack()
    files = [("kernels120.bin", image)] + [(p + ".opb", program(p)) for p in PROGRAMS]
    raw = b"".join(struct.pack("<32sQ", n.encode(), len(b)) + b for n, b in files)
    return {"ops.inc": ops_inc().encode(), "rows120.s": rows.encode(), "kernels120.inc": kernels.encode(), "pack120.xz": raw}


def unpack(folder):
    """pack120.xz's files into a folder (what the engine's build includes)"""
    with lzma.open(os.path.join(HERE, "pack120.xz")) as f:
        raw = f.read()
    at = 0
    while at < len(raw):
        name, n = struct.unpack_from("<32sQ", raw, at)
        with open(os.path.join(folder, name.rstrip(b"\0").decode()), "wb") as f:
            f.write(raw[at + 40:at + 40 + n])
        at += 40 + n


def sums():
    """kernel -> the first 8 hex digits of its bytes' SHA-256, from the files that are checked in"""
    with tempfile.TemporaryDirectory() as d:
        unpack(d)
        with open(os.path.join(d, "kernels120.bin"), "rb") as f:
            image = f.read()
    with open(os.path.join(HERE, "kernels120.inc")) as f:
        at = {l.split("KO_")[1].split(",")[0]: int(l.split(",")[1], 0) for l in f if " KO_" in l}
    ends = sorted(at.values()) + [len(image)]
    return {n: hashlib.sha256(image[a:next(b for b in ends if b > a)]).hexdigest()[:8] for n, a in at.items()}


def exact_version():
    with open(os.path.join(ROOT, "server", "exact.version")) as f:
        return f.read().strip()


def proofs(kernels):
    """gpu/chips.tsv -> its chips; (chip, family) -> the kernels whose bytes today did not run right there, [] when all did.
    kernels: sm120-exact-VERSION, or sm120-fast"""
    now, known, ran, blind = sums(), [], {}, set()
    with open(os.path.join(ROOT, "gpu", "chips.tsv")) as f:
        for l in f:
            c = l.rstrip("\n").split("\t")
            if c[0] == "chip":
                known.append((c[1], int(c[2], 0), int(c[3], 0)))
            elif c[0] == "ran" and c[1] == kernels:
                k = ran.setdefault((c[3], c[2]), {})
                if c[8] == "-":
                    blind.add((c[3], c[2]))
                    continue
                for n, s in (x.split("=") for x in c[8].split()):
                    k[n] = k.get(n, False) or now.get(n) == s
    return known, {key: sorted(n for n, same in k.items() if not same) + ["(bytes not recorded)"] * (key in blind and not k) for key, k in ran.items()}


def chips(version):
    """-> chips.s: the chips of gpu/chips.tsv, and for which families this pack's exact kernels ran right on each"""
    words = [{} for _ in range(4)]              # exact mode: proven, other bytes; fast mode: the same two
    for i, kernels in enumerate(("sm120-exact-" + version, "sm120-fast")):
        known, state = proofs(kernels)
        for (chip, family), changed in state.items():
            d = words[2 * i + bool(changed)]
            d[chip] = d.get(chip, 0) | 1 << CHIP_FAMILIES.index(family)
    o = ["// chips.s -- written by gen.py from gpu/chips.tsv", "        .section .rodata", "        .balign 8", "        .globl  chips, chips_end, exact_version",
         "// architecture, implementation; exact mode, bit n: family n proven; bit n: it ran, some kernels in other bytes; the same two for fast mode; name", "chips:"]
    o += ["        .word   0x%x, 0x%x, %s\n        .ascii  \"%s\"\n        .zero   %d" % (
        a, i, ", ".join(str(w.get(n, 0)) for w in words), n, 16 - len(n)) for n, a, i in known]
    o += ["chips_end:", 'exact_version:  .asciz  "%s"' % version, '        .section .note.GNU-stack, "", %progbits']
    return "\n".join(o) + "\n"


def main():
    if sys.argv[1:2] == ["--unpack"]:
        with open(os.path.join(sys.argv[2], "chips.s"), "w") as o:
            o.write(chips(exact_version()))
        return unpack(sys.argv[2])
    if sys.argv[1:] == ["--names"]:
        with open(os.path.join(HERE, "rows120.s")) as f:
            gone = missing(f.read())
        print("gpu/arm64/rows120.s: %s" % ("the engine has every function" if not gone else "not in the engine: " + " ".join(gone)))
        return 1 if gone else 0
    check, bad = sys.argv[1:] == ["--check"], 0
    made = parts()
    gone = missing(made["rows120.s"].decode() if isinstance(made["rows120.s"], bytes) else made["rows120.s"])
    if gone:
        raise SystemExit("gen.py: the engine has no function for these names in the pack's rows: %s (write them, or put the row's predicate into NOT_HERE)" % " ".join(gone))
    for name, b in made.items():
        path = os.path.join(HERE, name)
        if check:
            with (lzma.open if name.endswith(".xz") else open)(path, "rb") as f:
                same = f.read() == b
            print("gpu/arm64/%s: %s" % (name, "what the sources give" if same else "NOT what the sources give: python3 gpu/arm64/gen.py"))
            bad += not same
        else:
            with open(path, "wb") as f:
                f.write(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME) if name.endswith(".xz") else b)
    rows = [(k, mode, v) for mode, kernels in (("exact", "sm120-exact-" + exact_version()), ("fast", "sm120-fast")) for k, v in proofs(kernels)[1].items()]
    for (chip, family), mode, changed in sorted(rows):          # said, no failure: a chip is not always at hand
        print("gpu/chips.tsv: %s on %s, %s mode: %s" % (family, chip, mode, "every kernel that ran right there has the same bytes today" if not changed else
                                               "not proven with today's bytes: " + " ".join(changed)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
