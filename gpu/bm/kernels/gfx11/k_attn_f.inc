; ============================================================================
; k_attn_f: fast mode's prompt attention on WMMA (f16 operands, f32
; accumulators), llama.cpp's fattn-mma idea for RDNA3: causal GQA, head
; dim 128, a GQA group of four query heads, the fp16 cache. Not the
; contract's steps (exact mode keeps k_attn): per query row b (position
; start + b) and head h, with q' = fl16(q scale log2 e) (round toward 0),
; over key blocks of 16 positions in order, online:
;   s = q' . k (WMMA, f32), masked to -inf past the row's position;
;   m' = max(m, max s), a = exp2(m - m'), p = exp2(s - m'),
;   l = fma(l, a, sum p), o = a o + fl16(p) . v (WMMA), m = m';
; out = o (1 / l).
; A workgroup is one kv head's four query heads (wave w: head 4 kvh + w)
; for 16 rows; the four waves share each block's K and V through LDS
; (two stages: the next block's loads in flight while this one computes;
; V stored transposed, a dimension's 16 keys contiguous, as the second
; WMMA's operand wants). Operand roles: S^T = K Q'^T (A: a key's 16
; dims, B: a row's), so D's element (VGPR i, lane l) is key 2 i + l / 16,
; row l % 16: a row's max and sum are in-lane, plus the other half-wave
; (v_permlanex16); O^T = V^T P^T, O's element dim 16 t + 2 i + l / 16.
;   grid (nkv, ceil(B / 16), 1), block 128, LDS 20992
;   kernarg as k_attn, +80 u32 B (rows)
; LDS: stage z at 10496 z: K [16 keys][272 B] (256 used), V^T [128 dims]
; [48 B] (32 used: the 16 keys' fp16) at 4352.
; ============================================================================
%define AF_STAGE        10496
%define AF_VT           4352

%define AF_QF           24              ; q' f16: 8 chunks x 8
%define AF_O            88              ; o: 8 dim tiles x 8
%define AF_S            152             ; s, then p
%define AF_P            160             ; p as the B operand (f16 pairs)
%define AF_KA           168             ; K operands: 2 sets x 8
%define AF_VA           184             ; V^T operands: 2 sets x 8
%define AF_Z            200             ; eight zeros
%define AF_KST          208             ; staging: K 32 B
%define AF_VST          216             ; staging: V 32 B
%define AF_PT           224             ; p (16), q's f32 at the start
%define AF_TMP          240

; one block's K and V (positions p0 = s46 .. + 15, clamped to s35 - 1)
; into staging registers
%macro AF_ISSUE 0
    v_add_nc_u32        v(14), s(46), v(8)      ; p0 + key
    v_min_u32           v(14), s(36), v(14)     ; positions - 1
    v_lshlrev_b32       v(14), k(8), v(14)
    v_add_nc_u32        v(14), v(14), v(9)      ; + 32 chunk
    global_load_b128    v(AF_KST), v(14), s(38)
    global_load_b128    v(AF_KST + 4), v(14), s(38), 16
    global_load_b128    v(AF_VST), v(14), s(40)
    global_load_b128    v(AF_VST + 4), v(14), s(40), 16
%endmacro

; the staged block to stage s43: K as it is, V transposed
%macro AF_STORE 0
    s_waitcnt           WAIT_VM0
    v_add_nc_u32        v(14), s(43), v(12)
    ds_store_b128       v(14), v(AF_KST)
    ds_store_b128       v(14), v(AF_KST + 4), 16
    v_add_nc_u32        v(14), s(43), v(13)
%assign j 0
%rep 8
    ds_store_b16        v(14), v(AF_VST + j), AF_VT + 96 * j
    v_lshrrev_b32       v(AF_TMP + j), k(16), v(AF_VST + j)
    ds_store_b16        v(14), v(AF_TMP + j), AF_VT + 96 * j + 48
%assign j j + 1
%endrep
%endmacro

KD k_attn_f_kd, k_attn_f, 84, 20992, 248, RSRC2_XY
    s_load_b512         s(8), s(0), 0           ; s8 q, s10 out, s12 kc, s14 vc, s16 state, s18 part, s20 nh, s21 nkv, s22 hstride, s23 scale
    s_load_b128         s(24), s(0), 64         ; s24 flags, s25 q stride, s26 out stride, s27 Z
    s_load_b32          s(28), s(0), 80         ; s28 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(29), v(1)             ; wave w
    v_and_b32           v(1), k(31), v(0)       ; l
    v_and_b32           v(2), k(15), v(1)       ; n = l % 16
    v_lshrrev_b32       v(3), k(4), v(1)        ; hh = l / 16
    v_lshlrev_b32       v(6), k(4), v(3)        ; 16 hh: the P pairs' rotation
    s_mov_b32           s(60), lit(0x76543210)  ; v_permlanex16: the other half's same lane
    s_mov_b32           s(61), lit(0xFEDCBA98)
%assign i 0
%rep 8
    v_mov_b32           v(AF_Z + i), k(0)
%assign i i + 1
%endrep
%assign i 0
%rep 64
    v_mov_b32           v(AF_O + i), k(0)
%assign i i + 1
%endrep
    v_mov_b32           v(16), lit(0xff800000)  ; m
    v_mov_b32           v(17), k(0)             ; l
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(30), s(16), 4         ; start
    s_lshl_b32          s(31), s(3), k(4)       ; b0
    s_lshl_b32          s(32), s(2), k(2)
    s_add_u32           s(32), s(32), s(29)     ; head h = 4 kvh + w
    s_sub_u32           s(33), s(28), k(1)      ; B - 1
    ; q: the row b0 + n (clamped), head h
    v_add_nc_u32        v(14), s(31), v(2)
    v_min_u32           v(14), s(33), v(14)
    v_mul_lo_u32        v(14), v(14), s(25)
    s_lshl_b32          s(34), s(32), k(7)
    v_add_nc_u32        v(14), s(34), v(14)
    v_lshlrev_b32       v(14), k(2), v(14)
    v_mov_b32           v(21), lit(0x3FB8AA3B)  ; log2 e
    v_mul_f32           v(21), s(23), v(21)     ; scale log2 e
%assign c 0
%rep 8
%assign i 0
%rep 4
    global_load_b128    v(AF_PT + 4 * i), v(14), s(8), 64 * c + 16 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign i 0
%rep 8
    v_mul_f32           v(AF_PT + 2 * i), v(21), v(AF_PT + 2 * i)
    v_mul_f32           v(AF_PT + 2 * i + 1), v(21), v(AF_PT + 2 * i + 1)
    v_cvt_pk_rtz_f16_f32 v(AF_QF + 8 * c + i), v(AF_PT + 2 * i), v(AF_PT + 2 * i + 1)
%assign i i + 1
%endrep
%assign c c + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    ; positions: n_pos = start + B; this group's last row's: start + min(b0 + 16, B)
    s_add_u32           s(35), s(30), s(28)     ; positions
    s_sub_u32           s(36), s(35), k(1)
    s_add_u32           s(37), s(31), k(16)
    s_min_u32           s(37), s(37), s(28)
    s_add_u32           s(37), s(37), s(30)
    s_add_u32           s(37), s(37), k(15)
    s_lshr_b32          s(37), s(37), k(4)      ; blocks
    v_add3_u32          v(4), s(30), s(31), v(2) ; this row's position
    v_mov_b32           v(5), v(3)              ; hh: key 2 i + hh of a block
    ; K, V of this kv head
    s_mul_i32           s(44), s(2), s(22)
    SADD64              s(38), s(12), s(44)
    SADD64              s(40), s(14), s(44)
    ; staging: lane (key tid % 16, chunk tid / 16): 32 B of the key's row
    v_and_b32           v(8), k(15), v(0)       ; key
    v_lshrrev_b32       v(9), k(4), v(0)        ; chunk
    v_mul_u32_u24       v(12), lit(272), v(8)
    v_lshlrev_b32       v(14), k(5), v(9)
    v_add_nc_u32        v(12), v(12), v(14)     ; K: key 272 + 32 chunk
    v_mul_u32_u24       v(13), lit(768), v(9)
    v_lshlrev_b32       v(14), k(1), v(8)
    v_add_nc_u32        v(13), v(13), v(14)     ; V^T: 16 chunk 48 + 2 key
    v_lshlrev_b32       v(9), k(5), v(9)        ; 32 chunk (bytes in the row)
    ; compute reads: lane n's key (K) and dim (V^T) rows
    v_mul_u32_u24       v(10), lit(272), v(2)
    v_mul_u32_u24       v(11), k(48), v(2)
    v_add_nc_u32        v(11), lit(AF_VT), v(11)
    ; block 0
    s_mov_b32           s(46), k(0)
    s_mov_b32           s(43), k(0)
    AF_ISSUE
    AF_STORE
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_mov_b32           s(42), k(0)             ; this stage
    s_mov_b32           s(43), lit(AF_STAGE)    ; the next
    s_mov_b32           s(45), k(0)             ; block kb
.blk:
    s_add_u32           s(47), s(45), k(1)
    s_cmp_lt_u32        s(47), s(37)
    s_cselect_b32       s(48), k(1), k(0)       ; a next block
    s_cmp_eq_u32        s(48), k(0)
    s_cbranch_scc1      .noissue
    s_lshl_b32          s(46), s(47), k(4)
    AF_ISSUE
.noissue:
    ; ---------------------------------------------- S^T = K Q'^T
    v_add_nc_u32        v(14), s(42), v(10)
    v_add_nc_u32        v(15), s(42), v(11)
    ds_load_b128        v(AF_KA), v(14), 0
    ds_load_b128        v(AF_KA + 4), v(14), 16
%assign c 0
%rep 8
%assign cs c & 1
%if c < 7
    ds_load_b128        v(AF_KA + 8 * (1 - cs)), v(14), 32 * (c + 1)
    ds_load_b128        v(AF_KA + 8 * (1 - cs) + 4), v(14), 32 * (c + 1) + 16
    s_waitcnt           WAIT(63, 7, 2)
%else
    ; the first V^T operands while the last product runs
    ds_load_b128        v(AF_VA), v(15), 0
    ds_load_b128        v(AF_VA + 4), v(15), 16
    s_waitcnt           WAIT(63, 7, 2)
%endif
%if c == 0
    v_wmma_f32_16x16x16_f16 v(AF_S), v(AF_KA + 8 * cs), v(AF_QF + 8 * c), v(AF_Z)
%else
    v_wmma_f32_16x16x16_f16 v(AF_S), v(AF_KA + 8 * cs), v(AF_QF + 8 * c), v(AF_S)
%endif
%assign c c + 1
%endrep
    ; ---------------------------------------------- the causal mask
    s_lshl_b32          s(46), s(45), k(4)      ; p0
    s_add_u32           s(47), s(46), k(15)
    s_add_u32           s(49), s(30), s(31)     ; the group's first row's position
    s_cmp_le_u32        s(47), s(49)
    s_cbranch_scc1      .nomask
    v_add_nc_u32        v(22), s(46), v(5)      ; key p0 + hh
%assign i 0
%rep 8
    v_add_nc_u32        v(23), k(2 * i), v(22)
    v_cmp_lt_u32_e64    s(50), v(4), v(23)      ; key past the row's position
    v_cndmask_b32_e64   v(AF_S + i), v(AF_S + i), lit(0xff800000), s(50)
%assign i i + 1
%endrep
.nomask:
    ; ---------------------------------------------- online softmax
    v_max_f32           v(AF_TMP), v(AF_S), v(AF_S + 1)
    v_max_f32           v(AF_TMP + 1), v(AF_S + 2), v(AF_S + 3)
    v_max_f32           v(AF_TMP + 2), v(AF_S + 4), v(AF_S + 5)
    v_max_f32           v(AF_TMP + 3), v(AF_S + 6), v(AF_S + 7)
    v_max_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 1)
    v_max_f32           v(AF_TMP + 2), v(AF_TMP + 2), v(AF_TMP + 3)
    v_max_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 2)
    v_permlanex16_b32   v(AF_TMP + 1), v(AF_TMP), s(60), s(61)
    v_max_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 1)
    v_max_f32           v(AF_TMP), v(16), v(AF_TMP)     ; m'
    v_sub_f32           v(18), v(16), v(AF_TMP)
    v_exp_f32           v(18), v(18)                    ; a = exp2(m - m')
    v_mov_b32           v(16), v(AF_TMP)
    ; p = exp2(s - m'): m' twice, in banks 3 and 0 (v19, v20)
    v_mov_b32           v(19), v(16)
    v_mov_b32           v(20), v(16)
%assign i 0
%rep 4
%if i & 2
%define AF_MC v(20)
%else
%define AF_MC v(19)
%endif
    v_dual sub_f32, v(AF_PT + i), v(AF_S + i), AF_MC, subrev_f32, v(AF_PT + i + 1), AF_MC, v(AF_S + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 8
    v_exp_f32           v(AF_PT + i), v(AF_PT + i)
%assign i i + 1
%endrep
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    ; l = fma(l, a, sum p), both half-waves' keys
    v_add_f32           v(AF_TMP), v(AF_PT), v(AF_PT + 1)
    v_add_f32           v(AF_TMP + 1), v(AF_PT + 2), v(AF_PT + 3)
    v_add_f32           v(AF_TMP + 2), v(AF_PT + 4), v(AF_PT + 5)
    v_add_f32           v(AF_TMP + 3), v(AF_PT + 6), v(AF_PT + 7)
    v_add_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 1)
    v_add_f32           v(AF_TMP + 2), v(AF_TMP + 2), v(AF_TMP + 3)
    v_add_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 2)
    v_permlanex16_b32   v(AF_TMP + 1), v(AF_TMP), s(60), s(61)
    v_add_f32           v(AF_TMP), v(AF_TMP), v(AF_TMP + 1)
    v_fmac_f32          v(AF_TMP), v(17), v(18)
    v_mov_b32           v(17), v(AF_TMP)
    ; P^T: lane n's keys (2 j, 2 j + 1) as an f16 pair, the other half's
    ; keys by v_permlanex16, the upper half-wave's pairs rotated
%assign i 0
%rep 8
    v_permlanex16_b32   v(AF_PT + 8 + i), v(AF_PT + i), s(60), s(61)
    v_cvt_pk_rtz_f16_f32 v(AF_P + i), v(AF_PT + i), v(AF_PT + 8 + i)
    v_alignbit_b32      v(AF_P + i), v(AF_P + i), v(AF_P + i), v(6)
%assign i i + 1
%endrep
    ; o = a o (skipped when a is 1 on every lane): a twice, banks 3 and 0
    v_cmp_neq_f32       F_ONE, v(18)
    s_cbranch_vccz      .noscale
    v_mov_b32           v(19), v(18)
    v_mov_b32           v(20), v(18)
%assign i 0
%rep 32
%if i & 2
%define AF_AC v(20)
%else
%define AF_AC v(19)
%endif
    v_dual mul_f32, v(AF_O + i), AF_AC, v(AF_O + i), mul_f32, v(AF_O + i + 1), v(AF_O + i + 1), AF_AC
%assign i i + 2
%endrep
.noscale:
    ; ---------------------------------------------- O^T += V^T P^T
%assign t 0
%rep 8
%assign ts t & 1
%if t < 7
    ds_load_b128        v(AF_VA + 8 * (1 - ts)), v(15), 768 * (t + 1)
    ds_load_b128        v(AF_VA + 8 * (1 - ts) + 4), v(15), 768 * (t + 1) + 16
    s_waitcnt           WAIT(63, 7, 2)
%else
    s_waitcnt           WAIT_LGKM0
%endif
    v_wmma_f32_16x16x16_f16 v(AF_O + 8 * t), v(AF_VA + 8 * ts), v(AF_P), v(AF_O + 8 * t)
%assign t t + 1
%endrep
    s_cmp_eq_u32        s(48), k(0)
    s_cbranch_scc1      .last
    AF_STORE
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_xor_b32           s(42), s(42), lit(AF_STAGE)
    s_xor_b32           s(43), s(43), lit(AF_STAGE)
    s_add_u32           s(45), s(45), k(1)
    s_branch            .blk
.last:
    ; out = o / l: row b0 + n if < B, head h, dim 16 t + 2 i + hh
    v_rcp_f32           v(18), v(17)
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mov_b32           v(19), v(18)
    v_mov_b32           v(20), v(18)
%assign i 0
%rep 32
%if i & 2
%define AF_AC v(20)
%else
%define AF_AC v(19)
%endif
    v_dual mul_f32, v(AF_O + i), AF_AC, v(AF_O + i), mul_f32, v(AF_O + i + 1), v(AF_O + i + 1), AF_AC
%assign i i + 2
%endrep
    v_add_nc_u32        v(14), s(31), v(2)      ; the row
    v_cmpx_gt_u32       s(28), v(14)
    v_mul_lo_u32        v(14), v(14), s(26)
    s_lshl_b32          s(34), s(32), k(7)
    v_add3_u32          v(14), s(34), v(14), v(3)
    v_lshlrev_b32       v(14), k(2), v(14)
%assign t 0
%rep 8
%assign i 0
%rep 8
    global_store_b32    v(14), v(AF_O + 8 * t + i), s(10), 64 * t + 8 * i
%assign i i + 1
%endrep
%assign t t + 1
%endrep
    KEND
