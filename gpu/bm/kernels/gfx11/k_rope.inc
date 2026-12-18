; ============================================================================
; k_rope: rope_kv for head_dim 128 (docs/EXACT.md "RMSNorm", "RoPE"): per
; row b (position start + b) and head: q and k heads RMS-normed with their
; weights (flag 1: n = 128, the contract's steps), rotated on all 128 dims
; (NeoX halves: x1' = fma(-x2, sin_i, fl(x1 cos_i)), x2' = fma(x1, sin_i,
; fl(x2 cos_i)), cos and sin from the host's tables), q to out, k and v to
; the caches at the position (f32, or fp16 rounded to nearest even: flag 2).
; A wave per (head, row): heads 0 .. nh-1 q, then nkv k, then nkv v.
; Lane l holds dims l, l + 32 (the first half) and l + 64, l + 96.
;   grid (nh + 2 nkv, rows), block 32
;   kernarg +0 qkv (rows)  +8 out (q rows)  +16 q norm  +24 k norm
;   +32 K cache  +40 V cache  +48 cos  +56 sin ([pos][64] f32)  +64 state
;   (+4: the start position)  +72 u32 nh  +76 u32 nkv  +80 u32 cache
;   head stride (bytes)  +84 f32 eps  +88 u32 flags  +92 u32 qkv row
;   stride (floats)  +96 u32 out row stride
; ============================================================================
KD k_rope_kd, k_rope, 104, 0, 40, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 qkv, s6 out, s8 qn, s10 kn, s12 kc, s14 vc, s16 cos, s18 sin
    s_load_b256         s(20), s(0), 64         ; s20 state, s22 nh, s23 nkv, s24 hstride, s25 eps, s26 flags, s27 in stride
    s_load_b32          s(28), s(0), 96         ; s28 out stride
    v_and_b32           v(1), k(31), v(0)
    v_lshlrev_b32       v(2), k(2), v(1)        ; 4 l
    XSEL_INIT           s(40), s(41)
    s_waitcnt           WAIT_LGKM0
    s_load_b32          s(29), s(20), 4         ; start
    ; the head's 128 floats: qkv + 4 (row stride + 128 head)
    s_mul_i32           s(30), s(3), s(27)
    s_lshl_b32          s(31), s(2), k(7)
    s_add_u32           s(30), s(30), s(31)
    s_lshl_b32          s(30), s(30), k(2)
    SADD64              s(32), s(4), s(30)
    global_load_b32     v(10), v(2), s(32)
    global_load_b32     v(11), v(2), s(32), 128
    global_load_b32     v(12), v(2), s(32), 256
    global_load_b32     v(13), v(2), s(32), 384
    s_add_u32           s(34), s(22), s(23)     ; nh + nkv
    s_waitcnt           WAIT_ALL
    s_add_u32           s(29), s(29), s(3)      ; position
    s_cmp_ge_u32        s(2), s(34)
    s_cbranch_scc1      .v                      ; v: stored as is
    ; q or k: norm (flag 1), then RoPE
    s_cmp_lt_u32        s(2), s(22)
    s_cselect_b32       s(36), s(8), s(10)
    s_cselect_b32       s(37), s(9), s(11)      ; its norm weights
    s_bitcmp1_b32       s(26), k(0)
    s_cbranch_scc0      .rope
    v_mov_b32           v(14), k(0)
    v_fmac_f32          v(14), v(10), v(10)
    v_fmac_f32          v(14), v(11), v(11)
    v_fmac_f32          v(14), v(12), v(12)
    v_fmac_f32          v(14), v(13), v(13)
    XTREE32             v(15), v(14), v(16), s(40), s(41)
    v_readlane_b32      s(38), v(15), k(0)
    v_mov_b32           v(15), s(38)
    v_mov_b32           v(16), lit(0x43000000)          ; 128.0
    XDIV                v(17), v(15), v(16), v(18), v(19), v(20), v(21)
    v_add_f32           v(17), s(25), v(17)
    XSQRT               v(18), v(17), v(19), v(20), v(21), v(22), s(42), s(43)
    v_mov_b32           v(19), F_ONE
    XDIV                v(20), v(19), v(18), v(21), v(22), v(23), v(24)   ; inv
    global_load_b32     v(21), v(2), s(36)
    global_load_b32     v(22), v(2), s(36), 128
    global_load_b32     v(23), v(2), s(36), 256
    global_load_b32     v(24), v(2), s(36), 384
    v_mul_f32           v(10), v(10), v(20)
    v_mul_f32           v(11), v(11), v(20)
    v_mul_f32           v(12), v(12), v(20)
    v_mul_f32           v(13), v(13), v(20)
    s_waitcnt           WAIT_VM0
    v_mul_f32           v(10), v(10), v(21)
    v_mul_f32           v(11), v(11), v(22)
    v_mul_f32           v(12), v(12), v(23)
    v_mul_f32           v(13), v(13), v(24)
.rope:
    s_lshl_b32          s(30), s(29), k(8)      ; position 64 floats
    SADD64              s(32), s(16), s(30)
    global_load_b32     v(21), v(2), s(32)      ; cos_l
    global_load_b32     v(22), v(2), s(32), 128 ; cos_{l+32}
    SADD64              s(32), s(18), s(30)
    global_load_b32     v(23), v(2), s(32)      ; sin_l
    global_load_b32     v(24), v(2), s(32), 128
    s_waitcnt           WAIT_VM0
    ; (x1, x2) = (dims l, l + 64) and (l + 32, l + 96)
    v_mul_f32           v(25), v(10), v(21)
    v_fma_f32           v(25), v(12), v(23), v(25), 1   ; -x2 sin + fl(x1 cos)
    v_mul_f32           v(26), v(12), v(21)
    v_fma_f32           v(26), v(10), v(23), v(26)      ; x1 sin + fl(x2 cos)
    v_mul_f32           v(27), v(11), v(22)
    v_fma_f32           v(27), v(13), v(24), v(27), 1
    v_mul_f32           v(28), v(13), v(22)
    v_fma_f32           v(28), v(11), v(24), v(28)
    v_mov_b32           v(10), v(25)
    v_mov_b32           v(11), v(27)
    v_mov_b32           v(12), v(26)
    v_mov_b32           v(13), v(28)
    s_cmp_ge_u32        s(2), s(22)
    s_cbranch_scc1      .k
    ; q: out + 4 (row out stride + 128 head)
    s_mul_i32           s(30), s(3), s(28)
    s_lshl_b32          s(31), s(2), k(7)
    s_add_u32           s(30), s(30), s(31)
    s_lshl_b32          s(30), s(30), k(2)
    SADD64              s(32), s(6), s(30)
    global_store_b32    v(2), v(10), s(32)
    global_store_b32    v(2), v(11), s(32), 128
    global_store_b32    v(2), v(12), s(32), 256
    global_store_b32    v(2), v(13), s(32), 384
    s_branch            .done
.k:
    s_sub_u32           s(35), s(2), s(22)      ; kv head
    s_mov_b32           s(36), s(12)
    s_mov_b32           s(37), s(13)
    s_branch            .store
.v:
    s_sub_u32           s(35), s(2), s(34)
    s_mov_b32           s(36), s(14)
    s_mov_b32           s(37), s(15)
.store:
    ; cache + head stride kvh + position 128 elements
    s_mul_i32           s(30), s(35), s(24)
    s_bitcmp1_b32       s(26), k(1)
    s_cbranch_scc1      .f16
    s_lshl_b32          s(31), s(29), k(9)
    s_add_u32           s(30), s(30), s(31)
    SADD64              s(32), s(36), s(30)
    global_store_b32    v(2), v(10), s(32)
    global_store_b32    v(2), v(11), s(32), 128
    global_store_b32    v(2), v(12), s(32), 256
    global_store_b32    v(2), v(13), s(32), 384
    s_branch            .done
.f16:
    s_lshl_b32          s(31), s(29), k(8)
    s_add_u32           s(30), s(30), s(31)
    SADD64              s(32), s(36), s(30)
    v_lshlrev_b32       v(3), k(1), v(1)
    v_cvt_f16_f32       v(10), v(10)
    v_cvt_f16_f32       v(11), v(11)
    v_cvt_f16_f32       v(12), v(12)
    v_cvt_f16_f32       v(13), v(13)
    global_store_b16    v(3), v(10), s(32)
    global_store_b16    v(3), v(11), s(32), 64
    global_store_b16    v(3), v(12), s(32), 128
    global_store_b16    v(3), v(13), s(32), 192
.done:
    KEND
