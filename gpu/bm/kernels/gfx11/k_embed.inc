; ============================================================================
; k_embed: rows of an embedding (docs/EXACT.md "Embeddings"): a token's
; row of the pack's Q8_0, Q4_K or Q6_K rows widened to f32 as the CPU
; engines read it:
;   Q8_0: x = fl(float(w) ws)
;   Q4_K: the float route to Q8_0 (scripts/gguf_to_asmbin.py float_rows,
;         f32_q8_rows: w = fl(fl(fl(d sc) q) - fl(dmin m)), scale =
;         fp16(fl(max |w| / 127)), q8 = clamp(rint(fl(w fl(1 / scale))))),
;         then x = fl(float(q8) scale)
;   Q6_K: the integer route (ints_q8_rows: v = (code - 32) sc, m = max |v|,
;         q8 = sign(v) ((2 |v| 127 + m) div 2m), scale = fp16(fl(fl(d m) /
;         127)), zeros when m = 0), then x = fl(float(q8) scale)
; A wave per 32-block, eight a workgroup.
;   grid (ceil(K / 256), rows), block 256
;   kernarg +0 W  +8 out  +16 ids (u32 [rows]) or the state block (its
;   token at +0)  +24 u32 K  +28 u32 W row stride  +32 u32 type (8 Q8_0,
;   12 Q4_K, 14 Q6_K)  +36 u32 the row: 1 ids[y], 0 the state's token, 2 y
;   +40 u32 out row stride (floats; form 1: bytes)  +44 u32 out form: 0 f32
;   rows, 1 the Q8_0 rows themselves (K int8, then K/32 fp16 scales: the
;   load-time conversion to exact mode's prompt rows, LAY_Q8ROWS)
; ============================================================================
KD k_embed_kd, k_embed, 48, 0, 32, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 W, s6 out, s8 ids, s10 K, s11 stride, s12 type, s13 mode, s14 out stride, s15 form
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(20), v(1)
    v_and_b32           v(1), k(31), v(0)       ; lane
    XSEL_INIT           s(40), s(41)
    s_movk_i32          s(44), -127
    s_movk_i32          s(45), 127
    s_lshl3_add_u32     s(20), s(2), s(20)      ; block
    s_waitcnt           WAIT_LGKM0
    s_lshr_b32          s(21), s(10), k(5)
    s_cmp_ge_u32        s(20), s(21)
    s_cbranch_scc1      .done
    s_mov_b32           s(23), s(3)             ; mode 2: the row is y
    s_cmp_eq_u32        s(13), k(2)
    s_cbranch_scc1      .row
    s_lshl_b32          s(22), s(3), k(2)
    s_cmp_eq_u32        s(13), k(0)
    s_cselect_b32       s(22), k(0), s(22)
    SADD64              s(24), s(8), s(22)
    s_load_b32          s(23), s(24), 0         ; the token
    s_waitcnt           WAIT_LGKM0
.row:
    s_mul_i32           s(26), s(23), s(11)
    s_mul_hi_u32        s(27), s(23), s(11)
    s_add_u32           s(24), s(4), s(26)
    s_addc_u32          s(25), s(5), s(27)      ; its row
    s_lshr_b32          s(30), s(20), k(3)      ; super-block (K-quants)
    s_and_b32           s(31), s(20), k(7)      ; 32-block in it
    s_cmp_eq_u32        s(12), k(12)
    s_cbranch_scc1      .q4k
    s_cmp_eq_u32        s(12), k(14)
    s_cbranch_scc1      .q6k
    ; ---- Q8_0: codes, then fp16 scales
    s_lshl_b32          s(26), s(20), k(5)
    v_add_nc_u32        v(2), s(26), v(1)
    global_load_i8      v(3), v(2), s(24)
    s_lshl_b32          s(26), s(20), k(1)
    s_add_u32           s(26), s(26), s(10)
    v_mov_b32           v(4), s(26)
    global_load_u16     v(5), v(4), s(24)
    s_waitcnt           WAIT_VM0
    v_cvt_f32_i32       v(3), v(3)
    v_cvt_f32_f16       v(5), v(5)
    v_mul_f32           v(20), v(3), v(5)
    s_branch            .store
.q4k:
    ; the header (SMEM): d | dmin, then the 12 bytes of scales and mins
    s_lshr_b32          s(26), s(10), k(1)
    s_lshl_b32          s(27), s(30), k(4)
    s_add_u32           s(26), s(26), s(27)
    SADD64              s(28), s(24), s(26)
    s_load_b128         s(32), s(28), 0         ; s32 d|dmin, s33 q[0..3], s34 q[4..7], s35 q[8..11]
    ; the code byte: 128 s + 32 (j / 2) + lane, nibble j & 1
    s_lshl_b32          s(26), s(30), k(7)
    s_lshr_b32          s(27), s(31), k(1)
    s_lshl_b32          s(27), s(27), k(5)
    s_add_u32           s(26), s(26), s(27)
    v_add_nc_u32        v(2), s(26), v(1)
    global_load_u8      v(3), v(2), s(24)
    s_and_b32           s(27), s(31), k(1)
    s_lshl_b32          s(27), s(27), k(2)      ; nibble shift
    s_waitcnt           WAIT_LGKM0
    ; sc, m of 32-block j (get_scale_min_k4)
    s_and_b32           s(36), s(31), k(3)
    s_lshl_b32          s(36), s(36), k(3)      ; 8 (j & 3)
    s_lshr_b32          s(37), s(33), s(36)
    s_and_b32           s(37), s(37), lit(0xff) ; b0 = q[j & 3]
    s_lshr_b32          s(38), s(34), s(36)
    s_and_b32           s(38), s(38), lit(0xff) ; b1 = q[(j & 3) + 4]
    s_lshr_b32          s(39), s(35), s(36)
    s_and_b32           s(39), s(39), lit(0xff) ; b2 = q[(j & 3) + 8]
    s_cmp_ge_u32        s(31), k(4)
    s_cbranch_scc1      .q4hi
    s_and_b32           s(42), s(37), k(63)     ; sc
    s_and_b32           s(43), s(38), k(63)     ; m
    s_branch            .q4w
.q4hi:
    s_and_b32           s(42), s(39), k(15)
    s_lshr_b32          s(46), s(37), k(6)
    s_lshl_b32          s(46), s(46), k(4)
    s_or_b32            s(42), s(42), s(46)
    s_lshr_b32          s(43), s(39), k(4)
    s_lshr_b32          s(46), s(38), k(6)
    s_lshl_b32          s(46), s(46), k(4)
    s_or_b32            s(43), s(43), s(46)
.q4w:
    s_waitcnt           WAIT_VM0
    v_lshrrev_b32       v(3), s(27), v(3)
    v_and_b32           v(3), k(15), v(3)
    v_cvt_f32_u32       v(3), v(3)              ; q
    v_cvt_f32_f16       v(4), s(32)             ; d
    s_lshr_b32          s(46), s(32), k(16)
    v_cvt_f32_f16       v(5), s(46)             ; dmin
    v_cvt_f32_u32       v(6), s(42)
    v_mul_f32           v(6), v(4), v(6)        ; fl(d sc)
    v_mul_f32           v(6), v(6), v(3)        ; fl(. q)
    v_cvt_f32_u32       v(7), s(43)
    v_mul_f32           v(7), v(5), v(7)        ; fl(dmin m)
    v_sub_f32           v(6), v(6), v(7)        ; w
    ; the float route: scale = fp16(fl(max |w| / 127))
    v_and_b32           v(7), lit(0x7fffffff), v(6)
    XQMAX               v(8), v(7), v(9), s(46), s(40), s(41)
    v_readlane_b32      s(47), v(8), k(0)
    v_mov_b32           v(8), s(47)
    v_mov_b32           v(9), lit(0x42fe0000)
    XDIV                v(10), v(8), v(9), v(11), v(12), v(13), v(14)
    v_cvt_f16_f32       v(10), v(10)
    v_and_b32           v(10), lit(0xffff), v(10)
    v_mov_b32           v(29), v(10)            ; its fp16 bits
    v_cvt_f32_f16       v(10), v(10)            ; scale
    v_mov_b32           v(15), F_ONE
    XDIV                v(16), v(15), v(10), v(11), v(12), v(13), v(14)
    v_cmp_lt_f32_e64    VCC, k(0), v(10)
    v_cndmask_b32       v(16), k(0), v(16)      ; fl(1 / scale), 0 for 0
    v_mul_f32           v(17), v(6), v(16)
    v_rndne_f32         v(17), v(17)
    v_cvt_i32_f32       v(17), v(17)
    v_med3_i32          v(17), v(17), s(44), s(45)
    v_mov_b32           v(28), v(17)            ; the code
    v_cvt_f32_i32       v(17), v(17)
    v_mul_f32           v(20), v(17), v(10)
    s_branch            .store
.q6k:
    ; i = j: h = i / 4, quarter i % 4; lane l: ql byte 128 s + 64 h +
    ; 32 (i & 1) + l (nibble i / 2 & 1), qh byte K/2 + 64 s + 32 h + l
    ; (bits 2 (i % 4)), scale K/2 + K/4 + 16 s + 2 i + l / 16, d after
    s_lshl_b32          s(26), s(30), k(7)
    s_lshr_b32          s(27), s(31), k(2)
    s_lshl_b32          s(28), s(27), k(6)
    s_add_u32           s(26), s(26), s(28)
    s_and_b32           s(28), s(31), k(1)
    s_lshl_b32          s(28), s(28), k(5)
    s_add_u32           s(26), s(26), s(28)
    v_add_nc_u32        v(2), s(26), v(1)
    global_load_u8      v(3), v(2), s(24)       ; ql
    s_lshr_b32          s(32), s(10), k(1)      ; K / 2
    s_lshl_b32          s(28), s(30), k(6)
    s_add_u32           s(28), s(28), s(32)
    s_lshl_b32          s(29), s(27), k(5)
    s_add_u32           s(28), s(28), s(29)
    v_add_nc_u32        v(4), s(28), v(1)
    global_load_u8      v(5), v(4), s(24)       ; qh
    s_lshr_b32          s(33), s(10), k(2)
    s_add_u32           s(33), s(33), s(32)     ; K / 2 + K / 4
    s_lshl_b32          s(28), s(30), k(4)
    s_add_u32           s(28), s(28), s(33)
    s_lshl_b32          s(29), s(31), k(1)
    s_add_u32           s(28), s(28), s(29)
    v_lshrrev_b32       v(6), k(4), v(1)
    v_add_nc_u32        v(6), s(28), v(6)
    global_load_i8      v(7), v(6), s(24)       ; sc
    s_lshr_b32          s(34), s(10), k(4)
    s_add_u32           s(34), s(34), s(33)
    s_lshl_b32          s(28), s(30), k(1)
    s_add_u32           s(28), s(28), s(34)
    v_mov_b32           v(8), s(28)
    global_load_u16     v(9), v(8), s(24)       ; d
    s_bfe_u32           s(35), s(31), lit(0x10001)      ; i / 2 & 1
    s_lshl_b32          s(35), s(35), k(2)      ; nibble shift
    s_and_b32           s(36), s(31), k(3)
    s_lshl_b32          s(36), s(36), k(1)      ; qh shift
    s_waitcnt           WAIT_VM0
    v_lshrrev_b32       v(3), s(35), v(3)
    v_and_b32           v(3), k(15), v(3)
    v_lshrrev_b32       v(5), s(36), v(5)
    v_and_b32           v(5), k(3), v(5)
    v_lshl_or_b32       v(3), v(5), k(4), v(3)  ; code
    v_subrev_nc_u32     v(3), k(32), v(3)       ; code - 32
    v_mul_i32_i24       v(10), v(3), v(7)       ; v
    v_sub_nc_u32        v(11), k(0), v(10)
    v_max_i32           v(11), v(10), v(11)     ; |v|
    ; m = max |v| over the block (integers: any order)
    v_max_i32_dpp       v(12), v(11), v(11), DPP_ROW_XMASK(1)
    v_max_i32_dpp       v(12), v(12), v(12), DPP_ROW_XMASK(2)
    v_max_i32_dpp       v(12), v(12), v(12), DPP_ROW_XMASK(4)
    v_max_i32_dpp       v(12), v(12), v(12), DPP_ROW_XMASK(8)
    v_permlanex16_b32   v(13), v(12), s(40), s(41)
    v_max_i32           v(12), v(12), v(13)     ; m
    ; q8 = sign(v) ((2 |v| 127 + m) div 2m): a float quotient, then exact
    v_mul_u32_u24       v(13), lit(254), v(11)
    v_add_nc_u32        v(13), v(13), v(12)     ; numerator
    v_lshlrev_b32       v(14), k(1), v(12)      ; 2m
    v_max_u32           v(14), k(1), v(14)
    v_cvt_f32_u32       v(15), v(13)
    v_cvt_f32_u32       v(16), v(14)
    v_rcp_f32           v(16), v(16)
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    v_mul_f32           v(15), v(15), v(16)
    v_cvt_u32_f32       v(15), v(15)            ; q, maybe one off
    v_mul_u32_u24       v(16), v(15), v(14)
    v_sub_nc_u32        v(17), v(13), v(16)     ; remainder (as signed)
    v_cmp_gt_i32        k(0), v(17)
    v_cndmask_b32_e64   v(18), k(0), km(1), VCC
    v_add_nc_u32        v(15), v(15), v(18)     ; too big: one less
    v_mul_u32_u24       v(16), v(15), v(14)
    v_sub_nc_u32        v(17), v(13), v(16)
    v_cmp_ge_u32        v(17), v(14)
    v_cndmask_b32_e64   v(18), k(0), k(1), VCC
    v_add_nc_u32        v(15), v(15), v(18)     ; too small: one more
    v_sub_nc_u32        v(16), k(0), v(15)
    v_cmp_gt_i32        k(0), v(10)
    v_cndmask_b32       v(15), v(15), v(16)     ; sign(v)
    ; scale = fp16(fl(fl(d m) / 127)), 0 when m = 0
    v_cvt_f32_f16       v(9), v(9)
    v_cvt_f32_u32       v(16), v(12)
    v_mul_f32           v(16), v(9), v(16)
    v_mov_b32           v(17), lit(0x42fe0000)
    XDIV                v(18), v(16), v(17), v(19), v(20), v(21), v(22)
    v_cvt_f16_f32       v(18), v(18)
    v_and_b32           v(18), lit(0xffff), v(18)
    v_cmp_eq_u32        k(0), v(12)
    v_cndmask_b32_e64   v(18), v(18), k(0), VCC
    v_cndmask_b32_e64   v(15), v(15), k(0), VCC
    v_mov_b32           v(29), v(18)
    v_mov_b32           v(28), v(15)
    v_cvt_f32_f16       v(18), v(18)
    v_cvt_f32_i32       v(15), v(15)
    v_mul_f32           v(20), v(15), v(18)
.store:
    s_cmp_eq_u32        s(15), k(1)
    s_cbranch_scc0      .f32
    ; the Q8_0 row: codes at out + y stride + 32 b, scales at + K + 2 b
    s_mul_i32           s(26), s(3), s(14)
    SADD64              s(28), s(6), s(26)
    s_lshl_b32          s(26), s(20), k(5)
    v_add_nc_u32        v(2), s(26), v(1)
    global_store_b8     v(2), v(28), s(28)
    s_lshl_b32          s(26), s(20), k(1)
    s_add_u32           s(26), s(26), s(10)
    v_mov_b32           v(2), s(26)
    v_cmpx_eq_u32       k(0), v(1)
    global_store_b16    v(2), v(29), s(28)
    s_branch            .done
.f32:
    s_mul_i32           s(26), s(3), s(14)
    s_lshl_b32          s(27), s(20), k(5)
    s_add_u32           s(26), s(26), s(27)
    s_lshl_b32          s(26), s(26), k(2)
    SADD64              s(28), s(6), s(26)
    v_lshlrev_b32       v(2), k(2), v(1)
    global_store_b32    v(2), v(20), s(28)
.done:
    KEND
