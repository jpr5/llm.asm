; ============================================================================
; k_steer: OP_STEER, what a steering file does to a layer (docs/STEERING.md), by the steps of docs/EXACT.md
; "Steering", in both modes: every float step is one IEEE operation with its subnormals.
;   A workgroup of eight waves a row.  Wave w takes the directions w, w + 8, ..: 32 lanes are the contract's 32 sums
;   (each product and each sum rounded), then the 32-lane tree; t + (-b), the clamp, and c' = fl(-a t) goes to LDS.
;   A barrier: every c' comes from the row as it was.  Then the row's 32-blocks are shared out (wave w: blocks
;   w, w + 8, ..), four at a time: h = fl(h + fl(c' w)) for each direction in order, and one store.
;   A direction whose strength is 0 is left out.
;   grid (rows), block 256, LDS 256 (32 c', then 32 times whether the strength is one)
;   kernarg +0 in  +8 sets (STS_*, 32 bytes each)  +16 u32 [rows]: each row's set (0: all have set 1)  +24 out
;   +32 u32 K, the rows' stride too  +36 u32 1: added to out
; ============================================================================
; STEER_OUT n: n of the wave's blocks from s(31) on, 1,024 bytes apart
%macro STEER_OUT 1
    s_lshl_b32          s(32), s(31), k(7)      ; 128 b
    SADD64              s(34), s(20), s(32)     ; the row's blocks
%assign t 0
%rep %1
    global_load_b32     v(20 + t), v(3), s(34), 1024 * t
%assign t t + 1
%endrep
    s_mov_b32           s(33), k(0)             ; j
    s_mov_b32           s(36), s(26)            ; what it writes
    s_mov_b32           s(37), s(27)
%%dir:
    s_cmp_ge_u32        s(33), s(16)
    s_cbranch_scc1      %%put
    s_lshl_b32          s(38), s(33), k(2)
    v_mov_b32           v(5), s(38)
    ds_load_b32         v(6), v(5), 0           ; c'
    ds_load_b32         v(7), v(5), 128         ; is there a strength?
    SADD64              s(38), s(36), s(32)
%assign t 0
%rep %1
    global_load_b32     v(24 + t), v(3), s(38), 1024 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_ALL
    v_readfirstlane_b32 s(39), v(7)
    s_cmp_eq_u32        s(39), k(0)
    s_cbranch_scc1      %%skip
%assign t 0
%rep %1
    v_mul_f32           v(24 + t), v(6), v(24 + t)
    v_add_f32           v(20 + t), v(20 + t), v(24 + t)
%assign t t + 1
%endrep
%%skip:
    s_add_u32           s(36), s(36), s(19)
    s_addc_u32          s(37), s(37), k(0)
    s_add_u32           s(33), s(33), k(1)
    s_branch            %%dir
%%put:
    s_waitcnt           WAIT_ALL
    SADD64              s(34), s(22), s(32)
    s_cmp_eq_u32        s(13), k(0)
    s_cbranch_scc1      %%store
%assign t 0
%rep %1
    global_load_b32     v(24 + t), v(3), s(34), 1024 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_ALL
%assign t 0
%rep %1
    v_add_f32           v(20 + t), v(24 + t), v(20 + t)
%assign t t + 1
%endrep
%%store:
%assign t 0
%rep %1
    global_store_b32    v(3), v(20 + t), s(34), 1024 * t
%assign t t + 1
%endrep
%endmacro

KD k_steer_kd, k_steer, 40, 256, 64, RSRC2_X
    s_load_b256         s(4), s(0), 0           ; s4 in, s6 sets, s8 the rows' sets, s10 out
    s_load_b64          s(12), s(0), 32         ; s12 K, s13 flags
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(24), v(1)             ; wave
    v_and_b32           v(1), k(31), v(0)       ; lane
    v_lshlrev_b32       v(3), k(2), v(1)        ; 4 lane
    XSEL_INIT           s(40), s(41)
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(25), k(1)
    s_or_b32            s(28), s(8), s(9)
    s_cmp_eq_u32        s(28), k(0)
    s_cbranch_scc1      .set
    s_lshl_b32          s(28), s(2), k(2)
    SADD64              s(14), s(8), s(28)
    s_load_b32          s(25), s(14), 0
    s_waitcnt           WAIT_LGKM0
.set:
    s_lshl_b32          s(28), s(25), k(5)      ; (STS_BYTES)
    SADD64              s(14), s(6), s(28)
    s_load_b256         s(44), s(14), 0         ; s44 reads, s46 writes, s48 coefficients, s50 how many, s51 flags
    s_lshl_b32          s(19), s(12), k(2)      ; 4 K
    s_mul_i32           s(28), s(2), s(19)
    SADD64              s(20), s(4), s(28)      ; the row
    SADD64              s(22), s(10), s(28)     ; where it goes
    s_lshr_b32          s(30), s(12), k(5)      ; blocks
    s_waitcnt           WAIT_LGKM0
    s_mov_b32           s(16), s(50)
    s_mov_b32           s(17), s(51)
    s_mov_b32           s(26), s(46)
    s_mov_b32           s(27), s(47)
    s_mov_b32           s(18), s(24)            ; j = wave
.sum:
    s_cmp_ge_u32        s(18), s(16)
    s_cbranch_scc1      .summed
    s_lshl_b32          s(28), s(18), k(3)
    SADD64              s(14), s(48), s(28)
    s_load_b64          s(42), s(14), 0         ; s42 -a (a vector to add: a), s43 -b
    s_waitcnt           WAIT_LGKM0
    v_mov_b32           v(8), s(42)             ; a vector to add: c' = a
    s_bitcmp1_b32       s(17), k(2)             ; (STF_ADD)
    s_cbranch_scc1      .have
    s_mul_i32           s(28), s(18), s(19)
    SADD64              s(34), s(44), s(28)     ; what it reads
    s_mov_b32           s(36), s(20)
    s_mov_b32           s(37), s(21)
    v_mov_b32           v(2), k(0)              ; the lane's sum
    s_mov_b32           s(31), k(0)
.l8:                                            ; eight blocks a step
    s_add_u32           s(32), s(31), k(8)
    s_cmp_gt_u32        s(32), s(30)
    s_cbranch_scc1      .l1
%assign t 0
%rep 8
    global_load_b32     v(20 + t), v(3), s(36), 128 * t
    global_load_b32     v(28 + t), v(3), s(34), 128 * t
%assign t t + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign t 0
%rep 8
    v_mul_f32           v(20 + t), v(28 + t), v(20 + t)
    v_add_f32           v(2), v(2), v(20 + t)
%assign t t + 1
%endrep
    s_add_u32           s(36), s(36), lit(1024)
    s_addc_u32          s(37), s(37), k(0)
    s_add_u32           s(34), s(34), lit(1024)
    s_addc_u32          s(35), s(35), k(0)
    s_mov_b32           s(31), s(32)
    s_branch            .l8
.l1:
    s_cmp_ge_u32        s(31), s(30)
    s_cbranch_scc1      .tree
    global_load_b32     v(20), v(3), s(36)
    global_load_b32     v(28), v(3), s(34)
    s_waitcnt           WAIT_VM0
    v_mul_f32           v(20), v(28), v(20)
    v_add_f32           v(2), v(2), v(20)
    s_add_u32           s(36), s(36), lit(128)
    s_addc_u32          s(37), s(37), k(0)
    s_add_u32           s(34), s(34), lit(128)
    s_addc_u32          s(35), s(35), k(0)
    s_add_u32           s(31), s(31), k(1)
    s_branch            .l1
.tree:
    XTREE32             v(4), v(2), v(5), s(40), s(41)
    v_readlane_b32      s(28), v(4), k(0)
    v_mov_b32           v(8), s(28)
    v_add_f32           v(8), s(43), v(8)       ; t - b
    s_bitcmp1_b32       s(17), k(0)             ; (STF_RELU)
    s_cbranch_scc0      .scale
    XMAX_SEL            v(8), v(8), k(0), s(28) ; t > 0 ? t : +0 (NaN: +0)
.scale:
    v_mul_f32           v(8), s(42), v(8)       ; c'
.have:
    s_lshl_b32          s(28), s(18), k(2)
    v_mov_b32           v(5), s(28)
    s_lshl_b32          s(28), s(42), k(1)      ; 0: no strength, of either sign
    v_mov_b32           v(6), s(28)
    s_mov_b32           s(29), EXEC
    v_cmpx_eq_u32       k(0), v(1)
    ds_store_b32        v(5), v(8), 0
    ds_store_b32        v(5), v(6), 128
    s_mov_b32           EXEC, s(29)
    s_add_u32           s(18), s(18), k(8)
    s_branch            .sum
.summed:
    s_waitcnt           WAIT_ALL
    s_barrier
    s_mov_b32           s(31), s(24)
.out4:
    s_add_u32           s(28), s(31), k(24)
    s_cmp_ge_u32        s(28), s(30)
    s_cbranch_scc1      .out
    STEER_OUT           4
    s_add_u32           s(31), s(31), k(32)
    s_branch            .out4
.out:
    s_cmp_ge_u32        s(31), s(30)
    s_cbranch_scc1      .done
    STEER_OUT           1
    s_add_u32           s(31), s(31), k(8)
    s_branch            .out
.done:
    KEND
