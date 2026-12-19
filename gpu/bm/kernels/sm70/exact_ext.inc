; ============================================================================
; kernels/sm70/exact_ext.inc - what the sm86 exact kernels (kernels/sm86/
; exact_*.inc) need on Volta beyond sass_sm70.inc: Volta has no IMMA and no
; F2FP. Volta's encodings only (00-engine/kernels/sm70/dense/sass_sm70.inc).
; ============================================================================
%ifndef TIE_EXACT_EXT_INC
%define TIE_EXACT_EXT_INC

; S_F32_TO_F16_PACK Rd, RZ, Rb, ctrl: fp16(Rb) (RN) in the low half, 0 in the
; high one, as F2FP.PACK_AB Rd, RZ, Rb gives it. F2F is variable-latency on
; Volta (scoreboard 5, which no exact kernel uses otherwise). The exact
; kernels pack with RZ as the high half only.
%macro S_F32_TO_F16_PACK 4
    S_F2F_F16_F32       %1, %3, CTRL_WR(5, 1)
    S_LOP3_I            %1, %1, 0xffff, LOP3_AND, CTRL_WAIT(32, 6)
%endmacro

; XI2F d, s, T: float(s) (RN) for any int32 s. sass_sm70.inc's S_I2F_S32 is
; the magic-float add, exact for |s| <= 2^22 only (every other I2F of the
; exact kernels: codes, scales, block totals); XDIV's mantissas and
; remainders and XSQRT's residue take this: s = 65536 hi + lo (lo = s & 0xffff,
; hi the sign-extended top half), both exact by the magic add, 65536 hi exact
; by one FMUL, then one FADD fl(65536 hi + lo): the one rounding of I2F (the
; instructions upstream's Volta kernels use; FFMA with an immediate they do not).
%define XI2F(d, s, t) XI2F70 d, s, t
%macro XI2F70 3
    S_SHF_R_U32_I       %3, %2, 16, CTRL_ALU(6)                ; top half
    S_LOP3_I            %1, %2, 0xffff, LOP3_AND, CTRL_ALU(6)  ; lo
    S_LOP3_I            %3, %3, 0x8000, LOP3_XOR, CTRL_ALU(6)  ; hi + 0x8000
    S_IADD3_I           %1, %1, 0x4b400000, RZ, CTRL_ALU(6)
    S_IADD3_I           %3, %3, (0x4b400000 - 0x8000), RZ, CTRL_ALU(6)
    S_FADD_I            %1, %1, 0xcb400000, CTRL_ALU(6)        ; float(lo)
    S_FADD_I            %3, %3, 0xcb400000, CTRL_ALU(6)        ; float(hi)
    S_FMUL_I            %3, %3, 0x47800000, CTRL_ALU(6)        ; 65536 hi (exact)
    S_FADD_R            %1, %3, %1, CTRL_ALU(6)                ; fl(65536 hi + lo)
%endmacro

; XG_MMAS A, B: kernels/sm86/exact_gemm.inc's k-step of four IMMA.16832.S8
; (D = magic + the 16 x 8 x 32 integer products of m tile mt, n tile nt)
; without IMMA: the warp puts its fragments in shared memory in their
; memory order (A rows r at 32 r + 8 t: bytes 8t..8t+3 then 8t+4..8t+7,
; tokens likewise), and each lane computes its own 16 outputs (rows g, g+8
; of both m tiles x tokens 2t, 2t+1 of both n tiles: IMMA's D layout) as
; eight IDP4A.S8.S8 over the 32 bytes. The weights' and the activations'
; bytes are in the same order, so each total is the block's exact integer
; T, as IMMA's: D = 1.5 * 2^23 + T as an int32, bits a float takes exactly.
; A warp's region: 1536 bytes at 1536 warp (A 1024: rows 0..31; B 512:
; tokens 0..15) -- 6 KB a CTA. Temps R212..R247 (regs 248 on the rows),
; scoreboard 5.
%macro XG_MMAS 2
    S_IMAD_I            212, 173, 2, 172, CTRL_ALU(6)        ; warp = wm + 2 wn
    S_IMAD_I            212, 212, 1536, RZ, CTRL_ALU(6)      ; W
    S_IMAD_I            214, R2, 32, 212, CTRL_ALU(6)        ; W + 32 g
    S_IMAD_I            215, R3, 64, 212, CTRL_ALU(1)        ; W + 64 t
    S_IMAD_I            213, R3, 8, 214, CTRL_ALU(6)         ; W + 32 g + 8 t
    S_IADD3_I           215, 215, 1024, RZ, CTRL_ALU(1)      ; tokens 2t of n tile 0
    %assign _mt 0
    %rep 2
    S_STS               213, (512 * _mt), (%1 + 4 * _mt + 0), CTRL_RD(5, 1)
    S_STS               213, (512 * _mt + 4), (%1 + 4 * _mt + 2), CTRL_RD(5, 1)
    S_STS               213, (512 * _mt + 256), (%1 + 4 * _mt + 1), CTRL_RD(5, 1)
    S_STS               213, (512 * _mt + 260), (%1 + 4 * _mt + 3), CTRL_RD(5, 1)
    %assign _mt (_mt + 1)
    %endrep
    S_STS_64            213, 1024, %2, CTRL_RD(5, 1)
    S_STS_64            213, 1280, (%2 + 2), CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    %assign _mt 0
    %rep 2
    S_LDS_128           216, 214, (512 * _mt), CTRL_WR(5, 1)
    S_LDS_128           220, 214, (512 * _mt + 16), CTRL_WR(5, 1)
    S_LDS_128           224, 214, (512 * _mt + 256), CTRL_WR(5, 1)
    S_LDS_128           228, 214, (512 * _mt + 272), CTRL_WR(5, 1)
    %assign _nt 0
    %rep 2
    S_LDS_128           232, 215, (256 * _nt), CTRL_WR(5, 1)
    S_LDS_128           236, 215, (256 * _nt + 16), CTRL_WR(5, 1)
    S_LDS_128           240, 215, (256 * _nt + 32), CTRL_WR(5, 1)
    S_LDS_128           244, 215, (256 * _nt + 48), CTRL_WR(5, 2)
    S_NOP               CTRL_WAIT(32, 2)
    %assign _w 0
    %rep 8
    %assign _i 0
    %rep 4
    %assign _d (40 + 8 * _mt + 4 * _nt + _i)
    %assign _a (216 + 8 * (_i >> 1) + _w)
    %assign _b (232 + 8 * (_i & 1) + _w)
    %if _w == 0
    S_IDP4A_S8          _d, _a, _b, R4, CTRL_ALU(2)
    %else
    S_IDP4A_S8          _d, _a, _b, _d, CTRL_ALU(2)
    %endif
    %assign _i (_i + 1)
    %endrep
    %assign _w (_w + 1)
    %endrep
    %assign _nt (_nt + 1)
    %endrep
    %assign _mt (_mt + 1)
    %endrep
    S_NOP               CTRL_ALU(8)
%endmacro

%endif
