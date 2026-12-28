; ============================================================================
; att.asm -- fast mode's attention for a chunk of a prompt: k_att128 (Qwen3's heads
; of 128) and k_att256 (Qwen3.5's of 256, with their gate), for Blackwell.
;
; A chunk far into a prompt reads the K and V of all the tokens before it, and by its
; times a GB10 waits for its L2 cache more than for its tensor cores.  So a CTA takes 128
; tokens of one head (eight warps, 16 each) and reads each K and V once for all of
; them, through shared memory: 16 keys at a time, the next 16 while it works on
; these.  A warp multiplies its Q by the K, once, and the softmax by all of the V.
;
; The softmax has no maximum to look for at each step: a warp keeps the exponents
; relative to a number of its own, m, and moves m (and what it has summed up) only
; when one gets larger than LIMIT.  The sums stay with their lanes until the end.
;
;   c0[0x160] u64 out      0x168 u64 K       0x170 u64 V      f16, a layer's cache
;     [0x178] u64 Q        0x180 u64 gate    f32 (att256's gate: sigmoid, times the result)
;     [0x188] u32 rows B   0x18c u32 the first one's position
;     [0x190] u32 values from one row of Q to the next, 0x194 of the output
;     [0x198] u32 bytes from one key to the next, 0x19c from one KV head to the next
;     [0x1a0] u32 the heads a KV head as 65536 / n, rounded up
;     [0x1a4] f32 the scores' scale times log2(e), 0x1a8 u32 the grid's y
;   grid = (heads, B / 128 rounded up, 1), block = 256, 250 registers
;   k_att128: shared memory 0x4400, the output packed f16 as the dense prompt GEMMs read
;   it (f16p.asm), k_att128f's f32; k_att256: 0x8400, f32
; ============================================================================
%include "sass_sm86.inc"
%ifndef ATT_IN_PACK                             ; (the x86-64 pack has these macros already: kq128_code.inc)
%include "sass_qwen35_ext.inc"
%endif
%ifndef F32_ZERO
%define F32_ZERO 0
%endif
%define A_ONE       0x3f800000
%define A_NLOG2E    0xbfb8aa3b                  ; -log2(e)
%define A_NLIMIT    0xc0a00000                  ; -5: an exponent that m has to follow
%define A_NINF      0xff800000

%ifnmacro HMMA_B_ADDRESS
%macro HMMA_B_ADDRESS 6                         ; to, base, row, value, values a row, six registers
    S_SHF_R_U32_I       (%6+0), %3, 4, CTRL_ALU(6)
    S_LOP3_I            (%6+1), %3, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+2), %3, 8, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+3), %4, 0xfffffff0, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+4), %4, 6, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            (%6+5), %4, 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            (%6+0), (%6+0), %5, RZ, CTRL_ALU(6)
    S_IMAD_I            (%6+1), (%6+1), 64, (%6+2), CTRL_ALU(6)
    S_IMAD_I            (%6+3), (%6+3), 32, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       (%6+5), (%6+5), 1, CTRL_ALU(6)
    S_IMAD_I            (%6+0), (%6+0), 32, (%6+1), CTRL_ALU(6)
    S_IMAD_I            (%6+3), (%6+4), 8, (%6+3), CTRL_ALU(6)
    S_IADD3_R           (%6+0), (%6+0), (%6+3), (%6+5), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %1, (%6+0), 1, %2, CTRL_ALU(6)
%endmacro
%endif

; Registers.  Q 0 .., 4 for each 16 channels; the sums after it, 8 for each; then
; what comes from shared memory (AL), what goes there next (AG), the scores (AS)
%define AQ      0
%define AO      (AD / 4)
%define AL      (AO + AD / 2)
%define AG      (AL + 16)
%define AS      (AL + 32)
%define AM      (AL + 40)                       ; m of the lane's two rows
%define AN      (AL + 42)                       ; their sums of the softmax's weights
%define AK      (AL + 44)                       ; the next K, and V
%define AV      (AL + 46)
%define ASTS    (AL + 48)                       ; the lane's place in shared memory, storing
%define ALK     (AL + 49)                       ; and loading K, and V
%define ALV     (AL + 50)
%define AT      (AL + 51)                       ; the 16 keys at hand
%define ATW     (AL + 52)                       ; the warp's last ones, the CTA's
%define ATC     (AL + 53)
%define ALEFT   (AL + 54)                       ; the last key of all less the lane's row
%define ASC     (AL + 55)
; Shared memory: a key's row and 16 bytes more, so that rows start in other banks
%define AP      (2 * AD + 16)
%define AKV     (16 * AP)                       ; V's place after K's
%define ABUF    (2 * AKV)                       ; two of both
%define AJ      (AD / 128)                      ; 16-byte loads a lane and tile

%macro ATT_FETCH 0                              ; the K and V of the lane, where P0
    %assign _i 0
    %rep 8*AJ
        S_MOV_I     (AG+_i), 0, CTRL_ALU(1), PRED_NP0
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep AJ
        S_LDG_E_128 (AG+4*_i), AK, (256*_i), CTRL_WR(5, 1), PRED_P0
        S_LDG_E_128 (AG+4*AJ+4*_i), AV, (256*_i), CTRL_WR(5, 1), PRED_P0
        %assign _i _i+1
    %endrep
%endmacro

%macro ATT_PUT 1                                ; to the shared memory's half %1
    %assign _i 0
    %rep AJ
        S_STS_128   ASTS, (%1*ABUF+256*_i), (AG+4*_i), CTRL_RD_WAIT(4, (_i==0)*32, 1)
        S_STS_128   ASTS, (%1*ABUF+AKV+256*_i), (AG+4*AJ+4*_i), CTRL_RD(4, 1)
        %assign _i _i+1
    %endrep
%endmacro

; the next tile is loaded from here on: AT is the one at hand
%macro ATT_AHEAD 0
    S_MOV_C0            (AG+0), 0x198, CTRL_WAIT(16, 1)
    S_IADD3_I           (AG+1), AT, 1, RZ, CTRL_ALU(6)
    S_SHL_I             (AG+2), (AG+1), 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   AK, (AG+0), 16, AK, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   AV, (AG+0), 16, AV, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LE, P0, (AG+2), ALEFT, CTRL_YLD(13)
    S_ISETP_S32_R       CMP_LE, P0, (AG+1), ATC, CTRL_YLD(13), PRED_P0
    ATT_FETCH
%endmacro

; ATT name, heads' values, 0: f32 with a gate, 1: packed f16, 2: f32
%macro ATT 3
%define AD %2
    align 256
    global %1
%1:
%ifdef SASS_SM120
    S_CCTL_IVALL
%endif
    S_S2R               (AL+0), SR_TID_X, CTRL_WR(0, 2)
    S_S2R               (AL+1), SR_CTAID_X, CTRL_WR(0, 2)
    S_S2R               (AL+2), SR_CTAID_Y, CTRL_WR(0, 2)
    S_MOV_C0            (AL+3), 0x1a8, CTRL_ALU(1)
    S_MOV_C0            (AL+7), 0x188, CTRL_ALU(1)
    S_MOV_C0            (AL+8), 0x18c, CTRL_ALU(6)
    S_ISUB_R            (AL+2), (AL+3), (AL+2), CTRL_WAIT(1, 6)
    S_IADD3_I           (AL+2), (AL+2), -1, RZ, CTRL_ALU(6)         ; the longest first
    S_SHF_R_U32_I       (AL+4), (AL+0), 5, CTRL_ALU(1)              ; warp
    S_LOP3_I            (AL+5), (AL+0), 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            (AL+6), (AL+2), 8, (AL+4), CTRL_ALU(6)
    S_SHL_I             (AL+6), (AL+6), 4, CTRL_ALU(6)              ; the warp's first row
    S_IADD3_I           (AL+9), (AL+7), -1, (AL+8), CTRL_ALU(6)     ; the last key of all
    ; the last tile of the warp and of the CTA
    S_IADD3_I           (AL+10), (AL+6), 15, (AL+8), CTRL_ALU(6)
    S_IMIN_U32_R        (AL+10), (AL+10), (AL+9), CTRL_ALU(6)
    S_SHF_R_U32_I       ATW, (AL+10), 4, CTRL_ALU(1)
    S_IMAD_I            (AL+11), (AL+2), 128, (AL+8), CTRL_ALU(6)
    S_IADD3_I           (AL+11), (AL+11), 127, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        (AL+11), (AL+11), (AL+9), CTRL_ALU(6)
    S_SHF_R_U32_I       ATC, (AL+11), 4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (AL+6), (AL+7), CTRL_YLD(13)    ; a warp without rows helps to load
    S_MOV_I             ATW, -1, CTRL_ALU(6), PRED_NP6
    S_MOV_I             AT, 0, CTRL_ALU(1)
    S_MOV_C0            ASC, 0x1a4, CTRL_ALU(1)
    ; where the lane loads: key tid / 16, its bytes 16 (tid & 15) + 256 j
    S_SHF_R_U32_I       (AL+12), (AL+0), 4, CTRL_ALU(1)
    S_LOP3_I            (AL+13), (AL+0), 15, LOP3_AND, CTRL_ALU(6)
    S_ISUB_R            ALEFT, (AL+9), (AL+12), CTRL_ALU(1)
    S_SHL_I             (AL+13), (AL+13), 4, CTRL_ALU(6)
    S_IMAD_I            ASTS, (AL+12), AP, (AL+13), CTRL_ALU(1)
    S_MOV_C0            (AL+14), 0x1a0, CTRL_ALU(1)
    S_MOV_C0            (AL+15), 0x19c, CTRL_ALU(6)
    S_IMAD_R            (AL+14), (AL+1), (AL+14), RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       (AL+14), (AL+14), 16, CTRL_ALU(6)           ; the KV head
    S_IMAD_R            (AL+14), (AL+14), (AL+15), (AL+13), CTRL_ALU(6)
    S_MOV_C0            (AL+15), 0x198, CTRL_ALU(6)
    S_IMAD_R            (AL+14), (AL+12), (AL+15), (AL+14), CTRL_ALU(6)
    S_MOV_C0            (AG+0), 0x168, CTRL_ALU(1)
    S_MOV_C0            (AG+1), 0x16c, CTRL_ALU(1)
    S_MOV_C0            (AG+2), 0x170, CTRL_ALU(1)
    S_MOV_C0            (AG+3), 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   AK, (AL+14), 1, (AG+0), CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   AV, (AL+14), 1, (AG+2), CTRL_ALU(6)
    ; K for the scores: key 8 (lane / 16) + lane % 8, V turned: key lane % 16
    S_SHF_R_U32_I       (AL+12), (AL+5), 4, CTRL_ALU(1)
    S_LOP3_I            (AL+13), (AL+5), 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (AL+14), (AL+5), 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            (AL+13), (AL+12), 8, (AL+13), CTRL_ALU(6)
    S_SHL_I             (AL+14), (AL+14), 1, CTRL_ALU(6)
    S_IMAD_I            ALK, (AL+13), AP, (AL+14), CTRL_ALU(1)
    S_LOP3_I            (AL+13), (AL+5), 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             (AL+12), (AL+12), 4, CTRL_ALU(6)
    S_IMAD_I            (AL+13), (AL+13), AP, (AL+12), CTRL_ALU(6)
    S_IADD3_I           ALV, (AL+13), AKV, RZ, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GE, P0, ALEFT, 0, CTRL_YLD(13)
    ATT_FETCH
    ; the warp's Q: a lane has two neighbouring channels of rows g and g + 8, of each 8 channels
    %assign _i 0
    %rep AD/2
        S_MOV_I         (AO+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA               .loaded, PRED_NP6, CTRL_ALU(5)
    S_SHF_R_U32_I       (AL+12), (AL+5), 2, CTRL_ALU(1)
    S_LOP3_I            (AL+13), (AL+5), 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           (AL+12), (AL+12), (AL+6), RZ, CTRL_ALU(6)   ; g
    S_SHL_I             (AL+13), (AL+13), 1, CTRL_ALU(6)
    S_IMAD_I            (AL+13), (AL+1), AD, (AL+13), CTRL_ALU(1)
    S_MOV_C0            (AL+14), 0x190, CTRL_ALU(6)
    S_IMAD_R            (AL+13), (AL+12), (AL+14), (AL+13), CTRL_ALU(1)
    S_MOV_C0            (AL+2), 0x178, CTRL_ALU(1)
    S_MOV_C0            (AL+3), 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (AL+2), (AL+13), 4, (AL+2), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (AL+4), (AL+14), 32, (AL+2), CTRL_ALU(1)
    S_IADD3_I           (AL+13), (AL+12), 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, (AL+12), (AL+7), CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, (AL+13), (AL+7), CTRL_YLD(13)
    %assign _k 0
    %rep AD/16
        S_LDG_E_64      (AO+8*_k+0), (AL+2), (64*_k), CTRL_WR(0, 1), PRED_P1
        S_LDG_E_64      (AO+8*_k+2), (AL+4), (64*_k), CTRL_WR(0, 1), PRED_P2
        S_LDG_E_64      (AO+8*_k+4), (AL+2), (64*_k+32), CTRL_WR(0, 1), PRED_P1
        S_LDG_E_64      (AO+8*_k+6), (AL+4), (64*_k+32), CTRL_WR(0, 1), PRED_P2
        %assign _k _k+1
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _k 0
    %rep AD/4
        S_F32_TO_F16_PACK (AQ+_k), (AO+2*_k+1), (AO+2*_k), CTRL_ALU(1)
        %assign _k _k+1
    %endrep
    S_NOP               CTRL_ALU(6)
.loaded:
    %assign _i 0
    %rep AD/2
        S_MOV_I         (AO+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_MOV_I         (AM+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ATT_PUT 0
    S_NOP               CTRL_ALU(2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    ATT_AHEAD

%assign _u 0
%rep 2
.tile%[_u]:
    S_ISETP_S32_R       CMP_LE, P5, AT, ATW, CTRL_YLD(13)
    S_BRA               .next%[_u], PRED_NP5, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_MOV_I         (AS+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; the scores, Q by K
    %assign _k 0
    %rep AD/64
        %assign _i 0
        %rep 4
            S_LDSM_16_M88_4 (AL+4*_i), ALK, (_u*ABUF+32*(_k+_i)), CTRL_WR(_i, 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 AS, (AQ+4*(_k+_i)), (AL+4*_i), AS, CTRL_WAIT_YLD((1<<_i), 12)
            S_HMMA_16816_F32 (AS+4), (AQ+4*(_k+_i)), (AL+4*_i+2), (AS+4), CTRL_YLD(12)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_IADD3_I           (AL+0), AT, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_GE, P4, (AL+0), ATW, CTRL_YLD(13)       ; keys after a row's own are in the last two only
    S_ISETP_U32_I       CMP_EQ, P1, AT, 0, CTRL_YLD(13)
    S_NOP               CTRL_YLD(12)
    S_BRA               .mask%[_u], PRED_P4, CTRL_ALU(5)
.scores%[_u]:
    %assign _i 0
    %rep 8
        S_FFMA_NEGC_R   (AS+_i), (AS+_i), ASC, (AM+((_i>>1)&1)), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP               CTRL_ALU(4)
    S_FMAX_R            (AL+0), (AS+0), (AS+1), CTRL_ALU(1)
    S_FMAX_R            (AL+1), (AS+4), (AS+5), CTRL_ALU(1)
    S_FMAX_R            (AL+2), (AS+2), (AS+3), CTRL_ALU(1)
    S_FMAX_R            (AL+3), (AS+6), (AS+7), CTRL_ALU(6)
    S_FMAX_R            (AL+0), (AL+0), (AL+1), CTRL_ALU(1)         ; row g's
    S_FMAX_R            (AL+2), (AL+2), (AL+3), CTRL_ALU(6)         ; row g + 8's
    S_FMAX_R            (AL+1), (AL+0), (AL+2), CTRL_ALU(6)
    S_FADD_I            (AL+1), (AL+1), A_NLIMIT, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, (AL+1), RZ, CTRL_YLD(13)
    S_VOTE_ANY          (AL+3), P0, P0, CTRL_YLD(13)
    S_BRA               .move%[_u], PRED_P1, CTRL_ALU(5)
    S_BRA               .move%[_u], PRED_P0, CTRL_ALU(5)
.weights%[_u]:
    %assign _i 0
    %rep 8
        S_MUFU          MUFU_EX2, (AS+_i), (AS+_i), CTRL_WR(0, 1)
        %assign _i _i+1
    %endrep
    ; V while the weights are made
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (AL+4*_i), ALV, (_u*ABUF+32*_i), CTRL_WR(1+(_i>>1), 1)
        %assign _i _i+1
    %endrep
    S_FFMA_I            (AN+0), (AS+0), A_ONE, (AN+0), CTRL_WAIT(1, 1)
    S_FFMA_I            (AN+1), (AS+2), A_ONE, (AN+1), CTRL_ALU(4)
    S_FADD_R            (AN+0), (AN+0), (AS+1), CTRL_ALU(1)
    S_FADD_R            (AN+1), (AN+1), (AS+3), CTRL_ALU(4)
    S_FADD_R            (AN+0), (AN+0), (AS+4), CTRL_ALU(1)
    S_FADD_R            (AN+1), (AN+1), (AS+6), CTRL_ALU(4)
    S_FADD_R            (AN+0), (AN+0), (AS+5), CTRL_ALU(1)
    S_FADD_R            (AN+1), (AN+1), (AS+7), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (AS+0), (AS+1), (AS+0), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (AS+1), (AS+3), (AS+2), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (AS+2), (AS+5), (AS+4), CTRL_ALU(1)
    S_F32_TO_F16_PACK   (AS+3), (AS+7), (AS+6), CTRL_ALU(8)
    ; the weights by V
    %assign _k 0
    %rep AD/64
        %if _k
            %assign _i 0
            %rep 4
                S_LDSM_16_MT88_4 (AL+4*_i), ALV, (_u*ABUF+32*(_k+_i)), CTRL_WR(1+(_i>>1), 1)
                %assign _i _i+1
            %endrep
        %endif
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 (AO+8*(_k+_i)), AS, (AL+4*_i), (AO+8*(_k+_i)), CTRL_WAIT(((_i&1)==0) << (1+(_i>>1)), 4)
            S_HMMA_16816_F32 (AO+8*(_k+_i)+4), AS, (AL+4*_i+2), (AO+8*(_k+_i)+4), CTRL_ALU(4+4*(_i==3))
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
.next%[_u]:
    ; what has come goes into the other half, and what comes after it is asked for
    S_ISETP_U32_R       CMP_EQ, P3, AT, ATC, CTRL_YLD(13)
    S_BRA               .done, PRED_P3, CTRL_ALU(5)
    ATT_PUT (1-_u)
    S_IADD3_I           AT, AT, 1, RZ, CTRL_ALU(2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    ATT_AHEAD
    %if _u
    S_BRA               .tile0, PRED_PT, CTRL_ALU(5)
    %endif
    %assign _u _u+1
%endrep

%assign _u 0
%rep 2
; keys after the row's own
.mask%[_u]:
    S_S2R               (AL+0), SR_TID_X, CTRL_WR(0, 2)
    S_S2R               (AL+1), SR_CTAID_Y, CTRL_WR(0, 2)
    S_MOV_C0            (AL+2), 0x1a8, CTRL_ALU(1)
    S_MOV_C0            (AL+3), 0x18c, CTRL_ALU(6)
    S_ISUB_R            (AL+1), (AL+2), (AL+1), CTRL_WAIT(1, 6)
    S_IADD3_I           (AL+1), (AL+1), -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       (AL+2), (AL+0), 5, CTRL_ALU(6)
    S_IMAD_I            (AL+1), (AL+1), 8, (AL+2), CTRL_ALU(1)
    S_LOP3_I            (AL+4), (AL+0), 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       (AL+2), (AL+4), 2, CTRL_ALU(1)
    S_LOP3_I            (AL+4), (AL+4), 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            (AL+1), (AL+1), 16, (AL+2), CTRL_ALU(6)
    S_IADD3_R           (AL+0), (AL+1), (AL+3), RZ, CTRL_ALU(6)     ; row g's position
    S_IADD3_I           (AL+1), (AL+0), 8, RZ, CTRL_ALU(1)
    S_SHL_I             (AL+4), (AL+4), 1, CTRL_ALU(6)
    S_IMAD_I            (AL+4), AT, 16, (AL+4), CTRL_ALU(6)         ; the lane's keys
    S_IADD3_I           (AL+5), (AL+4), 1, RZ, CTRL_ALU(1)
    S_IADD3_I           (AL+6), (AL+4), 8, RZ, CTRL_ALU(1)
    S_IADD3_I           (AL+7), (AL+4), 9, RZ, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R   CMP_GT, P0, (AL+4+(_i&1)+((_i>>2)<<1)), (AL+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I         (AS+_i), A_NINF, CTRL_ALU(6), PRED_P0
        %assign _i _i+1
    %endrep
    S_BRA               .scores%[_u], PRED_PT, CTRL_ALU(5)
; m follows a row's largest score; the first tile gives it its first value (P1)
.move%[_u]:
    %assign _i 0
    %rep 2
        S_SHFL_BFLY     (AL+4+_i), (AL+2*_i), 2, CTRL_WR(_i, 2)
        %assign _i _i+1
    %endrep
    S_NOP               CTRL_WAIT(3, 1)
    S_FMAX_R            (AL+4), (AL+0), (AL+4), CTRL_ALU(1)
    S_FMAX_R            (AL+5), (AL+2), (AL+5), CTRL_ALU(6)
    S_SHFL_BFLY         (AL+6), (AL+4), 1, CTRL_WR(0, 2)
    S_SHFL_BFLY         (AL+7), (AL+5), 1, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    S_FMAX_R            (AL+4), (AL+4), (AL+6), CTRL_ALU(1)
    S_FMAX_R            (AL+5), (AL+5), (AL+7), CTRL_ALU(6)
    S_FMAX_R            (AL+4), (AL+4), RZ, CTRL_ALU(1), PRED_NP1
    S_FMAX_R            (AL+5), (AL+5), RZ, CTRL_ALU(6), PRED_NP1
    S_FADD_R            (AM+0), (AM+0), (AL+4), CTRL_ALU(1)
    S_FADD_R            (AM+1), (AM+1), (AL+5), CTRL_ALU(1)
    %assign _i 0
    %rep 8
        S_FSUB_R        (AS+_i), (AS+_i), (AL+4+((_i>>1)&1)), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA               .weights%[_u], PRED_P1, CTRL_ALU(5)
    S_FSUB_R            (AL+4), RZ, (AL+4), CTRL_ALU(1)
    S_FSUB_R            (AL+5), RZ, (AL+5), CTRL_ALU(6)
    S_MUFU              MUFU_EX2, (AL+4), (AL+4), CTRL_WR(0, 2)
    S_MUFU              MUFU_EX2, (AL+5), (AL+5), CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_FMUL_R            (AN+0), (AN+0), (AL+4), CTRL_ALU(1)
    S_FMUL_R            (AN+1), (AN+1), (AL+5), CTRL_ALU(1)
    %assign _i 0
    %rep AD/2
        S_FMUL_R        (AO+_i), (AO+_i), (AL+4+((_i>>1)&1)), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP               CTRL_ALU(6)
    S_BRA               .weights%[_u], PRED_PT, CTRL_ALU(5)
    %assign _u _u+1
%endrep

.done:
    S_EXIT              PRED_NP6, CTRL_ALU(5)
    ; one over the weights' sums over the row's four lanes.  Q is done with: 0 .. 31 are free
    S_SHFL_BFLY         R0, (AN+0), 2, CTRL_WR(0, 2)
    S_SHFL_BFLY         R1, (AN+1), 2, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R0, (AN+0), R0, CTRL_ALU(1)
    S_FADD_R            R1, (AN+1), R1, CTRL_ALU(6)
    S_SHFL_BFLY         R2, R0, 1, CTRL_WR(0, 2)
    S_SHFL_BFLY         R3, R1, 1, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R0, R0, R2, CTRL_ALU(1)
    S_FADD_R            R1, R1, R3, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, (AN+0), R0, CTRL_WR(0, 2)
    S_MUFU              MUFU_RCP, (AN+1), R1, CTRL_WR(1, 2)
    S_S2R               R0, SR_TID_X, CTRL_WR(2, 2)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(2, 2)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)
    S_MOV_C0            R3, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R4, 0x188, CTRL_ALU(6)
    S_ISUB_R            R2, R3, R2, CTRL_WAIT(4, 6)
    S_IADD3_I           R2, R2, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R2, R2, 8, R3, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R3, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R2, R2, 16, R3, CTRL_ALU(1)                 ; the lane's rows, R2 and R3
    S_SHL_I             R0, R0, 1, CTRL_ALU(6)
    S_IADD3_I           R3, R2, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R2, R4, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P6, R3, R4, CTRL_YLD(13)
    S_IMAD_I            R0, R1, AD, R0, CTRL_ALU(1)                 ; and its first value
    S_MOV_C0            R5, 0x194, CTRL_ALU(1)
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(6)
    %assign _i 0
    %rep AD/2
        S_FMUL_R        (AO+_i), (AO+_i), (AN+((_i>>1)&1)), CTRL_WAIT((_i==0)*3, 1)
        %assign _i _i+1
    %endrep
%if %3 == 1
    HMMA_B_ADDRESS      R8, R6, R2, R0, R5, R10
    %assign _t 0
    %rep AD/64
        %assign _j 0
        %rep 8
            S_F32_TO_F16_PACK (R16+_j), (AO+1+_t*32+_j*4), (AO+_t*32+_j*4), CTRL_WAIT((_j==0)*(_t>0)*32, 1)
            S_F32_TO_F16_PACK (R24+_j), (AO+3+_t*32+_j*4), (AO+2+_t*32+_j*4), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_NOP           CTRL_ALU(6)
        %assign _j 0
        %rep 8
            S_STG_E     R8, (_t*2048+(_j>>1)*512+(_j&1)*4), (R16+_j), CTRL_RD(5, 1), PRED_P5
            S_STG_E     R8, (_t*2048+(_j>>1)*512+(_j&1)*4+8), (R24+_j), CTRL_RD(5, 2), PRED_P6
            %assign _j _j+1
        %endrep
        %assign _t _t+1
    %endrep
%else
    S_IMAD_R            R9, R2, R5, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 32, R6, CTRL_ALU(6)
%if %3 == 2
    %assign _i 0
    %rep AD/8
        S_STG_E_64      R6, (32*_i), (AO+4*_i), CTRL_RD(5, 2), PRED_P5
        S_STG_E_64      R8, (32*_i), (AO+4*_i+2), CTRL_RD(5, 2), PRED_P6
        %assign _i _i+1
    %endrep
%else
    ; the gate, raw: each head's 256 follow its Q's 256, before the norm
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_IMAD_I            R4, R1, AD, R0, CTRL_ALU(6)
    S_IADD3_I           R4, R4, AD, RZ, CTRL_ALU(1)
    S_SHL_I             R5, R5, 1, CTRL_ALU(6)
    S_IMAD_R            R4, R2, R5, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R4, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R5, 32, R10, CTRL_ALU(6)
    %assign _t 0
    %rep AD/32
        %assign _i 0
        %rep 4
            S_LDG_E_64  (16+4*_i), R10, (128*_t+32*_i), CTRL_WR_WAIT(0, (_i==0)*(_t>0)*32, 1), PRED_P5
            S_LDG_E_64  (18+4*_i), R12, (128*_t+32*_i), CTRL_WR(0, 2), PRED_P6
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 16
            S_FMUL_I    (16+_i), (16+_i), A_NLOG2E, CTRL_WAIT((_i==0), 1)
            %assign _i _i+1
        %endrep
        S_NOP           CTRL_ALU(4)
        %assign _i 0
        %rep 16
            S_MUFU      MUFU_EX2, (16+_i), (16+_i), CTRL_WR(0, 2)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 16
            S_FADD_I    (16+_i), (16+_i), A_ONE, CTRL_WAIT((_i==0), 1)
            %assign _i _i+1
        %endrep
        S_NOP           CTRL_ALU(4)
        %assign _i 0
        %rep 16
            S_MUFU      MUFU_RCP, (16+_i), (16+_i), CTRL_WR(0, 2)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 16
            S_FMUL_R    (16+_i), (16+_i), (AO+16*_t+_i), CTRL_WAIT((_i==0), 1)
            %assign _i _i+1
        %endrep
        S_NOP           CTRL_ALU(6)
        %assign _i 0
        %rep 4
            S_STG_E_64  R6, (128*_t+32*_i), (16+4*_i), CTRL_RD(5, 2), PRED_P5
            S_STG_E_64  R8, (128*_t+32*_i), (18+4*_i), CTRL_RD(5, 2), PRED_P6
            %assign _i _i+1
        %endrep
        %assign _t _t+1
    %endrep
%endif
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%undef AD
%endmacro

%ifdef ATT_ONLY                                 ; one of them (gen.py)
%if ATT_ONLY == 128
    ATT k_att128, 128, 1
%elif ATT_ONLY == 1280
    ATT k_att128f, 128, 2
%else
    ATT k_att256, 256, 0
%endif
%else
    ATT k_att128, 128, 1
    ATT k_att128f, 128, 2
    ATT k_att256, 256, 0
%endif
