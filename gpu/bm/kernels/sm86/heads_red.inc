; ============================================================================
; kernels/sm86/heads_red.inc - what the attentions of heads_wide.inc and gemma_wide.inc share
; ============================================================================
%ifndef HEADS_RED
%define HEADS_RED
; HW_RED op: R0, R1 = op over the warp's values of rows g, g + 8 (S, P of k_h_attn_q256)
%macro HW_RED 1
    %1                  R0, R32, R33, CTRL_ALU(1)
    %1                  R1, R34, R35, CTRL_ALU(1)
    %1                  R2, R36, R37, CTRL_ALU(1)
    %1                  R3, R38, R39, CTRL_ALU(6)
    %1                  R0, R0, R2, CTRL_ALU(1)
    %1                  R1, R1, R3, CTRL_ALU(6)
    %assign _d 2
    %rep 2
    S_SHFL_BFLY         R2, R0, _d, CTRL_WR(0, 1)
    S_SHFL_BFLY         R3, R1, _d, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    %1                  R0, R0, R2, CTRL_ALU(1)
    %1                  R1, R1, R3, CTRL_ALU(6)
    %assign _d (_d >> 1)
    %endrep
%endmacro
%endif
