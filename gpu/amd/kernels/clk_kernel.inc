; clk_kernel.inc - the shader clock, measured on the GPU: one wave reads the 100 MHz
; reference clock (MSG_RTN_GET_REALTIME) and the shader's own cycle counter
; (HW_REG_SHADER_CYCLES, 20 bits), spins N times, and reads both again. Hand-assembled
; RDNA3 (gfx11).
;   kernarg +0 : u64 out (realtime0, realtime1, cycles0 | cycles1),  +8 : u32 N
; Needs upstream's rdna3.inc (00-engine/kernels/gfx1100). Reference source: clk_kernel.s,
; checked byte for byte against llvm-mc -mcpu=gfx1100 (scripts/gpu/amdvf.sh verify-isa).
%define SOPK_GETREG_B32         0x11
%define HWREG_SHADER_CYCLES20   (29 | (19 << 11))   ; hwreg(HW_REG_SHADER_CYCLES, 0, 20)

AMD_KD tie_clk_kd, tie_clk_code, 16, 0, RSRC1_GFX11(8), RSRC2_KARG_TGIDX
tie_clk_code:
    S_LOAD      SMEM_LOAD_DWORDX2, 4, 0, 0          ; s[4:5] = out
    S_LOAD      SMEM_LOAD_DWORD, 6, 0, 8            ; s6 = N
    S_LOAD_SO   SMEM_MEMREALTIME, 8, 0, 0, 0        ; s[8:9] = realtime
    S_SOPK      SOPK_GETREG_B32, 10, HWREG_SHADER_CYCLES20
    S_WAIT_LGKM0
.loop:
    S_SOP2      SOP2_SUB_U32, 6, 6, IK(1)
    S_SOPC      SOPC_CMP_LG_U32, 6, IK(0)
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop
    S_SOPK      SOPK_GETREG_B32, 11, HWREG_SHADER_CYCLES20
    S_LOAD_SO   SMEM_MEMREALTIME, 12, 0, 0, 0       ; s[12:13] = realtime
    S_WAIT_LGKM0
    V_VOP1      VOP1_MOV_B32, 1, IK(0)
    V_VOP1      VOP1_MOV_B32, 2, 8
    V_VOP1      VOP1_MOV_B32, 3, 9
    V_VOP1      VOP1_MOV_B32, 4, 12
    V_VOP1      VOP1_MOV_B32, 5, 13
    V_VOP1      VOP1_MOV_B32, 6, 10
    V_VOP1      VOP1_MOV_B32, 7, 11
    G_STOREX    GLOBAL_STORE_B64, 1, 2, 4, 0
    G_STOREX    GLOBAL_STORE_B64, 1, 4, 4, 8
    G_STOREX    GLOBAL_STORE_B64, 1, 6, 4, 16
    S_ENDPGM
tie_clk_code_end:
    S_CODE_END_PAD
tie_clk_end:
%define TIE_CLK_SIZE (tie_clk_end - tie_clk_kd)
