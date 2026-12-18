; vadd_kernel.inc - TIE's first kernel through its own V710 driver, hand-assembled RDNA3 (gfx11).
;   kernarg +0 : u64 a,  +8 : u64 b,  +16 : u64 c
;   c[gid] = a[gid] + b[gid],  gid = wg_id_x * 256 + tid   (u32)
; Needs upstream's rdna3.inc (00-engine/kernels/gfx1100). Reference source: vadd_kernel.s,
; checked byte for byte against llvm-mc -mcpu=gfx1100 (scripts/gpu/amdvf.sh verify-isa).

AMD_KD tie_vadd_kd, tie_vadd_code, 24, 0, RSRC1_GFX11(4), RSRC2_KARG_TGIDX
tie_vadd_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0          ; s[4:5] = a, s[6:7] = b
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 16         ; s[8:9] = c
    S_SOP2      SOP2_LSHL_B32, 10, 2, IK(8)         ; s10 = wg_id_x << 8
    V_VOP2      VOP2_ADD_NC_U32, 0, 10, 0           ; v0 = gid
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0       ; v1 = gid * 4
    S_WAIT_LGKM0
    G_LOAD      2, 1, 4, 0                          ; v2 = a[v1]
    G_LOAD      3, 1, 6, 0                          ; v3 = b[v1]
    S_WAIT_VM0
    V_VOP2      VOP2_ADD_NC_U32, 2, V(2), 3         ; v2 += v3
    G_STORE     1, 2, 8, 0                          ; c[v1] = v2
    S_ENDPGM
tie_vadd_code_end:
    S_CODE_END_PAD
tie_vadd_end:
%define TIE_VADD_SIZE (tie_vadd_end - tie_vadd_kd)
