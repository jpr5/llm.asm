; ============================================================================
; shared/yarn.inc - YaRN on a RoPE table's inverse frequencies (docs/EXACT.md,
; "RoPE"), for the CPU engine (arch.asm) and the GPU op runtime (gpu/bm/
; runtime/ops/prog.asm): ARM's arch_rope_yarn (aarch64/arch.s), the same double
; operations in the same order.
; ROPE_YARN OUT: rdi = the inverse frequencies (binary64, changed in place),
; r8 = the rotary dims, xmm8 = the factor, xmm9 = the original context, xmm10 =
; theta (binary64) -> xmm3 = what cos and sin are multiplied by (binary32).
; No pair: jumps to OUT. Clobbers rax, rcx, rdx, r9, r10, xmm0..xmm15.
; YARN_CONST: its constants (yarn_c), in a data section.
; ============================================================================
%macro YARN_CONST 0
yarn_c: dq 6.283185307179586, 32.0, 0.001, 1.0  ; 2 pi, beta_fast, 0.001, 1
        dq 0.6931471805599453, 0.1              ; ln 2, 0.1
%endmacro
%macro ROPE_YARN 1
    mov     r9, r8
    shr     r9, 1                       ; n
    jz      %1
    vmovsd  xmm11, [rel yarn_c]         ; 2 pi
    vmulsd  xmm12, xmm11, [rel yarn_c + 8]
    vdivsd  xmm12, xmm12, xmm9          ; 2 pi 32 / L
    vdivsd  xmm13, xmm11, xmm9          ; 2 pi / L
    xor     ecx, ecx                    ; k
    xor     edx, edx                    ; count
    mov     r10, r8                     ; first (d: none)
%%k:
    cmp     rcx, r9
    jae     %%k_ext
    vmovsd  xmm0, [rdi + rcx*8]
    jmp     %%k_cmp
%%k_ext:
    mov     rax, rcx
    sub     rax, r9
    vmovsd  xmm0, [rdi + rax*8]
    vdivsd  xmm0, xmm0, xmm10
%%k_cmp:
    vucomisd xmm0, xmm12
    jb      %%k_lo
    jp      %%k_lo
    inc     rdx
%%k_lo:
    vucomisd xmm0, xmm13
    ja      %%k_next
    cmp     r10, r8
    cmove   r10, rcx
%%k_next:
    inc     rcx
    cmp     rcx, r8
    jb      %%k
    dec     rdx
    xor     eax, eax
    test    rdx, rdx
    cmovs   rdx, rax                    ; low
    lea     rax, [r8 - 1]
    cmp     r10, rax
    cmova   r10, rax                    ; high
    vcvtsi2sd xmm14, xmm14, rdx         ; low
    vcvtsi2sd xmm15, xmm15, r10
    vsubsd  xmm15, xmm15, xmm14         ; high - low
    vmovsd  xmm1, [rel yarn_c + 16] ; 0.001
    vucomisd xmm15, xmm1
    ja      %%den
    vmovapd xmm15, xmm1                 ; max(0.001, high - low)
%%den:
    vmovsd  xmm7, [rel yarn_c + 24] ; 1.0
    vxorpd  xmm6, xmm6, xmm6
    xor     ecx, ecx
%%i:
    vcvtsi2sd xmm0, xmm0, rcx
    vsubsd  xmm0, xmm0, xmm14
    vdivsd  xmm0, xmm0, xmm15           ; y
    vucomisd xmm0, xmm6
    ja      %%y0
    vmovapd xmm0, xmm6
%%y0:
    vucomisd xmm0, xmm7
    jb      %%y1
    vmovapd xmm0, xmm7                  ; clamp(y, 0, 1)
%%y1:
    vsubsd  xmm1, xmm7, xmm0            ; mix
    vsubsd  xmm2, xmm7, xmm1
    vdivsd  xmm2, xmm2, xmm8
    vaddsd  xmm2, xmm2, xmm1            ; (1 - mix) / s + mix
    vmulsd  xmm3, xmm2, [rdi + rcx*8]
    vmovsd  [rdi + rcx*8], xmm3
    inc     rcx
    cmp     rcx, r9
    jb      %%i
    ; ln s (as ARM: s = m 2^e, z = (m - 1) / (m + 1), 24 terms)
    vmovq   rax, xmm8
    mov     rcx, rax
    shr     rcx, 52
    sub     rcx, 1023                   ; e
    mov     rdx, 0x000FFFFFFFFFFFFF
    and     rax, rdx
    mov     rdx, 0x3FF0000000000000
    or      rax, rdx
    vmovq   xmm0, rax                   ; m
    vsubsd  xmm1, xmm0, xmm7
    vaddsd  xmm2, xmm0, xmm7
    vdivsd  xmm1, xmm1, xmm2            ; z
    vmulsd  xmm2, xmm1, xmm1            ; z^2
    vxorpd  xmm3, xmm3, xmm3            ; sum
    xor     edx, edx
%%ln:
    lea     rax, [rdx*2 + 1]
    vcvtsi2sd xmm4, xmm4, rax
    vdivsd  xmm4, xmm1, xmm4
    vaddsd  xmm3, xmm3, xmm4
    vmulsd  xmm1, xmm1, xmm2
    inc     rdx
    cmp     rdx, 24
    jb      %%ln
    vaddsd  xmm3, xmm3, xmm3            ; ln m
    vcvtsi2sd xmm4, xmm4, rcx
    vmulsd  xmm4, xmm4, [rel yarn_c + 32] ; e ln 2
    vaddsd  xmm3, xmm3, xmm4            ; ln s
    vmulsd  xmm3, xmm3, [rel yarn_c + 40] ; 0.1 ln s
    vaddsd  xmm3, xmm3, xmm7
    vcvtsd2ss xmm3, xmm3, xmm3
%endmacro
