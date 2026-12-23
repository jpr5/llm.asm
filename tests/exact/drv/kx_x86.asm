; ============================================================================
; kx_x86.asm -- the x86-64 family's hook into the exact-contract golden suite
; (docs/EXACT.md, tests/exact/exc_proto.h). Static, zero libc. Reads records
; from stdin, runs each through the engine's own entry points (the ones the
; transformer calls, with the engine's dispatch) and writes each record's
; output region to stdout. Linked against the default build's matmul.o and
; math.o (-DFAST_Q8=1, no -DQWEN35), so the kernels are the ones exact mode
; runs; EXC_SELECT picks the ISA path as matmul_isa_init does at start-up.
; Exit codes: 0 ok, 2 bad op, 4 input too large.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define IN_MAX      (192 * 1024 * 1024)

%define R_OUTOFF    16
%define R_OUTLEN    24
%define A0          32
%define A1          40
%define A2          48
%define A3          56
%define A4          64
%define A5          72
%define A6          80
%define A7          88
%define A8          96

extern sys_write_all, sys_exit_group
extern fast_expf_avx2, fast_sincos_f64, log_f64, exp_f64, f_2m64
extern init_rope_freqs, compute_rope_cs, rope_apply_avx2
extern rmsnorm_avx2, softmax_ml_avx2, silu_mul_avx2, vec_add_avx2, argmax_f32
extern sample_top_p
extern matmul_set_fp16, matmul_set_wq4, quantize_x_q8_0, dequant_row_q8_0, dequant_row_q4_0
extern matmul_q8_0_range, matmul_q8_0_batch_range, q8v_quant, matmul_isa_init
extern dot_f32_avx2, saxpy_f32_avx2
extern conv4_step_avx2, deltanet_head_avx2, sigmoid_mul_avx2, scale_f32_avx2
extern q8b_n, q8b_out_stride, g_q6w, g_q6nq8
extern g_cpu_intel, g_q8v1_paired, g_q4kv1_dense, g_q8vnni1
extern g_q4k_force, q4k_kernel_set, q4k_layout
; file-local in matmul.asm; made visible only in the test copy via objcopy
extern q8_xq, q8_xs, q8_xsum

%macro P 2
    mov     %1, [r12 + %2]
    add     %1, r12
%endmacro
%macro OUTP 1
    mov     %1, [r12 + R_OUTOFF]
    add     %1, r12
%endmacro

section .text
global _start

_start:
    and     rsp, -16
    lea     rbx, [rel inbuf]
    xor     r13d, r13d
.rd:
    xor     edi, edi
    lea     rsi, [rbx + r13]
    mov     rdx, IN_MAX
    sub     rdx, r13
    jz      L_too_big
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      .rd
    test    rax, rax
    jle     .rd_done
    add     r13, rax
    jmp     .rd
.rd_done:
    mov     r14, rbx
    lea     r15, [rbx + r13]
rec_loop:
    cmp     r14, r15
    jae     L_end
    mov     r12, r14
    mov     rax, [r12]
    cmp     rax, NOPS
    jae     L_bad
    lea     rcx, [rel jt]
    jmp     [rcx + rax*8]
L_after:
    mov     rdx, [r12 + R_OUTLEN]
    test    rdx, rdx
    jz      L_next
    mov     edi, 1
    OUTP    rsi
    call    sys_write_all
L_next:
    add     r14, [r12 + 8]
    jmp     rec_loop
L_end:
    xor     edi, edi
    call    sys_exit_group
L_bad:
    mov     edi, 2
    call    sys_exit_group
L_too_big:
    mov     edi, 4
    call    sys_exit_group

; set_wtype(edi = protocol weight type, rsi = W): matmul_set_fp16 / _wq4 as
; the transformer sets them (WT_SET); Q6_K rows at g_q6w
set_wtype:
    push    rbx
    sub     rsp, 8                      ; keep rsp 16-byte aligned at the calls
    mov     ebx, edi
    cmp     ebx, 3
    jne     .not6
    mov     [rel g_q6w], rsi
    mov     dword [rel g_q6nq8], 1
.not6:
    xor     edi, edi
    cmp     ebx, 4
    setne   dil                         ; fp16 scales unless type 4
    call    matmul_set_fp16
    mov     edi, ebx
    cmp     edi, 4
    jne     .wq
    xor     edi, edi                    ; 4: Q8_0 rows with fp32 scales
.wq:
    call    matmul_set_wq4
    add     rsp, 8
    pop     rbx
    ret

; q4_place: a Q4_K record's W (all its M rows, A6) to the selected Q4_K family's
; layout, as the loader hands it over (transformer.asm q4k_place); nothing for
; other types or a family that reads the engine's rows
q4_place:
    cmp     qword [r12 + A0], 2
    jne     .r
    sub     rsp, 8
    P       rdi, A1
    mov     rsi, [r12 + A6]
    mov     rdx, [r12 + A3]
    call    q4k_layout
    add     rsp, 8
.r:
    ret

; ------------------------------------------------------------------- ops --
h_quant:                                ; xq[K], xs[K/32], xsum[K/32]
    P       rdi, A0
    mov     rsi, [r12 + A1]
    call    quantize_x_q8_0
    OUTP    rdi
    lea     rsi, [rel q8_xq]
    mov     rcx, [r12 + A1]
    rep movsb
    lea     rsi, [rel q8_xs]
    mov     rcx, [r12 + A1]
    shr     rcx, 3
    rep movsb
    lea     rsi, [rel q8_xsum]
    mov     rcx, [r12 + A1]
    shr     rcx, 3
    rep movsb
    jmp     L_after

h_matvec:                               ; tp_matmul_q8_0's order: quantize, then rows
    mov     rdi, [r12 + A0]
    P       rsi, A1
    call    set_wtype
    call    q4_place
    P       rdi, A2
    mov     rsi, [r12 + A3]
    call    quantize_x_q8_0
    P       rdi, A1
    P       rsi, A2
    OUTP    rdx
    mov     rcx, [r12 + A3]
    mov     r8, [r12 + A4]
    mov     r9, [r12 + A5]
    call    matmul_q8_0_range
    xor     edi, edi
    call    matmul_set_wq4
    jmp     L_after

h_batch:                                ; bb_quant per token, then bb_matmul
    mov     rdi, [r12 + A0]
    P       rsi, A1
    call    set_wtype
    call    q4_place
    xor     ebx, ebx
.q:
    cmp     rbx, [r12 + A7]
    jae     .mm
    mov     rdi, [r12 + A3]
    imul    rdi, rbx
    shl     rdi, 2
    add     rdi, [r12 + A2]
    add     rdi, r12                    ; X + b * K
    mov     rsi, [r12 + A3]
    mov     rdx, rbx
    call    q8v_quant
    inc     rbx
    jmp     .q
.mm:
    mov     rax, [r12 + A6]
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    mov     rax, [r12 + A7]
    mov     [rel q8b_n], rax
    P       rdi, A1
    xor     esi, esi
    OUTP    rdx
    mov     rcx, [r12 + A3]
    mov     r8, [r12 + A4]
    mov     r9, [r12 + A5]
    call    matmul_q8_0_batch_range
    mov     qword [rel q8b_n], 0
    xor     edi, edi
    call    matmul_set_wq4
    jmp     L_after

h_dequant:
    mov     rdi, [r12 + A0]
    xor     esi, esi
    call    set_wtype
    xor     edi, edi
    call    matmul_set_wq4
    P       rdi, A1
    OUTP    rsi
    mov     rdx, [r12 + A2]
    cmp     qword [r12 + A0], 1
    je      .q4
    call    dequant_row_q8_0
    jmp     L_after
.q4:
    call    dequant_row_q4_0
    jmp     L_after

h_rms:
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    mov     rcx, [r12 + A2]
    vmovss  xmm0, [r12 + A3]
    call    rmsnorm_avx2
    jmp     L_after
h_freqs:
    OUTP    rdi
    mov     rsi, [r12 + A0]
    vmovss  xmm0, [r12 + A1]
    call    init_rope_freqs
    jmp     L_after
h_ropecs:                               ; out: cos[half], sin[half]
    OUTP    rdi
    mov     rcx, [r12 + A1]
    lea     rsi, [rdi + rcx*4]
    P       rdx, A0
    mov     r8, [r12 + A2]
    call    compute_rope_cs
    jmp     L_after
h_ropeapply:
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    mov     rcx, [r12 + A2]
    mov     r8, [r12 + A3]
    call    rope_apply_avx2
    jmp     L_after
h_softmax:                              ; x[n] in place, then ml[2]
    OUTP    rdi
    mov     rsi, [r12 + A0]
    lea     rdx, [rdi + rsi*4]
    call    softmax_ml_avx2
    jmp     L_after
h_silu:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    silu_mul_avx2
    jmp     L_after
h_vecadd:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    vec_add_avx2
    jmp     L_after
h_dot:
    P       rdi, A0
    P       rsi, A1
    mov     rdx, [r12 + A2]
    call    dot_f32_avx2
    OUTP    rax
    vmovss  [rax], xmm0
    jmp     L_after
h_saxpy:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    vmovss  xmm0, [r12 + A2]
    call    saxpy_f32_avx2
    jmp     L_after
h_argmax:
    P       rdi, A0
    mov     rsi, [r12 + A1]
    call    argmax_f32
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_sample:                               ; out: index, rng (in place), probs[n]
    P       rdi, A0
    OUTP    rsi
    add     rsi, 16
    mov     rdx, [r12 + A1]
    vmovss  xmm0, [r12 + A2]
    vmovss  xmm1, [r12 + A3]
    OUTP    rcx
    add     rcx, 8
    xor     r9, r9                      ; top_k off (main.asm passes 0)
    call    sample_top_p
    OUTP    rcx
    mov     [rcx], rax
    jmp     L_after
h_expf:
    P       rax, A0
    vmovups ymm0, [rax]
    call    fast_expf_avx2
    OUTP    rax
    vmovups [rax], ymm0
    vzeroupper
    jmp     L_after
h_sincos:
    vmovsd  xmm0, [r12 + A0]
    call    fast_sincos_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    vmovsd  [rax + 8], xmm1
    jmp     L_after
h_log:
    vmovsd  xmm0, [r12 + A0]
    call    log_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    jmp     L_after
h_exp:
    vmovsd  xmm0, [r12 + A0]
    call    exp_f64
    OUTP    rax
    vmovsd  [rax], xmm0
    jmp     L_after

h_select:                               ; matmul_isa_init(mode, exact), then overrides
    mov     rdi, [r12 + A0]
    xor     esi, esi
    xor     edx, edx                    ; no certification check: the suite certifies
    call    matmul_isa_init
    mov     ebx, eax
    mov     rcx, [r12 + A1]
    test    ecx, 1
    jz      .s1
    mov     eax, [r12 + A2]
    mov     [rel g_cpu_intel], eax
.s1:
    test    ecx, 2
    jz      .s2
    mov     eax, [r12 + A3]
    mov     [rel g_q8v1_paired], eax
.s2:
    test    ecx, 4
    jz      .s3
    mov     eax, [r12 + A4]
    mov     [rel g_q4kv1_dense], eax
.s3:
    test    ecx, 8
    jz      .s4
    mov     eax, [r12 + A5]
    mov     [rel g_q8vnni1], eax
.s4:
    test    ecx, 16                     ; the Q4_K family (q4ksel.inc): entry A6
    jz      .s5
    mov     eax, [r12 + A6]
    inc     eax
    mov     [rel g_q4k_force], eax
    call    q4k_kernel_set
.s5:
    OUTP    rax
    movsxd  rbx, ebx
    mov     [rax], rbx
    jmp     L_after

h_cert:                                 ; matmul_isa_init(mode, exact, exact output asked for)
    mov     rdi, [r12 + A0]
    xor     esi, esi
    mov     edx, 1
    call    matmul_isa_init
    OUTP    rcx
    movsxd  rax, eax
    mov     [rcx], rax
    jmp     L_after

; Gated DeltaNet (Qwen3.5): the engine's conv4_step_avx2, deltanet_head_avx2
; and sigmoid_mul_avx2; the head's decay / write strength and the q / k
; l2norm as transformer.asm's deltanet head loop and l2norm128 compose them
; (exp_f64, log_f64, dot_f32_avx2, scale_f32_avx2)
h_conv4:                                ; x[n], then the history [3][n]
    OUTP    rdi
    mov     rcx, [r12 + A1]
    lea     rsi, [rdi + rcx*4]
    P       rdx, A0
    call    conv4_step_avx2
    vzeroupper
    jmp     L_after
h_dnhead:                               ; S[128][128], then o[128]
    OUTP    rdi
    P       rsi, A0
    P       rdx, A1
    P       rcx, A2
    lea     r8, [rdi + 65536]
    lea     r9, [rel dn_delta]
    vmovss  xmm0, [r12 + A3]
    vmovss  xmm1, [r12 + A4]
    call    deltanet_head_avx2
    vzeroupper
    jmp     L_after
h_dngate:                               ; dec, beta
    vmovss  xmm0, [r12 + A0]
    vcvtss2sd xmm0, xmm0, xmm0
    vmovss  xmm1, [r12 + A1]
    vcvtss2sd xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1            ; sp
    vucomisd xmm0, [rel d_twenty]
    ja      .sp_done                    ; softplus(sp) = sp
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel d_one]
    call    log_f64
.sp_done:
    vmovss  xmm1, [r12 + A2]
    vcvtss2sd xmm1, xmm1, xmm1
    vmulsd  xmm0, xmm0, xmm1            ; g
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    vcmpss  xmm1, xmm0, [rel f_2m64], 5  ; below 2^-64: 0
    vandps  xmm0, xmm0, xmm1
    OUTP    rax
    vmovss  [rax], xmm0                 ; dec
    vmovss  xmm0, [r12 + A3]
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel d_signmask]
    call    exp_f64                     ; exp(-b)
    vaddsd  xmm0, xmm0, [rel d_one]
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vcmpss  xmm0, xmm1, [rel f_2m64], 5  ; below 2^-64: 0
    vandps  xmm1, xmm1, xmm0
    OUTP    rax
    vmovss  [rax + 4], xmm1             ; beta
    jmp     L_after
h_l2norm:                               ; x[n] in place
    OUTP    rdi
    mov     rsi, rdi
    mov     rdx, [r12 + A0]
    call    dot_f32_avx2
    vaddss  xmm0, xmm0, [rel f_l2eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel f_one]
    vdivss  xmm0, xmm1, xmm0
    OUTP    rdi
    mov     rsi, [r12 + A0]
    call    scale_f32_avx2
    cmp     qword [r12 + A1], 0
    je      .l2_done
    OUTP    rdi
    mov     rsi, [r12 + A0]
    vmovss  xmm0, [r12 + A2]
    call    scale_f32_avx2
.l2_done:
    vzeroupper
    jmp     L_after
h_sigmoid:
    OUTP    rdi
    P       rsi, A0
    mov     rdx, [r12 + A1]
    call    sigmoid_mul_avx2
    vzeroupper
    jmp     L_after

bad_ent:
    mov     edi, 2
    call    sys_exit_group

section .rodata
align 8
jt:
    dq bad_ent, h_quant, h_matvec, h_batch, h_dequant, h_rms, h_freqs, h_ropecs     ; 0-7
    dq h_ropeapply, h_softmax, h_silu, h_vecadd, h_dot, h_saxpy, h_argmax, h_sample ; 8-15
    dq h_expf, h_sincos, h_log, h_exp                                               ; 16-19
    dq h_conv4, h_dnhead, h_dngate, h_l2norm, h_sigmoid                             ; 20-24
    times 4 dq bad_ent                                                              ; 25-28
    dq h_cert                                                                       ; 29
    dq h_select                                                                     ; 30
NOPS equ ($ - jt) / 8
align 16
d_signmask: dq 0x8000000000000000, 0
d_twenty:   dq 20.0
d_one:      dq 1.0
f_l2eps:    dd 1.0e-6                   ; l2norm128's epsilon
f_one:      dd 1.0

section .bss
alignb 64
dn_delta: resb 512
alignb 64
inbuf:   resb IN_MAX
