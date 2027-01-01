; ============================================================================
; kernels/sm86/qwen4_args.inc - argument writers and predicates of the Qwen4
; rows (qwen4_rows.inc), and the host's part of the PLE rows: the n-gram
; hashes of each token of a run and the table's rows (IQ4_NL, decoded to
; f32) into a host-visible buffer when the state block is written
; (q4_state, qwen4_ple.inc), which the run's first PLE launch copies to the GPU. Upstream's
; kernels take upstream's arguments (kernels_qwen4.asm; host_qwen4.asm's
; emit_hc_norm4, emit_hc_read, emit_hc_write, emit_ple_block,
; qwen4_ple_stage); the pack's are in qwen4_kernels.inc.
; Writers: (rdi = cbuf, rsi = OPA, rdx = context, rcx = QMD, r8 = the next
; call of a fused row). Predicates: (rdi = OPA, rsi = context, rdx = next).
; ============================================================================

extern q35_k_hc_norm4, q35_k_hc_gate_mean, q35_k_hc_broadcast
extern q35_k_ple_gate_bcast, q35_k_ple_conv_add, q35_k_vram_copy_128
extern fam_alloc, fam_send, kv_find_typed, ops_run_ids, sys_mmap_anon, host_ahead, fin_hit
extern ops_while, ops_next_ids, ops_next_at, ops_next_n, ops_look
%define PLE_DIR "../../../../shared/"
%include "../../../../shared/ple_rows.inc"
%define Q4_PLE_HEADS 32                 ; hash heads at most

; ---------------------------------------------------------------------------
; predicates
; ---------------------------------------------------------------------------
%ifdef SASS_SM120
p_hc4:                                  ; ... on a card that has run the model (every layer has this row), or under test
    test dword [rel ops_mode],PM_FTEST | PM_XTEST
    jnz p_hc4_any
    call x_ran_here
    test eax,eax
    jnz p_hc4_any
    lea rax,[rel s_untested]
    mov [rel ops_why],rax
    xor eax,eax
    ret
p_hc4_any:
%else
p_hc4:                                  ; upstream's: 4 streams, K a multiple of 4
%endif
    xor eax,eax
    cmp dword [rdi+HCA_HC],4
    jne .r
    test dword [rdi+OPA_K],3
    setz al
.r: ret

p_hcbc:                                 ; hc_add flags 1: every stream = A0
    call p_hc4
    test eax,eax
    jz .r
    mov eax,[rdi+HCA_FLAGS]
    and eax,1
.r: ret

p_hcadd:
    call p_hc4
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+HCA_FLAGS],1
    setz al
.r: ret

; ple_rows: a 2- and 3-gram table of IQ4_NL rows (upstream's: K 128, the
; hash keys in the GGUF); the first call reads the keys and allocates the
; host rows (MAX_CHUNK rows of M floats)
p_plerows:
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
    xor eax,eax
    cmp dword [rbx+PLA_N],3
    jne .r
    mov ecx,[rbx+PLA_PER]
    lea ecx,[rcx+rcx]
    test ecx,ecx
    jz .r
    cmp ecx,Q4_PLE_HEADS
    ja .r
    mov [rel q4_ple_nh],ecx
    mov eax,[rbx+PLA_PER]
    mov qword [rel q4_ple_pld+PLD_NG],3
    mov [rel q4_ple_pld+PLD_PER],rax
    lea rax,[rel q4_ple_mult]
    mov [rel q4_ple_pld+PLD_MULT],rax
    lea rax,[rel q4_ple_off]
    mov [rel q4_ple_pld+PLD_OFF],rax
    lea rax,[rel q4_ple_voc]
    mov [rel q4_ple_pld+PLD_VOC],rax
    xor eax,eax
    shl ecx,7
    cmp dword [rbx+OPA_K],128
    jne .r
    cmp [rbx+OPA_M],ecx                 ; M = heads x 128
    jne .r
    cmp dword [rbx+OPA_WSTRIDE],72
    jne .r
    mov rax,[rbx+OPA_W]
    mov [rel q4_ple_tab],rax
    mov eax,[rbx+PLA_EOS]
    mov [rel q4_ple_eos],rax
    mov eax,[rbx+OPA_M]
    mov [rel q4_ple_m],eax
    cmp qword [rel q4_ple_buf],0
    jne .keys
    mov edi,[r12+OC_MAX_CHUNK]
    imul edi,[rbx+OPA_M]
    shl rdi,2
    add rdi,4095
    and rdi,-4096
    mov esi,1 | 2 | 8                   ; system memory, CPU-mapped
    call fam_alloc
    mov [rel q4_ple_buf],rax
    test rax,rax
    jz .no
    mov edi,[r12+OC_MAX_CHUNK]          ; and the host's own
    call q4_ple_bytes
    mov rdi,rax
    call sys_mmap_anon
    test rax,rax
    js .none
    mov rdi,rax
    mov esi,[r12+OC_MAX_CHUNK]
    call q4_ple_lay
    lea rax,[rel q4_ple_next]
    mov [rel ops_while],rax
    lea rax,[rel q4_ple_cold]
    mov [rel ops_look],rax
.keys:
    lea rdi,[rel q4_k_mult]
    lea rsi,[rel q4_ple_mult]
    mov edx,3
    call q4_u64s
    test eax,eax
    jz .no
    lea rdi,[rel q4_k_off]
    lea rsi,[rel q4_ple_off]
    mov edx,[rel q4_ple_nh]
    call q4_u64s
    test eax,eax
    jz .no
    lea rdi,[rel q4_k_voc]
    lea rsi,[rel q4_ple_voc]
    mov edx,[rel q4_ple_nh]
    call q4_u64s
    test eax,eax
    jz .no
    xor ecx,ecx                         ; the numbers that the program's check has looked at (prog.asm array_ends):
.fit:                                   ; none negative, none past 32 bits
    lea rax,[rel q4_ple_off]
    mov rdx,[rax+rcx*8]
    lea rax,[rel q4_ple_voc]
    or rdx,[rax+rcx*8]
    shr rdx,32
    jnz .no
    inc ecx
    cmp ecx,[rel q4_ple_nh]
    jb .fit
    mov eax,1
    jmp .r
.none:
    mov qword [rel q4_ple_buf],0
.no:
    mov qword [rel q4_ple_tab],0
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; q4_u64s(rdi = key, rsi = u64 out, edx = count) -> eax 1: the GGUF array's
; first count values (U32, I32, U64, I64), none of the divisors 0
q4_u64s:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edx
    call kv_find_typed
    test rax,rax
    jz .no
    cmp dword [rax],9                   ; an array
    jne .no
    mov ebx,[rax+4]                     ; its elements' type
    cmp [rax+8],r13
    jb .no
    lea rsi,[rax+16]
    xor ecx,ecx
.l: cmp ecx,r13d
    jae .yes
    cmp ebx,10
    je .q
    cmp ebx,11
    je .q
    cmp ebx,4
    je .u
    cmp ebx,5
    jne .no
    movsxd rax,dword [rsi+rcx*4]
    jmp .st
.u: mov eax,[rsi+rcx*4]
    jmp .st
.q: mov rax,[rsi+rcx*8]
.st:
    mov [r12+rcx*8],rax
    inc ecx
    jmp .l
.yes:
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

p_plemix:                               ; upstream's conv: kernel 4, dilation 3, 4 streams
    xor eax,eax
    cmp dword [rdi+PMA_HC],4
    jne .r
    cmp dword [rdi+PMA_N],3
    jne .r
    cmp dword [rdi+PMA_KERN],4
    jne .r
    test dword [rdi+OPA_K],3
    jnz .r
    cmp dword [rdi+OPA_A3+4],NO_ACT     ; A4: the normed scratch
    je .r
    mov eax,1
.r: ret

; M = 64 n + 4 (a hyper-connection's down | inject rows): the first M - 4 rows
; a GEMM's shape
p_kq_tail4:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,68
    jb .r
    mov edx,ecx
    and edx,63
    cmp edx,4
    jne .r
    sub ecx,4
    mov edx,[rdi+OPA_WT]
    jmp p_kq_shape
.r: ret

p_q8_tail4:                             ; Q8_0: 64 n + 4 rows, a chunk of 16 or more
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_ROWS],16
    jb .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,68
    jb .r
    and ecx,63
    cmp ecx,4
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,255
    jnz .r
    cmp ecx,16384
    setbe al
.r: ret

p_bf16:                                 ; one matrix, K a multiple of 256
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

; qsa_index: the rows recorded all within top + kpool - 1 positions (every
; cell attended: llama.cpp's build_qsa_sel keeps all while the complete
; blocks are at most top / kpool); past them the pack has no row yet, and
; the decode graph's regime changes there (q4_regime)
p_qsa:
    xor eax,eax
    mov ecx,[rdi+QSA_KPOOL]
    test ecx,ecx
    jz .r
    add ecx,[rdi+QSA_TOP]
    dec ecx
    mov [rel q4_qsa_end],ecx
    mov edx,[rsi+OC_START]
    add edx,[rdi+OPA_ROWS]
    cmp edx,ecx
    setbe al
.r: ret

p_conv_ldx:                             ; Qwen4: q|k|v of q|k|v|z rows
    xor eax,eax
    cmp dword [rdi+CVA_LDX],0
    setne al
    ret

p_gnsig:                                ; Qwen4: sigmoid(z), heads of 128
    xor eax,eax
    test dword [rdi+GNA_FLAGS],1
    jnz p_gn128
    ret

; a chunk's delta rule on [beta | alpha] rows (A6 the gates' scratch): the
; gates, then upstream's chunked rule (Hv a power of two)
p_delta_q4:
    xor eax,eax
    cmp dword [rdi+OPA_A3+12],NO_ACT
    je .r
    cmp dword [rdi+OPA_ROWS],1
    jbe .r
    cmp dword [rdi+DTA_NV],0
    jne p_delta_hk.any
.r: ret

; ---------------------------------------------------------------------------
; writers
; ---------------------------------------------------------------------------
; hc_pre: k_hc_norm4 (HCA_FLAGS 1: the chunk's last row, a head)
q4_hcpre:
    mov rax,[rsi+OPA_IN_VA]
    mov r9d,[rsi+OPA_ROWS]
    test dword [rsi+HCA_FLAGS],1
    jz .in
    mov r8d,[rdx+OC_CHUNK]
    dec r8d
    imul r8d,[rsi+OPA_M]
    lea rax,[rax+r8*4]
    mov r9d,1
.in:
    mov [rdi+QA(0x00)],rax
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_K]
    A32 0x1c, [rsi+HCA_EPS]
    call q4_inv_k
    mov [rdi+QA(0x20)],eax
    QGRID 4, r9d, 1
    ret

; q4_inv_k(rsi = OPA) -> eax: f32 1 / K
q4_inv_k:
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+OPA_K]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd eax,xmm0
    ret

; hc_act: k_q4_hc_act
q4_hcact:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_OUT_VA]
    mov eax,[rsi+OPA_M]
    mov [rdi+QA(0x10)],eax
    mov r9d,[rsi+HCA_LDX]
    test r9d,r9d
    cmovz r9d,eax
    mov [rdi+QA(0x14)],r9d
    mov eax,__float32__(1.0)
    movd xmm0,eax
    mov eax,[rsi+HCA_HC]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rdi+QA(0x18)],xmm0
    mov eax,[rsi+OPA_M]
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; hc_mix: k_hc_gate_mean
q4_hcmix:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_IN2_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_K]
    mov eax,[rsi+OPA_K]
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; hc_add flags 1: k_hc_broadcast
q4_hcbc:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_OUT_VA]
    A32 0x10, [rsi+OPA_K]
    mov eax,[rsi+OPA_K]
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; hc_add: k_q4_hc_add
q4_hcadd:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rsi+OPA_IN_VA]
    mov eax,[rsi+HCA_COL]
    shl rax,2
    add rax,[rsi+OPA_IN2_VA]
    mov [rdi+QA(0x10)],rax
    A32 0x18, [rsi+OPA_K]
    mov eax,[rsi+HCA_LDX]
    test eax,eax
    jnz .ld
    mov eax,[rsi+HCA_COL]
    add eax,[rsi+HCA_HC]
.ld:
    mov [rdi+QA(0x1c)],eax
    mov eax,0xbfb8aa3b                  ; -log2(e)
    movd xmm0,eax
    mov eax,[rsi+HCA_HC]
    cvtsi2ss xmm1,rax
    divss xmm0,xmm1
    movd [rdi+QA(0x20)],xmm0
    mov eax,[rsi+OPA_K]
    add eax,255
    shr eax,8
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; ple_rows: the run's rows (q4_ple_stage wrote them) to OUT
q4_plerows:
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x08, [rel q4_ple_buf]
    mov eax,[rsi+OPA_ROWS]
    imul eax,[rsi+OPA_M]
    mov [rdi+QA(0x10)],eax
    add eax,1023
    shr eax,10
    QGRID eax, 1, 1
    ret

; ple_mix (upstream's emit_ple_block, steps 3 - 7): the keys normed in place
; (W0), the streams normed into A4 (W1), the gate per stream and the gated
; value into IN, its norm into A4 (W2), then the conv, its SiLU and both into
; the streams (OUT), the history shifted
q4_plemix:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov r14d,[rbx+OPA_ROWS]
    ; 1. keys: hc_norm4(IN, W0) -> IN (the row's kernel)
    mov rax,[rbx+OPA_IN_VA]
    mov rcx,[rbx+OPA_W]
    mov rdx,rax
    call q4_norm4_args
    ; 2. the streams: hc_norm4(A3, W1) -> A4
    lea rdi,[r13+QSLOT]
    call q4_qmd_norm4
    lea rdi,[r13+QSLOT+256]
    mov rax,[rbx+OPA_A3_VA]
    mov rcx,[rbx+OPA_W1]
    mov rdx,[rbx+OPA_A3_VA+8]
    call q4_norm4_args
    ; 3. the gate: k_ple_gate_bcast(IN, A4, IN2) -> IN
    lea rdi,[r13+2*QSLOT]
    lea rsi,[rel q35_k_ple_gate_bcast]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+2*QSLOT+256]
    A64 0x00, [rbx+OPA_IN_VA]
    A64 0x08, [rbx+OPA_A3_VA+8]
    A64 0x10, [rbx+OPA_IN2_VA]
    A64 0x18, [rbx+OPA_IN_VA]
    A32 0x20, [rbx+OPA_K]
    mov eax,[rbx+OPA_K]
    cvtsi2ss xmm1,rax
    sqrtss xmm1,xmm1
    mov eax,__float32__(1.0)
    movd xmm0,eax
    divss xmm0,xmm1
    movd [rdi+QA(0x24)],xmm0
    mov dword [r13+2*QSLOT+12*4],4
    mov [r13+2*QSLOT+13*4],r14d
    mov dword [r13+2*QSLOT+14*4],1
    ; 4. the gated value's norm: hc_norm4(IN, W2) -> A4
    lea rdi,[r13+3*QSLOT]
    call q4_qmd_norm4
    lea rdi,[r13+3*QSLOT+256]
    mov rax,[rbx+OPA_IN_VA]
    mov rcx,[rbx+OPA_W2]
    mov rdx,[rbx+OPA_A3_VA+8]
    call q4_norm4_args
    ; 5. k_ple_conv_add(OUT, IN, A4, history, taps)
    lea rdi,[r13+4*QSLOT]
    lea rsi,[rel q35_k_ple_conv_add]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+4*QSLOT+256]
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [rbx+OPA_IN_VA]
    A64 0x10, [rbx+OPA_A3_VA+8]
    A64 0x18, [rbx+PMA_STATE]
    A64 0x20, [rbx+PMA_CONV]
    A32 0x28, [rbx+OPA_M]
    mov [rdi+QA(0x2c)],r14d
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    mov [r13+4*QSLOT+12*4],eax
    mov dword [r13+4*QSLOT+13*4],1
    mov dword [r13+4*QSLOT+14*4],1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; q4_qmd_norm4(rdi = QMD): a further launch of k_hc_norm4
q4_qmd_norm4:
    lea rsi,[rel q35_k_hc_norm4]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    jmp ops_qmd_x

; q4_norm4_args(rdi = bank, rax = x, rcx = w, rdx = y, rbx = OPA, r14d =
; rows): k_hc_norm4's bank and grid (the QMD at rdi - 256)
q4_norm4_args:
    mov [rdi+QA(0x00)],rax
    mov [rdi+QA(0x08)],rcx
    mov [rdi+QA(0x10)],rdx
    A32 0x18, [rbx+OPA_K]
    A32 0x1c, [rbx+PMA_EPS]
    push rsi
    mov rsi,rbx
    call q4_inv_k
    pop rsi
    mov [rdi+QA(0x20)],eax
    mov dword [rdi-256+12*4],4
    mov [rdi-256+13*4],r14d
    mov dword [rdi-256+14*4],1
    ret

; matmul of M = 64 n + 4 rows: q35_kq on the first M - 4 (rows M apart), then
; the B-row GEMV on the last 4 (its M the row stride: rows 0 .. 3 of the tail)
q4_kq_tail4:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    push rdi
    lea rdi,[rel q4_tail_opa]
    mov ecx,OPA_SIZE
    rep movsb
    pop rdi
    lea rsi,[rel q4_tail_opa]
    mov eax,[rsi+OPA_M]
    cmp dword [rsi+OPA_LDY],0
    jne .ld
    mov [rsi+OPA_LDY],eax
.ld:
    sub eax,4
    mov [rsi+OPA_M],eax
    mov rdx,r12
    mov rcx,r13
    call q35_kq
    lea rsi,[rel q35_k_gemv_q4k_1w]
    cmp dword [rbx+OPA_WT],WT_Q4_K
    je .k
    lea rsi,[rel q35_k_gemv_q6k_1w]
.k: mov edx,48
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov ecx,[rbx+OPA_M]
    sub ecx,4                           ; the tail's first row
    mov r8d,[rbx+OPA_WSTRIDE]
    imul r8,rcx
    add r8,[rbx+OPA_W]
    mov [rdi+QA(0x00)],r8
    A64 0x08, [rbx+OPA_IN_VA]
    lea r8,[rcx*4]
    add r8,[rbx+OPA_OUT_VA]
    mov [rdi+QA(0x10)],r8
    mov ecx,[rbx+OPA_LDY]
    test ecx,ecx
    jnz .l2
    mov ecx,[rbx+OPA_M]
.l2:
    mov [rdi+QA(0x18)],ecx              ; the row stride (rows 0 .. 3 < it)
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    mov ecx,[rbx+OPA_ADD]
    and ecx,1
    mov [rdi+QA(0x24)],ecx
    mov dword [rax+12*4],1
    mov ecx,[rbx+OPA_ROWS]
    mov [rax+13*4],ecx
    mov dword [rax+14*4],1
.r: pop r13
    pop r12
    pop rbx
    ret

; the same on Q8_0 rows: q8g on the first M - 4 (its M is the output's row stride alone),
; then the B-row GEMV on the last 4
q4_q8_tail4:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,[rsi+OPA_LDY]
    mov r13,rcx
    mov r12d,r12d
    test r12d,r12d
    jnz .ld
    mov r12d,[rsi+OPA_M]
.ld:
    mov r8,[rbx+OPA_W]
    mov r9d,[rbx+OPA_M]
    sub r9d,4
    mov r10,[rbx+OPA_OUT_VA]
    mov r11d,[rbx+OPA_ADD]
    and r11d,1
    call q8g
    mov [r13+256+QA(0x28)],r12d
    QNEW q35_k_gemv_q8_planar, 64, 0x400, 128, 9, 4096
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov ecx,[rbx+OPA_M]
    sub ecx,4                           ; the tail's first row
    mov r8d,[rbx+OPA_WSTRIDE]
    imul r8,rcx
    add r8,[rbx+OPA_W]
    mov [rdi+QA(0x00)],r8
    A64 0x08, [rbx+OPA_IN_VA]
    lea r8,[rcx*4]
    add r8,[rbx+OPA_OUT_VA]
    mov [rdi+QA(0x10)],r8
    mov [rdi+QA(0x18)],r12d             ; the row stride (rows 0 .. 3 < it)
    A32 0x1c, [rbx+OPA_K]
    A32 0x20, [rbx+OPA_WSTRIDE]
    mov ecx,[rbx+OPA_ADD]
    and ecx,1
    mov [rdi+QA(0x24)],ecx
    mov qword [rdi+QA(0x28)],0
    mov ecx,[rbx+OPA_ROWS]
    QG rax, 1, ecx, 1
.r: pop r13
    pop r12
    pop rbx
    ret

; matmul BF16: k_q4_mv_bf16, grid (rows / 4, B)
q4_bf16:
    A64 0x00, [rsi+OPA_W]
    A64 0x08, [rsi+OPA_IN_VA]
    A64 0x10, [rsi+OPA_OUT_VA]
    A32 0x18, [rsi+OPA_M]
    A32 0x1c, [rsi+OPA_K]
    A32 0x20, [rsi+OPA_WSTRIDE]
    mov eax,[rsi+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x24)],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+QA(0x28)],eax
    mov eax,[rsi+OPA_M]
    add eax,3
    shr eax,2
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; qsa_index in the dense regime: each row's count ~0 (every cell)
q4_qsa:
    A64 0x00, [rsi+OPA_OUT_VA]
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+QA(0x08)],eax
    A32 0x0c, [rsi+OPA_M]
    mov dword [rdi+QA(0x10)],0xffffffff
    add eax,255
    shr eax,8
    QGRID eax, 1, 1
    ret

; conv_l2 on q|k|v|z rows: q_conv with A0's row stride
q4_conv:
    push rsi
    call q_conv
    pop rsi
    A32 0x30, [rsi+CVA_LDX]
    ret

; gated_norm, sigmoid(z): k_q4_gnorm_sig, grid (heads, B)
q4_gnsig:
    A64 0x00, [rsi+OPA_IN_VA]
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rsi+OPA_IN2_VA]
    A64 0x18, [rsi+OPA_OUT_VA]
    mov eax,[rsi+OPA_M]
    mov [rdi+QA(0x20)],eax
    A32 0x24, [rsi+GNA_EPS]
    mov r9d,[rsi+GNA_LDZ]
    test r9d,r9d
    cmovz r9d,eax
    mov [rdi+QA(0x28)],r9d
    shr eax,7
    mov r9d,[rsi+OPA_ROWS]
    QGRID eax, r9d, 1
    ret

; a chunk's delta rule: k_q4_delta_gates into A6 (g, then sigmoid(beta)),
; then upstream's k_delta128_prefill on them (q_delta_pf's second launch)
q4_delta:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+DTA_NV]               ; B Hv
    mov rcx,[rbx+OPA_A3_VA+24]          ; A6
    lea rdx,[rcx+rax*4]
    mov [rel q4_dg_b],rdx               ; sigmoid(beta) after g
    mov [rdi+QA(0x00)],rcx
    mov [rdi+QA(0x08)],rdx
    A64 0x10, [rbx+OPA_W]
    A64 0x18, [rbx+OPA_W2]
    mov [rdi+QA(0x20)],eax
    A64 0x28, [rbx+OPA_A3_VA+16]        ; A5: beta | alpha rows
    mov ecx,[rbx+DTA_NV]
    mov [rdi+QA(0x24)],ecx
    push rax
    call x35_nth
    mov [rdi+QA(0x30)],eax
    pop rax
    add eax,127
    shr eax,7
    mov [r13+12*4],eax
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    lea rdi,[r13+QSLOT]
%ifdef SASS_SM120
    lea rsi,[rel q35_k_delta128_prefill]
%else
    call delta_kernel
%endif
    mov edx,128
    mov ecx,0x400
    mov r8d,128
    mov r9d,9
    mov r10d,4096
    call ops_qmd_x
    lea rdi,[r13+QSLOT+256]
    A64 0x00, [rbx+OPA_IN_VA]
    A64 0x08, [rbx+OPA_IN2_VA]
    A64 0x10, [rbx+OPA_A3_VA]
    A64 0x18, [rbx+OPA_A3_VA+24]        ; g
    A64 0x20, [rel q4_dg_b]             ; sigmoid(beta)
    A64 0x28, [rbx+DTA_STATE]
    A64 0x30, [rbx+OPA_OUT_VA]
    A32 0x38, [rbx+DTA_NQK]
    A32 0x3c, [rbx+DTA_NV]
    mov eax,[rbx+DTA_NV]
    shl eax,7
    mov [rdi+QA(0x40)],eax
    A32 0x44, [rbx+OPA_ROWS]
    mov eax,[rbx+DTA_NV]
    shl eax,2                           ; value width / 32
    mov [r13+QSLOT+12*4],eax
    mov dword [r13+QSLOT+13*4],1
    mov dword [r13+QSLOT+14*4],1
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; host hooks for Qwen4 (family 2's, ahead of Qwen3.5's)
; ---------------------------------------------------------------------------
; pack_regime: Qwen3.5's, and past the indexer's dense positions (a program
; with qsa_index) a regime the pack has no rows for
q4_regime:
    push rdi
    call q35_regime
    pop rdi
    cmp edi,[rel hl_from]               ; (Qwen3's mixtures: heads_args.inc)
    jb .q
    or eax,4
.q:
    mov ecx,[rel q4_qsa_end]
    test ecx,ecx
    jz .r
    cmp edi,ecx
    jb .r
    or eax,2
.r: ret

; pack_state: Qwen3.5's state block; with a PLE row, the run's PLE rows
q4_state:
    push rdi
    push rsi
    push rdx
    push rcx
    call q35_state
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    cmp qword [rel q4_ple_tab],0
    je .r
    jmp q4_ple_stage
.r: ret

%include "qwen4_ple.inc"             ; q4_ple_stage

section .rodata
q4_k_mult:      db "@ple.layer_multipliers", 0
q4_k_off:       db "@ple.head_offsets", 0
q4_k_voc:       db "@ple.head_vocab_sizes", 0

section .bss
alignb 8
q4_ple_tab:     resq 1                  ; the table (host), 0: no PLE row
q4_ple_buf:     resq 1                  ; the run's rows (host-visible)
q4_ple_at:      resq 1                  ; the host's own (qwen4_ple.inc q4_ple_lay): [the run's tokens][heads]: their addresses,
q4_ple_raw:     resq 1                  ; the next run's rows,
q4_ple_ids:     resq 1                  ; and its tokens
q4_ple_eos:     resq 1
q4_ple_pld:     resq PLD_N              ; those three for q4_ple_addrs
q4_ple_mult:    resq 3
q4_ple_off:     resq Q4_PLE_HEADS
q4_ple_voc:     resq Q4_PLE_HEADS
q4_ple_prev:    resd 2                  ; t-2, t-1 (-1: before the start)
q4_ple_was:     resd 2                  ; ... as they were before the run that q4_ple_next has looked at,
q4_ple_then:    resd 2                  ; and after it
q4_ple_start:   resd 1                  ; its first position
q4_ple_n:       resd 1                  ; its tokens, 0: none
q4_ple_nh:      resd 1
q4_ple_m:       resd 1
q4_qsa_end:     resd 1                  ; top + kpool - 1 once a qsa_index call is seen
alignb 8
q4_dg_b:        resq 1
alignb 16
q4_tail_opa:    resb OPA_SIZE
section .text

; p_glu_apart: gate and up both Q4_K, as many rows, not adjacent in the
; file (glu_adjacent's no)
p_glu_apart:
    xor eax,eax
    cmp dword [rdi+OPA_WT1],WT_Q4_K
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne .r
    call glu_adjacent
    xor eax,1
.r: ret

; p_mg6_grp256: Qwen3.5's grouped Q6_K-down row's shapes, 256 experts
p_mg6_grp256:
    call p_mg6_grp
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+MOA_NEXP],256
    sete al
.r: ret

; p_glu_kq_apart: a chunk of 16 or more, gate and up both Q4_K, as many rows
; (ff % 256 == 0: the quantizing SwiGLU), not adjacent in the file (Qwen4's
; shared expert): each takes the IMMA GEMM on its own
p_glu_kq_apart:
    call p_glu_apart
    test eax,eax
    jz .r
    xor eax,eax
    test dword [rdi+OPA_M],255
    jnz .r
    mov edx,[rdi+OPA_WT]
    mov ecx,[rdi+OPA_M]
    jmp p_kq_shape
.r: ret

; q_glu_kq2: q_glu_kq with gate and up apart: two IMMA GEMMs into the
; scratch's halves (M = ff each, LDY = 2 ff: gate | up per row, as the one
; GEMM over adjacent matrices writes them), then the quantizing SwiGLU
q_glu_kq2:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    ; gate: the row's first launch
    push rdi
    lea rdi,[rel q4_glu_opa]
    mov ecx,OPA_SIZE
    rep movsb
    pop rdi
    lea rsi,[rel q4_glu_opa]
    mov eax,[rbx+OPA_M]
    mov [rsi+OPA_M],eax
    add eax,eax
    mov [rsi+OPA_LDY],eax
    mov rax,[rbx+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rax
    mov dword [rsi+OPA_ADD],0
    mov dword [rsi+OPA_M1],0
    mov rdx,r12
    mov rcx,r13
    call q35_kq
    ; up: a further launch of the same kernel, W1 into the scratch + ff
    lea rsi,[rel q35_k_gemm_kq4g_imma_64x128]
    mov edx,128
    mov ecx,0x7C00
    mov r8d,256
    mov r9d,17
    mov r10d,8192
    call q_new
    test rax,rax
    jz .r
    lea rsi,[rel q4_glu_opa]
    mov rcx,[rbx+OPA_W1]
    mov [rsi+OPA_W],rcx
    mov ecx,[rbx+OPA_M]
    shl rcx,2
    add rcx,[rbx+OPA_A3_VA]
    mov [rsi+OPA_OUT_VA],rcx
    lea rdi,[rax+256]
    mov rcx,rax
    mov rdx,r12
    call q35_kq
    ; k_swiglu_quant_q8_xs_batch, as q_glu_kq
    lea rsi,[rel q35_k_swiglu_quant_q8_xs_batch]
    mov edx,48
    mov ecx,0x400
    mov r8d,256
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    A64 0x00, [r12+IMMA_Q]
    A64 0x08, [r12+IMMA_SC]
    A64 0x10, [rbx+OPA_A3_VA]
    mov rcx,[r12+OC_STATE]
    sub rcx,8
    mov [rdi+QA(0x18)],rcx
    mov ecx,[rbx+OPA_M]
    mov [rdi+QA(0x20)],ecx
    mov rcx,[r12+KQ_SS]
    mov [rdi+QA(0x28)],rcx
    mov ecx,[rbx+OPA_ROWS]
    add ecx,127
    and ecx,-128
    mov [rax+12*4],ecx
    mov dword [rax+13*4],1
    mov dword [rax+14*4],1
.r: pop r13
    pop r12
    pop rbx
    ret

section .bss
q4_glu_opa:     resb OPA_SIZE
section .text
