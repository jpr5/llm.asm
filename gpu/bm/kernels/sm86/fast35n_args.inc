; ============================================================================
; kernels/sm86/fast35n_args.inc - who takes fast35n.inc's kernels, the file's own blocks for several requests' tokens at once
; (fast35n_rows.inc), and their arguments.
; ============================================================================
section .data
align 4
global x_beside
x_beside:       dd 0                    ; 1: a pass of several requests is recorded (runtime/ops/slots.inc)
section .text
%ifdef SASS_SM120
; f35n_new() -> ZF clear: this card has run them, or rows under test were asked for.  Keeps the registers
f35n_new:
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    push rax
    mov eax,[rel g_card]
    test eax,eax
    jz .d
    cmp eax,[rel f35n_ran]
    sete al
    test al,al
.d: pop rax
.r: ret
section .data
align 4
f35n_ran:       dd CARD_PRO4500         ; the card that has run them
section .text
%else
%define f35n_new f35_new
%endif
; p_f35n(rdi = OPA) -> eax 1: a product, or a gate | up of one type, for 2 to 16 tokens of a pass of several requests, on the
; file's Q4_K, Q5_K or Q6_K blocks, whole super-blocks (Q6_K: pairs of them, no gaps), on a GPU that has run them (f35_ran).
; f35n_fast: ... or for more tokens (a prompt's piece beside them), which fast mode's tiles take.  Both keep the registers
p_f35n:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],16
    ja f35n_fast.r
global f35n_fast
f35n_fast:
    xor eax,eax
    cmp [rel x_beside],eax
    je .r
    push rcx
    push rdx
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .n
    cmp dword [rdi+OPA_WLAY],LAY_GGUF
    jne .n
    cmp dword [rdi+OPA_ROWS],2
    jb .n
    cmp dword [rdi+OPA_M],256           ; (not the few rows of ssm_alpha and ssm_beta: k_dot_q4kg_4)
    jb .n
    mov edx,144
    mov ecx,[rdi+OPA_WT]
    cmp ecx,WT_Q4_K
    je .k
    mov edx,176
    cmp ecx,WT_Q5_K
    je .k
    mov edx,210
    cmp ecx,WT_Q6_K
    jne .n
    test dword [rdi+OPA_K],511
    jnz .n
.k: test dword [rdi+OPA_K],255
    jnz .n
    mov ecx,[rdi+OPA_K]
    shr ecx,8
    imul ecx,edx
    cmp ecx,[rdi+OPA_WSTRIDE]
    jne .n
    cmp dword [rdi+OPA_OP],OP_FFN_GLU
    je .glu
    cmp dword [rdi+OPA_M1],0
    jne .n
    jmp .gpu
.glu:
    push rax
    call p_x35_glu1                     ; (both of one type and size)
    test eax,eax
    pop rax
    jz .n
.gpu:
    call f35n_new
    setnz al
.n: pop rdx
    pop rcx
.r: ret

; ... for the kernel of two, four or eight tokens: the smallest that has them all
p_f35n2:
    cmp dword [rdi+OPA_ROWS],2
    je p_f35n
    xor eax,eax
    ret
p_f35n4:
    cmp dword [rdi+OPA_ROWS],4
    jbe p_f35n
    xor eax,eax
    ret

; f35n_grid: a bank's rest (rdi = the bank, rcx = QMD, rsi = OPA, r8d = tokens a launch's row): each warp's rows, whole pairs of them, spread over the
; eight warps that every SM holds at once with these registers, and the grid
f35n_grid:
    push rax
    push rdx
    push r9
    push r10
    push r8
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x1a8],eax
    mov r10d,[rsi+OPA_M]
    mov r9d,r10d
    mov r11d,8
    call xge_rows.of
    inc eax
    and eax,-2
    mov [rdi+0x1bc],eax
    lea r8d,[rax*4]
    lea eax,[r9+r8-1]
    xor edx,edx
    div r8d
    mov r9d,eax
    pop r8
    mov eax,[rsi+OPA_ROWS]
    lea eax,[rax+r8-1]
    xor edx,edx
    div r8d
    mov dword [rcx+12*4],r9d
    mov dword [rcx+13*4],eax
    mov dword [rcx+14*4],1
    pop r10
    pop r9
    pop rdx
    pop rax
    ret

; F35N name, tokens: a product's arguments (a_xwv's bank)
%macro F35N 2
%1:
    call a_xwv
    mov r8d,%2
    jmp f35n_grid
%endmacro
F35N a_f35n2, 2
F35N a_f35n4, 4
F35N a_f35n8, 8

; F35N_GLU name, kernel, registers, tokens: gate, up, then silu(gate) up as FMT_Q8E (x35_glu_mul)
%macro F35N_GLU 4
%1:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov rax,[rbx+OPA_W]
    xor r8d,r8d
    call .one
    QNEW %2, %3, 0x400, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_W1]
    mov r8d,[rbx+OPA_M]
    call .one
    jmp x35_glu_mul
.r: pop r13
    pop r12
    pop rbx
    ret
.one:
    call x35_glu_bank
    mov dword [rdi+0x198],32
    mov eax,[rbx+OPA_M]
    add eax,eax
    mov [rdi+0x19c],eax                 ; gate | up a row
    mov rsi,rbx
    mov r8d,%4
    jmp f35n_grid
%endmacro
F35N_GLU a_f35n_glu2_q4, k_f2_q4kg, 174 - F35N_FEWER, 2
F35N_GLU a_f35n_glu4_q4, k_f4_q4kg, 194 - F35N_FEWER, 4
F35N_GLU a_f35n_glu8_q4, k_f8_q4kg, 194 - F35N_FEWER, 8
F35N_GLU a_f35n_glu2_q5, k_f2_q5kg, 190 - F35N_FEWER, 2
F35N_GLU a_f35n_glu4_q5, k_f4_q5kg, 210 - F35N_FEWER, 4
F35N_GLU a_f35n_glu8_q5, k_f8_q5kg, 210 - F35N_FEWER, 8
F35N_GLU a_f35n_glu2_q6, k_f2_q6kg, 182 - F35N_FEWER, 2
F35N_GLU a_f35n_glu4_q6, k_f4_q6kg, 198 - F35N_FEWER, 4
F35N_GLU a_f35n_glu8_q6, k_f8_q6kg, 198 - F35N_FEWER, 8
