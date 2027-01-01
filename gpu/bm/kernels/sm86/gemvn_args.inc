; ============================================================================
; kernels/sm86/gemvn_args.inc - who takes exact_gemvn.inc's kernels, whole rows for two to four tokens at once
; (gemvn_rows.inc), and their arguments.
; ============================================================================
section .text
; x_newg() -> ZF clear: this GPU has run them (x_newg_ran), or rows under test were asked for.  Keeps the registers
; (Blackwell: with several requests at a time, slots120_rows.inc)
x_newg:
%ifdef SASS_SM120
    cmp dword [rel hl_lanes],1          ; (1: ZF)
    ret
%else
    push rcx
    lea rcx,[rel x_newg_ran]
    jmp x_new.in
%endif

%ifdef SASS_SM120
; p_sl: a row's predicate where there are several requests at a time
%macro P_SL 1
%1_sl:
    cmp dword [rel hl_lanes],2
    jae %1
    xor eax,eax
    ret
%endmacro
P_SL p_x_mm_eight
P_SL p_x_mm_eight8
P_SL p_x_mm_f
P_SL p_x_norm_f
%endif

; p_xwvn2, 3, 4: so many tokens, one matrix, whole super-blocks (Q8_0: blocks)
%macro P_XWVN 1
p_xwvn%1:
    cmp dword [rdi+OPA_ROWS],%1
    je p_xwvn
    xor eax,eax
    ret
%endmacro
P_XWVN 2
P_XWVN 3
P_XWVN 4
%ifndef SASS_SM120
; eight tokens, a matrix of 128 rows at most (Qwen3.5's gates have 32: k_x_gf8_q80's one CTA of them took six times as long),
; on the cards that have run k_x_g4y_q80 (x_norm22_ran)
p_xwvn8:
    cmp dword [rdi+OPA_ROWS],8
    jne .no
    cmp dword [rdi+OPA_M],128
    ja .no
    call x_norm22
    jnz p_xwvn
.no:
    xor eax,eax
    ret
%endif
p_xwvn:
    xor eax,eax
    call x_newg
    jz .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov eax,255                         ; (Q8_0: whole blocks of 32)
    cmp dword [rdi+OPA_WT],WT_Q8_0
    jne .k
    mov eax,31
.k: test [rdi+OPA_K],eax
    mov eax,0
    setz al
.r: ret

; a_xwvn: a_xwv's bank, and the rows spread over the warps that all SMs hold at once (by the kernel's registers: sixteen
; an SM for two tokens, else twelve)
a_xwvn:
    call a_xwv
    push rdx
    mov r11d,16
    mov eax,[rsi+OPA_ROWS]
    cmp eax,2
    je .n
    mov r11d,12
.n: mov r10d,[rsi+OPA_M]
    mov r9d,r10d
    call xge_rows.of
    mov [rdi+0x1bc],eax
    lea r8d,[rax*4]
    lea eax,[r9+r8-1]
    xor edx,edx
    div r8d
    pop rdx
    GRID eax,1,1
    ret

%ifndef SASS_SM120
a_xwvn8:
    call a_xwvn
    mov word [rcx+13*4],2               ; the grid's y: tokens 0 to 3, 4 to 7
    ret
%endif

; fast mode's own products (fast35n.inc) on the pack's rows for the tokens of several requests, or of one with guesses: recorded like exact
; mode's (runtime/ops/graph.asm ops_by_row), so that the calls around them stay as they are, but only where x_pk_fast says that the pass is
; fast mode's.  p_pk2, p_pk4: two, up to four tokens, one Q4_K matrix, whole super-blocks
%ifndef SASS_SM120
p_pk2:
    cmp dword [rdi+OPA_ROWS],2
    je p_pk4
    xor eax,eax
    ret
p_pk4:
    xor eax,eax
    cmp [rel x_pk_fast],eax
    je .r
    cmp dword [rdi+OPA_ROWS],4
    ja .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],255
    jnz .r
    push rcx
    lea rcx,[rel x_pk_ran]
    call x_new_at
    pop rcx
    setnz al
.r: ret
; x_new_at(rcx = a list as x_new_ran) -> ZF clear: this GPU is in it, or rows under test were asked for.  Keeps the registers
x_new_at:
    push rcx
    jmp x_new.in
%endif

section .data
align 4
global x_pk_fast
x_pk_fast:      dd 0                    ; 1: such a pass of fast mode is recorded (runtime/ops/slots.inc)
%ifndef SASS_SM120
x_pk_ran:       dd 1, 58,  0, 80,  1, 142,  -1
x_newg_ran:     dd 1, 58,  0, 80,  1, 142,  -1       ; Ada, SMs (x_new_ran)
%endif
section .text
