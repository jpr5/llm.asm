; ============================================================================
; kernels/sm86/qwen4_ple.inc - the host's part of Qwen4's n-gram layer: a run's rows of the table in the model's second file, decoded into
; q4_ple_buf.  Included by qwen4_args.inc, whose variables it takes, and by itself in tests/exact/gpu/test_ple_rows.py.
;
; Which rows a token has and how they are asked for is shared/ple_rows.inc.  Here: the window of tokens, the values, and while the GPU works on a
; chunk the next one's rows (q4_ple_next): only a prompt's first chunk waits for a disk, and that one is short then (q4_ple_cold).
; ============================================================================
%define Q4_ROW          72              ; IQ4_NL: 4 x {f16 d, 16 bytes} for 128 values
%define PLE_DIR         "../../../../shared/"
%include "../../../../shared/ple_rows.inc"

section .text
; q4_ple_bytes(edi = a run's tokens at most) -> rax: the host memory that its rows take beside q4_ple_buf
q4_ple_bytes:
    mov eax,[rel q4_ple_nh]
    imul rax,rax,8 + Q4_ROW
    add rax,4
    mov edi,edi
    imul rax,rdi
    add rax,8 * PLE_FETCH_AT + 64
    ret

; q4_ple_lay(rdi = that memory, esi = the tokens): its parts
q4_ple_lay:
    mov [rel q4_ple_at],rdi
    mov edx,esi
    imul edx,[rel q4_ple_nh]
    lea rdi,[rdi+rdx*8+8*PLE_FETCH_AT]      ; (behind the last address some of nothing: PLE_NEXT)
    mov [rel q4_ple_ids],rdi
    mov esi,esi
    lea rdi,[rdi+rsi*4]
    mov [rel q4_ple_raw],rdi
    mov dword [rel q4_ple_n],0
    ret

PLE_ADDRS q4_ple_addrs
PLE_IS_COLD q4_ple_is_cold, Q4_ROW

; q4_ple_cold() -> eax 1: a prompt's rows will come from a disk (prog.asm ops_look), 0
q4_ple_cold:
    mov rdi,[rel q4_ple_tab]
    mov eax,[rel q4_ple_nh]
    lea rcx,[rel q4_ple_off]
    mov rsi,[rcx+rax*8-8]               ; the last head's rows are the table's last
    lea rcx,[rel q4_ple_voc]
    add rsi,[rcx+rax*8-8]
    jmp q4_ple_is_cold

; q4_ple_stage(esi = token, edx = start, ecx = B): the rows of the run
; (ops_run_ids, or the one token), each one's 128 values d * kvalues[q],
; into q4_ple_buf
q4_ple_stage:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rsp],esi
    mov r13d,ecx                        ; B
    mov r12,[rel ops_run_ids]
    test r12,r12
    jnz .ids
    mov r12,rsp                         ; a decode step: its token
.ids:
    call q4_ple_ready
    test eax,eax
    jnz .rows
    call q4_ple_find
.rows:
    mov r14d,PLE_HERE
    test eax,eax
    jnz .here
    xor r14d,r14d
.here:
    mov ebp,r13d
    imul ebp,[rel q4_ple_nh]
    mov r12,[rel q4_ple_at]             ; the next row's address
    lea rbp,[r12+rbp*8]                 ; the last one's end
    mov r15,[rel q4_ple_buf]
.row:
    cmp r12,rbp
    jae .done
    PLE_NEXT
    PLE_LOOK Q4_ROW, host_ahead
    mov rdi,r15
    call q4_iq4nl_128
    add r15,512
    jmp .row
.done:
    vzeroupper
    mov rdi,[rel q4_ple_buf]            ; (a card in confidential mode sees what it is sent)
    mov rsi,r15
    sub rsi,rdi
    call fam_send
    sfence
    add rsp,8
    jmp q4_ple_out

; q4_ple_next(): while the GPU runs a chunk (prog.asm ops_while): the next one's rows (ops_next_*), from wherever they are, to the host's own
; memory.  No answer depends on it: q4_ple_stage asks whether that run came
q4_ple_next:
    cmp dword [rel ops_next_n],0
    jne .go
    ret
.go:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel ops_next_ids]
    mov r13d,[rel ops_next_n]
    mov edx,[rel ops_next_at]
    mov [rel q4_ple_start],edx
    mov rsi,r12
    mov rdi,[rel q4_ple_ids]
    mov ecx,r13d
    rep movsd
    mov rax,[rel q4_ple_prev]
    mov [rel q4_ple_was],rax
    call q4_ple_find
    mov rax,[rel q4_ple_was]
    xchg rax,[rel q4_ple_prev]
    mov [rel q4_ple_then],rax
    mov ebp,r13d
    imul ebp,[rel q4_ple_nh]
    mov r12,[rel q4_ple_at]
    lea rbp,[r12+rbp*8]
    mov r15,[rel q4_ple_raw]
    xor r14d,r14d
.row:
    cmp r12,rbp
    jae .done
    PLE_NEXT
    PLE_LOOK Q4_ROW, host_ahead
    vmovdqu ymm0,[rsi]
    vmovdqu ymm1,[rsi+32]
    mov rax,[rsi+64]
    vmovdqu [r15],ymm0
    vmovdqu [r15+32],ymm1
    mov [r15+64],rax
    mov [r12-8],r15                     ; it is here now
    add r15,Q4_ROW
    jmp .row
.done:
    vzeroupper
    mov [rel q4_ple_n],r13d
q4_ple_out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; q4_ple_ready(r12 = tokens, r13d = B, edx = start) -> eax 1: q4_ple_next has this run's rows (q4_ple_at says where), and q4_ple_prev is as after
; it; 0: it hasn't.  Either way they are nobody's afterwards.  Keeps edx
q4_ple_ready:
    xor eax,eax
    mov ecx,[rel q4_ple_n]
    mov [rel q4_ple_n],eax
    test ecx,ecx
    jz .r
    cmp ecx,r13d
    jne .r
    cmp edx,[rel q4_ple_start]
    jne .r
    mov rdi,[rel q4_ple_was]
    cmp rdi,[rel q4_ple_prev]
    jne .r
    mov rsi,r12
    mov rdi,[rel q4_ple_ids]
    repe cmpsd
    jne .r
    mov rdi,[rel q4_ple_then]
    mov [rel q4_ple_prev],rdi
    inc eax
.r: ret

; q4_ple_find(r12 = tokens, r13d = B, edx = start) -> eax 0: where each token's rows are, to q4_ple_at (q4_ple_addrs), by the window t, t-1, t-2: an EOS or
; the sequence's start ends it, EOS from there on (llama.cpp qwen4exp.cpp; upstream's qwen4_ple_stage).  Clobbers all but r12, r13
q4_ple_find:
    sub rsp,24                          ; the window
    test edx,edx
    jnz .hist
    mov qword [rel q4_ple_prev],-1      ; the sequence's start
.hist:
    mov r8,[rel q4_ple_at]
    xor r14d,r14d
.tok:
    cmp r14d,r13d
    jae .r
    mov eax,[r12+r14*4]                 ; t
    mov [rsp],rax
    mov rcx,[rel q4_ple_eos]
    movsxd rdx,dword [rel q4_ple_prev+4]
    movsxd rsi,dword [rel q4_ple_prev]
    mov [rel q4_ple_prev],edx
    mov [rel q4_ple_prev+4],eax
    test rdx,rdx                        ; t-1
    cmovs rdx,rcx
    mov [rsp+8],rdx
    cmp rdx,rcx                         ; t-2: behind an EOS another one
    cmove rsi,rcx
    test rsi,rsi
    cmovs rsi,rcx
    mov [rsp+16],rsi
    lea rdi,[rel q4_ple_pld]
    mov rsi,rsp
    mov rdx,[rel q4_ple_tab]
    mov ecx,Q4_ROW
    call q4_ple_addrs
    inc r14d
    jmp .tok
.r: add rsp,24
    xor eax,eax
    ret

; q4_iq4nl_128(rsi = row, rdi = 128 floats out): 4 blocks of 32 (f16 d, 16
; bytes: values j and j + 16 in the low and high nibbles), d * kvalues[q]; in order, for the memory behind them takes whole lines.
; Clobbers rax, rcx, rdx, r11, ymm0 .. ymm5
q4_iq4nl_128:
    vmovdqa xmm4,[rel q4_kvalues]
    vmovdqa xmm5,[rel q4_low]
    mov r11d,4
.blk:
    movzx eax,word [rsi]
    call q4_f16
    vbroadcastss ymm0,xmm0
    vmovdqu xmm1,[rsi+2]
    vpsrlw xmm2,xmm1,4
    vpand xmm1,xmm1,xmm5
    vpand xmm2,xmm2,xmm5
    vpshufb xmm1,xmm4,xmm1
    vpshufb xmm2,xmm4,xmm2
%macro Q4_8 2                           ; eight values from a register's low half -> floats out
    vpmovsxbd ymm3,%1
    vcvtdq2ps ymm3,ymm3
    vmulps ymm3,ymm3,ymm0
    vmovups [rdi+%2],ymm3
%endmacro
    Q4_8 xmm1,0
    vpsrldq xmm1,xmm1,8
    Q4_8 xmm1,32
    Q4_8 xmm2,64
    vpsrldq xmm2,xmm2,8
    Q4_8 xmm2,96
    add rsi,18
    add rdi,128
    dec r11d
    jnz .blk
    ret

; q4_f16(eax = binary16) -> xmm0 = its binary32 (exact; clobbers eax, ecx, edx)
q4_f16:
    mov ecx,eax
    and ecx,0x8000
    shl ecx,16
    mov edx,eax
    shr edx,10
    and edx,0x1f
    and eax,0x3ff
    test edx,edx
    jz .sub
    cmp edx,31
    je .inf
    add edx,112
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.sub:
    test eax,eax
    jnz .sn
    movd xmm0,ecx
    ret
.sn:
    mov edx,113
.sl:
    dec edx
    shl eax,1
    test eax,0x400
    jz .sl
    and eax,0x3ff
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.inf:
    mov dword [rel fin_hit],1           ; a damaged table: no answer for this sequence (runtime/ops/finite.inc)
    shl eax,13
    or eax,0x7f800000
    or eax,ecx
    movd xmm0,eax
    ret

section .rodata
align 16
q4_kvalues:     db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
q4_low:         times 16 db 15
section .text
