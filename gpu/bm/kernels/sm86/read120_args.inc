; ============================================================================
; kernels/sm86/read120_args.inc - the predicates and argument writers of
; read120_rows.inc: gpu/arm64/fast.s's ("In 8 bits", att, delta_wy), line for line
; but for where Qwen3.5's matrices are.  The int8 rows are in one of two buffers,
; OC_Q8B's: gate|up's launch reads the one and writes the other, which is OC_Q8B's
; from there on.
; ============================================================================
extern q35_k_delta_gates_log_precompute, q35_k_delta_chunk_prep, q35_k_delta_chunk_state

%define R8_HEADS    64                  ; value heads that the delta rule's records have room for
%define R8_RECORD   34832               ; bytes of one, 32 tokens of a head

section .data
align 8
r8_alt:         dq 0, 0, 0              ; the other int8 rows, their scales, and what the GEMMs read beside them
r8_wy:          dq 0                    ; the gates' logarithms and the records behind them
r8_glu_off:     dd 0                    ; 1: a gate or up, or a ffn_down, that these rows don't take (r8_scan)
r8_moe:         dd 0                    ; 1: the file has experts (r8_scan)
r8_q80:         dd 0                    ; 1: every gate, up and ffn_down is in Q8_0 (r8_scan)
r8_ran120:                              ; "qwen3", "qwen35" or "qwen2" (bytes 4 to 7), or another architecture's first four, the model's width, and the SMs of a card that ran it right
                                        ; and read faster with it (docs/GPU-OPS.md)
                dd '3', 2560, 82        ; Qwen3-4B, an RTX PRO 4500
                dd '35', 2560, 82       ; Qwen3.5-4B
                dd '35', 4096, 82       ; Qwen3.5-9B
                dd '35', 5120, 82       ; Qwen3.8-27B
                dd '3', 2560, 188       ; both, an RTX PRO 6000 Server Edition
                dd '35', 2560, 188
                dd '3', 4096, 82        ; Qwen3-8B, an RTX PRO 4500
                dd 'llam', 4096, 82     ; Llama 3.1 8B
                dd '2', 3584, 82        ; Qwen2.5-7B
                dd 'llam', 2048, 82     ; Llama 3.2 1B, SmolLM2 1.7B
                dd 'llam', 3072, 82     ; Llama 3.2 3B
                dd '2', 896, 82         ; Qwen2.5-0.5B
                dd '2', 2048, 82        ; Qwen2.5-3B
                dd 'gran', 2048, 82     ; Granite 3.1 2B
                dd 'gran', 2560, 82     ; Granite 4.1 3B, 4.2 3B
                dd 'phi3', 3072, 82     ; Phi-4-mini
                dd 'gemm', 3840, 82     ; Gemma 4 12B
                dd 'gemm', 5376, 82     ; Gemma 4 31B
                dd 0
section .text

; r8_mode(rdi = the file's architecture, ecx = its width, esi = the card (cards.inc), edx = 1 in confidential mode): PM_R8 in
; ops_mode, for a dense Qwen3 or Qwen3.5 in fast mode, on a card of r8_ran120 or with TIE_FAST=t, for the others that run as Qwen3 does in the same way, and for Qwen3.5's mixtures,
; Qwen4 and Nemotron-H's files
global r8_mode
r8_mode:
    and dword [rel ops_mode],~PM_R8
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    cmp dword [rdi],'nemo'              ; Nemotron-H's
    je .nemo
    cmp dword [rdi],'qwen'
    jne .plain
    cmp word [rdi+4],'2'
    je .plain
    mov eax,[rdi+4]
    cmp ax,'3'                          ; ("qwen3" and its end)
    jne .q35
    movzx eax,ax
    jmp .q
.q35:
    cmp eax,'4exp'                      ; "qwen4exp": the same, and its Q5_K matrices; not for a DGX Spark, whose engine reads it another way
    jne .q35m
    cmp esi,CARD_SPARK
    jne .moe
    ret
.q35m:
    and eax,0xffffff
    cmp eax,'35m'                       ; "qwen35moe": its attention and its delta rule (r8_p_att256, r8_p_delta; its matrices are
    je .moe                             ; in Q8_0), on an RTX PRO 4500 or with TIE_FAST=t
    cmp eax,'35'
    jne .r
.q: test edx,edx
    jnz .r
    test dword [rel ops_mode],PM_FTEST
    jnz .y
    lea r8,[rel r8_ran120]
.l: cmp dword [r8],0
    je .r
    cmp eax,[r8]
    jne .n
    cmp ecx,[r8+4]
    jne .n
    cmp esi,[r8+8]
    je .y
.n: add r8,12
    jmp .l
.plain:                                 ; the other dense files that run as a Qwen3 does: Qwen2.5, Llama's and Mistral's, Phi-4-mini, Granite 4.1
    mov eax,'2'
    cmp dword [rdi],'qwen'
    je .q
    mov eax,[rdi]
    cmp eax,'llam'
    je .q
    cmp eax,'phi3'
    je .q
    cmp eax,'gemm'                      ; Gemma 4's dense files, if every gate, up and ffn_down is one that these rows take (the mixture's
    jne .granite                        ; are Q8_0); without the rows a chunk has no others here
    cmp dword [rel r8_glu_off],0
    je .q
    ret
.granite:
    mov r8,'granite'                    ; (with its end: not the hybrids)
    cmp [rdi],r8
    je .q
    ret
.nemo:
    cmp esi,CARD_SPARK                  ; (its launches there are gpu/arm64's)
    je .r
.moe:                                   ; a card that takes them by itself (cards120.inc), or with TIE_FAST=t
%ifndef FX_OFF                          ; (as moe_fast_args.inc's)
    test edx,edx
    jnz .r
    CARD CARD_ATT8
    jnz .y
    test dword [rel ops_mode],PM_FTEST
    jz .r
%else
    jmp .r
%endif
.y: or dword [rel ops_mode],PM_R8
.r: ret

; r8_bytes(rdi = max K) -> rax: what r8_alloc takes for each token of a chunk, rdx: and whatever the chunk; 0 and 0 without these rows
global r8_bytes
r8_bytes:
    xor eax,eax
    xor edx,edx
    test dword [rel ops_mode],PM_R8
    jz .r
    cmp dword [rel g_arch_buf],'nemo'
    je .r
    imul rax,rdi,11                     ; 1, 1/8 and 1/4 of K
    shr rax,3
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .r
    lea rax,[rax*2+R8_HEADS*(R8_RECORD/32+5)]
    mov edx,[rel ops_ctx+OC_SMS]
    shl edx,16
.r: ret

; r8_alloc(rdi = max K): the buffers of these rows.  Without room for them the older rows serve
global r8_alloc
r8_alloc:
    test dword [rel ops_mode],PM_R8
    jz .none
    cmp dword [rel g_arch_buf],'nemo'   ; (no gate and up in one: nothing goes from one buffer to the other)
    je .none
    push rbx
    push r12
    push r13
    mov r12,rdi
    lea r13,[rel r8_alt]
    call .rows
    jc .no
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .ok
    lea r13,[rel ops_ctx+OC_Q8B]        ; (the dense family has these and OC_FX: alloc_forms)
    call .rows
    jc .no
    mov edi,[rel ops_ctx+OC_SMS]        ; a tile for each SM
    shl edi,16
    call .one
    jc .no
    mov [rel ops_ctx+OC_FX],rax
    mov edi,[rel ops_ctx+OC_MAX_CHUNK]
    lea eax,[rdi+31]
    shr eax,5
    imul eax,eax,R8_RECORD
    lea edi,[rax+rdi*4]
    imul rdi,rdi,R8_HEADS
    call .one
    jc .no
    mov [rel r8_wy],rax
    jmp .ok
.no:
    and dword [rel ops_mode],~PM_R8
.ok:
    pop r13
    pop r12
    pop rbx
.none:
    ret
.rows:                                  ; int8 [chunk][max K], f32 [chunk][max K / 32], 16 bytes a token and 64 values
    mov ebx,3
.b: mov edi,[rel ops_ctx+OC_MAX_CHUNK]
    cmp ebx,2
    ja .s
    jb .t
    shr edi,3
    jmp .s
.t: shr edi,2
.s: imul rdi,r12
    call .one
    jc .rr
    mov [r13],rax
    add r13,8
    dec ebx
    jnz .b
    clc
.rr:
    ret
.one:
    push rbx
    xor esi,esi
    call fam_alloc
    pop rbx
    test rax,rax                        ; (CF 0)
    jnz .r1
    stc
.r1:
    ret

; r8_scan(rdi = a tensor's record, each of a file's in turn): is every gate and up in Q4_K (no Blackwell GPU has
; run k_kq6_glu_128) and every ffn_down one that reads the int8 rows of a SwiGLU?  Keeps rdi, rsi
r8_scan:
    cmp rdi,[rel kh_scan_last]          ; (kh_scan: a new pass is a new model)
    ja .same
    mov dword [rel r8_glu_off],0
    mov dword [rel r8_moe],0
    mov dword [rel r8_q80],1
.same:
    mov ecx,[rdi+TR_NLEN]
    mov r8,[rdi+TR_NAME]
    sub ecx,12                          ; "_exps.weight"
    jl .r
    mov rax,'_exps.we'
    cmp [r8+rcx],rax
    jne .name
    mov dword [rel r8_moe],1
    ret
.name:
    dec ecx                             ; "ffn_up.weight"
    jl .r
    mov rax,'ffn_up.w'
    cmp [r8+rcx],rax
    je .q4
    sub ecx,2                           ; "ffn_gate.weight", "ffn_down.weight"
    jl .r
    mov rax,'ffn_gate'
    cmp [r8+rcx],rax
    je .q4
    mov rax,'ffn_down'
    cmp [r8+rcx],rax
    jne .r
    mov eax,[rdi+TR_TYPE]
    cmp eax,WT_Q8_0
    je .off
    mov dword [rel r8_q80],0
    cmp eax,WT_Q4_K
    je .t
    cmp eax,WT_Q6_K
    jne .off
.t: test dword [rdi+TR_NE0],255
    jnz .off
    test dword [rdi+TR_NE1],127
    jz .r
    jmp .off
.q4:
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    je .off
    mov dword [rel r8_q80],0
    cmp dword [rdi+TR_TYPE],WT_Q4_K
    je .r
.off:
    mov dword [rel r8_glu_off],1
.r: ret

; r8_state(rdx = context) -> rax: the block whose u32 at 16 is the chunk's rows (Qwen3.5's state has them at 8)
r8_state:
    mov rax,[rdx+OC_STATE]
    cmp dword [rdx+OC_FAM],FAM_QWEN35
    jne .r
    sub rax,8
.r: ret

r8_quant:
    A64 0x00, [rdx+OC_Q8B]
    A64 0x08, [rdx+OC_Q8B_SC]
    A64 0x10, [rsi+OPA_IN_VA]
    call r8_state
    mov [rdi+QA(0x18)],rax
    A32 0x20, [rsi+OPA_K]
    A64 0x28, [rdx+OC_Q8B_SS]
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    and eax,-128
    QGRID eax, 1, 1
    ret

; what the GEMMs have in common -> r9d: tiles of tokens
r8_in:
    A64 0x08, [rsi+OPA_W]
    A64 0x10, [rdx+OC_Q8B]
    call r8_state
    mov [rdi+QA(0x20)],rax
    A32 0x2c, [rsi+OPA_K]
    A32 0x30, [rsi+OPA_WSTRIDE]
    A64 0x38, [rdx+OC_Q8B_SS]
    mov dword [rdi+QA(0x40)],0
    mov r9d,[rsi+OPA_ROWS]
    add r9d,127
    shr r9d,7
    ret

r8_gemm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    call r8_in
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x18, [r12+OC_Q8B_SC]
    A64 0x48, [r12+OC_FX]
    mov r15d,[rbx+OPA_LDY]
    test r15d,r15d
    jnz .ld
    mov r15d,[rbx+OPA_M]
.ld:
    mov [rdi+QA(0x28)],r15d
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+QA(0x34)],eax
    mov dword [rdi+QA(0x50)],128
    mov dword [rdi+QA(0x54)],0
    mov r8d,[rbx+OPA_M]
    test r8d,127
    jz .whole
    mov [rdi+QA(0x60)],r8d              ; (k_kq?_imma_128h)
    add r8d,64
.whole:
    shr r8d,7                           ; tiles of rows
    mov [rdi+QA(0x44)],r8d
    mov [r13+12*4],r9d
    mov [r13+13*4],r8d
    mov dword [r13+14*4],1
    imul r9d,r8d
    ; a tile an SM at a time.  If that would leave an SM in thirty without work, the tiles are cut into one share an SM
    mov r14d,[r12+OC_SMS]
    test r14d,r14d
    jz .r
    lea eax,[r9+r14-1]
    xor edx,edx
    div r14d
    imul eax,r14d
    imul eax,eax,97
    imul ecx,r9d,100
    cmp ecx,eax
    jae .r
    mov eax,[rbx+OPA_K]
    shr eax,6
    imul eax,r9d                        ; (each share a step or more)
    cmp r14d,eax
    cmova r14d,eax
    ; and two steps or more of the tiles that whole ones leave over: a share without a step writes no part of a
    ; tile, and the kernel that joins them would add what an older launch left there
    mov ecx,[rbx+OPA_K]
    shr ecx,7
.n: mov eax,r9d
    xor edx,edx
    div r14d
    imul edx,ecx
    test edx,edx
    jz .s
    cmp edx,r14d
    jae .s
    dec r14d
    jmp .n
.s: mov [rdi+QA(0x40)],r14d
    mov [r13+12*4],r14d
    mov dword [r13+13*4],1
    lea rsi,[rel k_kq_fixup_128]        ; what joins the tiles that two shares have parts of
    mov edx,56
    cmp dword [r12+OC_FAM],FAM_QWEN35
    je .f35
    cmp dword [rbx+OPA_WT],WT_Q5_K      ; (the file's blocks in both families)
    je .f35
    test dword [rbx+OPA_M],127
    jz .f
    lea rsi,[rel k_kq_fixup_128h]
    mov edx,126
    jmp .f
.f35:
    lea rsi,[rel k_kq_fixup_128e]
    mov edx,126
    cmp dword [rbx+OPA_WT],WT_Q6_K
    je .f
    lea rsi,[rel k_kq_fixup_128w]
.f: mov ecx,0x400
    mov r8d,512
    mov r9d,9
    mov r10d,4096
    call q_new
    test rax,rax
    jz .r
    lea rdi,[rax+256]
    mov rcx,rax
    A64 0x00, [rbx+OPA_OUT_VA]
    A64 0x08, [r12+OC_FX]
    mov rdx,r12
    call r8_state
    mov [rdi+QA(0x10)],rax
    mov [rdi+QA(0x18)],r15d
    mov eax,[rbx+OPA_K]
    shr eax,6
    mov [rdi+QA(0x1c)],eax
    mov eax,[rbx+OPA_M]
    test eax,127
    jz .fw
    mov [rdi+QA(0x28)],eax
    add eax,64
.fw:
    shr eax,7
    mov [rdi+QA(0x20)],eax
    mov [rdi+QA(0x24)],r14d
    mov [rcx+12*4],r14d
    mov dword [rcx+13*4],1
    mov dword [rcx+14*4],1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

r8_glu35:                               ; gate and up are two matrices, up some rows after the gate
    push rdx
    mov rax,[rsi+OPA_W1]
    sub rax,[rsi+OPA_W]
    xor edx,edx
    mov r11d,[rsi+OPA_WSTRIDE]
    div r11
    pop rdx
    mov r11d,eax
    mov r10d,[rsi+OPA_M]
    jmp r8_glu8
r8_glu:                                 ; one matrix, the SwiGLU after it the call's second (r8)
    mov r10d,[r8+OPA_M]
    mov r11d,r10d
r8_glu8:                                ; r10d = values a row, r11d = rows from the gate's to up's
    sub r11d,64
    mov [rdi+QA(0x54)],r11d             ; (A64 and A32 use r11)
    call r8_in
    mov [rdi+QA(0x28)],r10d
    mov dword [rdi+QA(0x50)],64
    shr r10d,6
    mov [rdi+QA(0x44)],r10d
    mov [rcx+12*4],r9d
    mov [rcx+13*4],r10d
    mov dword [rcx+14*4],1
    ; from one set of rows into the other, which is the one from here on
    lea r11,[rel r8_alt]
    mov rax,[r11]
    mov [rdi+QA(0x00)],rax
    xchg rax,[rdx+OC_Q8B]
    mov [r11],rax
    mov rax,[r11+8]
    mov [rdi+QA(0x18)],rax
    xchg rax,[rdx+OC_Q8B_SC]
    mov [r11+8],rax
    mov rax,[r11+16]
    mov [rdi+QA(0x58)],rax
    xchg rax,[rdx+OC_Q8B_SS]
    mov [r11+16],rax
    ret

; r8_few(rdi = OPA) -> ZF clear: the few tokens of a pass of several requests, or of one with guesses, on a matrix that fast35n.inc reads once for all
; of them: a tile of 128 tokens takes twice that time for two.  Keeps the registers but rax
r8_few:
%ifdef OPS_SLOTS
    call p_f35n
    test eax,eax
%else                                   ; (gpu/arm64/gen.py's build of the pack: fast35n_args.inc isn't in it)
    cmp esp,esp
%endif
    ret

; one matrix of whole tiles.  Not in a chunk of one row, the last of 512 k + 1 tokens, nor where r8_p_glu doesn't
; take Qwen3's gate and up: the SwiGLU of a chunk alone writes f16 rows, which nothing makes int8 ones of
r8_p_gemm:
    call r8_few
    jnz r8_none
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne r8_none
    cmp dword [rel ops_many],0
    jne r8_none
    cmp dword [rel r8_glu_off],0
    je r8_p_shape
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je r8_p_shape
r8_none:
    xor eax,eax
    ret
r8_p_shape:
%ifdef OPS_SLOTS
    cmp dword [rel x_beside],0          ; a few tokens of several requests: their own kernels read a matrix once for all (fast35n.inc), and a tile's kernel
    je .rows                            ; writes as many rows as the pass has.  The head's are fewer when a piece of a prompt is beside them, and so is
    cmp dword [rdi+OPA_ROWS],16         ; the room for them
    jbe r8_none
.rows:
%endif
    xor eax,eax
    mov ecx,[rdi+OPA_M]
    test ecx,ecx
    jz .r
    test ecx,127
    jnz .r
    mov ecx,[rdi+OPA_K]
    test ecx,ecx
    jz .r
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    test dword [rdi+OPA_W],15
    setz al
.r: ret

; a Nemotron's matrix of 128 k + 64 rows, for more than 32 tokens
r8_p_half:
    xor eax,eax
    cmp dword [rel g_arch_buf],'nemo'
    jne .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rel ops_many],0
    jne .r
    cmp dword [rdi+OPA_ROWS],32
    jbe .r
    mov ecx,[rdi+OPA_M]
    and ecx,127
    cmp ecx,64
    jne .r
    mov ecx,[rdi+OPA_K]
    test ecx,ecx
    jz .r
    test ecx,255
    jnz .r
    cmp ecx,32768
    ja .r
    test dword [rdi+OPA_W],15
    setz al
.r: ret

; the product of gate and up in one, and the SwiGLU in place after it
r8_p_gelu:                              ; ... Gemma 4's GELU
    mov r9d,OP_GEGLU
    jmp r8_glu_op
r8_p_glu:
    mov r9d,OP_SWIGLU
r8_glu_op:
    xor eax,eax
    test rdx,rdx
    jz .r
    cmp [rdx+OPA_OP],r9d
    jne .r
    cmp dword [rel r8_glu_off],0
    jne .r
    test dword [rdi+OPA_ADD],1
    jnz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    jne .r
    cmp ecx,[rdx+OPA_OUT]
    jne .r
    mov ecx,[rdx+OPA_M]
    test ecx,ecx
    jz .r
    test ecx,255
    jnz .r
    add ecx,ecx
    cmp ecx,[rdi+OPA_M]
    jne .r
    jmp r8_p_gemm
.r: ret

r8_p_tail:                              ; Gemma 4's gate in place, in a chunk of one row
    xor eax,eax
    cmp dword [rel ops_many],0
    je .r
    cmp dword [rel g_arch_buf],'gemm'
    je p_in_place
.r: ret

r8_p_glu35:
    call r8_few
    jnz r8_none
    xor eax,eax
    cmp dword [rel r8_glu_off],0
    jne .r
    cmp dword [rel ops_many],0
    jne .r
    mov ecx,[rdi+OPA_WT]
    cmp ecx,[rdi+OPA_WT1]
    jne .r
    test dword [rdi+OPA_M],255
    jnz .r
    mov r8d,[rdi+OPA_WSTRIDE]
    test r8d,r8d
    jz .r
    mov rax,[rdi+OPA_W1]
    sub rax,[rdi+OPA_W]
    jbe .no
    push rdx
    xor edx,edx
    div r8
    test rdx,rdx                        ; whole rows between them
    pop rdx
    jnz .no
    shr rax,20
    jz r8_p_shape
.no:
    xor eax,eax
.r: ret

; what att.asm's two kernels have in common, and the grid: xmm0 = the scores' scale -> r8d = heads, r9d = a head's values
r8_att:
    A64 0x08, [rsi+ATA_KCACHE]
    A64 0x10, [rsi+ATA_VCACHE]
    A64 0x18, [rsi+OPA_IN_VA]
    A32 0x28, [rsi+OPA_ROWS]
    A32 0x2c, [rdx+OC_START]
    mov eax,0x3fb8aa3b                  ; log2(e)
    movd xmm1,eax
    mulss xmm0,xmm1
    movd [rdi+QA(0x44)],xmm0
    push rdx
    mov r8d,[rsi+ATA_NH]
    mov eax,r8d
    xor edx,edx
    div dword [rsi+ATA_NKV]
    mov r10d,eax                        ; heads a KV head
    add eax,65535
    xor edx,edx
    div r10d
    mov [rdi+QA(0x40)],eax
    pop rdx
    mov r9d,[rsi+ATA_HDIM]
    mov eax,r9d
    imul eax,r8d
    mov [rdi+QA(0x34)],eax
    mov eax,[rsi+OPA_ROWS]
    add eax,127
    shr eax,7
    mov [rdi+QA(0x48)],eax
    mov [rcx+12*4],r8d
    mov [rcx+13*4],eax
    mov dword [rcx+14*4],1
    ret
r8_att128:
    movss xmm0,[rsi+ATA_SCALE]
    call r8_att
    A64 0x00, [rsi+OPA_OUT_VA]
    mov qword [rdi+QA(0x20)],0
    mov eax,[rsi+ATA_NKV]
    lea eax,[r8+rax*2]                  ; (its rows: q, k and v side by side)
    imul eax,r9d
    mov [rdi+QA(0x30)],eax
    add r9d,r9d
    mov [rdi+QA(0x38)],r9d
    A32 0x3c, [rsi+ATA_KVSTRIDE]
    ret
r8_att256:
    mov eax,[rsi+ATA_HDIM]
    cvtsi2ss xmm1,rax
    sqrtss xmm1,xmm1
    mov eax,__float32__(1.0)
    movd xmm0,eax
    divss xmm0,xmm1
    call r8_att
    A64 0x00, [rsi+OPA_OUT_VA]
    A64 0x20, [rsi+OPA_IN2_VA]          ; the gate's
    A32 0x30, [rdi+QA(0x34)]
    add r9d,r9d
    mov [rdi+QA(0x3c)],r9d
    imul r9d,[rsi+ATA_NKV]
    mov [rdi+QA(0x38)],r9d
    ret
r8_p_att256:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],32
    ja p_hd256
    ret

r8_p_delta:                             ; more than 32 tokens; p_delta_pf: value and key heads a power of two
    xor eax,eax
    cmp qword [rel r8_wy],0
    je .r
    cmp dword [rdi+OPA_ROWS],32
    jbe .r
    cmp dword [rdi+DTA_NV],R8_HEADS
    ja .r
    cmp dword [rdi+OPA_A3+12],NO_ACT    ; (Qwen4's: r8_p_delta4)
    je p_delta_pf
.r: ret
r8_p_delta4:                            ; [beta | alpha] rows, and A6 to have the gates in
    xor eax,eax
    cmp qword [rel r8_wy],0
    je .r
    cmp dword [rdi+OPA_ROWS],32
    jbe .r
    cmp dword [rdi+DTA_NV],R8_HEADS
    ja .r
    call p_delta_q4
    test eax,eax
    jz .r
    mov ecx,[rdi+DTA_NV]                ; (k_fx_q4_lgates: a power of two)
    lea edx,[rcx-1]
    test ecx,edx
    jz .r
    xor eax,eax
.r: ret
; the gates, a record for each head and 32 tokens, then the states through the records
r8_delta:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    mov r13,rcx
    mov qword [rel ab_src],0
    mov r12d,[rbx+DTA_NV]
    mov r14d,[rbx+OPA_ROWS]
    add r14d,31
    shr r14d,5                          ; records a head
    A64 0x00, [rbx+OPA_A3_VA+8]
    A64 0x08, [rbx+OPA_A3_VA+16]
    A64 0x10, [rbx+OPA_W]
    A64 0x18, [rbx+OPA_W2]
    mov eax,[rbx+OPA_ROWS]
    imul eax,r12d
    mov [rdi+QA(0x20)],eax
    lea ecx,[r12-1]
    mov [rdi+QA(0x24)],ecx
    mov r15,[rel r8_wy]
    cmp dword [rbx+OPA_A3+12],NO_ACT
    jne .q4
    mov [rdi+QA(0x28)],r15
    mov qword [rdi+QA(0x30)],0
    jmp .g
.q4:                                    ; k_fx_q4_lgates: the logarithms, sigmoid(beta) into A6, the rows
    mov [rdi+QA(0x00)],r15
    A64 0x08, [rbx+OPA_A3_VA+24]
    A64 0x28, [rbx+OPA_A3_VA+16]
.g:
    add eax,127
    shr eax,7
    mov [r13+12*4],eax
    mov dword [r13+13*4],1
    mov dword [r13+14*4],1
    QNEW q35_k_delta_chunk_prep, 96, 0xab00, 128, 26, 4096
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    A64 0x00, [rbx+OPA_IN_VA]
    A64 0x08, [rbx+OPA_IN2_VA]
    A64 0x10, [rbx+OPA_A3_VA]
    mov [rdi+QA(0x18)],r15
    mov rax,[rbx+OPA_A3_VA+16]          ; sigmoid(beta)
    cmp dword [rbx+OPA_A3+12],NO_ACT
    je .b
    mov rax,[rbx+OPA_A3_VA+24]
.b: mov [rdi+QA(0x20)],rax
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]  ; the records are behind the logarithms, one a token and head
    imul rax,r12
    lea r15,[r15+rax*4]
    mov [rdi+QA(0x28)],r15
    A32 0x30, [rbx+DTA_NQK]
    mov [rdi+QA(0x34)],r12d
    mov eax,r12d
    shl eax,7
    mov [rdi+QA(0x38)],eax
    mov [rdi+QA(0x3c)],r14d
    A32 0x40, [rbx+OPA_ROWS]
    mov [rcx+12*4],r12d
    mov [rcx+13*4],r14d
    mov dword [rcx+14*4],1
    QNEW q35_k_delta_chunk_state, 120, 0x8000, 128, 26, 4096
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov [rdi+QA(0x00)],r15
    A64 0x08, [rbx+DTA_STATE]
    A64 0x10, [rbx+OPA_OUT_VA]
    mov eax,r12d
    shl eax,7
    mov [rdi+QA(0x18)],eax
    mov [rdi+QA(0x1c)],r14d
    A32 0x20, [rbx+OPA_ROWS]
    mov [rcx+12*4],r12d
    mov dword [rcx+13*4],8
    mov dword [rcx+14*4],1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
