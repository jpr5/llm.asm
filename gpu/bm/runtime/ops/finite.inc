; ============================================================================
; runtime/ops/finite.inc -- weights that are not finite
; (included by prog.asm, for every backend).
;
; An infinity or a NaN in a model file (a damaged one): the engine doesn't start, and says which tensor
; (docs/EXACT.md, "Results that are not finite"). Behind a sigmoid gate, in a choice of experts or in fast mode's
; 8-bit activation rows such a value gets lost, and an ordinary answer would come. So the file's values are looked at
; once, as the rows are uploaded, while they are in the CPU's cache. No finite weight gives an infinity on the way:
; rows are normalized before every product.
;
; ops_any_weights = 1 (tieops TIE_ANY_WEIGHTS=1, a test's alone): it starts, and what comes after is looked at:
;   a row of the token embedding   its token id is kept (FIN_IDS at most), and
;                                  a request that reads that token gets no
;                                  answer from there on; the others do
;   any other weight, or an embedding that is the LM head too
;                                  every request would read it: none gets an
;                                  answer
; A run then costs one compare. "No answer" is what the argmax's own finding
; looks like: token -1, and a NaN in the logits for whoever reads them.
;
; That is not all.  A kernel that reads what it shouldn't, or a product that
; overflows, makes such a value of finite weights, and the rows that are 8-bit
; hide it: a row that isn't finite becomes a row of zeros.  In a prompt's last
; row all logits are 0 then, in another one they look like any others.  But the
; row itself stays what it is, since each layer adds to it.  So in both modes all
; rows of a prompt's chunk are looked at where they go into the last layer that
; keeps something of them for later tokens (fin_layer: OP_FINITE; docs/EXACT.md:
; the CPU engines look there, too), and one that isn't finite ends the request as a
; damaged weight does (fin_ran); nothing of it is kept for the next prompt.  A
; token's own row goes to the head, whose logits the host looks at.
;
; A second GGUF, Qwen4's table, is read by the host, token by token: a row with such a number (kernels/sm86/qwen4_args.inc
; q4_f16) ends the sequence that reads it in the same way.  Not looked at: the metadata's numbers.
; ============================================================================
%define FIN_IDS         256

section .rodata
; type, bytes per block, where its FP16 scales are, how many (1 or 2)
fin_blocks:     dd WT_Q4_K, 144, 0, 2,  WT_Q5_K, 176, 0, 2,  WT_Q6_K, 210, 208, 1
                dd WT_Q4_0, 18, 0, 1,  WT_Q5_0, 22, 0, 1,  WT_Q5_1, 24, 0, 2
                dd WT_Q8_0, 34, 0, 1,  WT_IQ4_NL, 18, 0, 1,  WT_IQ4_XS, 136, 0, 1
                dd WT_Q3_K, 110, 108, 1,  WT_IQ3_S, 110, 0, 1,  -1, 0, 0, 0
align 16
fin_x32:        times 4 dd 0x7f800000   ; exponent bits
fin_x16:        times 8 dw 0x7c00
fin_xb16:       times 8 dw 0x7f80
k_fin_emb:      db "token_embd.weight"
K_FIN_EMB_LEN   equ $ - k_fin_emb
k_fin_out:      db "output.weight"
K_FIN_OUT_LEN   equ $ - k_fin_out
s_fin:          db "ops: the model file is damaged: a value that is not finite in "
S_FIN_LEN       equ $ - s_fin
s_fin_row:      db "ops: a prompt's row was not finite at the last layer: its request gets no answer", 10, 0

section .bss
alignb 8
fin_buf:        resb S_FIN_LEN + 128    ; the line that names the first one
fin_ids:        resd FIN_IDS
fin_n:          resd 1                  ; ids in fin_ids
fin_all:        resd 1                  ; 1: every request
fin_act:        resd 1                  ; the activation whose rows go to the head, or NO_ACT
fin_k:          resd 1                  ; its values a row
fin_for:        resq 1                  ; the forward program's loop over the layers
fin_each:       resd 1                  ; 1: each layer's input is looked at
fin_from:       resd 1                  ; the rows of the graph being recorded that are looked at: the first,
fin_rows:       resd 1                  ; and how many (0: none)
fin_on:         resd 1                  ; 1: this card looks (fin_card)
fin_looks:      resd 1                  ; the looks in it (ST_LOOKS)
fin_said:       resd 1                  ; 1: s_fin_row is out
global ops_any_weights
ops_any_weights: resd 1                 ; 1: such a file starts (above)

section .text
; fin_init(): before the upload
fin_init:
    xor eax,eax
    mov [rel fin_n],eax
    mov [rel fin_all],eax
    mov [rel fin_hit],eax
    ret

; fin_row(rsi = a row of the file, edi = type, rdx = cols) -> eax 1: every
; value is finite (or the type is none of the above), 0; keeps rsi
fin_row:
    cmp edi,WT_F32
    je .f32
    cmp edi,WT_F16
    je .f16
    cmp edi,WT_BF16
    je .bf16
    cmp edi,WT_MXFP4
    je .mx
    lea r8,[rel fin_blocks]
.t: mov eax,[r8]
    cmp eax,-1
    je .yes
    cmp eax,edi
    je .blocks
    add r8,16
    jmp .t
.blocks:
    mov rcx,rdx                         ; blocks: of 256 values, or of 32
    shr rcx,8
    cmp edi,WT_Q8_0
    jbe .b32                            ; (Q4_0, Q5_0, Q5_1, Q8_0)
    cmp edi,WT_IQ4_NL
    jne .nb
.b32:
    mov rcx,rdx
    shr rcx,5
.nb:
    test rcx,rcx
    jz .yes
    mov r9d,[r8+4]
    mov r10d,[r8+8]
    add r10,rsi
    xor edx,edx
    cmp dword [r8+12],2
    je .two
    ; an exponent of all ones carries out of its field when one is added to it
.one:
    movzx eax,word [r10]
    add r10,r9
    and eax,0x7c00
    add eax,0x0400
    or edx,eax
    dec rcx
    jnz .one
    jmp .carry
.two:
    mov eax,[r10]
    add r10,r9
    and eax,0x7c007c00
    add eax,0x04000400
    or edx,eax
    dec rcx
    jnz .two
.carry:
    xor eax,eax
    test edx,0x80008000
    setz al
    ret
.mx:                                    ; MXFP4: a scale byte, then 32 weights; 0xff is the format's NaN
    mov rcx,rdx
    mov r10,rsi
    shr rcx,5
    jz .yes
.mxl:
    cmp byte [r10],0xff
    je .no
    add r10,17
    dec rcx
    jnz .mxl
    jmp .yes
.f16:
    movdqa xmm2,[rel fin_x16]
    jmp .w
.bf16:
    movdqa xmm2,[rel fin_xb16]
.w: mov rcx,rdx                         ; 16-bit values: eight at a time, then one
    mov r10,rsi
    pxor xmm3,xmm3
    shr rcx,3
    jz .w1
.w8:
    movdqu xmm0,[r10]
    pand xmm0,xmm2
    pcmpeqw xmm0,xmm2
    por xmm3,xmm0
    add r10,16
    dec rcx
    jnz .w8
.w1:
    and edx,7
    jz .v
    movd r8d,xmm2
    and r8d,0xffff
.w1l:
    movzx eax,word [r10]
    and eax,r8d
    cmp eax,r8d
    je .no
    add r10,2
    dec edx
    jnz .w1l
    jmp .v
.f32:
    movdqa xmm2,[rel fin_x32]
    mov rcx,rdx
    mov r10,rsi
    pxor xmm3,xmm3
    shr rcx,2
    jz .d1
.d4:
    movdqu xmm0,[r10]
    pand xmm0,xmm2
    pcmpeqd xmm0,xmm2
    por xmm3,xmm0
    add r10,16
    dec rcx
    jnz .d4
.d1:
    and edx,3
    jz .v
.d1l:
    mov eax,[r10]
    and eax,0x7f800000
    cmp eax,0x7f800000
    je .no
    add r10,4
    dec edx
    jnz .d1l
.v: pmovmskb eax,xmm3
    test eax,eax
    jnz .no
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; fin_up(rbx = tensor record, rsi = the file's row, rax = its index): notes a
; row that is not finite; keeps every register but rax, rcx, rdx, r8 .. r11
; and xmm0 .. xmm3
fin_up:
    push rdi
    push rsi
    push rax
    movzx edi,byte [rbx+TR_SRCT]        ; the row's type in the file
    cmp dword [rbx+TR_SRCT],0
    jne .ty
    mov edi,[rbx+TR_FTYPE]
    and edi,~WT_EXPERTS
    jnz .ty
    mov edi,[rbx+TR_TYPE]
.ty:
    mov rdx,[rbx+TR_NE0]
    cmp dword [rbx+TR_SRCT],0
    je .known
    call fin_knows
    jc .known
    lea rcx,[rel rc_scratch]            ; (as long as a row of f32)
    call gg_row_f32
    lea rsi,[rel rc_scratch]
    mov rdx,[rbx+TR_NE0]
    xor edi,edi                         ; WT_F32
.known:
    call fin_row
    test eax,eax
    pop rax
    jnz .ok
    call fin_mark
.ok:
    pop rsi
    pop rdi
    ret

; fin_knows(edi = type) -> CF 1: fin_row looks at rows of it. Keeps rdi, rsi, rdx
fin_knows:
    cmp edi,WT_F16
    jbe .y
    cmp edi,WT_BF16
    je .y
    cmp edi,WT_MXFP4
    je .y
    lea r8,[rel fin_blocks]
.t: mov eax,[r8]
    cmp eax,-1
    je .r                               ; (CF 0)
    add r8,16
    cmp eax,edi
    jne .t
.y: stc
    ret
.r: clc
    ret

; fin_mark(rbx = tensor record, rax = row)
fin_mark:
    push r12
    mov r12,rax
    mov eax,[rel fin_n]
    or eax,[rel fin_all]
    jnz .said
    lea rsi,[rel s_fin]                 ; the first one is named
    lea rdi,[rel fin_buf]
    mov ecx,S_FIN_LEN
    rep movsb
    mov rsi,[rbx+TR_NAME]
    mov ecx,[rbx+TR_NLEN]
    cmp ecx,120
    jbe .cp
    mov ecx,120
.cp:
    rep movsb
    mov word [rdi],10
    lea rdi,[rel fin_buf]
    call say
.said:
    cmp dword [rbx+TR_NLEN],K_FIN_EMB_LEN
    jne .all
    mov rsi,[rbx+TR_NAME]
    lea rdi,[rel k_fin_emb]
    mov ecx,K_FIN_EMB_LEN
    repe cmpsb
    jne .all
    lea rdi,[rel k_fin_out]             ; the embedding is the LM head too?
    mov esi,K_FIN_OUT_LEN
    call t_find
    test rax,rax
    jz .all
    mov ecx,[rel fin_n]
    cmp ecx,FIN_IDS
    jae .all
    lea rdx,[rel fin_ids]
    mov [rdx+rcx*4],r12d
    inc dword [rel fin_n]
    pop r12
    ret
.all:
    mov dword [rel fin_all],1
    pop r12
    ret

; fin_range(rdi = first file byte, rsi = bytes): a program that takes the
; file's own layout uploads the data region in pieces, and no row is
; converted: the rows of its tensors that begin in this piece
fin_range:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    lea r13,[rdi+rsi]                   ; the piece's end
    xor ebp,ebp
.t: cmp rbp,[rel g_nt]
    jae .d
    imul rbx,rbp,TR_SIZE
    lea rax,[rel t_rec]
    add rbx,rax
    inc rbp
    cmp dword [rbx+TR_USED],0
    je .t
    cmp dword [rbx+TR_LAY],LAY_GGUF
    jne .t
    mov r8,[rbx+TR_OFF]
    add r8,[rel g_data]                 ; the tensor's first byte
    cmp r8,r13
    jae .t
    mov ecx,[rbx+TR_SRCSTR]
    test ecx,ecx
    jz .t
    xor r14d,r14d                       ; the first row from r12 on
    mov rax,r12
    sub rax,r8
    jbe .row
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
    mov r14,rax
.row:
    cmp r14,[rbx+TR_NE1]
    jae .t
    mov ecx,[rbx+TR_SRCSTR]
    mov rsi,r14
    imul rsi,rcx
    add rsi,[rbx+TR_OFF]
    add rsi,[rel g_data]
    cmp rsi,r13
    jae .t
    mov rax,r14
    call fin_up
    inc r14
    jmp .row
.d: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; fin_find(): after the buffers are there: fin_act, the activation that the head reads, a family's residual stream: the input of the
; first operation in the program's head; fin_for, the forward's layers: fin_loops; fin_each.  A program without one of the first two doesn't
; start (ops_entry): its prompts would go unseen without a word
fin_find:
    push rbx
    call fin_card
    mov [rel fin_on],eax
    mov dword [rel fin_act],NO_ACT
    mov dword [rel fin_said],0
    mov dword [rel fin_each],0
    mov qword [rel fin_for],0
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_GFLEN]
    mov edx,[rax+PH_GF]
    add rdx,rax
    add rcx,rdx                         ; the forward's end
    call fin_loops
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_GHLEN]
    mov edx,[rax+PH_GH]
    add rdx,rax
    add rcx,rdx                         ; the head's end
.l: lea r8,[rdx+4]
    cmp r8,rcx
    ja .r
    cmp byte [rdx],1
    je .op
    add rdx,12                          ; into a block
    cmp byte [rdx-12],2
    je .l
    add rdx,4
    cmp byte [rdx-16],3
    je .l
    jmp .r
.op:
    cmp byte [rdx+1],OP_RES_MIX         ; Inkling 2: a block's sum goes into a slot and the next one begins: seen before each layer
    jne .in
    mov dword [rel fin_each],1
.in:
    movzx r8d,word [rdx+2]
    lea r9,[rdx+4]
    lea rdx,[r9+r8*8]                   ; the next one
    cmp dword [rel fin_act],NO_ACT
    jne .l
.f: test r8d,r8d
    jz .r
    cmp word [r9],OPA_IN
    jne .n
    cmp byte [r9+2],K_ACT
    je .is
.n: add r9,8
    dec r8d
    jmp .f
.is:
    mov ebx,[r9+4]
    mov r10,[rel g_prog]
    cmp ebx,[r10+PH_NACT]
    jae .r
    mov eax,[r10+PH_AC]
    add rax,r10
    imul r9d,ebx,12
    cmp dword [rax+r9+4],1              ; one with rows
    jne .r
    push rcx
    push rdx
    mov edi,[rax+r9]
    call eval
    pop rdx
    pop rcx
    test eax,3
    jnz .r
    mov [rel fin_k],eax
    mov [rel fin_act],ebx
    jmp .l
.r: pop rbx
    ret

; fin_card() -> eax 1: a prompt's rows are looked at on this card (look_cards.inc), or a test asks.  Keeps the others
%include "look_cards.inc"
fin_card:
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jnz .yes
    push rdx
    push rcx
    mov ecx,[rel g_card]
    cmp dword [rel pack_name],'gfx1'
    jne .t
    movzx ecx,byte [rel pack_name+4]    ; AMD's have no name in cards.inc: their generation
    sub ecx,'0'-10
.t: lea rdx,[rel look_cards]
.l: mov eax,[rdx]
    test eax,eax
    jz .r
    cmp eax,[rel pack_name]
    jne .n
    mov eax,[rdx+4]
    test eax,eax
    jz .is
    cmp eax,ecx
    je .is
.n: add rdx,12
    jmp .l
.is:
    mov eax,[rdx+8]
.r: pop rcx
    pop rdx
    ret
.yes:
    mov eax,1
    ret

; fin_loops(rdx = code, rcx = its end): fin_for = the last loop there that is in no other one.  Of an "if", the half that run_code
; takes, too: Qwen4's layers are in one, and the block that drafts, which its file may hold, is the other half (DRAFT, 0 but while that is recorded)
fin_loops:
    cmp rdx,rcx
    jae .r
    movzx r8d,byte [rdx]
    cmp r8d,1
    je .op
    cmp r8d,2
    je .for
    cmp r8d,3
    jne .r
    push rcx
    push rdx
    mov edi,[rdx+4]
    call eval
    pop rdx
    mov r8d,[rdx+8]                     ; then bytes
    mov r9d,[rdx+12]                    ; else bytes
    add rdx,16
    lea rcx,[rdx+r8]
    lea r9,[rcx+r9]                     ; behind both
    push r9
    test rax,rax
    jnz .half
    mov rdx,rcx
    mov rcx,r9
.half:
    call fin_loops
    pop rdx
    pop rcx
    jmp fin_loops
.for:
    mov [rel fin_for],rdx
    mov r8d,[rdx+8]
    lea rdx,[rdx+r8+12]
    jmp fin_loops
.op:
    movzx r8d,word [rdx+2]
    lea rdx,[rdx+r8*8+4]
    jmp fin_loops
.r: ret

; fin_look(edi = the first row, esi = how many): the graph that is recorded now has them looked at
fin_look:
    mov [rel fin_from],edi
    mov [rel fin_rows],esi
    mov dword [rel fin_looks],0
    ret

; fin_layer(edi = a layer of the forward, esi = how many) -> rax 0 | -1: before it is recorded: where fin_rows says that there are rows to
; look at, the last one's input, or each one's (fin_each).  Nothing where the pack has no kernel for it
fin_layer:
    cmp dword [rel fin_on],0
    je .no
    cmp dword [rel fin_rows],0
    je .no
    cmp dword [rel fin_act],NO_ACT
    je .no
    inc edi
    cmp edi,esi
    je .go
    cmp dword [rel fin_each],0
    je .no
.go:
    sub rsp,8
%ifdef OPS_SLOTS
    cmp dword [rel sl_on],0
    je .alone
    call sl_flush                       ; what is held of the layer before
    test rax,rax
    jnz .r
.alone:
%endif
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rdi+OPA_OP],OP_FINITE
    mov eax,[rel fin_rows]
    mov [rdi+OPA_ROWS],eax
    mov eax,[rel fin_from]
    mov [rdi+FNA_ROW],eax
    mov eax,[rel fin_looks]
    mov [rdi+FNA_LOOK],eax
    mov eax,[rel fin_act]
    mov [rdi+OPA_IN],eax
    mov eax,[rel fin_k]
    mov [rdi+OPA_K],eax
    mov [rdi+OPA_M],eax
    mov esi,[rel ops_mode]
    call ops_row_in
    test rax,rax
    jz .r
    mov eax,[rel fin_looks]
    cmp eax,ST_LOOKS_N
    jae .many
    inc dword [rel fin_looks]
    mov rdi,[rel ops_ctx+OC_STATE]      ; nobody has looked yet (pass.inc)
    lea rdi,[rdi+rax*4+ST_LOOKS]
    mov dword [rdi],PASS_NOBODY
    mov esi,4
    call fam_send
    sfence
    lea rdi,[rel g_opa]
    call ops_record
.r: add rsp,8
    ret
.many:
    mov rax,-1
    jmp .r
.no:
    xor eax,eax
    ret

; fin_ran() -> eax 1: a row that fin_layer looked at wasn't finite: the request at hand gets no answer, and what is kept
; of it no other one (pfx_start goes by fin_hit); -1: a look that is in the graph didn't run (pass.inc).  Keeps nothing else.  After the run
fin_ran:
%ifdef OPS_FAIL
    call fin_planted
%endif
    mov rcx,[rel ops_ctx+OC_STATE]
    mov edx,[rel fin_looks]
.l: sub edx,1
    jc .looked
    cmp dword [rcx+rdx*4+ST_LOOKS],PASS_NOBODY
    jne .l
    mov eax,-1
    ret
.looked:
    xor eax,eax
    cmp dword [rcx+ST_FIN],eax
    je .r
    mov dword [rel fin_hit],1
    cmp dword [rel fin_said],eax
    jne .y
    mov dword [rel fin_said],1
    sub rsp,8
    lea rdi,[rel s_fin_row]
    call say
    add rsp,8
.y: mov eax,1
.r: ret

%ifdef OPS_FAIL
; fin_planted(): as fail_here: file descriptor 9's second u32: 0 none, else behind how many chunks from now on the kernel's answer is that
; the first row isn't finite
fin_planted:
    sub rsp,24
    mov edi,9
    mov rsi,rsp
    mov edx,4
    mov r10d,4
    mov eax,17                          ; pread64
    syscall
    cmp eax,4
    jne .r
    mov eax,[rsp]
    test eax,eax
    jz .r
    dec dword [rsp]
    jnz .w
    mov rcx,[rel ops_ctx+OC_STATE]
    mov dword [rcx+ST_FIN],1
.w: mov edi,9
    mov rsi,rsp
    mov edx,4
    mov r10d,4
    mov eax,18                          ; pwrite64
    syscall
.r: add rsp,24
    ret
%endif

; fin_tokens(rsi = token ids, rcx = how many): the tokens a run reads
fin_tokens:
    cmp dword [rel fin_n],0
    je .r
    lea rdx,[rel fin_ids]
.i: test rcx,rcx
    jz .r
    mov eax,[rsi+rcx*4-4]
    mov r8d,[rel fin_n]
.l: cmp eax,[rdx+r8*4-4]
    je .hit
    dec r8d
    jnz .l
    dec rcx
    jmp .i
.hit:
    mov dword [rel fin_hit],1
.r: ret

; fin_out(): after a run, before anyone reads its token or its logits
fin_out:
    cmp dword [rel ops_lost],0
    jne .r
    cmp dword [rel fin_hit],0
    je .r
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov dword [rcx+rax],-1
    cmp qword [rel logits_va],0
    je .r
    mov byte [rel g_stage_zero],0
    mov rdi,[rel g_stage]
    mov eax,0x7fc00000
    mov ecx,64
    rep stosd
    sfence
    mov rdi,[rel logits_va]
    mov rsi,[rel g_stage]
    mov edx,256
    jmp fam_dma
.r: ret
