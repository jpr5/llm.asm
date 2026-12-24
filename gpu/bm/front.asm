; ============================================================================
; gpu/bm/front.asm -- the GPU engine's front end: token ids and chat templates
; of every family, from the CPU engine's own sources (shared/gguf.asm with
; GG_TOK_ONLY, tokenizer.asm, pretok.asm, arch.asm), so a prompt has the ids
; the CPU engine gives it. Assembled twice, as the CPU engine is: the default
; build (fe_base: Qwen3, Llama, Mistral, SmolLM2, Qwen2.5, Granite, Phi,
; Gemma 4) and the Qwen3.5 build (-DQWEN35=1, fe_q35: Qwen3.5, the mixtures of
; experts, Qwen4). scripts/gpu/bm.sh links each with its objects into one, with
; only its table global.
;
; What is here: the state the CPU engine keeps in model_init and main.asm (the
; tokenizer's part of g_ctx), READY's template block as main.asm sends it, and
; the conversation of the no-OS image's API as token ids (fe_chat), which
; server/archtmpl.go and template.go render for the container: the same
; pieces, each encoded by itself. The symbols of the forward pass that the
; shared objects name are placeholders nothing here runs.
; ============================================================================
bits 64
default rel
%include "constants.inc"
%include "front.inc"

; platform/bm.inc's message record and roles (its other names are constants.inc's too)
%define MSG_ROLE        0
%define MSG_TEXT        8
%define MSG_LEN         16
%define MSG_SIZE        24
%define ROLE_SYSTEM     0
%define ROLE_USER       1
%define BUF_BYTES       (1200 << 10)    ; one piece of text: a request's body at most

extern gguf_load, tok_encode_bpe, tok_build_chat_prompt
extern plat_alloc
%if ARCH_GG
extern arch_reset, g_tok_tpl, g_tpl_seq, g_tpl_force
%endif

%ifdef QWEN35
%define FE_NAME fe_q35
%else
%define FE_NAME fe_base
%endif
global FE_NAME
global g_ctx, sys_write_all, str_len

section .text
; ---------------------------------------------------------------------------
; fe_init(rdi = GGUF, rsi = bytes) -> rax 0, or a line that says why not, and
; rdx 1 when memory ran out on the way (0: the file itself is the reason)
; ---------------------------------------------------------------------------
fe_init:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
%if ARCH_GG
    call arch_reset
%endif
    mov [rel gguf],r12
    lea rdi,[rel gguf_ops]
    mov rsi,r13
    call gguf_load
    test rax,rax
    jnz .image
    mov rax,rdx
    test rax,rax
    jnz .r
    lea rax,[rel s_not_v3]
    jmp .r
.image:
    mov rbx,rax
    lea rax,[rel s_not_ours]            ; the header alone: another build's file, or
    cmp qword [rbx+HDR_OFF_TOKENIZER],0 ; dimensions the engine refuses
    je .r
    ; as model_init (transformer.asm) sets them
    lea r8,[rel g_ctx]
    lea r9,[rel info]
    mov eax,[rbx+HDR_VOCAB_SIZE]
    mov [r8+CTX_VOCAB_SIZE],rax
    mov [r9+FI_VOCAB],eax
    mov [r9+FI_LIMIT],eax
    mov eax,[rbx+HDR_HT_MASK]
    mov [r8+CTX_HT_MASK],rax
    mov eax,[rbx+HDR_EOS_1]
    mov [r8+CTX_EOS_1],rax
    mov [r9+FI_EOS1],eax
    mov eax,[rbx+HDR_EOS_2]
    mov [r8+CTX_EOS_2],rax
    mov [r9+FI_EOS2],eax
    mov dword [r9+FI_KIND],0
    mov rax,[rbx+HDR_OFF_TOKENIZER]
    add rax,rbx
    mov rcx,[rax+TOKH_OFF_B2T]
    add rcx,rax
    mov [r8+CTX_B2T_PTR],rcx
    mov rcx,[rax+TOKH_OFF_OFFSETS]
    add rcx,rax
    mov [r8+CTX_TOK_OFFS_PTR],rcx
    mov rcx,[rax+TOKH_OFF_BYTES]
    add rcx,rax
    mov [r8+CTX_TOK_BYTES_PTR],rcx
    mov rcx,[rax+TOKH_OFF_HT]
    add rcx,rax
    mov [r8+CTX_HT_PTR],rcx
%ifdef QWEN35
    mov eax,[rbx+HDR_ARGMAX_LIMIT]
    test eax,eax
    cmovz eax,[rbx+HDR_VOCAB_SIZE]
    mov [r8+CTX_SAMPLE_N],rax
    mov [r9+FI_LIMIT],eax
    mov eax,1                           ; a Qwen3.5 header always has its template ids
    xor ecx,ecx
    test dword [rbx+HDR_FLAGS2],HDR_FLAG2_THINK_Q3
    cmovnz eax,ecx
    mov ecx,2
    test dword [rbx+HDR_FLAGS2],HDR_FLAG2_NO_THINK
    cmovnz eax,ecx
    test dword [rbx+HDR_FLAGS2],HDR_FLAG2_KEEP_THINK
    jz .tnl
    mov eax,[rbx+HDR_FLAGS2]            ; 3, or 4 with HDR_FLAG2_EFFORT
    shr eax,6
    and eax,1
    add eax,3
.tnl:
    mov [r8+CTX_TPL_THINK_NL],rax
    xor ecx,ecx                         ; <|im_start|> .. "\n\n": the header's u32s from
.ids:                                   ; HDR_TOK_IM_START, g_ctx's u64s from CTX_TOK_IM_START
    mov eax,[rbx+HDR_TOK_IM_START+rcx*4]
    mov [r8+CTX_TOK_IM_START+rcx*8],rax
    inc ecx
    cmp ecx,8
    jb .ids
    cmp qword [rel g_q4_on],0
    je .kind
    mov dword [r9+FI_KIND],18
.kind:
    mov eax,3                           ; on, off
    mov rcx,[r8+CTX_TPL_THINK_NL]
    cmp rcx,2                           ; a template without a think block: off
    jne .levels
    mov eax,2
.levels:
    cmp rcx,4                           ; Qwen3.8 has levels of effort
    jne .can
    mov eax,3 | 8
.can:
    mov [r9+FI_THINK],eax
%else
    mov rax,[rel g_tok_tpl]
    mov [r9+FI_KIND],eax
    lea rcx,[rel think_kinds]
    movzx eax,byte [rcx+rax]
    mov [r9+FI_THINK],eax
%endif
    lea rdi,[rel ready]
    call fe_ready                       ; the template's ids, for fe_chat
    mov edi,BUF_BYTES
    call plat_alloc
    mov [rel buf],rax
    test rax,rax
    lea rax,[rel s_mem]
    jz .mem
    xor eax,eax
    jmp .r
.mem:
    mov byte [rel no_mem],1
.r: movzx edx,byte [rel no_mem]
    pop r13
    pop r12
    pop rbx
    ret

; gguf_load's reader (LD_OPS_*): the file is in memory. Nothing is given back
; (plat_alloc has no way to)
gguf_alloc:
    sub rsp,8
    call plat_alloc
    add rsp,8
    test rax,rax
    jnz .r
    mov byte [rel no_mem],1
.r: ret
gguf_read:
    add rdi,[rel gguf]
    mov rcx,rsi
    mov rsi,rdi
    mov rdi,rdx
    rep movsb
    xor eax,eax
gguf_free:
    ret

; fe_encode: tok_encode_bpe's arguments and result (TOK_TOO_LONG is -1)
fe_encode:
    xor eax,eax
    test rsi,rsi
    jz .r
    jmp tok_encode_bpe
.r: ret

; fe_piece(edi = id) -> rax = bytes, rdx = length
fe_piece:
    lea rcx,[rel g_ctx]
    mov eax,edi
    xor edx,edx
    cmp rax,[rcx+CTX_VOCAB_SIZE]
    jae .r
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov edx,[r8+rax*4+4]
    mov eax,[r8+rax*4]
    sub edx,eax
    add rax,[rcx+CTX_TOK_BYTES_PTR]
.r: ret

; fe_user: a CHAT segment, as main.asm's worker takes it (.seg_chat)
fe_user:
    sub rsp,8
%if ARCH_GG
    mov [rel g_tpl_force],rcx
%endif
    xor ecx,ecx                         ; not raw
    call tok_build_chat_prompt
%if ARCH_GG
    mov qword [rel g_tpl_force],-1
%endif
    add rsp,8
    ret

; ---------------------------------------------------------------------------
; fe_ready(rdi = out) -> rax bytes: what READY says of the chat template after
; its first nine numbers, as main.asm's worker_main writes it: nothing (Qwen3),
; the kind and its special tokens (28 bytes), or a Qwen3.5 model's (40)
; ---------------------------------------------------------------------------
fe_ready:
    push rbx
    mov rbx,rdi
%ifdef QWEN35
    lea r8,[rel g_ctx]
    xor ecx,ecx
    cmp qword [rel g_q4_on],0
    je .v3
    mov dword [rbx],18
.q4:
    mov rax,[r8+CTX_TOK_IM_START+rcx*8]
    mov [rbx+4+rcx*4],eax
    inc ecx
    cmp ecx,4
    jb .q4
    mov qword [rbx+20],0
    mov eax,28
    jmp .r
.v3:
    mov rax,[r8+CTX_TOK_IM_START+rcx*8]
    mov [rbx+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .v3
    mov rax,[r8+CTX_SAMPLE_N]
    mov [rbx+32],eax
    mov rax,[r8+CTX_TPL_THINK_NL]
    mov [rbx+36],eax
    mov eax,40
%else
    mov rax,[rel g_tok_tpl]
    test rax,rax
    jz .r
    mov [rbx],eax
    xor eax,eax
    mov [rbx+4],rax
    mov [rbx+12],rax
    mov [rbx+20],rax
    lea r8,[rel g_tpl_seq]
    xor r9d,r9d                         ; ids written
    mov r10d,TPL_SEQS * TPL_ITEMS
.item:
    cmp qword [r8],1
    jne .next
    mov r11,[r8+8]
    xor ecx,ecx
.seen:
    cmp ecx,r9d
    jae .new
    cmp [rbx+4+rcx*4],r11d
    je .next
    inc ecx
    jmp .seen
.new:
    cmp r9d,6
    jae .next
    mov [rbx+4+r9*4],r11d
    inc r9d
.next:
    add r8,16
    dec r10d
    jnz .item
    mov eax,28
%endif
.r: pop rbx
    ret

; ---------------------------------------------------------------------------
; The conversation as ids. Pieces of text collect in buf; b_end encodes them
; as one TEXT segment. A piece or an id that does not fit sets o_long, and
; everything after it does nothing.
; ---------------------------------------------------------------------------
%macro ID 1                             ; the template's special token %1
    mov edi,[rel ready+4+4*%1]
    call o_id
%endmacro
%macro QID 1                            ; a Qwen3 / Qwen3.5 template token (qids)
    mov edi,[rel qids+4*%1]
    call o_id
%endmacro
%macro LIT 1                            ; literal text into the piece
%ifidn %1,rolename
    call b_role
%else
    lea rsi,[rel %1]
    movzx edx,byte [rsi]
    inc rsi
    call b_add
%endif
%endmacro
%macro TXT 1                            ; literal text, a piece of its own
    LIT %1
    call b_end
%endmacro
%macro CONTENT 0                        ; rsi, rdx = the message's text
    mov rsi,[rbx+MSG_TEXT]
    mov rdx,[rbx+MSG_LEN]
%endmacro
%macro ADDC 0                           ; its text into the piece, as it is
    CONTENT
    call b_add
%endmacro
%macro NEXT 1                           ; the next message, or on
    add rbx,MSG_SIZE
    dec r12
    jnz %1
%endmacro

; o_id(edi = id)
o_id:
    cmp byte [rel o_long],0
    jne .r
    mov rcx,[rel o_n]
    cmp rcx,[rel o_room]
    jae .long
    mov rax,[rel o_ids]
    mov [rax+rcx*4],edi
    inc qword [rel o_n]
.r: ret
.long:
    mov byte [rel o_long],1
    ret
; b_add(rsi = bytes, rdx = length)
b_add:
    mov rax,[rel b_len]
    lea rcx,[rax+rdx]
    cmp rcx,BUF_BYTES
    ja .long
    mov [rel b_len],rcx
    mov rdi,[rel buf]
    add rdi,rax
    mov rcx,rdx
    rep movsb
    ret
.long:
    mov byte [rel o_long],1
    ret
; b_end(): the piece to ids
b_end:
    sub rsp,8
    mov rsi,[rel b_len]
    mov qword [rel b_len],0
    test rsi,rsi
    jz .r
    cmp byte [rel o_long],0
    jne .r
    mov rdi,[rel buf]
    mov rcx,[rel o_n]
    mov rdx,[rel o_ids]
    lea rdx,[rdx+rcx*4]
    neg rcx
    add rcx,[rel o_room]
    call tok_encode_bpe
    test rax,rax
    js .long
    add [rel o_n],rax
.r: add rsp,8
    ret
.long:
    mov byte [rel o_long],1
    jmp .r
; b_role(): the message's role name into the piece
b_role:
    lea rsi,[rel t_user]
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    je .go
    lea rsi,[rel t_system]
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    je .go
    lea rsi,[rel t_asst]
.go:
    movzx edx,byte [rsi]
    inc rsi
    jmp b_add

; after_think(rsi, rdx) -> rsi, rdx: the text after its last "</think>"
after_think:
    cmp rdx,8
    jb .r
    lea rcx,[rdx-8]
    mov rax,'</think>'
.f: cmp [rsi+rcx],rax
    je .hit
    dec rcx
    jns .f
.r: ret
.hit:
    add rcx,8
    add rsi,rcx
    sub rdx,rcx
    ret

; space_at(rsi, rdx > 0) -> eax = bytes of the white space character there
; (Unicode's White_Space, as Go's strings.TrimSpace), 0: none
space_at:
    movzx eax,byte [rsi]
    cmp eax,' '
    je .one
    lea ecx,[rax-9]
    cmp ecx,4                           ; \t \n \v \f \r
    jbe .one
    cmp rdx,2
    jb .no
    cmp eax,0xC2                        ; U+0085, U+00A0
    jne .three
    movzx eax,byte [rsi+1]
    cmp eax,0x85
    je .two
    cmp eax,0xA0
    jne .no
.two:
    mov eax,2
    ret
.three:
    cmp rdx,3
    jb .no
    movzx ecx,word [rsi+1]
    xchg cl,ch                          ; the two bytes after, first one high
    cmp eax,0xE1
    je .e1
    cmp eax,0xE3
    je .e3
    cmp eax,0xE2
    jne .no
    lea eax,[rcx-0x8080]                ; U+2000 .. U+200A
    cmp eax,10
    jbe .yes3
    cmp ecx,0x80A8                      ; U+2028, U+2029, U+202F, U+205F
    je .yes3
    cmp ecx,0x80A9
    je .yes3
    cmp ecx,0x80AF
    je .yes3
    cmp ecx,0x819F
    je .yes3
.no:
    xor eax,eax
    ret
.one:
    mov eax,1
    ret
.e1:
    cmp ecx,0x9A80                      ; U+1680
    jne .no
.yes3:
    mov eax,3
    ret
.e3:
    cmp ecx,0x8080                      ; U+3000
    je .yes3
    jmp .no

; trim_end(rsi, rdx) -> rsi, rdx without white space at the end
trim_end:
    push rbx
    push r12
    jmp trim.tail
; trim(rsi, rdx) -> rsi, rdx without white space at either end
trim:
    push rbx
    push r12
.l: test rdx,rdx
    jz .r
    call space_at
    test eax,eax
    jz .tail
    add rsi,rax
    sub rdx,rax
    jmp .l
.tail:
    mov rbx,rsi
    mov r12,rdx
.t: mov ecx,1                           ; the last character's first byte: at most two
.b: cmp rcx,r12                         ; continuation bytes back
    ja .done
    mov rsi,rbx
    add rsi,r12
    sub rsi,rcx
    movzx eax,byte [rsi]
    and eax,0xC0
    cmp eax,0x80
    jne .at
    inc ecx
    cmp ecx,3
    jbe .b
    jmp .done
.at:
    mov rdx,rcx
    push rcx
    call space_at
    pop rcx
    cmp eax,ecx
    jne .done
    sub r12,rcx
    jnz .t
.done:
    mov rsi,rbx
    mov rdx,r12
.r: pop r12
    pop rbx
    ret

%if ARCH_GG
; find10(rsi, rdx, rax = a text's first 8 bytes, cx = its last 2) -> r9 = where
; it first is in rsi's rdx bytes, or rdx
find10:
    xor r9d,r9d
.f: lea r10,[r9+10]
    cmp r10,rdx
    ja .no
    cmp [rsi+r9],rax
    jne .n
    cmp [rsi+r9+8],cx
    je .r
.n: inc r9
    jmp .f
.no:
    mov r9,rdx
.r: ret

; b_answer(): message rbx's text into the (empty) piece, without its thought
; channels, trimmed (archtmpl.go gemmaStripThought): of each part up to a
; <channel|>, what is before its <|channel>
b_answer:
    push r13
    push r14
    push r15
    mov r13,[rbx+MSG_TEXT]
    mov r14,[rbx+MSG_LEN]
.part:
    mov rsi,r13
    mov rdx,r14
    mov rax,'<channel'
    mov ecx,'|>'
    call find10
    mov r15,r9
    mov rdx,r9
    mov rax,'<|channe'
    mov ecx,'l>'
    call find10
    mov rdx,r9
    call b_add
    cmp r15,r14
    je .all
    lea rax,[r15+10]
    add r13,rax
    sub r14,rax
    jmp .part
.all:
    mov rsi,[rel buf]
    mov rdx,[rel b_len]
    call trim
    mov qword [rel b_len],0
    call b_add                          ; (down in the same buffer)
    pop r15
    pop r14
    pop r13
    ret
%endif

; ---------------------------------------------------------------------------
; fe_chat(rdi = messages, rsi = count, rdx = ids out, rcx = room, r8 = think):
; server/template.go's BuildPromptFor. rbx = message, r12 = messages left,
; ebp = think
; ---------------------------------------------------------------------------
fe_chat:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov [rel o_ids],rdx
    mov [rel o_room],rcx
    mov ebp,r8d
    xor eax,eax
    mov [rel o_n],rax
    mov [rel b_len],rax
    mov [rel o_long],al
%ifdef QWEN35
    lea r8,[rel g_ctx]                  ; the template's ids; "system" goes as text
    xor ecx,ecx
.qi:
    mov rax,[r8+CTX_TOK_IM_START+rcx*8]
    lea rdx,[rel qids]
    mov [rdx+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .qi
    mov eax,[rel info+FI_KIND]
    cmp eax,18
    je .qwen4
%else
    mov eax,[rel info+FI_KIND]
    test eax,eax
    jz .qwen
    cmp eax,2
    jbe .llama
    cmp eax,4
    jbe .r1
    cmp eax,7
    je .mistral
    cmp eax,8                           ; 5 Qwen2.5, 6 ChatML, 8 SmolLM2
    jbe .chatml
    cmp eax,9
    je .granite
    cmp eax,10
    je .phi
    cmp eax,14
    je .granite
    cmp eax,15
    je .granite
    cmp eax,16
    je .chatml16
    cmp eax,17
    je .chatml17
    sub eax,11                          ; 11, 12
    cmp eax,1
    jbe .gemma
    lea rdx,[rel s_no_tpl]
    jmp .refused
%endif

; ---- Qwen3, Qwen3.5: template.go's renderMessages and generationPrompt
%define Q_IMS   0
%define Q_IME   1
%define Q_TH    2
%define Q_ETH   3
%define Q_USER  4
%define Q_ASST  5
%define Q_NL    6
%define Q_NL2   7
%define Q_SYS   8
.qwen:
%ifdef QWEN35
    cmp qword [rel g_ctx+CTX_TPL_THINK_NL],4 ; Qwen3.8, thinking: the effort first, a system
    jne .qw_go                          ; message after it in the same turn
    test ebp,ebp
    jz .qw_go
    QID Q_IMS
    LIT t_effort
    test r12,r12
    jz .qw_eff
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    jne .qw_eff
    CONTENT
    add rbx,MSG_SIZE
    dec r12
    test rdx,rdx
    jz .qw_eff
    push rsi
    push rdx
    LIT t_nl2
    pop rdx
    pop rsi
    call trim
    call b_add
.qw_eff:
    call b_end
    QID Q_IME
    QID Q_NL
.qw_go:
%endif
    test r12,r12
    jz .qw_gen
.qw_msg:
    QID Q_IMS
    mov edi,[rel qids+4*Q_USER]
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    je .qw_role
    mov edi,[rel qids+4*Q_SYS]
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    je .qw_sys
    mov edi,[rel qids+4*Q_ASST]
    jmp .qw_role
.qw_sys:
    test edi,edi
    jnz .qw_role
    TXT t_system
    jmp .qw_nl
.qw_role:
    call o_id
.qw_nl:
    QID Q_NL
    CONTENT
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    jbe .qw_text
    mov r13,rsi                         ; an earlier answer without its reasoning
    call after_think
%ifdef QWEN35
    cmp qword [rel g_ctx+CTX_TPL_THINK_NL],3 ; or with a think block, empty or not
    jae .qw_keep
%endif
    cmp rsi,r13
    je .qw_text
.qw_lf:
    test rdx,rdx
    jz .qw_text
    cmp byte [rsi],10
    jne .qw_text
    inc rsi
    dec rdx
    jmp .qw_lf
    jmp .qw_text
%ifdef QWEN35
.qw_keep:
    mov r14,rsi                         ; the answer, its length
    push rdx
    push rdx
    xor edx,edx
    cmp rsi,r13
    je .qw_k_r
    mov rdx,rsi                         ; the reasoning, as .q4_asst takes it
    sub rdx,r13
    sub rdx,8
    mov rsi,r13
    call trim
    cmp rdx,7
    jb .qw_k_r
    cmp dword [rsi],'<thi'
    jne .qw_k_r
    cmp dword [rsi+3],'ink>'
    jne .qw_k_r
    add rsi,7
    sub rdx,7
    call trim
.qw_k_r:
    push rsi
    push rdx
    QID Q_TH
    LIT t_nl
    pop rdx
    pop rsi
    call b_add
    LIT t_nl
    call b_end
    QID Q_ETH
    LIT t_nl2
    mov rsi,r14
    pop rdx
    pop rdx
    call trim
%endif
.qw_text:
    call b_add
    call b_end
    QID Q_IME
    QID Q_NL
    NEXT .qw_msg
.qw_gen:
    QID Q_IMS
    QID Q_ASST
    QID Q_NL
%ifdef QWEN35
    cmp qword [rel g_ctx+CTX_TPL_THINK_NL],2 ; a template without a think block
    je .done
%endif
    test ebp,ebp
    jnz .qw_think
    QID Q_TH
    QID Q_NL2
    QID Q_ETH
    QID Q_NL2
    jmp .done
.qw_think:
%ifdef QWEN35
    cmp qword [rel g_ctx+CTX_TPL_THINK_NL],0
    je .done
    QID Q_TH
    QID Q_NL
%endif
    jmp .done

%ifdef QWEN35
; ---- 18 Qwen4 (archtmpl.go tplQwen4): the effort off, or high with thinking
.qwen4:
    ID 0
    lea rsi,[rel t_q4_off]
    lea rax,[rel t_q4_high]
    test ebp,ebp
    cmovnz rsi,rax
    movzx edx,byte [rsi]
    inc rsi
    call b_add
    call b_end
    ID 1
    TXT t_nl
    test r12,r12
    jz .q4_gen
.q4_msg:
    ID 0
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    ja .q4_asst
    LIT rolename
    LIT t_nl
    ADDC
    call b_end
    jmp .q4_end
.q4_asst:
    TXT t_asst_nl
    ID 2
    CONTENT
    mov r13,rsi
    call after_think
    mov r14,rsi                         ; the answer, its length (kept in rdx's place)
    push rdx
    push rdx
    cmp rsi,r13
    je .q4_nothink
    mov rdx,rsi                         ; the reasoning: up to "</think>", trimmed,
    sub rdx,r13                         ; without a leading "<think>", trimmed
    sub rdx,8
    mov rsi,r13
    call trim
    cmp rdx,7
    jb .q4_r
    cmp dword [rsi],'<thi'
    jne .q4_r
    cmp dword [rsi+3],'ink>'
    jne .q4_r
    add rsi,7
    sub rdx,7
.q4_r:
    call trim
    call b_add
    call b_end
.q4_nothink:
    ID 3
    mov rsi,r14
    pop rdx
    pop rdx
    call trim
    call b_add
    call b_end
.q4_end:
    ID 1
    TXT t_nl
    NEXT .q4_msg
.q4_gen:
    ID 0
    TXT t_asst_nl
    ID 2
    test ebp,ebp
    jnz .done
    ID 3
    jmp .done
%else
; ---- 1, 2 Llama 3: every content trimmed; 3.1+: the system header first
.llama:
    ID 0
    cmp dword [rel info+FI_KIND],1
    jne .ll_go
    ID 1
    TXT t_system
    ID 2
    TXT t_llama31
    test r12,r12
    jz .ll_sys
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    jne .ll_sys
    CONTENT
    call trim
    call b_add
    call b_end
    add rbx,MSG_SIZE
    dec r12
.ll_sys:
    ID 3
.ll_go:
    test r12,r12
    jz .ll_gen
.ll_msg:
    ID 1
    TXT rolename
    ID 2
    TXT t_nl2
    CONTENT
    call trim
    call b_add
    call b_end
    ID 3
    NEXT .ll_msg
.ll_gen:
    ID 1
    TXT t_asst
    ID 2
    TXT t_nl2
    jmp .done

; ---- 3, 4 DeepSeek-R1: the system messages joined, then the turns
.r1:
    ID 0
    mov r13,rbx
    mov r14,r12
    xor eax,eax
    mov [rel r1_sys],eax
    test r12,r12
    jz .r1_gen
.r1_s:
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    jne .r1_sn
    cmp dword [rel r1_sys],0
    je .r1_s1
    LIT t_nl2
.r1_s1:
    mov dword [rel r1_sys],1
    ADDC
.r1_sn:
    NEXT .r1_s
    call b_end
    mov rbx,r13
    mov r12,r14
.r1_msg:
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    jb .r1_n
    ja .r1_a
    ID 1
    ADDC
    call b_end
    jmp .r1_n
.r1_a:
    ID 2
    CONTENT
    call after_think
    call b_add
    call b_end
    mov edi,[rel info+FI_EOS1]
    call o_id
.r1_n:
    NEXT .r1_msg
.r1_gen:
    ID 2
    cmp dword [rel info+FI_KIND],4
    jne .done
    ID 3
    TXT t_nl
    jmp .done

; ---- 5 Qwen2.5, 6 ChatML, 8 SmolLM2
.chatml:
    cmp eax,6
    je .cm_go
    test r12,r12
    jz .cm_def
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    je .cm_go
.cm_def:                                ; the default system message
    ID 0
    lea rsi,[rel t_qwen25]
    lea rax,[rel t_smol]
    cmp dword [rel info+FI_KIND],8
    cmove rsi,rax
    movzx edx,byte [rsi]
    inc rsi
    call b_add
    call b_end
    ID 1
    TXT t_nl
.cm_go:
    test r12,r12
    jz .cm_gen
.cm_msg:
    ID 0
    LIT rolename
    TXT t_nl
    ADDC
    call b_end
    ID 1
    TXT t_nl
    NEXT .cm_msg
.cm_gen:
    ID 0
    TXT t_asst_nl
    jmp .done

; ---- 16 ChatML with an empty system turn, <think></think> before an answer;
; 17 (Nemotron 3) the same after the BOS, its first id
%macro ID16 1
    mov edi,[rel c16+4*%1]
    call o_id
%endmacro
.chatml17:
    ID 0
    lea rsi,[rel ready+8]
    jmp .c16_ids
.chatml16:
    lea rsi,[rel ready+4]
.c16_ids:
    mov rax,[rsi]
    mov [rel c16],rax
    mov rax,[rsi+8]
    mov [rel c16+8],rax
    ID16 0
    LIT t_system
    LIT t_nl
    test r12,r12
    jz .c16_s
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    jne .c16_s
    ADDC
    add rbx,MSG_SIZE
    dec r12
.c16_s:
    call b_end
    ID16 1
    TXT t_nl
    test r12,r12
    jz .c16_gen
.c16_msg:
    ID16 0
    LIT rolename
    TXT t_nl
    CONTENT
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    jbe .c16_t
    ID16 2
    ID16 3
    CONTENT
    call after_think
    call trim_end                       ; (white space in front stays)
.c16_t:
    call b_add
    call b_end
    ID16 1
    TXT t_nl
    NEXT .c16_msg
.c16_gen:
    ID16 0
    TXT t_asst_nl
    ID16 2
    test ebp,ebp
    jz .c16_off
    TXT t_nl
    jmp .done
.c16_off:
    ID16 3
    jmp .done

; ---- 7 Mistral v0.3: SentencePiece, a space in front of every piece
.mistral:
    mov rcx,rbx                         ; user and assistant in turn, from a user
    xor r8d,r8d
.mi_chk:
    cmp r8,r12
    jae .mi_ok
    mov rax,[rcx+MSG_ROLE]
    lea rdx,[rel s_mi_roles]
    test rax,rax                        ; ROLE_SYSTEM
    jz .refused
    lea rdx,[rel s_mi_turns]
    dec eax                             ; 0 user, 1 assistant
    mov r9d,r8d
    and r9d,1
    cmp eax,r9d
    jne .refused
    add rcx,MSG_SIZE
    inc r8
    jmp .mi_chk
.mi_ok:
    ID 0
    test r12,r12
    jz .done
.mi_msg:
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    jne .mi_a
    ID 1
    LIT t_sp2
    ADDC
    TXT t_sp
    ID 2
    jmp .mi_n
.mi_a:
    cmp qword [rbx+MSG_LEN],0
    je .mi_e
    LIT t_sp
    ADDC
    call b_end
.mi_e:
    ID 3
.mi_n:
    NEXT .mi_msg
    jmp .done

; ---- 9 Granite 3, 14 Granite 4.0, 15 Granite 4.1
.granite:
    lea r13,[rel t_nl]                  ; what follows <|end_of_text|>
    lea r14,[rel t_granite4]            ; the default system message
    cmp eax,9
    jne .gr_sys
    lea r13,[rel t_sp]
    lea r14,[rel t_granite3]
.gr_sys:
    test r12,r12
    jz .gr_def
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    je .gr_msg
.gr_def:
    cmp dword [rel info+FI_KIND],15
    je .gr_go
    ID 0
    TXT t_system
    ID 1
    mov rsi,r14
    movzx edx,byte [rsi]
    inc rsi
    call b_add
    call b_end
    ID 2
    mov rsi,r13
    movzx edx,byte [rsi]
    inc rsi
    call b_add
    call b_end
.gr_go:
    test r12,r12
    jz .gr_gen
.gr_msg:
    ID 0
    TXT rolename
    ID 1
    ADDC
    call b_end
    ID 2
    mov rsi,r13
    movzx edx,byte [rsi]
    inc rsi
    call b_add
    call b_end
    NEXT .gr_msg
.gr_gen:
    ID 0
    TXT t_asst
    ID 1
    jmp .done

; ---- 10 Phi-4-mini: <|user|> <|end|> <|assistant|> <|system|>
.phi:
    test r12,r12
    jz .ph_gen
.ph_msg:
    mov edi,[rel ready+4]
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    je .ph_role
    mov edi,[rel ready+4+12]
    cmp qword [rbx+MSG_ROLE],ROLE_SYSTEM
    je .ph_role
    mov edi,[rel ready+4+8]
.ph_role:
    call o_id
    ADDC
    call b_end
    ID 1
    NEXT .ph_msg
.ph_gen:
    ID 2
    jmp .done

; ---- 11 Gemma 4, 12 without the empty thought channel: every content trimmed;
; answers in a row are one turn
.gemma:
    ID 0
    xor r13d,r13d                       ; 1: the message before is an answer
    test r12,r12
    jz .gm_gen
.gm_msg:
    cmp qword [rbx+MSG_ROLE],ROLE_USER
    ja .gm_a
    ID 1
    LIT rolename
    TXT t_nl
    CONTENT
    call trim
    call b_add
    call b_end
    xor r13d,r13d
    jmp .gm_close
.gm_a:
    test r13d,r13d
    jnz .gm_text
    ID 1
    TXT t_model_nl
.gm_text:
    call b_answer
    call b_end
    mov r13d,1
    cmp r12,1
    je .gm_close
    cmp qword [rbx+MSG_SIZE+MSG_ROLE],ROLE_USER
    ja .gm_next
.gm_close:
    ID 2
    TXT t_nl
.gm_next:
    NEXT .gm_msg
.gm_gen:
    ID 1
    TXT t_model_nl
    cmp dword [rel info+FI_KIND],11
    jne .done
    ID 3
    TXT t_thought_nl
    ID 4
%endif
.done:
    mov rax,[rel o_n]
    cmp byte [rel o_long],0
    je .r
    mov rax,-1
    jmp .r
.refused:
    mov rax,-2
.r: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; What the shared objects call: memory from the platform, never given back
; ---------------------------------------------------------------------------
sys_write_all:                          ; tok_write_stdout: not called here
    xor eax,eax
    ret
str_len:
    xor eax,eax
.l: cmp byte [rdi+rax],0
    je .r
    inc rax
    jmp .l
.r: ret
%if ARCH_GG
global sys_clock_real_s, compute_rope_cs, rope_apply_avx2, vec_add_avx2
sys_clock_real_s:                       ; the date in gpt-oss's template: no GPU program
    xor eax,eax
    ret
compute_rope_cs:                        ; arch.asm's forward pass: never run
rope_apply_avx2:
vec_add_avx2:
    ud2
%endif

section .rodata
%macro STR 2+
%1:     db %%e - %%s
%%s:    db %2
%%e:
%endmacro
STR t_system,   "system"
STR t_user,     "user"
STR t_asst,     "assistant"
STR t_asst_nl,  "assistant", 10
STR t_nl,       10
%ifdef QWEN35
STR t_q4_off,   "system", 10, "Reasoning effort is set to off."
STR t_effort,   "system", 10, "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
STR t_q4_high,  "system", 10, "Reasoning effort is set to high."
STR t_nl2,      10, 10
%else
STR t_nl2,      10, 10
STR t_sp,       " "
STR t_sp2,      "  "
STR t_llama31,  10, 10, "Cutting Knowledge Date: December 2023", 10, "Today Date: 26 Jul 2024", 10, 10
STR t_qwen25,   "system", 10, "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
STR t_smol,     "system", 10, "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
STR t_model_nl, "model", 10
STR t_thought_nl, "thought", 10
STR t_granite3, "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
STR t_granite4, "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
; FI_THINK by the chat template's kind (server/archtmpl.go thinking, shared/chat.inc
; chat_thinks): 1 on, 2 off, 4 on without the switch; 8 levels of effort, 16 it always reasons.
; One for every kind that arch.asm knows (22, Inkling 2, is the last), rendered here or not
think_kinds:    db 3, 2, 2, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 27, 2, 2, 7, 7, 3, 3, 3, 27, 11
%if $ - think_kinds != 23
%error "think_kinds: an entry for each kind"
%endif
s_no_tpl:       db "this image does not render the model's chat template", 0
s_mi_roles:     db "this model's chat template takes only user and assistant messages", 0
s_mi_turns:     db "this model's chat template needs user and assistant messages in turn, from a user message", 0
%endif
s_not_v3:       db "error: not a GGUF file (version 3)", 10, 0
s_not_ours:     db "error: not a model this front end reads", 10, 0
s_mem:          db "error: not enough memory for the tokenizer", 10, 0

section .data
align 8
gguf_ops:       dq gguf_read, gguf_alloc, gguf_free
FE_NAME:
    dq fe_init, fe_encode, fe_piece, fe_user, fe_chat, fe_ready, info
align 4
qids:                                   ; Qwen3's (server/template.go); the Qwen3.5
%ifdef QWEN35                           ; build's from the file, "system" as text
    times 9 dd 0
%else
    dd 151644, 151645, 151667, 151668, 872, 77091, 198, 271, 8948
%endif

section .bss
alignb 64
g_ctx:          resb CTX_SIZE + 128
info:           resb FI_SIZE
alignb 8
gguf:           resq 1                  ; the file (gguf_read)
ready:          resb 48                 ; fe_ready's: kind, ids
c16:            resd 4                  ; templates 16 and 17: im_start, im_end, think, /think
buf:            resq 1                  ; the piece of text being collected
no_mem:         resb 1                  ; an allocation failed
alignb 8
b_len:          resq 1
o_ids:          resq 1
o_n:            resq 1
o_room:         resq 1
o_long:         resb 1
alignb 4
r1_sys:         resd 1
; state of the forward pass the shared objects write or read
%macro HOLD 1-*
%rep %0
alignb 8
global %1
%1:             resb 64
%rotate 1
%endrep
%endmacro
    HOLD g_chat_pos
%ifdef QWEN35
    HOLD g_q4_on, q35_lt, q35_moe_e, q35_moe_k, q35_moe_f, q35_moe_wt, q35_moe_nosh, q35_tiled
%else
    HOLD g_gm_on, g_gm_lt, g_gm_hdg, g_gm_kvg, g_gm_win, g_gm_softcap, g_gm_thetag, g_gm_ropeff, g_gm_emb
    HOLD g_mu_on, g_gm_lmq4, g_gm_embq4, g_gm_ready, g_gm_s, g_gm_kva, g_gm_ne, g_gm_nk, g_gm_nf, g_gm_ple, g_gm_plemb
    HOLD g_gm_plprj, g_gm_plnrm, g_go_lt, g_go_win, g_go_yarn, g_go_lm, g_go_ready, g_go_e, g_go_k
    HOLD g_ik_lt, g_ik_en, g_ik_oq, g_ik_lm, g_ik_ready
global g_ik_h
g_ik_h:         resq 18
%endif
