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
; for the no-OS image's API the conversation as token ids (fe_chat) and the
; reply as the client gets it (fe_reply). Both are shared/chat.inc's, as in the
; CPU images: the segments that server/archtmpl.go and template.go write for
; the container, each piece of text encoded by itself. The symbols of the
; forward pass that the shared objects name are placeholders nothing here runs.
; ============================================================================
bits 64
default rel
%include "constants.inc"
%include "front.inc"
%include "request_mac.inc"

%define BUF_BYTES       (2300 << 10)    ; a conversation's segments (chat_render): a request's body and more

extern gguf_load, gate_memory, gguf_why, g_tpl_seen, g_tpl_form, g_tpl_calls, tok_encode_bpe, tok_room_at, req_room, tok_build_chat_prompt
extern plat_alloc, plat_unix_time
%if ARCH_GG
extern arch_reset, tpl_eom, g_tok_tpl, g_tpl_seq, g_tpl_force, tpl_date
%endif

%ifdef QWEN35
%define FE_NAME fe_q35
%else
%define FE_NAME fe_base
%endif
global FE_NAME
global g_ctx, sys_write_all, str_len

%include "chat.inc"
%include "wproto.inc"
%include "pickrec.inc"
%ifndef PICK_PLAIN
%define PICK_FAST       1               ; pickfast.inc
%endif
%include "pick.inc"
; a request's record (front.inc FR_*) goes on with pick.inc's and its bias
%define FR_PICK         16
%define FR_BIAS         (FR_PICK + PK_SIZE)
%if FR_ARENA != FR_PICK + PK_ARENA
%error "FR_ARENA"
%endif
%if FR_BIAS + W_MAX_BIAS * 8 != FR_SIZE
%error "front.inc: FR_SIZE"
%endif

section .text
; ---------------------------------------------------------------------------
; fe_init(rdi = GGUF, rsi = bytes, rdx = g_tpl_seen, rcx = g_tpl_form) -> rax 0, or a line that says why not, and
; rdx 1 when memory ran out on the way (0: the file itself is the reason)
; ---------------------------------------------------------------------------
fe_init:
    push rbx
    mov [rel g_tpl_seen],rdx
    mov [rel g_tpl_form],rcx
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
%if ARCH_GG
    call tpl_eom
%endif
    mov [r9+FI_EOM],eax
    mov eax,[rbx+HDR_EOS_2]
    mov [r8+CTX_EOS_2],rax
    mov [r9+FI_EOS2],eax
    mov dword [r9+FI_KIND],0
    mov eax,[rbx+HDR_MAX_SEQ_LEN]
    mov [r9+FI_CTX],eax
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
    mov rcx,[rel g_tpl_calls]           ; 5, 6: 2, and calls as Qwen3-Coder writes them (as main.asm)
    test ecx,ecx
    jz .calls
    lea eax,[rax+rcx+2]
.calls:
    mov [r8+CTX_TPL_THINK_NL],rax
    xor ecx,ecx                         ; <|im_start|> .. "\n\n": the header's u32s from
.ids:                                   ; HDR_TOK_IM_START, g_ctx's u64s from CTX_TOK_IM_START
    mov eax,[rbx+HDR_TOK_IM_START+rcx*4]
    mov [r8+CTX_TOK_IM_START+rcx*8],rax
    lea rdx,[rel qids]
    mov [rdx+rcx*4],eax
    inc ecx
    cmp ecx,8
    jb .ids
    cmp qword [rel g_q4_tpl],0
    je .v3
    mov dword [r9+FI_KIND],18
    jmp .kind
.v3:
    mov dword [r9+FI_V3],1
.kind:
    lea rdi,[rel ready]
    call fe_ready                       ; the template's ids, for fe_chat
    lea rax,[rel ready+4]
    mov ecx,18
    xor edx,edx
    cmp qword [rel g_q4_tpl],0
    jne .program
    lea rax,[rel qids]                  ; Qwen3.5's: the eight ids, "system" as text
    mov rcx,[rel g_ctx+CTX_TPL_THINK_NL]
    mov edx,2                           ; 5 and 6, Qwen3-Coder's: Qwen3-Next's
    cmp ecx,5
    cmovae ecx,edx
    cmp ecx,3                           ; 3 and 4: the programs 19 and 20
    jae .keeps
    mov edx,CRF_OPENS                   ; 1
    cmp ecx,1
    je .plain
    mov edx,CRF_NOBLOCK                 ; 2
    ja .plain
    xor edx,edx
.plain:
    xor ecx,ecx
    jmp .program
.keeps:
    add ecx,16
%else
    mov rax,[rel g_tok_tpl]
    mov [r9+FI_KIND],eax
    lea rdi,[rel ready]
    call fe_ready
    xor edx,edx
    lea rax,[rel ready+4]
    mov ecx,[rel info+FI_KIND]
    test ecx,ecx
    jnz .program
    lea rax,[rel qids]
%endif
.program:
    mov [rel cr+CR_KIND],rcx
    mov [rel cr+CR_IDS],rax
    mov [rel tpl_flags],edx
    mov edi,ecx
    mov esi,edx
    push rcx
    call chat_thinks
    pop rcx
    mov [rel info+FI_THINK],eax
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

; fe_why: gguf_why of a file in memory
fe_why:
    mov [rel gguf],rdi
    lea rdi,[rel gguf_ops]
    jmp gguf_why

; fe_room: the tokenizers' buffers (tok_room_at) and a conversation's segments
fe_room:
    push rbx
    push r12
    sub rsp,8
    call req_room
    mov rbx,rax
    lea rdi,[rax*2+BUF_BYTES-(2<<20)]
    mov [rel buf_bytes],rdi
    call plat_alloc
    mov [rel buf],rax
    test rax,rax
    jz .r
    mov rsi,rbx
    xor edi,edi
    call tok_room_at
    mov rdi,rax
    call plat_alloc
    test rax,rax
    jz .r
    mov rdi,rax
    mov rsi,rbx
    call tok_room_at
    mov rax,rbx
.r: add rsp,8
    pop r12
    pop rbx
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
    mov dword [rel day],0               ; (the clock's: this way has no other, and what is there is another request's)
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
    cmp qword [rel g_q4_tpl],0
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
; fe_chat(rdi = messages, rsi = count, rdx = ids out, rcx = room, r8 = think | FCF_ANSWER,
; r9d = day, 0: today), or with FCF_TOOLS rdi = the request's functions (TL_*), rsi = tools_render
; -> rax ids, -1: they do not fit, -2: refused, rdx = why. chat_render's
; segments, encoded as the worker does a frame's. Starts fe_reply's state, and
; FI_DAY is the date in the prompt (0: it has none).
; ---------------------------------------------------------------------------
fe_chat:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    lea rbx,[rel cr]
    mov [rbx+CR_MSGS],rdi
    mov [rbx+CR_NMSG],rsi
    mov r12,rsi                         ; (with FCF_TOOLS a function's address: not out of a record behind buffers)
    mov r13,rdx
    mov r14,rcx
    mov ebp,r8d
    xor eax,eax
    test r8d,1
    mov ecx,CRF_THINK
    cmovnz eax,ecx
    mov [rel reply+CF_THINK],eax
    or eax,[rel tpl_flags]
    xor r10d,r10d                       ; the reply's filter, from its start
    test r8d,FCF_ANSWER
    jz .flags
    or eax,CRF_ANSWER
    mov r10d,0x102                      ; (and CF_CHAN)
.flags:
    mov [rbx+CR_FLAGS],rax
    mov rax,[rbx+CR_KIND]
    mov [rel reply+CF_KIND],eax
    mov [rel reply+CF_STATE],r10
    mov dword [rel info+FI_DAY],0
%if ARCH_GG
    mov [rel day],r9d
    cmp eax,TPL_OSS                     ; the prompt has the date
    je .date
    cmp eax,TPL_MUSE
    jne .render
.date:
    call tpl_date                       ; (its clock is sys_clock_real_s here)
    mov [rbx+CR_DATE],rax
.render:
%endif
    mov rax,[rel buf]
    mov [rbx+CR_OUT],rax
    add rax,[rel buf_bytes]
    mov [rbx+CR_END],rax
    test ebp,FCF_TOOLS
    jz .plain
    mov rdi,rbx                         ; the rules' prompt, or the messages for this one's
    mov rsi,[rbx+CR_MSGS]
    mov rax,r12
    xor edx,edx
%ifdef QWEN35
    cmp dword [rbx+CR_KIND],TPL_QWEN4
    cmovne edx,[rel g_ctx+CTX_TPL_THINK_NL]
%endif
    call rax
    cmp rax,1
    jne .rendered
.plain:
    mov rdi,rbx
    call chat_render
.rendered:
    mov rdx,[rbx+CR_WHY]
    test rax,rax
    jz .long
    js .refused
    mov rbp,rax                         ; the segments' end
    mov rbx,[rel buf]
    xor r12d,r12d                       ; ids written
.seg:
    cmp rbx,rbp
    jae .done
    mov eax,[rbx]
    mov esi,[rbx+4]
    add rbx,8
    mov rcx,r14
    sub rcx,r12                         ; the room left
    lea rdx,[r13+r12*4]
    cmp eax,1
    jne .text
    cmp rsi,rcx
    ja .long
    add r12,rsi
    mov rdi,rdx
    mov rcx,rsi
    mov rsi,rbx
    rep movsd
    mov rbx,rsi
    jmp .seg
.text:
    mov rdi,rbx
    add rbx,rsi
    cmp eax,7
    je .named
    ja .quoted
    call fe_encode
    test rax,rax
    js .long
    add r12,rax
    jmp .seg
.named:                                 ; one token, by its text
    test rsi,rsi                        ; without one: behind the prompt an outline of the calls begins (tools.rules), for a
    jz .done                            ; guesser that reads it.  The engine in an image does without
    test rcx,rcx
    jz .long
    call pick_named
    test rax,rax
    js .no_token
    mov [r13+r12*4],eax
    inc r12
    jmp .seg
.quoted:                                ; a token's text, 0xFF, and a text in which every other 0xFF is that token
    push rbx                            ; (its end)
    push rdi
    call .mark
    mov rsi,rdi
    pop rdi
    sub rsi,rdi
    lea rax,[rdi+rsi+1]
    push rax                            ; (the next piece)
    call pick_named
    test rax,rax
    js .q_none
    push rax                            ; (the token)
    sub rsp,8
.q: mov rdi,[rsp+16]
    mov rbx,[rsp+24]
    call .mark
    mov rsi,rdi
    xchg rdi,[rsp+16]
    sub rsi,rdi
    lea rdx,[r13+r12*4]
    mov rcx,r14
    sub rcx,r12
    call fe_encode
    test rax,rax
    js .q_long
    add r12,rax
    cmp [rsp+16],rbx
    jae .q_end
    cmp r12,r14
    jae .q_long
    mov eax,[rsp+8]
    mov [r13+r12*4],eax
    inc r12
    inc qword [rsp+16]
    jmp .q
.q_end:
    add rsp,32
    jmp .seg
.q_long:
    add rsp,32
    jmp .long
.q_none:
    add rsp,16
.no_token:
    lea rdx,[rel s_no_token]
    jmp .refused
.mark:                                  ; rdi -> the next 0xFF from there, or rbx
    cmp rdi,rbx
    jae .mark_r
    cmp byte [rdi],0xFF
    je .mark_r
    inc rdi
    jmp .mark
.mark_r:
    ret
.done:
    mov rax,r12
    jmp .r
.long:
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

; fe_open(rdi = messages, rsi = count, rdx = segments out, rcx = the end of that room, r8d = day) -> rax = the end of
; the segments, with thinking off and the last message, a user's, left open; rdx = where what closes it and starts the
; reply begins, ecx = the segments before, r8d = and of that part. rax = 0: they do not fit; -1: refused, rdx = why.
; Beside a running reply: what fe_reply reads stays.
fe_open:
    push rbx
    lea rbx,[rel cr]
    mov [rbx+CR_MSGS],rdi
    mov [rbx+CR_NMSG],rsi
    mov [rbx+CR_OUT],rdx
    mov [rbx+CR_END],rcx
    mov eax,[rbx+CR_KIND]
    mov ecx,CRF_SPLIT                   ; Muse Glimmer, Inkling 2: the answer's message is open
    mov edx,CRF_SPLIT|CRF_ANSWER        ; (server/archtmpl.go OpenPrompt)
    lea esi,[rax-21]
    cmp esi,2
    cmovb ecx,edx
    or ecx,[rel tpl_flags]
    mov [rbx+CR_FLAGS],rcx
%if ARCH_GG
    mov [rel day],r8d
    cmp eax,TPL_OSS                     ; the prompt has the date
    je .date
    cmp eax,TPL_MUSE
    jne .render
.date:
    call tpl_date
    mov [rbx+CR_DATE],rax
.render:
%endif
    mov rdi,rbx
    call chat_render
    mov rdx,[rbx+CR_WHY]
    test rax,rax
    js .r
    mov rdx,[rbx+CR_SPLIT]
    mov rcx,[rbx+CR_SPLITN]
    mov r8,[rbx+CR_SEGS]
    sub r8,rcx
.r: pop rbx
    ret

; fe_reply(rsi = bytes, rdx = length, ecx = token id) -> rsi, rdx: that token of
; the reply to fe_chat's conversation as the client gets it
fe_reply:
    lea rdi,[rel reply]
    mov r8,[rel cr+CR_IDS]
    jmp chat_reply

; fe_over(): fe_chat's conversation is over: its segments, chat_render's record but the model's kind and ids, the reply's
; filter and the date go
fe_over:
    mov rdi,[rel buf]
    mov rcx,[rel cr+CR_OUT]
    sub rcx,rdi
    jbe .no_segs                        ; (fe_open's are the caller's)
    cmp rcx,[rel buf_bytes]
    ja .no_segs
    mov al,RQ_LEFT
    rep stosb
.no_segs:
    mov al,RQ_LEFT
    lea rdi,[rel cr+CR_MSGS]
    mov ecx,CR_SIZE-CR_MSGS
    rep stosb
    lea rdi,[rel info+FI_DAY]
    mov ecx,4
    rep stosb
    lea rdi,[rel rq_rec]
    mov ecx,rq_rec_end-rq_rec
    rep stosb
    ret

; ---------------------------------------------------------------------------
; The next token, chosen on the host out of the GPU's logits (front.inc
; FE_FIELDS .. FE_LOGPROBS) by the CPU engine's own code (shared/pick.inc),
; with pickfast.inc for its passes over them all.
; Nothing of a request is outside its record.
; ---------------------------------------------------------------------------
fe_fields:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12,rdx
    mov r13d,[rsi]
    xor eax,eax                         ; LOGPROBS: top_n + 1
    test r13d,WF_LOGPROBS
    jz .lp
    mov eax,[rsi+28]
    inc eax
.lp:
    mov [rbx+FR_LP],eax
    mov [rbx+FR_PICK+PK_LP],eax
    and r13d,WF_LOGPROBS | WF_BIAS | WF_GRAMMAR
    setnz al
    movzx eax,al
    mov [rbx+FR_HOST],eax
    lea rdi,[rbx+FR_PICK]
    call pick_fields
    test eax,eax
    jnz .refused
    mov eax,WE_SEGMENT                  ; no bytes after them
    cmp rdx,r12
    jne .own
    mov ecx,[rbx+FR_PICK+PK_NBIAS]      ; the bias, out of the frame
    mov rsi,[rbx+FR_PICK+PK_BIAS]
    lea rdi,[rbx+FR_BIAS]
    mov [rbx+FR_PICK+PK_BIAS],rdi
    rep movsq
    xor eax,eax
    jmp .own
.refused:
    cmp eax,WE_SCHEMA
    je .r
.own:
    xor edx,edx
.r: pop r13
    pop r12
    pop rbx
    ret

fe_grammar:
    xor eax,eax
    mov [rdi+FR_LP],eax
    mov [rdi+FR_PICK+PK_LP],eax
    mov [rdi+FR_PICK+PK_NBIAS],eax
    mov [rdi+FR_PICK+PK_GRAM],rax
    test esi,esi
    setnz al
    mov [rdi+FR_HOST],eax
    jz .none
    push rbx
    lea rdi,[rdi+FR_PICK]
    call pick_grammar
    pop rbx
    cmp eax,WE_SCHEMA
    je .r
    xor edx,edx
.r: ret
.none:
    xor eax,eax
    xor edx,edx
    ret

fe_begin:
    mov [rdi+FR_PICK+PK_LOGITS],rsi
    mov [rdi+FR_PICK+PK_PROBS],rdx
    mov eax,1                           ; the generator needs a state other than 0
    test rcx,rcx
    cmovz rcx,rax
    mov [rdi+FR_PICK+PK_RNG],rcx
    mov [rdi+FR_PICK+PK_TEMP],r8d
    mov [rdi+FR_PICK+PK_TOPP],r9d
    test r8d,0x7fffffff                 ; sampled: on the host
    jz .r
    mov [rdi+FR_HOST],eax
.r: mov eax,[rdi+FR_HOST]
    ret

fe_pick:
    lea rdi,[rdi+FR_PICK]
    jmp pick_token

fe_told:
    lea rdi,[rdi+FR_PICK]
    jmp pick_told

fe_logprobs:
    sub rsp,8
    lea rdi,[rdi+FR_PICK]
    call pick_logprobs
    add rax,8                           ; (after the frame's header)
    sub rdx,8
    add rsp,8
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
sys_clock_real_s:                       ; tpl_date's: the platform's clock, and the day it says
    mov eax,[rel day]                   ; (or the one that fe_chat was given)
    imul rax,rax,86400
    test eax,eax
    jnz .have
    sub rsp,8
    call plat_unix_time
    add rsp,8
.have:
    push rax
    xor edx,edx
    mov ecx,86400
    div rcx
    mov [rel info+FI_DAY],eax
    pop rax
    ret
compute_rope_cs:                        ; arch.asm's forward pass: never run
rope_apply_avx2:
vec_add_avx2:
    ud2
%endif

section .rodata
s_not_v3:       db "error: not a GGUF file (version 3)", 10, 0
s_not_ours:     db "error: not a model this front end reads", 10, 0
s_mem:          db "error: not enough memory for the tokenizer", 10, 0
s_no_token:     db "token id out of range", 0

section .data
align 8
gguf_ops:       dq gguf_read, gguf_alloc, gguf_free
FE_NAME:
    dq fe_init, fe_encode, fe_piece, fe_user, fe_chat, fe_ready, info, fe_reply
    dq fe_fields, fe_grammar, fe_begin, fe_pick, fe_logprobs, fe_told, pick_named, fe_open, fe_room, fe_why, fe_over, gate_memory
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
buf:            resq 1                  ; the segments of the conversation (buf_bytes: BUF_BYTES for a frame of 1 MiB)
buf_bytes:      resq 1
no_mem:         resb 1                  ; an allocation failed
alignb 8
cr:             resb CR_SIZE            ; chat_render's record: kind and ids from fe_init
alignb 8
%unmacro RQ_FRONT 2
%macro RQ_FRONT 2
%1:     resb %2
%endmacro
rq_rec:                                 ; what a conversation sets (reader_rules.inc)
%include "reader_rules.inc"
rq_rec_end:
alignb 4
tpl_flags:      resd 1                  ; the model's CRF_*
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
    HOLD g_q4_on, g_q4_tpl, q35_lt, q35_moe_e, q35_moe_k, q35_moe_f, q35_moe_wt, q35_moe_nosh, q35_tiled
%else
    HOLD g_gm_on, g_gm_lt, g_gm_hdg, g_gm_kvg, g_gm_win, g_gm_softcap, g_gm_thetag, g_gm_ropeff, g_gm_emb
    HOLD g_mu_on, g_gm_lmq4, g_gm_embq4, g_gm_ready, g_gm_s, g_gm_kva, g_gm_ne, g_gm_nk, g_gm_nf, g_gm_ple, g_gm_plemb
    HOLD g_gm_plprj, g_gm_plnrm, g_go_lt, g_go_win, g_go_yarn, g_go_lm, g_go_ready, g_go_e, g_go_k
    HOLD g_ik_lt, g_ik_en, g_ik_oq, g_ik_lm, g_ik_ready
global g_ik_h
g_ik_h:         resq 18
%endif
