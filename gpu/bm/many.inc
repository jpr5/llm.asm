; ============================================================================
; gpu/bm/many.inc -- several requests at a time (engine.asm).  A host that wants them says how many
; before engine_init (g_slots_ask); engine_slots says how many there are: 1 where the model or the pack
; has no passes for more (runtime/ops/slots.inc sl_ask), and then nothing here runs.
;
;   many_open     a GENERATE's payload for a slot that has no request: read and checked, its prompt waits its turn
;   many_cancel   its request ends before the next pass
;   many_step     what each request chose goes out, those that are done end, and one pass of the model runs: a token of
;                 each request that writes, and beside them a piece of the prompt that came first.  A longer rest of that
;                 prompt is read alone, up to MS_TURN ids, and the others write in the pass after it
;   many_prompt   its request ends once its prompt is read
;
; A request ends as engine_step's does: GR_DONE, GR_STATUS, GR_STOP and the rest in its GR_*.  Its callbacks are GR_EMIT and
; GR_RESULT; nothing polls: the host looks for frames between two passes.  SCORE and POINT run alone, through
; engine_frame, while no slot has a request.
; ============================================================================
%define MS_N            0               ; the runtime's table ops_slots: u32 requests at a time
%define MS_ROW          8               ; u32s: who writes, the token each reads, the token each chose (then the piece's)
%define MS_TOK          16
%define MS_OUT          24
%define MS_PC_N         32              ; the piece: ids, whose, 1 it is the prompt's last, u64 where they are
%define MS_PC_SLOT      40
%define MS_PC_END       48
%define MS_PC_IDS       56
%define MS_SELECT       64
%define MS_STEP         72
%define MS_SHOW         80
%define MS_PIECE        88
%define MS_TURN         96              ; (and MS_BACK, MS_GUESSES, MS_DRAFT, MS_GUESS: many_guess.inc)
%define MS_FELL         120             ; u32: requests at a time that have kernels, where the memory was divided for more
%define MS_WANT         144             ; u32: 1: this host guesses from the text

%define MANY_MAX        16
%define MANY_PIECE      64              ; a prompt's ids in a pass beside requests that write
%define MANY_ALONE      2048            ; and while nobody does

%define ML_REQ          0               ; a slot's record
%define ML_IDS          8               ; its prompt's ids: ids, and how many are read
%define ML_N            16
%define ML_READ         24
%define ML_NGEN         32
%define ML_MAX          40
%define ML_T0           48
%define ML_DECODE       56
%define ML_CAME         64              ; the order they came in
%define ML_REC          72              ; its FR_* record (front.inc)
%define ML_TOK          80              ; u32 the token chosen, not sent yet
%define ML_STATE        84              ; u32
%define ML_CANCEL       88              ; u32
%define ML_FULL         92              ; u32
%define ML_NEW          96              ; u32 1: its slot's cache has not been looked at yet
%define ML_LPN          100             ; u32 bytes of ML_LP: the log-probabilities of ML_TOK, 0: none asked for
%define ML_LP           104             ; as FE_LOGPROBS made them while its logits were on the host
%define ML_UNSENT       112             ; u32 1: ML_TOK has not gone out (a request that waits while a prompt is read alone keeps it)
%define ML_OVER         116             ; u32 1: its request is over: rq_slot_end clears the record when the pass is
%define ML_NALL         120             ; the ids that its request can have written to ML_IDS (rq_count)
%define ML_SIZE         128
%define ML_LP_MAX       8192            ; (20 of 16 + 255 bytes and 24)
%define ML_FREE         0
%define ML_READS        1
%define ML_WRITES       2

; many_init() -> eax 0 | 1 no memory: after the blob's entry
many_init:
    push rbx
    push r12
    sub rsp,8
    mov dword [rel g_nslots],1
    cmp dword [rel g_slots_ask],2
    jb .ok
    mov rcx,[rel g_bt]
    mov rcx,[rcx+BT_SLOTS]
    test rcx,rcx
    jz .ok
    add rcx,[rel g_blob]
    mov [rel g_ms],rcx
    mov rax,[rcx+MS_N]
    mov eax,[rax]                       ; (0: the model can't)
    cmp eax,2
    jb .ok
    cmp eax,MANY_MAX
    ja .ok
    mov [rel g_nslots],eax
    mov r12d,eax
    lea rbx,[rel g_many]
.slot:
    mov rdi,[rel g_frame_max]
    lea rdi,[rdi*4+4096]
    call plat_alloc
    test rax,rax
    jz .no
    mov [rbx+ML_IDS],rax
    mov edi,FR_SIZE
    call plat_alloc
    test rax,rax
    jz .no
    mov [rbx+ML_REC],rax
    mov rdi,rax
    mov ecx,FR_SIZE / 8
    xor eax,eax
    rep stosq
    mov edi,ML_LP_MAX
    call plat_alloc
    test rax,rax
    jz .no
    mov [rbx+ML_LP],rax
    add rbx,ML_SIZE
    dec r12d
    jnz .slot
.ok:
    call mg_init
    xor eax,eax
    jmp .r
.no:
    mov dword [rel g_nslots],1
    mov eax,1
.r: add rsp,8
    pop r12
    pop rbx
    ret

; engine_fell() -> eax = the requests at a time to start with once more: the model has no kernels for as many as its memory was divided for, and with
; fewer each has a longer context.  0: it's right as it is
engine_fell:
    xor eax,eax
    mov rcx,[rel g_ms]
    test rcx,rcx
    jz .r
    mov rcx,[rcx+MS_FELL]
    mov eax,[rcx]
.r: ret

; ml_of(edi = slot) -> rax = its record; keeps the rest
ml_of:
    imul eax,edi,ML_SIZE
    push rcx
    lea rcx,[rel g_many]
    add rax,rcx
    pop rcx
    ret

; many_open(rdi = request, rsi = a GENERATE's payload, rdx = bytes, ecx = slot, below engine_slots)
; -> eax 0, or the protocol's error code (GR_ERRMSG: its text, or 0)
many_open:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    mov qword [rbx+GR_ERRMSG],0
    mov edi,ecx
    call ml_of
    mov r14,rax
    mov eax,PWE_BUSY
    cmp dword [r14+ML_STATE],ML_FREE
    jne .back
    cmp qword [rel g_req],0             ; (a SCORE that runs alone)
    jne .back
    call rq_new
    lea rcx,[rel s_embed_only]
    cmp byte [rel g_embed],0
    jne .why
    mov eax,PWE_FIELD
    cmp r13,32
    jb .r
    mov r15,[rel g_ids]                 ; its ids to its own place
    mov rax,[r14+ML_IDS]
    mov [rel g_ids],rax
    mov rdi,r12
    mov rsi,r13
    mov edx,32
    mov ecx,[r12+24]
    mov r8d,1
    call seg_parse
    mov [rel g_ids],r15
    push rax
    push rax
    call rq_count                       ; they are the slot's
    mov [r14+ML_NALL],rcx
    xor eax,eax
    mov [rel rq_ids],rax
    mov [rel rq_more],rax
    pop rax
    pop rax
    test eax,eax
    jnz .r
    mov rdi,[r14+ML_REC]                ; its bias and its grammar
    mov rsi,r12
    mov rdx,r13
    mov ecx,[rel g_segend]
    mov rax,[rel g_fe]
    mov rax,[rax+FE_FIELDS]
    call call_es
    mov [rbx+GR_ERRMSG],rdx
    test eax,eax
    jnz .r
    mov eax,PWE_EMPTY
    mov rcx,[rel g_n]
    test rcx,rcx
    jz .r
    mov eax,PWE_LONG
    cmp rcx,[rel g_ctx]
    ja .r
    mov [r14+ML_N],rcx
    mov [rbx+GR_NPROMPT],rcx
    mov rdi,[r14+ML_REC]                ; who chooses its tokens (gen_begin)
    mov rsi,[rel g_lhost]
    mov rdx,[rel g_probs]
    mov rcx,[rbx+GR_SEED]
    mov r8d,[rbx+GR_TEMP]
    mov r9d,[rbx+GR_TOP_P]
    mov rax,[rel g_fe]
    mov rax,[rax+FE_BEGIN]
    call call_es
    test eax,eax
    jz .chooses
    lea rcx,[rel s_no_sampling]
    cmp qword [rel g_lhost],0
    je .why
.chooses:
    xor eax,eax
    mov [rbx+GR_DONE],eax
    mov dword [rbx+GR_STATUS],GEN_OK
    mov [rbx+GR_NGEN],rax
    mov [rbx+GR_PREFILL_NS],rax
    mov [rbx+GR_DECODE_NS],rax
    mov [r14+ML_READ],rax
    mov [rbx+GR_CACHED],eax
    mov [r14+ML_LPN],eax
    mov dword [r14+ML_NEW],1
    mov [r14+ML_NGEN],rax
    mov [r14+ML_DECODE],rax
    mov [r14+ML_CANCEL],eax
    mov [r14+ML_FULL],eax
    mov r15,[rel g_ids]
    mov rax,[r14+ML_IDS]
    mov [rel g_ids],rax
    call send_prompt
    mov rdi,[r14+ML_REC]
    mov esi,1                           ; what the tools' schemas had to give up
    mov r12d,WT_NOTES
    call send_told
    mov [rel g_ids],r15
    mov rcx,[rel g_ctx]                 ; the answer ends at max_tokens or when the context is full (gen_begin)
    sub rcx,[r14+ML_N]
    inc rcx
    mov rax,[rbx+GR_MAX_TOKENS]
    xor edx,edx
    cmp rax,rcx
    seta dl
    cmova rax,rcx
    mov [r14+ML_FULL],edx
    mov [r14+ML_MAX],rax
    call plat_clock_ns
    mov [r14+ML_T0],rax
    inc qword [rel g_came]
    mov rax,[rel g_came]
    mov [r14+ML_CAME],rax
    mov [r14+ML_REQ],rbx
    mov dword [r14+ML_STATE],ML_READS
    call mg_open
    xor eax,eax
.r: mov r15d,eax                        ; the slot has what it needs of the record, or nothing of the request stays
    call rq_end
    test r15d,r15d
    jz .taken
    mov rbx,r14
    call rq_slot_end
.taken:
    mov eax,r15d
.back:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.why:
    mov [rbx+GR_ERRMSG],rcx
    mov eax,PWE_FIELD
    jmp .r

; many_cancel(edi = slot)
many_cancel:
    call ml_of
    mov dword [rax+ML_CANCEL],1
    ret

; many_prompt(edi = slot): its request ends once its prompt is read (max_tokens 0)
many_prompt:
    call ml_of
    mov qword [rax+ML_MAX],0
    mov dword [rax+ML_FULL],0
    ret

; ml_end(rbx = slot's record, r12d = GS_*, ecx = GEN_*): its request is over
ml_end:
    mov rdx,[rbx+ML_REQ]
    mov [rdx+GR_STATUS],ecx
    mov eax,r12d
    mov [rdx+GR_STOP],rax
    mov rax,[rbx+ML_NGEN]
    mov [rdx+GR_NGEN],rax
    mov rax,[rbx+ML_DECODE]
    mov [rdx+GR_DECODE_NS],rax
    mov dword [rdx+GR_DONE],1
    cmp r12d,GS_LENGTH
    jne .not_full
    cmp dword [rbx+ML_FULL],0
    je .not_full
    mov dword [rdx+GR_WSTOP],PWS_CTX_FULL   ; its length was the context's
.not_full:
    mov dword [rbx+ML_STATE],ML_FREE
    mov qword [rbx+ML_REQ],0
    mov dword [rbx+ML_OVER],1           ; (many_step: the pass at hand still counts its guesses)
    ret

; ml_send(rbx = a slot that writes): the token it chose to its client, as engine_step sends one; or its end
ml_send:
    push r12
    push r13
    sub rsp,8
    mov r13d,[rbx+ML_TOK]
    mov r12d,GS_CANCELLED
    mov ecx,GEN_NOT_FINITE
    cmp r13d,-1
    je .odd
    mov ecx,GEN_FAILED
    cmp r13d,TOK_FAILED
    je .end
    mov r12d,GS_LENGTH
    cmp qword [rbx+ML_MAX],0
    je .ok_end
    mov r12d,GS_STOP
    mov rax,[rel g_fe]
    mov rcx,[rax+FE_DATA]
    cmp r13d,[rcx+FI_EOS1]
    je .ok_end
    cmp r13d,[rcx+FI_EOS2]
    je .ok_end
    mov ecx,[rbx+ML_LPN]
    test ecx,ecx
    jz .told
    mov rdx,[rbx+ML_LP]
    mov r8,[rbx+ML_REQ]
    mov rdi,[r8+GR_CTX]
    mov esi,WT_LOGPROBS
    call [r8+GR_RESULT]
.told:
    mov rdi,[rbx+ML_REC]
    xor esi,esi                         ; what it adds to a call of a tool
    mov r12d,WT_CALL
    push rbx
    mov rbx,[rbx+ML_REQ]
    call send_told
    pop rbx
    mov rax,[rel g_fe]
    mov edi,r13d
    call [rax+FE_PIECE]
    mov rsi,rax
    mov r8,rax                          ; (and as the model wrote them: the same, no template's filter here)
    mov r9,rdx
    mov r10,[rbx+ML_REQ]
    mov rdi,[r10+GR_CTX]
    mov ecx,r13d
    call [r10+GR_EMIT]
    mov r12d,GS_CANCELLED
    test rax,rax
    jnz .ok_end
    inc qword [rbx+ML_NGEN]
    mov rax,[rbx+ML_NGEN]
    mov r12d,GS_LENGTH
    cmp rax,[rbx+ML_MAX]
    jb .r
.ok_end:
    mov ecx,GEN_OK
.end:
    call ml_end
.r: add rsp,8
    pop r13
    pop r12
    ret
.odd:
    call engine_odd                     ; (prove.inc; keeps ecx)
    jmp .end

; ml_choose(rbx = a slot's record, edi = its row in the pass, eax = the GPU's own choice): ML_TOK
ml_choose:
    push r12
    push r13
    sub rsp,8
    mov r12d,edi
    mov r13d,eax
    mov rdi,[rbx+ML_REC]
    cmp dword [rdi+FR_HOST],0
    jne .look
    test r13d,r13d                      ; (choose looks at the logits behind the GPU's own 0)
    jnz .has
.look:
    mov edi,r12d                        ; its logits
    mov rax,[rel g_ms]
    mov rax,[rax+MS_SHOW]
    call call_es
    mov rdi,[rbx+ML_REC]
    mov eax,r13d
    call choose
    mov r13d,eax
    mov dword [rbx+ML_LPN],0
    mov rdi,[rbx+ML_REC]
    cmp dword [rdi+FR_LP],0
    je .back
    cmp eax,-1
    je .back
    cmp eax,TOK_FAILED
    je .back
    mov esi,eax                         ; its log-probabilities now: the next request's logits take the place of these
    mov rax,[rel g_fe]
    mov rax,[rax+FE_LOGPROBS]
    call call_es
    cmp edx,ML_LP_MAX
    ja .back
    mov [rbx+ML_LPN],edx
    mov rdi,[rbx+ML_LP]
    mov rsi,rax
    mov ecx,edx
    rep movsb
.back:
    mov edi,-1
    mov rax,[rel g_ms]
    mov rax,[rax+MS_SHOW]
    call call_es
.has:
    mov [rbx+ML_TOK],r13d
    mov dword [rbx+ML_UNSENT],1
    add rsp,8
    pop r13
    pop r12
    ret

; many_step() -> eax: slots that still have a request.  Those that ended have GR_DONE
many_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,56                          ; [rsp] writers, +4 the piece's ids, +8 its slot's record, +16 clock, +24 busy, +28 rows
    ; ---- what was chosen goes out; who ends
    xor ebp,ebp
.out:
    mov edi,ebp
    call ml_of
    mov rbx,rax
    cmp dword [rbx+ML_STATE],ML_FREE
    je .out_n
    cmp dword [rbx+ML_CANCEL],0
    je .goes
    mov r12d,GS_CANCELLED
    mov ecx,GEN_OK
    call ml_end
    jmp .out_n
.goes:
    cmp dword [rbx+ML_STATE],ML_WRITES
    jne .out_n
    cmp dword [rbx+ML_UNSENT],0         ; (it waited: nothing new)
    je .out_n
    mov dword [rbx+ML_UNSENT],0
    call ml_send
.out_n:
    inc ebp
    cmp ebp,[rel g_nslots]
    jb .out
    ; ---- the pass: the writers' rows, the prompt that came first
    xor eax,eax
    mov [rsp],rax
    mov [rsp+8],rax
    mov [rsp+24],eax
    mov r15,[rel g_ms]
    mov r12,-1                          ; came
    xor ebp,ebp
.who:
    mov edi,ebp
    call ml_of
    mov ecx,[rax+ML_STATE]
    cmp ecx,ML_FREE
    je .who_n
    inc dword [rsp+24]
    cmp ecx,ML_WRITES
    jne .reads
    mov ecx,[rsp]
    inc dword [rsp]
    mov rdx,[r15+MS_ROW]
    mov [rdx+rcx*4],ebp
    mov rdx,[r15+MS_TOK]
    mov r8d,[rax+ML_TOK]
    mov [rdx+rcx*4],r8d
    jmp .who_n
.reads:
    cmp r12,[rax+ML_CAME]
    jbe .who_n
    mov r12,[rax+ML_CAME]
    mov [rsp+8],rax
    mov r13d,ebp
.who_n:
    inc ebp
    cmp ebp,[rel g_nslots]
    jb .who
    cmp dword [rsp+24],0
    je .idle
    mov rbx,[rsp+8]
    test rbx,rbx
    jz .piece
    cmp dword [rbx+ML_NEW],0            ; a new one: its slot's cache is empty, or begins as its owner's last prompt there did
    je .size
    mov dword [rbx+ML_NEW],0
    mov edi,r13d
    mov rax,[r15+MS_SELECT]
    call call_es
    mov rdi,[rbx+ML_REQ]
    mov rsi,[rbx+ML_IDS]
    mov rdx,[rbx+ML_N]
    call prompt_start
    mov [rbx+ML_READ],rax
.size:
    mov rcx,[rbx+ML_N]
    sub rcx,[rbx+ML_READ]
    cmp dword [rsp],0
    je .alone
    cmp rcx,MANY_PIECE
    jbe .beside
    xor dword [rel g_turn],1            ; more than one piece: turns, the prompt's and theirs
    jz .theirs
    mov edi,ecx
    mov rax,[r15+MS_TURN]
    call call_es
    mov dword [rsp],0
    jmp .is
.theirs:
    xor eax,eax
    jmp .is
.beside:
    mov dword [rel g_turn],0
    mov edi,ecx
    mov esi,MANY_PIECE
    mov rax,[r15+MS_PIECE]
    call call_es
    test eax,eax
    jnz .is
    mov rcx,[rbx+ML_N]                  ; (one that can't be read beside others: they wait for a pass)
    sub rcx,[rbx+ML_READ]
    mov dword [rsp],0
.alone:
    mov eax,MANY_ALONE
    cmp rcx,rax
    cmovb eax,ecx
.is:
    mov [rsp+4],eax
.piece:
    mov eax,[rsp+4]
    mov rdx,[r15+MS_PC_N]
    mov [rdx],eax
    test eax,eax
    jz .run
    mov rcx,[rbx+ML_READ]
    mov rdx,[rbx+ML_IDS]
    lea rdx,[rdx+rcx*4]
    mov r8,[r15+MS_PC_IDS]
    mov [r8],rdx
    add rcx,rax
    xor eax,eax
    cmp rcx,[rbx+ML_N]
    sete al
    mov rdx,[r15+MS_PC_END]
    mov [rdx],eax
    mov rdx,[r15+MS_PC_SLOT]
    mov [rdx],r13d
.run:
    mov edi,[rsp]                       ; and what is guessed behind the writers' tokens (many_guess.inc)
    xor esi,esi
    cmp [rsp+4],esi
    setne sil
    call mg_add
    mov [rsp+28],eax                    ; rows
    call plat_clock_ns
    mov [rsp+16],rax
    mov byte [rel g_lost],0
    mov edi,[rsp+28]
    mov rax,[r15+MS_STEP]
    call call_es
    mov r12d,eax                        ; -1: nobody in it has a token
    call plat_clock_ns
    mov r14,rax
    sub rax,[rsp+16]
    mov [rsp+16],rax
    ; ---- each writer's next token
    xor ebp,ebp
.tok:
    cmp ebp,[rsp]
    jae .toks
    lea rdx,[rel mg_who]
    mov edi,[rdx+rbp*4]
    call ml_of
    mov rbx,rax
    mov rax,[rsp+16]
    add [rbx+ML_DECODE],rax
    mov dword [rbx+ML_TOK],TOK_FAILED
    mov dword [rbx+ML_UNSENT],1
    test r12d,r12d
    jnz .tok_n
    lea rcx,[rel mg_first]
    mov edi,[rcx+rbp*4]
    mov rdx,[r15+MS_OUT]
    mov eax,[rdx+rdi*4]
    call ml_choose
    call mg_more
.tok_n:
    inc ebp
    jmp .tok
.toks:
    ; ---- and the prompt's: further, or its first one
    mov ecx,[rsp+4]
    test ecx,ecx
    jz .done
    mov rbx,[rsp+8]
    add [rbx+ML_READ],rcx
    test r12d,r12d
    jz .read
    mov dword [rbx+ML_TOK],TOK_FAILED
    mov dword [rbx+ML_UNSENT],1
    mov dword [rbx+ML_STATE],ML_WRITES
    jmp .done
.read:
    mov rax,[rbx+ML_READ]
    cmp rax,[rbx+ML_N]
    jb .done
    mov edi,[rsp]
    mov rdx,[r15+MS_OUT]
    mov eax,[rdx+rdi*4]
    call ml_choose
    mov dword [rbx+ML_STATE],ML_WRITES
    call plat_clock_ns
    sub rax,[rbx+ML_T0]
    mov rdx,[rbx+ML_REQ]
    mov [rdx+GR_PREFILL_NS],rax
.done:
    mov eax,[rsp+24]
    jmp .r
.idle:
    xor eax,eax
.r: mov [rsp+24],eax
    xor ebp,ebp                         ; whose request is over: the one end of a slot
.over:
    mov edi,ebp
    call ml_of
    mov rbx,rax
    cmp dword [rbx+ML_OVER],0
    je .over_n
    call rq_slot_end
.over_n:
    inc ebp
    cmp ebp,[rel g_nslots]
    jb .over
    mov eax,[rsp+24]
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .data
align 8
g_ms:           dq 0                    ; the runtime's ops_slots, functions among them
g_nslots:       dd 1
g_turn:         dd 0                    ; 1: the last pass was a prompt's alone, while others wait to write
section .bss
alignb 8
g_came:         resq 1
g_many:         resb ML_SIZE * MANY_MAX
section .text
%include "many_guess.inc"
