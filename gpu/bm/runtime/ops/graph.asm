; ============================================================================
; runtime/ops/graph.asm - the op runtime's recorder (ops.inc): op calls in,
; launches out, through the kernel pack's table and the backend's encoder.
;
; Each op call becomes the launch(es) of one pack row: the first row of the
; op whose weight type, weight layout, mode, B class, family, condition and
; predicate match. Activation formats are settled here, not in the program:
; a producer of an op the pack lists in pack_hold_ops (a norm that can also
; write Q8_1, a batched SwiGLU that can write the GEMM's int8 form, ...) is
; held until its consumer is recorded and then emitted in the row that
; writes the form the consumer's row reads; when no row writes it, a
; conversion row (OP_QUANT) is inserted. Shared scratch forms belong to one
; activation at a time. An op that a pack row fuses with the next op
; (PE_FUSE) is held until the next call: if a fused row matches the pair it
; runs as one launch, else alone.
;
; Nothing here is NVIDIA's: launch slots, launch descriptors, chains and
; submits are the encoder's (encoders/qmd3.asm: enc_*).
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "cards.inc"

%ifdef OPS_SLOTS
%define MAX_ACTS        448             ; (slots.inc: a view a row)
%else
%define MAX_ACTS        192
%endif
%define CBUF_BYTES      768

; act record
%define AC_VA           0
%define AC_F32          8               ; u32 1: f32 values valid
%define AC_PEND         12              ; u32 1: a held producer (AC_OPA)
%define AC_OPA          16
%define AC_SIZE         (16 + OPA_SIZE)

extern pack_table, pack_table_end, pack_hold_ops
extern ops_lost, ops_lose, g_nviews
%ifdef OPS_SLOTS
extern f35n_fast
%endif
extern enc_maybe_split, enc_init, enc_upload_code, enc_begin, enc_slot, enc_end, enc_run, enc_flush
extern enc_reset, ops_qmd, enc_row_cfg, enc_row_pf, enc_row_op

global ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record, ops_end
global ops_run, ops_flush, ops_ctx, ops_mode, ops_many, ops_err, ops_short, ops_reset_acts, ops_reset
%ifdef OPS_SLOTS
global ops_act_wrote, ops_has_f32, ops_want_f32, ops_take, ops_again, ops_dyn_n
extern enc_again
%endif
global ops_act_set, ops_acts_keep, ops_settle, ops_share_q81, ops_row_in, ops_refused, g_own_q8e

; Lanes (OPS_LANES: the sm86 pack's engines).  The calls between two OP_LANEs are in one
; lane: 0 the graph's, 1 and 2 two branches that need nothing of each other, which the
; encoder lets run side by side (encoders/qmd3_forks.inc).  Lane 2 has the second half of
; FMT_Q8E's scratch, which the pack makes twice as large for it.  A call keeps the lane it
; was made in, also when its launch goes out later.  A profile times one launch after the
; other: no lanes then.
%ifdef OPS_LANES
extern enc_lane, enc_forks, enc_prof_buf, x_q8e_n
%ifdef OPS_SLOTS
extern enc_side, hl_lane, hl_lane_bytes
global ops_lane, ops_side_part, ops_side_q8e
%endif
global ops_lanes_off
%endif

section .text

; ops_init(rsi = staging VA) -> rax 0 | -1
ops_init:
    mov dword [rel g_nacts],0
    cmp dword [rel ops_ctx+OC_MAX_CHUNK],0      ; (prog.asm rows_max)
    jne .rows
    mov dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK
.rows:
    jmp enc_init

ops_upload_code:
    jmp enc_upload_code

; ops_reset(): the persistent graphs are recorded again
ops_reset:
    jmp enc_reset

; ops_reset_acts(): no activation handles (a program's are made again)
ops_reset_acts:
    mov dword [rel g_nacts],0
    ret

; ops_act(rdi = f32 VA) -> eax = handle (f32 valid)
ops_act:
    mov eax,[rel g_nacts]
    cmp eax,MAX_ACTS
    jae .full
    inc dword [rel g_nacts]
    imul rcx,rax,AC_SIZE
    lea rdx,[rel g_acts]
    add rdx,rcx
    mov [rdx+AC_VA],rdi
    mov dword [rdx+AC_F32],1
    mov dword [rdx+AC_PEND],0
    ret
.full:
    mov dword [rel ops_err],1
    xor eax,eax
    ret

; ops_act_set(edi = handle, rsi = f32 VA): the handle's buffer from now on
ops_act_set:
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    mov [rcx+rax+AC_VA],rsi
.r: ret

; ops_acts_keep(edi = count): the handles from count on are gone, and with them the views (prog.asm view_of), which come after all others
ops_acts_keep:
    cmp edi,[rel g_nacts]
    jae .r
    mov [rel g_nacts],edi
    mov dword [rel g_nviews],0
.r: ret

; ops_act_va(edi = handle) -> rax = f32 VA (NO_ACT: 0)
ops_act_va:
    xor eax,eax
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    mov rax,[rcx+rax+AC_VA]
.r: ret

; ops_begin(rdi = graph record, esi = GK_*, edx = 1 dynamic | 0 persistent)
; with OC_B / OC_START already set for the graph
ops_begin:
%ifdef OPS_SLOTS
    add [rel ops_dyn_n],edx             ; (dynamic graphs recorded: each is written over the one before)
%endif
%ifdef OPS_LANES
    call lane_home
%endif
    mov dword [rel g_pending],0
    mov dword [rel g_own_q81],-1
    mov dword [rel g_own_f16p],-1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
    mov dword [rel g_own_q8x],-1
    mov dword [rel g_own_q8e],-1
    ; nothing held, every activation's f32 form valid
    xor ecx,ecx
.l: cmp ecx,[rel g_nacts]
    jae .e
    imul rax,rcx,AC_SIZE
    lea r8,[rel g_acts]
    mov dword [r8+rax+AC_PEND],0
    mov dword [r8+rax+AC_F32],1
    inc ecx
    jmp .l
.e:
%ifndef OPS_LANES
    jmp enc_begin
%else
    push rdx
    push rdi
    call enc_begin
    pop rdi
    pop rdx
    mov dword [rel g_lane],0
    mov dword [rel g_call_lane],0
    mov dword [rel g_own_q8e2],-1
    xor eax,eax
    cmp qword [rel enc_prof_buf],0
    jne .lanes
%ifdef LANES_BW
    extern g_fam_turn
    cmp qword [rel g_fam_turn],0        ; (a card in confidential mode runs a graph as one chain: enc_turn)
    jne .lanes
    extern g_card
    cmp dword [rel g_card],CARD_PRO4500 ; the card that has run branches, an RTX PRO 4500, or a test
    je .ran
    cmp dword [rel g_card],CARD_SPARK   ; (a DGX Spark's GPU, under test neither: its own engine has none, and the launches of both
    je .lanes                           ; are compared: gpu/arm64/tests/engine_test.py)
    test dword [rel ops_mode],PM_XTEST | PM_FTEST
    jz .lanes
.ran:
%endif
    mov ecx,[rel ops_lanes_off]         ; 1: a chunk's graph has none, 2: none has
    add ecx,edx
    cmp ecx,2
    jae .lanes
    inc eax
.lanes:
    mov [rel g_lanes_ok],eax
    ret

; lane_call(rdi = OP_LANE's OPA) -> rax 0.  Lanes 3 and 4 are 1 and 2 on Blackwell alone (LANES_BW): branches that
; no other card has run side by side
lane_call:
    xor eax,eax
    cmp dword [rel g_lanes_ok],0
    je .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,2
    jbe .known
%ifndef LANES_BW
    ret
%endif
    sub ecx,2
    mov [rdi+OPA_M],ecx
.known:
%ifdef OPS_SLOTS
    cmp dword [rel enc_side],0          ; (the lanes are requests': a model's own branches are one after the other)
    jne .r
%endif
    mov eax,[rdi+OPA_M]
    mov [rel g_lane],eax
    cmp eax,2
    jne .z
    cmp dword [rel enc_lane],2          ; its half of the scratch: nothing of it is anyone's
    je .own
    mov eax,[rel x_q8e_n]
    shr eax,1
    mov rcx,[rel ops_ctx+OC_Q8E]
    add rcx,rax
    mov [rel g_q8e2],rcx
    shr eax,3
    mov rcx,[rel ops_ctx+OC_Q8E_XS]
    add rcx,rax
    mov [rel g_q8e2+8],rcx
    mov rcx,[rel ops_ctx+OC_Q8E_XSUM]
    add rcx,rax
    mov [rel g_q8e2+16],rcx
    mov dword [rel g_own_q8e2],-1
    jmp .z
.own:
    mov dword [rel g_own_q8e],-1
.z: xor eax,eax
.r: ret

; lane_home(): the scratch's addresses are the first lane's.  A recording that ended early, wherever it was, leaves those of
; its lane, so whoever begins a graph (ops_begin) or takes the addresses as the whole's (slots.inc sl_side_on) asks for it; nobody
; who gives up has to.  Keeps all but rax, rcx
global lane_home
lane_home:
    xor eax,eax
; lane_go(eax = the lane of the launches from here on): its scratch with it
lane_go:
    mov ecx,[rel enc_lane]
    cmp eax,ecx
    je .r
    mov [rel enc_lane],eax
    test eax,eax
    jz .s
    mov dword [rel enc_forks],1
.s:
%ifdef OPS_SLOTS
    cmp dword [rel enc_side],0          ; (a request's: its part of the scratch)
    jne .side
%endif
    cmp eax,2
    je .swap
    cmp ecx,2
    jne .r
.swap:
    %macro LANE_XCHG 3                  ; register, two words
    mov %1,[rel %2]
    xchg %1,[rel %3]
    mov [rel %2],%1
    %endmacro
    LANE_XCHG           rax, ops_ctx+OC_Q8E, g_q8e2
    LANE_XCHG           rax, ops_ctx+OC_Q8E_XS, g_q8e2+8
    LANE_XCHG           rax, ops_ctx+OC_Q8E_XSUM, g_q8e2+16
    LANE_XCHG           eax, g_own_q8e, g_own_q8e2
.r: ret
%ifdef OPS_SLOTS
.side:
    sub eax,1
    adc eax,0                           ; (0: the graph's own, from the start)
    mov ecx,[rel hl_lane_bytes]
    imul ecx,eax
    mov [rel hl_lane],ecx
    mov ecx,[rel ops_side_part]
    imul rax,rcx
    mov rcx,rax
    add rax,[rel ops_side_q8e]
    mov [rel ops_ctx+OC_Q8E],rax
    shr rcx,3                           ; (a scale and a sum, 4 bytes each, for 32 of its bytes)
    mov rax,[rel ops_side_q8e+8]
    add rax,rcx
    mov [rel ops_ctx+OC_Q8E_XS],rax
    add rcx,[rel ops_side_q8e+16]
    mov [rel ops_ctx+OC_Q8E_XSUM],rcx
    ret
%endif
%endif

; ---------------------------------------------------------------------------
; ops_record(rdi = OPA) -> rax 0 | -1 (no pack row, or out of slots: ops_err)
; ---------------------------------------------------------------------------
ops_record:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
%ifdef OPS_LANES
    cmp dword [r12+OPA_OP],OP_LANE
    jne .call
    call lane_call
    jmp .ret
.call:
    mov eax,[rel g_lane]
    mov [r12+OPA_LANE],eax
%else
    xor eax,eax
    cmp dword [r12+OPA_OP],OP_LANE
    je .ret
%endif
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    ; a held producer that reads what this op writes goes out first
    mov rdi,r12
    call flush_readers
    test rax,rax
    jnz .fail
    ; a call held for fusion: one fused row for the pair, or alone
    cmp dword [rel g_pending],0
    je .nopend
    mov dword [rel g_pending],0
    mov eax,[rel g_fopa+OPA_ROWS]       ; the held call's rows pick its rows
    mov [rel ops_ctx+OC_B],eax
%ifdef OPS_LANES
    mov eax,[rel g_fopa+OPA_LANE]
    mov [rel g_call_lane],eax
%endif
    lea rdi,[rel g_fopa]
    xor esi,esi
    mov edx,[r12+OPA_OP]
    mov rcx,r12
    call select
    test rax,rax
    jz .alone
    mov r13,rax
    lea rdi,[rel g_fopa]
    mov rsi,r13
    call ready_inputs
    test rax,rax
    jnz .fail
    mov rdi,r13
    lea rsi,[rel g_fopa]
    mov rdx,r12
    call emit
    jmp .ret
.alone:
    lea rdi,[rel g_fopa]
    call record_one
    test rax,rax
    jnz .fail
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
.nopend:
%ifdef OPS_LANES
    mov eax,[r12+OPA_LANE]
    mov [rel g_call_lane],eax
%endif
    ; an op the pack may fuse with the next: held
    mov rdi,r12
    call fusable
    test eax,eax
    jz .one
    lea rdi,[rel g_fopa]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov dword [rel g_pending],1
    xor eax,eax
    jmp .ret
.one:
    mov rdi,r12
    call record_one
    jmp .ret
.fail:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; record_one(rdi = OPA) -> rax 0 | -1: held (a producer the pack may write
; in several forms) or emitted in its row with its inputs ready
record_one:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov ecx,[r12+OPA_OP]
    mov eax,1                           ; (a bit an op: OP_COUNT is under 64)
    shl rax,cl
    test [rel pack_hold_ops],rax
    jnz .hold
.now:
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .nosel
    mov r13,rax
    mov rdi,r12
    mov rsi,r13
    call ready_inputs
    test rax,rax
    jnz .fail
    mov rdi,r13
    mov rsi,r12
    xor edx,edx
    call emit
    jmp .ret
.hold:
    mov rdi,r12
    call ready_side_inputs              ; its own inputs as they are now
    test rax,rax
    jnz .fail
    mov edi,[r12+OPA_OUT]
    call act_ptr
    test rax,rax
    jz .nosel
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .h_ok
    mov edi,[r12+OPA_OUT]               ; a held producer nobody read
    call flush_pending
    test rax,rax
    jnz .fail
.h_ok:
    ; its IN in the form its default row reads, now (not when emitted)
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .nosel
    mov rdi,r12
    mov rsi,rax
    call ready_inputs
    test rax,rax
    jnz .fail
    lea rdi,[rbx+AC_OPA]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov dword [rbx+AC_PEND],1
    mov dword [rbx+AC_F32],0
    mov edi,[r12+OPA_OUT]
    call disown
    xor eax,eax
    jmp .ret
.nosel:
    mov eax,[r12+OPA_OP]
    shl eax,8
    or eax,2
    mov [rel ops_err],eax
    lea rdi,[rel ops_refused]
    mov rsi,r12
    mov ecx,OPA_SIZE
    rep movsb
.fail:
    mov rax,-1
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; fusable(rdi = OPA) -> eax 1 when a row of its op fuses with a next op
fusable:
    push rbx
    push r12
    mov r12,rdi
    lea rbx,[rel pack_table]
.l: lea rax,[rel pack_table_end]
    cmp rbx,rax
    jae .no
    mov eax,[r12+OPA_OP]
    cmp [rbx+PE_OP],eax
    jne .n
    cmp dword [rbx+PE_FUSE],0
    je .n
    mov rdi,r12
    mov rsi,rbx
    call row_base_match
    test eax,eax
    jnz .r
.n: add rbx,PE_SIZE
    jmp .l
.no:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; flush_readers(rdi = OPA): held producers that read an activation this op
; writes are emitted first (in their default form)
flush_readers:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    xor r13d,r13d
.l: cmp r13d,[rel g_nacts]
    jae .ok
    imul rbx,r13,AC_SIZE
    lea rax,[rel g_acts]
    add rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .n
    ; does the held producer read any output of this op?
    xor r14d,r14d
.s: cmp r14d,OPA_NACT
    jae .n
    mov rdi,r12
    mov esi,r14d
    call slot_is_out
    test eax,eax
    jz .s_n
    mov rdi,r12
    mov esi,r14d
    call act_slot
    cmp eax,NO_ACT
    je .s_n
    mov ecx,eax
    lea rdi,[rbx+AC_OPA]
    call opa_reads
    test eax,eax
    jz .s_n
    mov edi,r13d
    call flush_pending
    test rax,rax
    jnz .r
    jmp .n
.s_n:
    inc r14d
    jmp .s
.n: inc r13d
    jmp .l
.ok:
    xor eax,eax
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret

; act_slot(rdi = OPA, esi = slot 0..7) -> eax = handle
act_slot:
    cmp esi,3
    jae .x
    mov eax,[rdi+OPA_IN+rsi*4]
    ret
.x: mov eax,[rdi+OPA_A3+rsi*4-12]
    ret

; slot_is_out(rdi = OPA, esi = slot) -> eax 1 when the op writes it
slot_is_out:
    mov eax,[rdi+OPA_OP]
    cmp eax,OP_COUNT
    jae .no
    lea rcx,[rel out_slots]
    movzx eax,byte [rcx+rax]
    bt eax,esi
    setc al
    movzx eax,al
    ret
.no:
    xor eax,eax
    ret

; opa_reads(rdi = OPA, ecx = handle) -> eax 1 when a non-output slot holds it
opa_reads:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,ecx
    xor ebx,ebx
.l: cmp ebx,OPA_NACT
    jae .no
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jnz .n
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,r13d
    je .yes
.n: inc ebx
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

; ready_inputs(rdi = OPA, rsi = row) -> rax 0 | -1: IN in the form the row
; reads; every other input slot f32 (held producers emitted)
ready_inputs:
%ifdef LANES_BW                         ; who owns the scratch depends on the lane: the call's, from here on.  A held producer
    push rdi                            ; goes out in its own, and then the input is looked at once more
    push rsi
    sub rsp,8
.lane:
    mov eax,[rel g_call_lane]
    call lane_go
    mov rdi,[rsp+16]
    mov rsi,[rsp+8]
    call .form
    test rax,rax
    jnz .lr
    mov ecx,[rel g_call_lane]
    cmp ecx,[rel enc_lane]
    jne .lane
.lr:
    add rsp,24
    ret
.form:
%endif
    push rbx
    push r12
    mov r12,rdi
    mov rbx,rsi
    call ready_side_inputs
    test rax,rax
    jnz .r
    mov edx,[rbx+PE_IN_FMT]
    test edx,edx
    jz .ok
    mov edi,[r12+OPA_IN]
    cmp edi,NO_ACT
    je .ok
    mov esi,edx
    mov edx,[r12+OPA_K]
    call ensure_fmt
    jmp .r
.ok:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; ready_side_inputs(rdi = OPA) -> rax 0 | -1: input slots other than IN
; f32 (a held producer there is emitted in its default form)
ready_side_inputs:
    push rbx
    push r12
    mov r12,rdi
    mov edi,[r12+OPA_OUT]
    cmp dword [r12+OPA_OP],OP_NORM_ADD  ; (reads its OUT too: f32, or an error)
    je .io
    mov edi,[r12+OPA_A3]                ; (its A3)
    cmp dword [r12+OPA_OP],OP_NORM_MIX
    jne .in
.io:
    mov esi,FMT_F32
    mov edx,[r12+OPA_K]
    call ensure_fmt
    test rax,rax
    jnz .r
.in:
    mov ebx,1
.l: cmp ebx,OPA_NACT
    jae .ok
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jnz .n
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,NO_ACT
    je .n
    mov edi,eax
    call flush_pending
    test rax,rax
    jnz .r
.n: inc ebx
    jmp .l
.ok:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; act_ptr(edi = handle) -> rax = record or 0
act_ptr:
    xor eax,eax
    cmp edi,[rel g_nacts]
    jae .r
    mov eax,edi
    imul rax,rax,AC_SIZE
    lea rcx,[rel g_acts]
    add rax,rcx
.r: ret

; disown(edi = handle): its scratch forms are stale
disown:
    cmp [rel g_own_q81],edi
    jne .a
    mov dword [rel g_own_q81],-1
.a: cmp [rel g_own_f16p],edi
    jne .b
    mov dword [rel g_own_f16p],-1
.b: cmp [rel g_own_q8b],edi
    jne .c
    mov dword [rel g_own_q8b],-1
.c: cmp [rel g_own_q8s],edi
    jne .d
    mov dword [rel g_own_q8s],-1
.d: cmp [rel g_own_q8x],edi
    jne .e
    mov dword [rel g_own_q8x],-1
.e: cmp [rel g_own_q8e],edi
    jne .f
    mov dword [rel g_own_q8e],-1
.f: ret

%ifdef OPS_SLOTS
; ops_act_wrote(edi = handle): its float32 values were written behind its back (through views)
ops_act_wrote:
    call act_ptr
    test rax,rax
    jz disown
    mov dword [rax+AC_F32],1
    jmp disown

; ops_take(edi = handle, rsi = room for a call) -> eax 1: its held producer, which has no row that
; writes float32, is the caller's to record now (its rows apart); 0: there is none such
ops_take:
    push rbx
    push r12
    sub rsp,8
    mov r12,rsi
    call act_ptr
    test rax,rax
    jz .no
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .no
    lea rdi,[rbx+AC_OPA]
    mov esi,FMT_F32
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jnz .no
    mov dword [rbx+AC_PEND],0
    lea rsi,[rbx+AC_OPA]
    mov rdi,r12
    mov ecx,OPA_SIZE
    rep movsb
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: add rsp,8
    pop r12
    pop rbx
    ret

ops_again:
    cmp dword [rel ops_lost],0
    jne ops_no
    jmp enc_again

; ops_want_f32(edi = handle, edx = row length) -> rax 0 | -1: its float32 values, for OC_B rows (a
; held producer goes out in a row that writes them, not in its default one)
ops_want_f32:
    mov esi,FMT_F32
    jmp ensure_fmt

; ops_has_f32(edi = handle) -> eax 1 | 0
ops_has_f32:
    mov esi,FMT_F32
%endif
; has_fmt(edi = handle, esi = FMT_*) -> eax 1 | 0
has_fmt:
    cmp esi,FMT_F32
    jne .q81
    call act_ptr
    test rax,rax
    jz .r
    mov eax,[rax+AC_F32]
.r: ret
.q81:
    xor eax,eax
    cmp esi,FMT_Q8_1
    jne .f16
    cmp [rel g_own_q81],edi
    sete al
    ret
.f16:
    cmp esi,FMT_F16P
    jne .q8
    cmp [rel g_own_f16p],edi
    sete al
    ret
.q8:
    cmp esi,FMT_Q8
    jne .q8s
    cmp [rel g_own_q8b],edi
    sete al
    ret
.q8s:
    cmp esi,FMT_Q8S
    jne .q8x
    cmp [rel g_own_q8s],edi
    jne .no
    cmp [rel g_own_q8b],edi
    sete al
    ret
.q8x:
    cmp esi,FMT_Q8XS
    jne .q8e
    cmp [rel g_own_q8x],edi
    sete al
    ret
.q8e:
    cmp esi,FMT_Q8E
    jne .no
    cmp [rel g_own_q8e],edi
    sete al
.no:
    ret

; ---------------------------------------------------------------------------
; ensure_fmt(edi = handle, esi = FMT_*, edx = row length) -> rax 0 | -1
; A held producer is emitted in the row that writes the form (or the form a
; conversion reads); otherwise a conversion row is inserted.
; ---------------------------------------------------------------------------
ensure_fmt:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,OPA_SIZE
    mov r12d,edi
    mov r13d,esi
    mov r15d,edx
    mov edi,r12d
    call act_ptr
    test rax,rax
    jz .err
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .have
    ; held producer: a row of it that writes the form?
    lea rdi,[rbx+AC_OPA]
    mov esi,r13d
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .via_conv
    mov dword [rbx+AC_PEND],0
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    xor edx,edx
    call emit
    jmp .ret
.via_conv:
    mov rdi,rsp
    call conv_row                       ; rax = OP_QUANT row writing r13d
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
    jmp .conv
.have:
    mov edi,r12d
    mov esi,r13d
    call has_fmt
    test eax,eax
    jnz .ok
    mov rdi,rsp
    call conv_row
    test rax,rax
    jz .err
    mov r14,rax
    mov edi,r12d
    mov esi,[r14+PE_IN_FMT]
    mov edx,r15d
    call ensure_fmt
    test rax,rax
    jnz .ret
.conv:
    mov rdi,r14
    mov rsi,rsp
    xor edx,edx
    call emit
    jmp .ret
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov eax,r13d
    shl eax,8
    or eax,3
    mov [rel ops_err],eax
    mov rax,-1
.ret:
    add rsp,OPA_SIZE
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; conv_row(rdi = room for a call, r12d = handle, r13d = form wanted, r15d = row length)
; -> rax = the first OP_QUANT row writing it for this graph's B and family whose
; condition holds, the conversion's call in rdi's room
conv_row:
    push rbx
    push r14
    mov r14,rdi
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    mov dword [r14+OPA_OP],OP_QUANT
    mov dword [r14+OPA_WT],WT_NONE
    mov [r14+OPA_IN],r12d
    mov [r14+OPA_OUT],r12d
    mov dword [r14+OPA_IN2],NO_ACT
    mov dword [r14+OPA_A3],NO_ACT
    mov dword [r14+OPA_A3+4],NO_ACT
    mov dword [r14+OPA_A3+8],NO_ACT
    mov dword [r14+OPA_A3+12],NO_ACT
    mov dword [r14+OPA_A3+16],NO_ACT
    mov [r14+OPA_M],r15d
    mov [r14+OPA_K],r15d
    mov eax,[rel ops_ctx+OC_B]
    mov [r14+OPA_ROWS],eax
%ifdef OPS_LANES
    mov eax,[rel g_call_lane]
    mov [r14+OPA_LANE],eax
%endif
    lea rbx,[rel pack_table]
.l: lea rcx,[rel pack_table_end]
    cmp rbx,rcx
    jae .none
    cmp dword [rbx+PE_OP],OP_QUANT
    jne .n
    test [rbx+PE_OUT_FMT],r13d
    jz .n
    mov ecx,[rel ops_mode]
%ifdef OPS_SLOTS
    or ecx,[rel ops_rows_x]
%endif
    test [rbx+PE_MODE],ecx
    jz .n
    call bclass_fam_ok
    test eax,eax
    jz .n
    mov rax,[rbx+PE_PRED]
    test rax,rax
    jz .r
    mov rdi,r14
    lea rsi,[rel ops_ctx]
    xor edx,edx
    call rax
    test eax,eax
    jz .n
.r: mov rax,rbx
    pop r14
    pop rbx
    ret
.n: add rbx,PE_SIZE
    jmp .l
.none:
    xor eax,eax
    pop r14
    pop rbx
    ret

; bclass_fam_ok(rbx = row) -> eax 1 when its B class and family fit
bclass_fam_ok:
    mov ecx,PB_MANY
    cmp dword [rel ops_many],0          ; a one-row chunk recorded as a batch
    jne .many
    cmp dword [rel ops_ctx+OC_B],1
    ja .b
    mov ecx,PB_ONE
    jmp .b
.many:
    ; exact mode: a one-row chunk takes the one-row rows too, where the
    ; table lists them first (the GEMVs on the chunk's weights, its prompt
    ; rows: the same steps per (row, token) as the GEMMs, at a GEMV's cost)
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .b
    mov ecx,PB_ONE | PB_MANY
.b: test [rbx+PE_BCLASS],ecx
    jz .no
    mov ecx,[rbx+PE_FAM]
    test ecx,ecx
    jz .yes
    cmp ecx,[rel ops_ctx+OC_FAM]
    jne .no
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; flush_pending(edi = handle) -> rax 0 | -1: a held producer in the first
; row of its op (its default form)
flush_pending:
    push rbx
    call act_ptr
    test rax,rax
    jz .z
    mov rbx,rax
    cmp dword [rbx+AC_PEND],0
    je .z
    mov dword [rbx+AC_PEND],0
    lea rdi,[rbx+AC_OPA]
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    test rax,rax
    jz .bad
    mov rdi,rax
    lea rsi,[rbx+AC_OPA]
    xor edx,edx
    call emit
    pop rbx
    ret
.z: xor eax,eax
    pop rbx
    ret
.bad:
    mov dword [rel ops_err],4
    mov rax,-1
    pop rbx
    ret

; ---------------------------------------------------------------------------
; select(rdi = OPA, esi = form the row must write or 0, edx = op the row
; must fuse with or 0, rcx = that op's call or 0) -> rax = row or 0
; ---------------------------------------------------------------------------
select:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push qword [rel ops_ctx+OC_B]       ; B classes go by this call's rows
    mov r12,rdi
%ifdef OPS_SLOTS
    push qword [rel ops_mode]           ; (slots.inc: what goes by row, in exact mode's rows)
    call ops_by_row
%endif
    mov eax,[r12+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    mov r13d,esi
    mov r14d,edx
    mov r15,rcx
    lea rbx,[rel pack_table]
.l: lea rax,[rel pack_table_end]
    cmp rbx,rax
    jae .none
    mov eax,[r12+OPA_OP]
    cmp [rbx+PE_OP],eax
    jne .n
    cmp [rbx+PE_FUSE],r14d
    jne .n
    test r13d,r13d
    jz .fmt_ok
    test [rbx+PE_OUT_FMT],r13d
    jz .n
.fmt_ok:
    mov rdi,r12
    mov rsi,rbx
    call row_base_match
    test eax,eax
    jz .n
    mov rdi,r12
    call feat_ok
    jnz .n
    mov rdi,r15
    call feat_ok
    jnz .n
    mov rax,[rbx+PE_PRED]
    test rax,rax
    jz .r
    mov rdi,r12
    lea rsi,[rel ops_ctx]
    mov rdx,r15
    call rax
    test eax,eax
    jnz .r
.n: add rbx,PE_SIZE
    jmp .l
.none:
%ifdef OPS_SLOTS
    mov ecx,r13d                        ; no exact row for the file's form of a matrix: fast mode's own (not for a
    or ecx,r14d                         ; form or a pair that exact rows alone make here)
    jnz .no_row
    mov eax,[rsp]
    lea rbx,[rel pack_table]
    cmp eax,[rel ops_mode]
    mov [rel ops_mode],eax
    jne .l
.no_row:
%endif
    xor ebx,ebx
.r: mov rax,rbx
%ifdef OPS_SLOTS
    pop rcx
    mov [rel ops_mode],ecx
%endif
    pop qword [rel ops_ctx+OC_B]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef OPS_SLOTS
; ops_by_row(r12 = OPA): ops_mode for the call, where a pass has rows of several requests in fast mode
; (ops_rows_x): products, norms and activations take exact mode's rows, whose kernels are for any
; number of tokens and give each the same bytes in any company.  A form that only fast rows read (the
; attention's) is still theirs, and so is a call that no exact row takes.  Keeps the registers but rax, r8
ops_by_row:
    mov r8d,[rel ops_rows_x]
    test r8d,r8d
    jz .r
    mov eax,[r12+OPA_OP]
    cmp eax,OP_QUANT
    je .both
    cmp eax,OP_NORM
    je .x
    cmp eax,OP_MATMUL
    je .mm
    cmp eax,OP_SWIGLU
    jne .r
.x: mov [rel ops_mode],r8d
.r: ret
%ifdef SL_PLANT_FORM                    ; (a test's: test_slots_kernels.py has to find it)
.mm equ .x
%else
.mm:                                    ; (its input was written in the form of a prompt's tiles alone, by a call of fast mode's own: only
    push rcx                            ; fast rows read that, and nothing makes another form of it)
    push rdi
    mov rdi,r12                         ; (nor where fast mode's own rows read a matrix once for them all: fast35n_rows.inc)
    call f35n_fast
    test eax,eax
    jnz .fast
    mov edi,[r12+OPA_IN]
    call act_ptr
    test rax,rax
    jz .mx
    cmp dword [rax+AC_PEND],0
    jne .mx
    cmp dword [rax+AC_F32],0
    jne .mx
    cmp [rel g_own_q8e],edi
    je .mx
    cmp [rel g_own_q8x],edi
    jne .mx
.fast:
    pop rdi
    pop rcx
    ret
.mx:
    pop rdi
    pop rcx
    jmp .x
%endif
.both:
    or [rel ops_mode],r8d
    ret
%endif

; ops_row_in(rdi = OPA, esi = PM_* modes) -> rax: a row for the call in these modes, or
; 0 (why ops_mode has none: ops_err stays)
ops_row_in:
    push qword [rel ops_mode]
    mov [rel ops_mode],esi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call select
    pop rcx
    mov [rel ops_mode],ecx
    ret

; feat_ok(rdi = OPA or 0, rbx = row) -> ZF: the row can do what the call asks
; for beyond its op (PM_WINDOW ..)
feat_ok:
    xor ecx,ecx
    test rdi,rdi
    jz .t
    mov eax,[rdi+OPA_OP]
    cmp eax,OP_ATTENTION
    je .att
    cmp eax,OP_MOE_ROUTE
    je .moe
    cmp eax,OP_MOE_GLU
    jne .t
.moe:
    mov edx,[rdi+MOA_FLAGS]             ; (bit 0 alone: every row's)
    shr edx,1
    or edx,[rdi+MOA_ACT]
    or edx,[rdi+MOA_SUM]
    jnz .moex
    cmp qword [rdi+MOA_BIAS],0          ; (MOA_BG)
    jne .moex
    cmp eax,OP_MOE_GLU
    jne .t
    cmp qword [rdi+OPA_W1],0            ; no gate
    jne .t
.moex:
    or ecx,PM_MOEX
    jmp .t
.att:
    cmp dword [rdi+ATA_WINDOW],0
    je .sink
    or ecx,PM_WINDOW
.sink:
    cmp qword [rdi+ATA_SINK],0
    je .t
    or ecx,PM_SINK
.t: mov eax,[rbx+PE_MODE]
    not eax
    test eax,ecx
    ret

; row_base_match(rdi = OPA, rsi = row) -> eax 1 when mode, weight type,
; layout, B class, family and condition fit (not the op, form or predicate)
row_base_match:
    push rbx
    mov rbx,rsi
    mov ecx,[rel ops_mode]
    test [rbx+PE_MODE],ecx
    jz .no
    mov ecx,[rbx+PE_WT]
    cmp ecx,WT_ANY
    je .wt_ok
    cmp ecx,[rdi+OPA_WT]
    jne .no
.wt_ok:
    mov ecx,[rbx+PE_LAYOUT]
    cmp ecx,LAY_ANY
    je .lay_ok
    cmp dword [rdi+OPA_WT],WT_NONE
    je .lay_ok
    cmp ecx,[rdi+OPA_WLAY]
    jne .no
.lay_ok:
    call bclass_fam_ok
    test eax,eax
    jz .no
    mov r10d,[rdi+OPA_K]
    mov ecx,[rbx+PE_COND]
    cmp ecx,PC_ANY
    je .yes
    cmp ecx,PC_K_GE_4096
    jne .c2
    cmp r10d,4096
    jae .yes
    jmp .no
.c2:
    cmp ecx,PC_K_LT_4096
    jne .c3
    cmp r10d,4096
    jb .yes
    jmp .no
.c3:
    mov edx,r10d
    shr edx,8
    and edx,1
    cmp ecx,PC_KSB_EVEN
    jne .c4
    test edx,edx
    jz .yes
    jmp .no
.c4:
    cmp ecx,PC_KSB_ODD
    jne .no
    test edx,edx
    jnz .yes
.no:
    xor eax,eax
    pop rbx
    ret
.yes:
    mov eax,1
    pop rbx
    ret

; ---------------------------------------------------------------------------
; emit(rdi = row, rsi = OPA, rdx = second OPA of a fused row or 0) -> rax 0
; | -1: the row's launch(es) into the current graph, its forms noted
; ---------------------------------------------------------------------------
emit:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rdi
    mov r14,rdx
    push qword [rel ops_ctx+OC_B]
    mov eax,[rsi+OPA_ROWS]
    mov [rel ops_ctx+OC_B],eax
    ; the record's copy, with its activations' VAs
    lea rdi,[rel e_opa]
    mov ecx,OPA_SIZE
    rep movsb
    lea r12,[rel e_opa]
%ifdef OPS_LANES
    mov eax,[r12+OPA_LANE]
    call lane_go
%endif
    mov rdi,r12
    call resolve_vas
    mov eax,[rbx+PE_OUT_FMT]
    and eax,0xff
    mov [r12+OPA_FMT],eax
    test r14,r14
    jz .slots
    lea rdi,[rel e_opa2]
    mov rsi,r14
    mov ecx,OPA_SIZE
    rep movsb
    lea r14,[rel e_opa2]
    mov rdi,r14
    call resolve_vas
    call pair2_fmt
    mov [r14+OPA_FMT],eax
.slots:
    mov edi,[rbx+PE_SLOTS]
    test edi,edi
    jnz .s1
    mov edi,1
.s1:
    mov r13d,edi
    call enc_slot
    test rax,rax
    jz .full
    mov r15,rax                         ; its first QMD
    ; constant banks zeroed: no argument of an earlier launch survives
    mov rdi,r15
    mov ebp,r13d
.z: lea rdi,[rdi+256]
    xor eax,eax
    mov ecx,CBUF_BYTES / 8
    rep stosq
    dec ebp
    jnz .z
    mov eax,[rbx+PE_CFG]
    mov [rel enc_row_cfg],eax
    mov eax,[rbx+PE_PF]
    mov [rel enc_row_pf],eax
    mov eax,[rbx+PE_OP]
    mov [rel enc_row_op],eax
    mov rdi,r15
    mov rsi,[rbx+PE_KERNEL]
    mov edx,[rbx+PE_REGS]
    mov ecx,[rbx+PE_SMEM]
    mov r8d,[rbx+PE_BLOCK]
    call ops_qmd
    test rax,rax
    jnz .bad
    ; the row's constant bank and grid
    mov dword [rel ops_short],0
    lea rdi,[r15+256]
    mov rsi,r12
    lea rdx,[rel ops_ctx]
    mov rcx,r15
    mov r8,r14
    mov eax,[r12+OPA_STATE]
    add [rel ops_ctx+OC_STATE],rax
    call [rbx+PE_ARGS]
    mov rax,[rbx+PE_SHAPE]
    test rax,rax
    jz .noted
    mov rdi,r15
    mov rsi,r12
    mov edx,[rel ops_ctx+OC_B]
    lea rcx,[rel ops_ctx]
    call rax
.noted:
    mov eax,[r12+OPA_STATE]
    sub [rel ops_ctx+OC_STATE],rax
    mov dword [rel enc_row_cfg],0
    mov dword [rel enc_row_pf],0
    mov eax,[rel ops_short]             ; a further launch the row couldn't have: the
    test eax,eax                        ; graph would go on without it
    jnz .short
    ; forms: what the row wrote to OUT (and a fused pair's second OUT)
    mov rdi,r12
    mov esi,[rbx+PE_OUT_FMT]
    and esi,0xff
    mov edx,[rbx+PE_OP]
    call note_forms
    test r14,r14
    jz .done
    call pair2_fmt
    mov esi,eax
    mov rdi,r14
    mov edx,[r14+OPA_OP]
    call note_forms
.done:
    call enc_maybe_split                ; the GPU may start on what is recorded
    test eax,eax
    jnz .full
    jmp .ret
.short:
    mov ecx,[rbx+PE_OP]
    shl ecx,8
    or eax,ecx
    mov [rel ops_err],eax
    jmp .fail
.full:
    mov dword [rel ops_err],5
    jmp .fail
.bad:
    mov dword [rel ops_err],6
.fail:
    mov rax,-1
.ret:
    pop qword [rel ops_ctx+OC_B]
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; pair2_fmt(rbx = row) -> eax: the form a fused row writes to its pair's
; second OUT (FMT_PAIR2 in PE_OUT_FMT; FMT_F32 when the row names none)
pair2_fmt:
    mov eax,[rbx+PE_OUT_FMT]
    shr eax,8
    and eax,0xff
    jnz .r
    mov eax,FMT_F32
.r: ret

; resolve_vas(rdi = OPA): the VAs of its activation slots
resolve_vas:
    push rbx
    push r12
    mov r12,rdi
    mov edi,[r12+OPA_IN]
    call ops_act_va
    mov [r12+OPA_IN_VA],rax
    mov edi,[r12+OPA_IN2]
    call ops_act_va
    mov [r12+OPA_IN2_VA],rax
    mov edi,[r12+OPA_OUT]
    call ops_act_va
    mov [r12+OPA_OUT_VA],rax
    xor ebx,ebx
.l: mov edi,[r12+OPA_A3+rbx*4]
    call ops_act_va
    mov [r12+OPA_A3_VA+rbx*8],rax
    inc ebx
    cmp ebx,5
    jb .l
    pop r12
    pop rbx
    ret

; note_forms(rdi = OPA, esi = FMT_* written to OUT, edx = op): every output
; slot's f32 form valid (OUT: as the row says), scratch owners updated
note_forms:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    cmp r14d,OP_ARGMAX
    je .ret
    cmp r14d,OP_QUANT
    je .forms
    ; the other output slots (CONV_L2's k and v): f32, scratch stale
    mov ebx,3
.o: cmp ebx,OPA_NACT
    jae .out
    mov rdi,r12
    mov esi,ebx
    call slot_is_out
    test eax,eax
    jz .on
    mov rdi,r12
    mov esi,ebx
    call act_slot
    cmp eax,NO_ACT
    je .on
    mov edi,eax
    push rdi
    call disown
    pop rdi
    call act_ptr
    test rax,rax
    jz .on
    mov dword [rax+AC_F32],1
.on:
    inc ebx
    jmp .o
.out:
    cmp r14d,OP_CONV_L2
    jne .o2
    mov edi,[r12+OPA_IN2]               ; CONV_L2 writes k to A1
    cmp edi,NO_ACT
    je .o2
    push rdi
    call disown
    pop rdi
    call act_ptr
    test rax,rax
    jz .o2
    mov dword [rax+AC_F32],1
.o2:
    mov edi,[r12+OPA_OUT]
    cmp edi,NO_ACT
    je .ret
    call disown
    mov edi,[r12+OPA_OUT]
    call act_ptr
    test rax,rax
    jz .ret
    xor ecx,ecx
    test r13d,FMT_F32
    setnz cl
    mov [rax+AC_F32],ecx
.forms:
    mov edi,[r12+OPA_OUT]
    test r13d,FMT_Q8_1
    jz .f1
    mov [rel g_own_q81],edi
    mov dword [rel g_own_q8x],-1        ; (FMT_Q8XS: the same storage)
    cmp dword [rel ops_share_q81],0     ; (the Q8 rows' storage: theirs is gone)
    je .f1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
.f1:
    test r13d,FMT_F16P
    jz .f2
    mov [rel g_own_f16p],edi
.f2:
    test r13d,FMT_Q8
    jz .f3
    mov [rel g_own_q8b],edi
    mov dword [rel g_own_q8s],-1
    cmp dword [rel ops_share_q81],0
    je .f3
    mov dword [rel g_own_q81],-1
.f3:
    test r13d,FMT_Q8S
    jz .f4
    mov [rel g_own_q8s],edi
.f4:
    test r13d,FMT_Q8XS
    jz .f5
    mov [rel g_own_q8x],edi
    mov dword [rel g_own_q81],-1
.f5:
    test r13d,FMT_Q8E
    jz .ret
    mov [rel g_own_q8e],edi
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; ops_settle() -> rax 0 | -1: the call held for fusion and the held producers
; out, every activation's f32 form valid and no scratch form owned: the
; activations' buffers may change now (ops_act_set)
; ---------------------------------------------------------------------------
; ops_as_chunk(eax = 1: the graph's one row is a chunk of a prompt and takes the rows for many, as the prompt's others do; 0: it takes
; those for one) -> rax 0 | -1.  The only writer of ops_many (tests/security/rules/settings.py): a call that is held chooses its kernel
; when it goes out, so what was asked for under the old setting goes out before the new one stands
; ops_as_before(): the setting without that, behind a recording that has ended.  Keeps the registers
; ops_drop(): behind a recording that failed: what it still holds is nobody's, and the next one doesn't begin with it (acts_mode settles
; before ops_begin does its work).  Keeps the registers
; ---------------------------------------------------------------------------
global ops_as_chunk, ops_as_before, ops_drop
ops_as_chunk:
    cmp eax,[rel ops_many]
    je .same
    push rax
    call ops_settle
    pop rcx
    test rax,rax
    jnz .r                              ; (the graph is given up: ops_drop)
    mov [rel ops_many],ecx
.r: ret
.same:
    xor eax,eax
    ret
ops_drop:
    push rax
    push rcx
    mov dword [rel g_pending],0
    lea rax,[rel g_acts]
    mov ecx,[rel g_nacts]
.l: dec ecx
    js .d
    mov dword [rax+AC_PEND],0
    add rax,AC_SIZE
    jmp .l
.d: pop rcx
    pop rax
ops_as_before:
    mov dword [rel ops_many],0
    ret

; ---------------------------------------------------------------------------
ops_settle:
    push rbx
    push r12
    sub rsp,8
    cmp dword [rel g_pending],0
    je .fl0
    mov dword [rel g_pending],0
    lea rdi,[rel g_fopa]
    call record_one
    test rax,rax
    jnz .ret
.fl0:
    xor r12d,r12d
.fl:
    cmp r12d,[rel g_nacts]
    jae .flushed
    mov edi,r12d
    call flush_pending
    test rax,rax
    jnz .ret
    inc r12d
    jmp .fl
.flushed:
    mov dword [rel g_own_q81],-1
    mov dword [rel g_own_f16p],-1
    mov dword [rel g_own_q8b],-1
    mov dword [rel g_own_q8s],-1
    mov dword [rel g_own_q8x],-1
    mov dword [rel g_own_q8e],-1
    xor eax,eax
.ret:
    add rsp,8
    pop r12
    pop rbx
    ret

; ops_end() -> rax 0 | -1: ops_settle, then the encoder's graph end
ops_end:
    cmp dword [rel ops_lost],0
    jne ops_no
    sub rsp,8
    call ops_settle
    test rax,rax
    jnz .ret
    mov edi,[rel ops_watch]             ; (prog.asm do_op: TIE_XSTOP's op)
    cmp edi,NO_ACT
    je .end
    mov dword [rel ops_watch],NO_ACT
    call act_ptr
    test rax,rax
    jz .end
    mov eax,[rax+AC_F32]
    mov [rel ops_kept],eax
.end:
    call enc_end
.ret:
    add rsp,8
    ret

; ops_run(rdi = graph) -> eax 1 done | 0 timeout
ops_run:
    cmp dword [rel ops_lost],0
    jne ops_none
    sub rsp,8
    call enc_run
    test eax,eax
    jnz .r
    call ops_lose                       ; (also where nobody asks)
    xor eax,eax
.r: add rsp,8
    ret
ops_no:                                 ; (the GPU has work whose end wasn't seen: prog.asm ops_lost)
    mov dword [rel ops_err],14
    mov rax,-1
    ret
ops_none:
    xor eax,eax
    ret

section .data
align 4
global ops_watch, ops_kept
ops_watch:  dd NO_ACT                   ; an activation: at its graph's end, whether its
ops_kept:   dd 0                        ; f32 values were written, or another form alone
section .text

ops_flush:
    cmp dword [rel ops_lost],0
    jne ops_none
    jmp enc_flush

section .rodata
; the activation slots each op writes (bit n: slot n; 0 IN, 1 IN2, 2 OUT,
; 3.. A3..)
out_slots:
    db 0                ; -
    db 1 << 2           ; EMBED
    db 1 << 2           ; NORM
    db 1 << 2           ; MATMUL
    db 1 << 2           ; ROPE_KV
    db 1 << 2           ; ATTENTION
    db 1 << 2           ; SWIGLU
    db 0                ; ARGMAX
    db 1 << 2           ; LAST_ROW
    db 0                ; QUANT
    db (1 << 2) | (1 << 1) | (1 << 3)   ; CONV_L2: q, k, v
    db (1 << 2) | (1 << 6)  ; DELTA (A6: a pack's scratch, Qwen4's)
    db 1 << 2           ; GATED_NORM
    db (1 << 2) | (1 << 3)  ; FFN_GLU: out, scratch
    db 1 << 2           ; MOE_ROUTE
    db (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)    ; MOE_GLU: out, scratch A3 .. A5
    db 1 << 2           ; GATE_ADD
    db 1 << 2           ; SCALE
    db 1 << 2           ; NORM_ADD
    db 1 << 2           ; SOFTCAP
    db 1 << 2           ; HC_PRE
    db 1 << 2           ; HC_ACT
    db 1 << 2           ; HC_MIX
    db 1 << 2           ; HC_ADD
    db 1 << 2           ; PLE_ROWS
    db (1 << 2) | (1 << 4) | (1 << 5)   ; PLE_MIX: the streams; A4, A5 its scratch
    db (1 << 2) | (1 << 3)  ; QSA_INDEX: the kept blocks; A3 the scores
    db 1 << 2           ; GEGLU
    db 1 << 2           ; ADD_BIAS
    db 1 << 2           ; NORM_MUL
    db 1 << 2           ; SGATE
    db (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) ; RES_MIX: the states, a mix a query
    db 1 << 2           ; CONV_SSM
    db (1 << 2) | (1 << 3)  ; SSM_SCAN: out; A3 the steps and decays
    db 1 << 2           ; SSM_NORM
    db 1 << 2           ; RELU2
    db 1 << 2           ; ADDTO
    db 1 << 2           ; COPY
    db 1 << 2           ; HC_CAT
    db (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)    ; NORM_MIX: out, the stream A3 (read too), A4, A5
    db 0                ; LANE
    db (1 << 2) | (1 << 3)  ; RES_CTL: out; A3 u
    db 1 << 2           ; CONV_RES
    db 1 << 2           ; HEADS
    db 1 << 2           ; ATTN_REL
    db 1 << 2           ; PLE_IN
    db 1 << 2           ; PLE_GATE
    db 1 << 2           ; STEER
    times OP_COUNT - ($ - out_slots) db 0

section .data
align 4
ops_mode:       dd PM_FAST
%ifdef OPS_SLOTS
global ops_rows_x
ops_rows_x:     dd 0                    ; slots.inc: PM_* that calls by row take in this pass, 0: ops_mode's
%endif
ops_many:       dd 0                    ; 1: B = 1 takes the B > 1 rows (pack_tail_batch)
ops_share_q81:  dd 0                    ; 1: FMT_Q8_1 is kept in FMT_Q8's storage (pack_forms)

section .bss
%ifdef OPS_SLOTS
alignb 4
ops_dyn_n:      resd 1
%endif
alignb 64
ops_ctx:        resb OC_SIZE
g_acts:         resb MAX_ACTS * AC_SIZE
alignb 16
%ifdef OPS_LANES
%ifdef LANES_BW                         ; (Blackwell: written tokens alone)
section .data
align 4
ops_lanes_off:  dd 1
section .bss
alignb 16
%else
ops_lanes_off:  resd 1                  ; 1: in a prompt's chunk every launch after the one before it, 2: always
%endif
g_lanes_ok:     resd 1                  ; the graph being recorded may have lanes
ops_lane:
g_lane:         resd 1                  ; the lane of the calls from here on
%ifdef OPS_SLOTS
ops_side_part:  resd 1                  ; slots.inc: a request's part of FMT_Q8E's scratch, bytes
alignb 8
ops_side_q8e:   resq 3                  ; ... and the first one, with its xs and xsum
%endif
g_call_lane:    resd 1                  ; ... of the call whose launches go out
g_own_q8e2:     resd 1                  ; the other half's g_own_q8e
alignb 8
g_q8e2:         resq 3                  ; the other half: rows, xs, xsum
%endif
e_opa:          resb OPA_SIZE
e_opa2:         resb OPA_SIZE
g_fopa:         resb OPA_SIZE
ops_refused:    resb OPA_SIZE           ; the call ops_err's cause 2 is about
alignb 8
g_nacts:        resd 1
g_pending:      resd 1
g_own_q81:      resd 1
g_own_f16p:     resd 1
g_own_q8b:      resd 1
g_own_q8s:      resd 1
g_own_q8x:      resd 1
g_own_q8e:      resd 1
ops_err:        resd 1
ops_short:      resd 1                  ; the call being emitted lacks a launch: why (q_new)
