; ============================================================================
; runtime/ops/pass.inc -- the pass's record: what one run of a graph answers with (included by prog.asm, for every backend)
;
; The GPU writes it, and whoever reads it can't see whether it did: a launch that isn't in the graph, or an answer that stays behind on the
; card, leaves what the pass before wrote.  So each word that a run has to write says PASS_NOBODY before it, "nobody has written this", and
; is looked at once behind it: PASS_NOBODY still there is a failure of the run (run_failed), and never a value.
;
;   the token     of the state block (pack_out_tok), of each request in a pass of several (SL_HEAD), of each lane of a draft
;   the looks     ST_LOOKS: a word for each launch of OP_FINITE in a graph, which writes ST_FIN only when it finds something
; ============================================================================
%define PASS_NOBODY     -2              ; no token (engine.asm TOK_FAILED), and nothing that a look writes

section .rodata
s_nobody:       db "ops: a pass ended and nobody had written its result: its request gets no answer", 10, 0

section .text
; pass_begin(rdi = a state block): its token's word, before the block goes to the GPU.  Clobbers rax
pass_begin:
    push rdi
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    pop rdi
    mov dword [rdi+rax],PASS_NOBODY
    ret

; pass_nobody(): there is none: as where a graph couldn't be run
pass_nobody:
    sub rsp,8
    lea rdi,[rel s_nobody]
    call say
    call run_failed
    add rsp,8
    ret
