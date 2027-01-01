; ============================================================================
; runtime/ops/prog.asm - the op runtime's program runner (README.md): one
; model engine for every family written as a graph program.
;
;   ops_entry(rdi = bm_env) reads the GGUF in memory, picks the program whose
;   arch list names its general.architecture, computes the program's scalars
;   from the metadata, uploads the tensors it reads (in the pack's layouts,
;   or the file's bytes in place), sizes the context, allocates its
;   activations, per-layer state and RoPE tables, records the decode graphs
;   and fills hal/llm_ops.inc's table (reset, encode, piece, prefill, head,
;   step, commit, info).
;   ops_probe(rdi = bm_env) answers, without the GPU, whether a program
;   serves the GGUF; a host runs another engine when none does.
;
; Graphs: "forward" runs the B rows of a chunk (B = 1: a decode step) and
; "head" turns the last row into logits and a token. A decode step is
; forward(1) + head, recorded once per pack regime (the pack's choices may
; change with the position: pack_regime) as a persistent graph; a prefill
; chunk is forward(B) (+ head when it is the last chunk), recorded at each
; run (its kernels and grids depend on B and the position).
;
; Nothing here is NVIDIA's or a family's: the encoder and the pack own the
; GPU side, the programs (families/*.asm) own the model.
; ============================================================================
bits 64
default rel

%include "ops.inc"
%include "cards.inc"
%include "ran.inc"
%include "../../../../shared/model_gate.inc"      ; what the gate found (GT_*, GR_*)

; bm_env (baremetal/qwen35/bm_qwen35_main.asm ENV_*)
%define QE_GGUF_BASE    0
%define QE_GGUF_SIZE    8
%define QE_GPU_ALLOC    16
%define QE_GPU_DMA      24
%define QE_GPU_SUBMIT   32
%define QE_GPU_WAIT     40
%define QE_GPU_QMD      48
%define QE_EMIT         56
%define QE_VRAM_FREE    152
%define QE_NET_POLL     160
%define QE_LLM_OPS      208
%define QE_MAX_SEQ      240             ; u64: a context the host asks for (0: sized here)
%define QE_HOST_COPIES  264             ; u64, 1: the computer has memory for copies of a running state (copies.inc)
%define QE_CARD         272             ; u64: the chip, and MiB of memory << 32 (0: unknown)
%define QE_GATED        280             ; u64: what the gate found in the model's file, and behind it in the table's (GT_*)
%define QE_SEQ_FIT      62              ; its bit: the number (0: none) comes from the host's user: as much of it as fits
%include "../../model_ops.inc"
%define LI_NAME         0
%define LI_ARCH         8
%define LI_CTX_POS      16
%define LI_CTX_MAX      24
%define LI_N_LAYERS     32
%define LI_N_EXPERTS    40
%define LI_IM_START     48
%define LI_IM_END       52
%define LI_THINK_S      56
%define LI_THINK_E      60
%define LI_FAMILY       64
%define LI_FLAGS        68
%define LI_SHORT        72
%define LI_WTS_MB       80
%define LI_KV_MB        88

; program header (opg.inc)
%define PH_FID          12
%define PH_TOK          16
%define PH_LAY          20
%define PH_NSTR         24
%define PH_STRTAB       28
%define PH_STRDAT       32
%define PH_NEXPR        36
%define PH_EXTAB        40
%define PH_EXDAT        44
%define PH_NSC          48
%define PH_SC           52
%define PH_NTE          56
%define PH_TE           60
%define PH_NTR          64
%define PH_TR           68
%define PH_NACT         72
%define PH_AC           76
%define PH_NST          80
%define PH_ST           84
%define PH_NRO          88
%define PH_RO           92
%define PH_NARCH        96
%define PH_ARCH         100
%define PH_GF           104
%define PH_GFLEN        108
%define PH_GH           112
%define PH_GHLEN        116
%define PH_CAP          120
%define PH_PERPOS       124
%define PH_RESERVE      128
%define PH_FLAGS        132
%define PH_SHORT        136
%define PH_SCRATCH      140
%define PH_TMASK        144             ; u32 per tensor decl: GGUF types served (0: any)
%define PH_EXT          148             ; u32 the extensions' offset (0: none): a count,
                                        ; then the RoPE extras' and row orders' offsets
%define EXT_RX          4               ; u32 per RoPE table: rot, freqs, factor (-1: none)
%define EXT_TX          8               ; u32 x 4 per tensor decl: perm kind, hd, rot, rows
%define EXT_REQ         12              ; u32 (a count of 3) the requirement's expression (-1: none)
%define EXT_TT          16              ; u32 (a count of 7) u32 per tensor decl: the types under test (0: none)
%define EXT_CACHE       20              ; ... the expression of a position's bytes in a layer (-1: none)
%define EXT_CHK         24              ; ... the check's expression (-1: none)
%define EXT_VIS         32              ; u32 x 2 (a count of 9) the visits' count and layer expressions
%define EXT_SHP         28              ; ... and u32 x 2 per tensor decl: weights per row, rows (-1: 1)

; field kinds
%define K_U32           1
%define K_F32           2
%define K_W0            3
%define K_W1            4
%define K_W2            5
%define K_TVA           6
%define K_ACT           7
%define K_STATE         8
%define K_ROPE          9

%define MAX_KV          1024
%define MG_NAME         128             ; mark_groups: a tensor name
%define MAX_T           4096
%define MAX_SC          128
%define MAX_ACT         64
%define MAX_ST          16
%ifdef OPS_SLOTS
%define MAX_VIEWS       256             ; (graph.asm MAX_ACTS has room for them)
%define REC_CALL        sl_record       ; slots.inc: ops_record, a pass's rows apart where they have to be
%else
%define MAX_VIEWS       64
%define REC_CALL        ops_record
%endif
%define MAX_RO          4
%define MAX_LAYERS      128
%define MAX_TDECL       64              ; tensor declarations tensor_rec remembers
%define HASH_BITS       13
%define ALLOC_SYS       (1 | 2 | 8)
%define ALLOC_BARVRAM   (2 | 8 | 16)
%include "../../cc/state.inc"            ; STATE_BYTES
%if ST_FIN + 4 > STATE_BYTES
%error "ST_FIN"
%endif
%define STAGE_BYTES     (16 << 20)
%define ROPE_CACHE_N    1024
%define MAX_ROPE        512             ; a RoPE table's dims (Gemma 4's heads)


extern ops_watch
extern ops_init, ops_upload_code, ops_act, ops_act_va, ops_begin, ops_record
extern ops_end, ops_run, ops_flush, ops_ctx, ops_err, ops_reset_acts, ops_reset
extern ops_as_chunk, ops_as_before, ops_drop, ops_act_set, ops_acts_keep, ops_settle, ops_share_q81, ops_row_in, ops_refused
extern pack_layouts, pack_layouts_end, pack_name, pack_regime, pack_state
extern pack_table, pack_table_end, pack_out_tok, pack_forms, pack_derive, pack_tail_batch, pack_ctx_max
extern ops_many
extern ops_mode, pack_derive_alt
%ifdef OPS_KEEP
extern pack_keep_of, pack_keep_add
%endif
extern prog_table, prog_table_end
extern tok_init, tok_encode, tok_piece, tok_special
extern init_rope_freqs, compute_rope_cs, log_f64

global ops_entry, ops_probe, ops_gguf_arch
global fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd, zero_dev
global ops_lost, ops_lose, g_nviews
extern enc_quiet
global fam_send, g_fam_send, g_fam_back ; (a host that does not own the GPU)
extern gpu_sm_count
global logits_va, vocab, g_env
global ops_ple_base, ops_ple_size, ops_run_ids, ops_failed_once
global ops_while, ops_next_ids, ops_next_at, ops_next_n, ops_look
global g_arch_buf, g_q35_mtp, ops_why, s_untested, s_fast_off, g_max_seq, g_ctx_fours
global temperature, ops_vocab, prog_gguf_meta, kv_find_typed, t_find, beside_q6, t_has_type, ops_dump_logits

section .text.entry
; ---------------------------------------------------------------------------
; ops_entry(rdi = bm_env) -> rax 0 (llm_ops filled); -1: something ran out,
; another start may do; -2: this file cannot run here in the mode asked for,
; rdx = why (a line)
; ---------------------------------------------------------------------------
ops_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov [rel g_load_rsp],rsp
    mov [rel g_env],rdi
    call card_name
    call gguf_index
    test rax,rax
    jnz .bad_gguf
    call pick_program
    test rax,rax
    jz .bad_arch
    mov [rel g_prog],rax
    lea rdi,[rel s_hello]
    call say
    mov rdi,[rel g_arch]
    call say
    lea rdi,[rel s_pack]
    call say
    lea rdi,[rel pack_name]
    call say
    lea rdi,[rel s_nl]
    call say
    call card_say
    mov rax,[rel g_prog]
    mov eax,[rax+PH_FID]
    mov [rel ops_ctx+OC_FAM],eax
    mov eax,[rel gpu_sm_count]
    mov [rel ops_ctx+OC_SMS],eax
    ; the tokenizer
    mov rax,[rel g_prog]
    mov edi,[rax+PH_TOK]
    call tok_init
    test rax,rax
    jnz .bad_tok
    ; scalars, tensors, weights
    call eval_scalars
    test rax,rax
    jnz .bad_meta
    call check_file
    test rax,rax
    jnz .bad_shape
    call q35_untried
    lea rdi,[rel s_q35_untried]
    dec eax                             ; 1 or 2
    cmp eax,2
    jb .file
    call q35_head
    lea rdi,[rel s_q35_head]
    test eax,eax
    jnz .file
    call gm_own_head
    lea rdi,[rel s_gm_head]
    test eax,eax
    jnz .file
%ifdef OPS_DRAFT
    call gm_mode                        ; (the experts' rows depend on it)
%endif
    call plan_tensors
    test rax,rax
    jnz .bad_tensor
    call mark_groups
    call steer_ask
    test rax,rax
    jnz .file
%ifdef OPS_MTP
    call dr_ask
%endif
%ifdef OPS_SLOTS
    call sl_ask
    call sl_head_rows
%endif
    call rows_max
%ifdef OPS_READ8
    extern r8_mode
    call der_bytes                      ; (the pack looks at each tensor's type there: r8_scan, which r8_mode asks)
    lea rdi,[rel s_k_dim]
    call meta_value
    mov ecx,0
    cmovnc ecx,eax
    mov rdi,[rel g_arch]
    mov esi,[rel g_card]
    xor edx,edx
    cmp qword [rel g_fam_send],0
    setne dl
    call r8_mode
%endif
    call size_context
%ifdef OPS_SLOTS
    call sl_tell
%endif
    call alloc_runtime
    test rax,rax
    jnz .oom
    call upload_weights
    test rax,rax
    jnz .oom
    mov eax,[rel fin_all]               ; a damaged file (finite.inc)
    or eax,[rel fin_n]
    jz .sound
    cmp dword [rel ops_any_weights],0
    je .damaged
.sound:
    call steer_upload
    test rax,rax
    jnz .oom
    call pfx_init
    call alloc_buffers
    test rax,rax
    jnz .oom
%ifdef OPS_MTP
    call dr_alloc
    test rax,rax
    jnz .oom
%endif
    call fin_find                       ; (behind dr_alloc: until then the program's halves are the draft block's)
    cmp qword [rel fin_for],0           ; a program whose prompts nobody could look at (finite.inc)
    je .unseen
    cmp dword [rel fin_act],NO_ACT
    je .unseen
%ifdef OPS_SLOTS
    call sl_alloc
%endif
    call derive_weights
    test rax,rax
    jnz .bad_graph
%ifdef OPS_KEEP
    call keep_rows
    test rax,rax
    jnz .bad_graph
%endif
    call special_ids
    mov rax,[rel g_chunk_max]
    mov [rel g_chunk_run],rax
%ifndef OPS_FAIL                        ; (the tests of that build count the operations of a prompt and of the decode graphs alone)
    call pc_check                       ; a prompt's kernels, at every length
    test rax,rax
    jnz .bad_graph
%endif
    ; the decode graphs
    xor edi,edi
    call record_decode
    test rax,rax
    jnz .bad_graph
    call steer_all
    test rax,rax
    jnz .file
%ifdef OPS_DRAFT
    call ck_alloc
%endif
%ifdef OPS_MTP
    cmp dword [rel dr_on],0
    je .no_draft
    lea rdi,[rel s_dr_on]
    call say
.no_draft:
%endif
    call ops_flush
%ifdef OPS_SLOTS
    call sl_check
%endif
    call lo_reset
    cmp dword [rel ops_lost],0          ; (at load, too: the weights' conversions, the first flush)
    jne .bad_lost
    ; llm_ops
    mov rax,[rel g_env]
    mov rbx,[rax+QE_LLM_OPS]
    test rbx,rbx
    jz .done
    lea rcx,[rel lo_reset]
    mov [rbx+LO_RESET],rcx
    lea rcx,[rel lo_encode]
    mov [rbx+LO_ENCODE],rcx
    lea rcx,[rel lo_piece]
    mov [rbx+LO_PIECE],rcx
    lea rcx,[rel lo_prefill]
    mov [rbx+LO_PREFILL],rcx
    lea rcx,[rel lo_head]
    mov [rbx+LO_HEAD],rcx
    lea rcx,[rel lo_step]
    mov [rbx+LO_STEP],rcx
    lea rcx,[rel lo_commit]
    mov [rbx+LO_COMMIT],rcx
    lea rcx,[rel lo_info]
    mov [rbx+LO_INFO],rcx
.done:
    lea rdi,[rel s_ready]
    call say
    xor eax,eax
    jmp .ret
.damaged:                               ; (fin_mark has said it)
    lea rbx,[rel fin_buf+5]             ; (after "ops: ")
    jmp .why
.unseen:
    lea rdi,[rel s_unseen]
    jmp .file
.bad_gguf:
    lea rdi,[rel s_bad_gguf]
    jmp .file
.bad_arch:
    lea rdi,[rel s_bad_arch]
    jmp .file
.bad_tok:
    lea rdi,[rel s_bad_tok]
    jmp .file
.bad_meta:
    lea rdi,[rel s_bad_meta]
.file:
    lea rbx,[rdi+5]                     ; (after "ops: ")
    jmp .fail
.bad_shape:
    lea rdi,[rel s_bad_shape]
    call say
    mov rdi,[rel g_miss]
    test rdi,rdi
    lea rax,[rel s_keys]
    cmovz rdi,rax
    call say
    lea rdi,[rel s_nl]
    lea rbx,[rel s_no_shape]
    jmp .fail
.bad_tensor:
    lea rdi,[rel s_bad_tensor]
    call say
    mov rdi,[rel g_miss]
    test rdi,rdi
    jz .bt_nl
    call say
.bt_nl:
    lea rdi,[rel s_nl]
    lea rbx,[rel s_no_tensor]
    jmp .fail
.oom:
    call say_oom
    xor ebx,ebx
    jmp .why
.bad_lost:                              ; (ops_lose has said it)
    xor ebx,ebx
    jmp .why
.bad_graph:
    cmp dword [rel ops_err],15          ; a tensor that an operation needs isn't in the file (do_op)
    je .bad_tensor
    cmp qword [rel g_oom],0             ; (not for want of a kernel)
    jne .oom
    xor ebx,ebx
    lea rdi,[rel s_full]
    cmp byte [rel ops_err],5            ; (nor for a kernel: enc_slot)
    je .fail
    call no_row_why
    mov rbx,rax
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_bad_end]
.fail:
    call say
.why:
    mov rdx,rbx
    cmp rbx,1                           ; no reason: -1, one: -2
    sbb rax,rax
    not rax
    lea rax,[rax-1]
.ret:
    mov qword [rel g_load_rsp],0
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (ops_why: a line a pack's predicate leaves when it refuses a call it has rows for)
; no_row_why() -> rax: why a graph could not be recorded, or 0 when it is not
; for want of a pack row (ops_err's low byte 2, 3: no row for a call, none for
; a form its input needs)
no_row_why:
    mov ecx,[rel ops_err]
    movzx eax,cl
    sub eax,2
    cmp eax,1
    ja .no
    shr ecx,8                           ; the call: a dense attention's
    cmp ecx,OP_ROPE_KV
    je .attn
    cmp ecx,OP_ATTENTION
    jne .mode
.attn:
    mov eax,[rel g_opa+OPA_OP]          ; (the pair is refused at either of the two)
    cmp eax,OP_ROPE_KV
    je .width
    cmp eax,OP_ATTENTION
    jne .mode
.width:
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN3
    jne .mode
    cmp dword [rel g_opa+ATA_HDIM],128
    je .mode
    mov esi,PM_FAST | PM_FTEST          ; fast mode has them: it is the mode, or no card
    lea rdi,[rel g_opa]                 ; has run them
    call .row_in
    test rax,rax
    jnz .mode
    lea rax,[rel s_no_heads]
    ret
.mode:
    mov rax,[rel ops_why]               ; the pack's own reason
    test rax,rax
    jnz .r
    test dword [rel ops_mode],PM_EXACT
    jz .fast
    lea rax,[rel s_no_exact]
    ret
.fast:
    cmp byte [rel ops_err],2
    jne .none
    mov esi,PM_FTEST
    lea rdi,[rel ops_refused]
    call .row_in
    test rax,rax
    lea rax,[rel s_fast_off]
    jnz .r
%ifdef CUT_FTEST                        ; (scripts/gpu/cut.py: the operations whose rows under test this image went without)
    mov ecx,[rel ops_refused+OPA_OP]
    mov rdx,CUT_FTEST
    bt rdx,rcx
    jc .r
%endif
.none:
    lea rax,[rel s_no_row]
.r: ret
.row_in:                                ; (a predicate may leave its own reason)
    push qword [rel ops_why]
    call ops_row_in
    pop qword [rel ops_why]
    ret
.no:
    xor eax,eax
    ret

; ---------------------------------------------------------------------------
; ops_probe(rdi = bm_env) -> rax 0: a program serves the GGUF (its
; architecture, every tensor it reads present, of a type it serves and the
; pack has a layout for); 1: none does; 2: none is for its architecture
; (Qwen3-Next); -1: not a GGUF this reads. Touches
; no GPU memory and says nothing: a host asks before it commits to the op
; runtime (main.asm: asm-llm-ops runs the file's engine when none does).
; Reads only bm_env's GGUF base and size, and what the gate found (QE_GATED).
; ---------------------------------------------------------------------------
ops_probe:
    push rbx
    mov [rel g_env],rdi
    call gguf_index
    test rax,rax
    jnz .bad
    call pick_program
    test rax,rax
    jz .no_arch
    mov [rel g_prog],rax
    mov qword [rel g_miss],0
    call eval_scalars                   ; a file whose keys and shapes contradict each other is for no
    test rax,rax                        ; engine: ops_entry refuses it with its line
    jnz .yes
    call check_file
    test rax,rax
    jnz .yes
    call q35_untried                    ; a kind that no card has run, or this one has: ours, and
    test eax,1                          ; ops_entry says what is wrong; the host's other engine
    jnz .yes                            ; does not get it, whatever its matrices' types are
    test eax,eax                        ; F32 ssm_alpha in another kind: that engine, as before
    jnz .no
    call plan_tensors
    test rax,rax
    jnz .no
.yes:
    xor eax,eax
    jmp .r
.no:
    mov eax,1
    jmp .r
.no_arch:                               ; none is for this architecture (Qwen3-Next)
    mov eax,2
    jmp .r
.bad:
    mov rax,-1
.r: pop rbx
    ret

; q35_untried() -> eax: 1 a Qwen3.5 file of a kind that no card, or not this one, has
; run in the mode asked for, and no test (TIE_FAST=t, TIE_EXACT=t): an MTP block
; (Ornith, Qwen3.8) but on a card that has run one (mtp_ran), or a number of query heads a KV head that is no power of two (the
; 27B files); in exact mode also more than four, a number of value heads that is no
; power of two, or ssm_alpha not Q8_0 (Q4_K where a card has run Ornith). 3: such a file that has run on this GPU
; (q35_ran), so ours or no engine's. 2: F32 ssm_alpha alone, in fast mode. 0: none of
; these. tie's gpu_check has the same rules, but for the GPU, which it can't know.
; A mixture of experts with F32 ssm_alpha is Qwen3.6-35B-A3B's kind: 0 on the GPUs that have
; run it (q36_ran), in either mode
q35_untried:
%ifdef AMD_OPS                          ; (what starts on the V710 its container asks cards.tsv before the card is touched: family.asm)
    xor eax,eax
    ret
%endif
    push rbx
    push r12
    push r13
    xor ebx,ebx
    test dword [rel ops_mode],PM_FTEST | PM_XTEST
    jnz .r
    mov rcx,[rel g_arch]
    mov rax,'qwen35mo'
    cmp [rcx],rax
    je .q
    cmp dword [rcx],'qwen'
    jne .r
    cmp word [rcx+4],'35'
    jne .r
    cmp byte [rcx+6],0
    jne .r
.q: lea rdi,[rel s_k_nkv]
    call meta_value
    jc .r
    mov r12d,eax
    test eax,eax
    jz .r
    lea rdi,[rel s_k_nh]
    call meta_value
    jc .r
    xor edx,edx
    div r12d
    mov r12d,eax                        ; query heads a KV head
    lea rdi,[rel s_alpha]               ; (the first layer is a DeltaNet one)
    mov esi,s_alpha_n
    call t_find
    mov r13d,WT_Q8_0
    test rax,rax
    jz .t
    mov r13d,[rax+TR_TYPE]
.t: lea rdi,[rel s_k_nextn]
    call meta_value
    jc .nomtp
    mov [rel g_q35_mtp],eax
    test eax,eax
    jz .nomtp
    call mtp_ran                        ; (a card that has run one asks what it asks of the same file without the block)
    test eax,eax
    jz .new
.nomtp:
    lea ecx,[r12-1]
    test ecx,r12d
    jnz .new
    call q36_ran
    test eax,eax
    jnz .r
    test dword [rel ops_mode],PM_EXACT
    jnz .exact
    cmp r13d,WT_F32
    jne .r
    mov ebx,2
    jmp .r
.exact:
    cmp r13d,WT_Q8_0
    je .alpha
    cmp r13d,WT_Q4_K                    ; (Ornith's: on the cards that gave the CPU's answers with it, mtp_ran)
    jne .yes
    cmp dword [rel g_q35_mtp],0
    je .yes
.alpha:
    mov rax,[rel g_arch]                ; (a mixture's groups of 8 have run)
    cmp byte [rax+6],0
    jne .hv
    cmp r12d,4
    ja .yes
.hv:
    lea rdi,[rel s_k_hv]
    call meta_value
    jc .r
    lea ecx,[rax-1]
    test ecx,eax
    jz .r
.yes:
    mov ebx,1
    jmp .r
.new:
    call q35_ran
    lea ebx,[rax*2+1]
.r: mov eax,ebx
    pop r13
    pop r12
    pop rbx
    ret

; q35_head() -> eax 1: exact mode was asked for, and the file's LM head is a Q4_K matrix of its own. The CPU
; engines read that as Q8_0 rows (docs/EXACT.md, "Load-time conversions"), and the pack has no kernel that makes them of this
; family's blocks: with the file's own rows the answers would be others. Fast mode has no such promise
q35_head:
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    jne .r
    lea rdi,[rel s_output]
    mov esi,s_output_n
    call t_find
    test rax,rax
    jz .r
    cmp dword [rax+TR_TYPE],WT_Q4_K
    mov rdi,rax
    mov eax,0
    jne .r
    mov esi,FAM_QWEN35
    call pack_derive_alt                ; (a pack that makes them; NVIDIA's has rows of four bits for it)
    cmp eax,LAY_Q8ROWS
    setne al
    movzx eax,al
.r: ret

; card_name(): g_card, before anything asks for it (cards.inc)
card_name:
    mov rax,[rel g_env]
    mov rax,[rax+QE_CARD]
    mov edx,eax                         ; the chip
    shr rax,32                          ; MiB
    mov dword [rel g_card],CARD_NONE
    lea rcx,[rel cards_known]
.l: cmp dword [rcx],0
    je .r
    cmp edx,[rcx+4]
    jne .n
    mov r8d,[rel gpu_sm_count]
    cmp r8d,[rcx+8]
    jne .n
    cmp eax,[rcx+12]
    jae .y
.n: add rcx,16
    jmp .l
.y: mov eax,[rcx]
    mov [rel g_card],eax
.r: ret
; card_say(): a card that the driver names and the list doesn't
card_say:
    cmp dword [rel g_card],CARD_NONE
    jne .r
    mov rax,[rel g_env]
    cmp qword [rax+QE_CARD],0
    je .r
    lea rdi,[rel s_card_new]
    call say
.r: ret
section .rodata
s_card_new:     db "ops: this GPU isn't one of the cards whose settings were measured: it takes those that every card of its generation takes", 10, 0
align 4
%macro CARD_ROW 4
    dd %1, %2, %3, %4
%endmacro
global cards_known
cards_known:    CARDS CARD_ROW
                dd 0
section .bss
alignb 4
global g_card
g_card:         resd 1                  ; the card's name, CARD_*
section .text

; gm_own_head() -> eax 1: a Gemma 4 file with an LM head of its own.  The program names the embedding as the head, so the file's
; would be left out without a word; every engine refuses such a file (shared/gguf.asm, aarch64/gguf.s, gpu/metal/prog.s check_file)
gm_own_head:
    mov rcx,[rel g_arch]
    cmp dword [rcx],'gemm'
    jne .no
    cmp word [rcx+4],'a4'
    jne .no
    lea rdi,[rel s_output]
    mov esi,s_output_n
    call t_find
    test rax,rax
    setne al
    movzx eax,al
    ret
.no:
    xor eax,eax
    ret

; q36_ran(r13d = ssm_alpha's type) -> eax 1: a mixture of experts with F32 ssm_alpha, on a GPU
; that has run Qwen3.6-35B-A3B
q36_ran:
    xor eax,eax
    cmp r13d,WT_F32
    jne .r
    mov rcx,[rel g_arch]
    cmp byte [rcx+6],'m'
    jne .r
    lea rcx,[rel ran_alpha]
    call ran_here
    setnz al
.r: ret

; ran_here(rcx = a pair of ran.inc's lists, the sm86 pack's and Blackwell's) -> ZF clear: the one of this pack has this card.  Clobbers rcx, rdx
ran_here:
    cmp dword [rel pack_name],'sm86'
    je .l
    cmp dword [rel pack_name],'sm12'
    jne .no
.skip:
    add rcx,4
    cmp dword [rcx-4],0
    jne .skip
.l: mov edx,[rcx]
    test edx,edx
    jz .r
    add rcx,4
    test edx,SMS_OPEN
    jz .any
    cmp qword [rel g_fam_send],0
    jne .l
.any:
    movzx edx,dx
    cmp edx,[rel gpu_sm_count]          ; (what may start: cards.inc)
    jne .l
    test edx,edx
.r: ret
.no:
    cmp eax,eax
    ret

; mtp_ran() -> eax 1: this card has run a dense file, or a mixture, with an MTP block of the kind that drafts take, in the mode asked for
section .rodata
align 4                                 ; (ran.inc: SMs, MTP_EXACT where the CPU's recorded answers came in exact mode, too, then 0)
mtp_dense:      RAN_MTP
                RAN_MTP120
mtp_moe:        RAN_MTP_MOE
                RAN_MTP_MOE120
section .text
mtp_ran:
%ifdef NULL_MODEL                       ; (a test without a GPU)
    mov eax,1
    ret
%endif
    xor eax,eax
    cmp qword [rel g_fam_send],0        ; (none in confidential mode)
    jne .r
    lea rcx,[rel mtp_dense]
    mov r8,[rel g_arch]
    cmp byte [r8+6],0
    je .in
    lea rcx,[rel mtp_moe]
.in:
    call ran_here
    jz .r
    test dword [rel ops_mode],PM_EXACT
    jz .yes
    test dword [rcx-4],MTP_EXACT
    jz .r
.yes:
    inc eax
.r: ret

; q35_ran(r12d = query heads a KV head, r13d = ssm_alpha's type) -> eax 1: this shape has
; run on this GPU in the mode asked for: Qwen3.8-27B's (6 query heads a KV head, 3 value
; heads a key head, with an MTP block or without) with a quantized ssm_alpha, on the cards of ran.inc's RAN_SIX_*
q35_ran:
    push rbx
    cmp r12d,6
    jne .no
    cmp r13d,WT_F32
    je .no
    lea rcx,[rel ran_six_fast]
    test dword [rel ops_mode],PM_EXACT
    jz .mode
    lea rcx,[rel ran_six_exact]
.mode:
    call ran_here
    jz .no
    lea rdi,[rel s_k_hk]
    call meta_value
    jc .no
    lea ebx,[rax+rax*2]
    lea rdi,[rel s_k_hv]
    call meta_value
    jc .no
    cmp eax,ebx
    jne .no
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; ops_gguf_arch() -> rax = the GGUF's general.architecture (NUL-terminated;
; after ops_probe or ops_entry read it), or 0
ops_gguf_arch:
    mov rax,[rel g_arch]
    ret

section .text
; ---------------------------------------------------------------------------
; The family's data path, through bm_env (fill_qmd also takes r10 = the
; constant bank's CPU pointer)
; ---------------------------------------------------------------------------
fam_alloc:                              ; (what failed, for say_oom)
    push rdi
    push rsi
    sub rsp,8
    mov rax,[rel g_env]
    call [rax+QE_GPU_ALLOC]
    add rsp,8
    pop rsi
    pop rdi
    test rax,rax
    jz .no
    test esi,ALLOC_SYS & 1
    jnz .r
    add [rel g_taken],rdi
.r: ret
.no:
    mov [rel g_oom],rdi
    mov [rel g_oom_flags],esi
    ret
; ops_lost: the GPU was given work whose end nobody saw: a wait ran out, or a copy.  It may still run, and write.  From
; then on nothing goes to it from here, for as long as this program runs: no launch, no copy, and no byte into memory that
; it may read.  Every request ends with an error, and the host ends this engine (engine.asm engine_lost)
fam_dma:                                ; -> eax 1 | 0
    cmp dword [rel ops_lost],0
    jne fam_no
    sub rsp,8
    mov rax,[rel g_env]
    call [rax+QE_GPU_DMA]
    jmp fam_seen
fam_submit:
    cmp dword [rel ops_lost],0
    jne fam_no
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_SUBMIT]
fam_wait:                               ; -> eax 1 | 0
    cmp dword [rel ops_lost],0
    jne fam_no
    sub rsp,8
    mov rax,[rel g_env]
    call [rax+QE_GPU_WAIT]
    lfence                              ; what the card wrote is read behind its word: a read of write-combined memory may run ahead of it
fam_seen:
    test eax,eax
    jnz .r
    call ops_lose
    xor eax,eax
.r: add rsp,8
    ret
fam_no:
    xor eax,eax
    ret
; ops_lose(): that has happened.  What is written before each pass goes elsewhere now, and is read there
ops_lose:
    cmp dword [rel ops_lost],0
    jne .r
    sub rsp,8
    mov dword [rel ops_lost],1
    mov dword [rel ops_failed],1
    mov dword [rel ops_failed_once],1
    lea rax,[rel lost_page]
    mov [rel ops_ctx+OC_STATE],rax
    add rax,0x1000
    mov [rel ops_ctx+OC_IDS],rax
    xor eax,eax
    mov [rel g_angles_va],rax
    lea rdi,[rel s_lost]
    call say
    add rsp,8
    mov rax,[rel g_load_rsp]            ; while the model is loaded: straight out of it.  (Its loops would go on writing into the
    test rax,rax                        ; staging buffer, which the copy may still be reading)
    jz .r
    mov rsp,rax
    jmp ops_entry.bad_lost
.r: ret
; fam_send(rdi = VA, rsi = bytes): the CPU wrote them, the GPU reads them after
; the next submit. Where the CPU writes the GPU's own memory (g_fam_send 0:
; every host but gpu/bm/cc) there is nothing to do
fam_send:
    cmp dword [rel ops_lost],0
    jne fam_no
    mov rax,[rel g_fam_send]
    test rax,rax
    jz .r
    jmp rax
.r: ret
fam_qmd:
    mov rax,[rel g_env]
    jmp [rax+QE_GPU_QMD]

say:                                    ; (rdi = NUL-terminated)
    push rbx
    mov rbx,rdi
.l: movzx eax,byte [rbx]
    test al,al
    jz .d
    mov rcx,[rel g_env]
    call [rcx+QE_EMIT]
    inc rbx
    jmp .l
.d: pop rbx
    ret
%ifdef CUT
; tie_absent: something called a function that this image was built without (scripts/gpu/cut.py, DORMANT).  It says so
; and stops: the no-OS image's handler for an invalid instruction restarts the machine, a program ends
tie_absent:
    lea rdi,[rel s_absent]
    call say
    ud2
section .rodata
s_absent:       db 10, "ops: this image has no code for that: it was built for one model", 10, 0
section .text
%endif
say_hex:                                ; (eax)
    push rbx
    sub rsp,24
    mov ebx,eax
    lea rdi,[rsp]
    mov ecx,8
.h: rol ebx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,7
.e: mov [rdi],al
    inc rdi
    dec ecx
    jnz .h
    mov byte [rdi],0
    lea rdi,[rsp]
    call say
    add rsp,24
    pop rbx
    ret

say_mib:                                ; (rdi = bytes): MiB, rounded up
    sub rsp,8
    add rdi,0xfffff
    shr rdi,20
    call say_dec
    lea rdi,[rel s_mib]
    call say
    add rsp,8
    ret
say_dec:                                ; (rdi)
    sub rsp,40
    mov rax,rdi
    lea rdi,[rsp+31]
    mov byte [rdi],0
    mov ecx,10
.d: xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .d
    call say
    add rsp,40
    ret
; say_oom(): the allocation that failed, the GPU memory the program had by then,
; and what it sized its context for (free at its start: another program on the GPU
; may have taken some since)
say_oom:
    sub rsp,8
    lea rdi,[rel s_oom]
    test dword [rel g_oom_flags],ALLOC_SYS & 1
    jz .gpu
    lea rdi,[rel s_oom_host]
.gpu:
    call say
    mov rdi,[rel g_oom]
    test rdi,rdi
    jz .nl
    lea rdi,[rel s_oom_n]
    call say
    mov rdi,[rel g_oom]
    call say_mib
    lea rdi,[rel s_oom_after]
    call say
    mov rdi,[rel g_taken]
    call say_mib
    lea rdi,[rel s_oom_of]
    call say
    mov rdi,[rel g_env]
    mov rdi,[rdi+QE_VRAM_FREE]
    call say_mib
    lea rdi,[rel s_oom_free]
    call say
.nl:
    lea rdi,[rel s_nl]
    call say
    add rsp,8
    ret
; say_graph(): why a graph could not be recorded or run
say_graph:
    cmp qword [rel g_oom],0
    jne say_oom
    sub rsp,8
    lea rdi,[rel s_bad_graph]
    call say
    mov eax,[rel ops_err]
    call say_hex
    lea rdi,[rel s_bad_end]
    call say
    add rsp,8
    ret

; ===========================================================================
; GGUF
; ===========================================================================
; gguf_index() -> rax 0 | -1: where the file's keys are, and its tensors with a name hash.  The host has had all of the header looked at
; (shared/model_gate.asm) and gives what was found (QE_GATED), so nothing here reckons a tensor's place, or asks whether one lies in the file
gguf_index:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax,[rel g_env]
    mov r12,[rax+QE_GGUF_BASE]
    mov r15,[rax+QE_GATED]
    mov rcx,[rax+QE_GGUF_SIZE]
    mov rdx,[r15+GT_DATA]
    sub rcx,rdx
    mov [rel g_data_bytes],rcx
    add rdx,r12
    mov [rel g_data],rdx
    mov rax,[r15+GT_COUNT]
    cmp rax,MAX_T
    ja .bad
    mov [rel g_nt],rax
    mov rax,[r12+16]
    cmp rax,MAX_KV
    ja .bad
    mov [rel g_nkv],rax
    lea r13,[r12+24]                    ; cursor
    xor ebx,ebx
.kv:
    cmp rbx,[rel g_nkv]
    jae .kv_done
    lea rax,[rel kv_key]
    mov [rax+rbx*8],r13
    mov rcx,[r13]
    lea r13,[r13+rcx+8]
    mov edi,[r13]
    lea rcx,[rel kv_type]
    mov [rcx+rbx*4],edi
    add r13,4
    lea rcx,[rel kv_val]
    mov [rcx+rbx*8],r13
    call skip_value
    inc rbx
    jmp .kv
.kv_done:
    ; tensors
    lea rdi,[rel t_hash]
    xor eax,eax
    mov ecx,1 << HASH_BITS
    rep stosd
    lea rdi,[rel g_tcache]              ; tensor_rec's memory
    mov ecx,MAX_TDECL * MAX_LAYERS
    rep stosq
    mov r13,[r15+GT_RECS]
    xor ebx,ebx
.t: cmp rbx,[rel g_nt]
    jae .t_done
    call index_rec
    add r13,GR_SIZE
    inc rbx
    jmp .t
.t_done:
    ; general.architecture
    lea rdi,[rel k_arch]
    call kv_find
    test rax,rax
    jz .bad
    cmp edx,8
    jne .bad
    mov rcx,[rax]
    cmp rcx,63
    ja .bad
    lea rsi,[rax+8]
    lea rdi,[rel g_arch_buf]
    rep movsb
    mov byte [rdi],0
    lea rax,[rel g_arch_buf]
    mov [rel g_arch],rax
    call gguf_index_ple
    test rax,rax
    jnz .bad
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; index_rec(r12 = a file, r13 = a record of the gate's, r15 = what the gate found there, rbx = its number here) -> r14 = the tensor's
; record, unplaced (a probe may have run), in the file's type and rows, and found by its name from now on
index_rec:
    imul r14,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r14,rax
    mov rdi,r14
    xor eax,eax
    mov ecx,TR_SIZE / 8
    rep stosq
    mov rax,[r13+GR_NAME]
    add rax,r12
    mov [r14+TR_NAME],rax
    mov eax,[r13+GR_NLEN]
    mov [r14+TR_NLEN],eax
    mov rsi,[r13+GR_NE]
    mov [r14+TR_NE0],rsi
    mov rax,[r13+GR_NE+8]
    imul rax,[r13+GR_NE+16]
    imul rax,[r13+GR_NE+24]
    mov [r14+TR_NE1],rax
    mov rax,[r13+GR_AT]
    sub rax,[r15+GT_DATA]
    mov [r14+TR_OFF],rax
    mov edi,[r13+GR_TYPE]
    mov [r14+TR_TYPE],edi
    call row_bytes
    mov [r14+TR_SRCSTR],eax             ; (0: a type no row reads)
    mov rdi,[r14+TR_NAME]
    mov esi,[r14+TR_NLEN]
    call name_hash
    lea rcx,[rel t_hash]
    mov edx,[rcx+rax*4]
    mov [r14+TR_NEXT],edx
    lea edx,[rbx+1]
    mov [rcx+rax*4],edx
    ret

; gguf_index_ple() -> rax 0 | -1: Qwen4's PLE table, out of a second GGUF
; (ops_ple_base, ops_ple_size: tieops TIE_PLE_PATH), after the model's tensors; one table
; in both files together. Not uploaded: LAY_HOST, the VA the host address of the
; tensor in the mapping (a pack row reads it on the host). The file's other
; tensors are not listed: a kernel would get an address that is not the GPU's.
gguf_index_ple:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel ops_ple_base]
    test r12,r12
    jz .ok
    mov rax,'qwen4exp'
    cmp [rel g_arch_buf],rax
    je .reads
    lea rdi,[rel s_ple_unread]          ; no other family reads one: whoever names it is told
    call say
    mov qword [rel ops_ple_base],0      ; (and the host, which asks: engine.asm engine_files)
    jmp .ok
.reads:
    mov rax,[rel g_env]
    mov r15,[rax+QE_GATED]
    add r15,GT_BYTES
    mov r13,[r15+GT_RECS]
    test r13,r13
    jz .bad                             ; (nobody has looked at it)
    mov rbx,[r15+GT_COUNT]
.t: test rbx,rbx
    jz .ok
    cmp dword [r13+GR_NLEN],s_ple_len
    jne .n
    mov rdi,[r13+GR_NAME]
    add rdi,r12
    lea rsi,[rel s_ple]
    mov ecx,s_ple_len
    repe cmpsb
    je .is
.n: add r13,GR_SIZE
    dec rbx
    jmp .t
.is:
    cmp dword [r13+GR_DIMS],2           ; (rows of values, as every engine takes it)
    jne .bad
    lea rdi,[rel s_ple]
    mov esi,s_ple_len
    call t_find
    test rax,rax
    jnz .bad                            ; the model's file has the table, too: the CPUs would take the other
    mov rbx,[rel g_nt]
    cmp rbx,MAX_T
    jae .bad
    call index_rec
    mov dword [r14+TR_LAY],LAY_HOST
    mov eax,[r14+TR_SRCSTR]
    mov [r14+TR_STRIDE],eax             ; placed (place leaves it; 0: a type no row reads)
    mov rax,[r13+GR_AT]
    add rax,r12
    mov [r14+TR_VA],rax
    inc qword [rel g_nt]
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; skip_value(edi = type, r13 = cursor) -> r13 past the value
skip_value:
    cmp edi,8
    jne .arr
    mov rax,[r13]
    lea r13,[r13+rax+8]
    ret
.arr:
    cmp edi,9
    jne .fixed
    mov edi,[r13]
    mov rcx,[r13+4]
    add r13,12
    cmp edi,8
    je .strs
    cmp edi,12
    ja .r
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    imul rax,rcx
    add r13,rax
    ret
.strs:
    test rcx,rcx
    jz .r
    mov rax,[r13]
    lea r13,[r13+rax+8]
    dec rcx
    jmp .strs
.fixed:
    cmp edi,12
    ja .r
    lea rax,[rel gguf_widths]
    movzx eax,byte [rax+rdi]
    add r13,rax
.r: ret

; row_bytes(edi = type, rsi = cols) -> rax = bytes per row in the file (0: unknown)
row_bytes       equ gg_row_bytes        ; (shared/gguf_rows.inc)

; name_hash(rdi = bytes, esi = length) -> eax bucket
name_hash:
    mov eax,2166136261
    xor ecx,ecx
.l: cmp ecx,esi
    jae .d
    movzx edx,byte [rdi+rcx]
    xor eax,edx
    imul eax,eax,16777619
    inc ecx
    jmp .l
.d: and eax,(1 << HASH_BITS) - 1
    ret

; t_has_type(edi = WT_*) -> eax 1 if a tensor of the file has that type
; (the pack's forms: pack_forms), else 0
t_has_type:
    lea rcx,[rel t_rec]
    mov rdx,[rel g_nt]
.l: test rdx,rdx
    jz .no
    cmp [rcx+TR_TYPE],edi
    je .yes
    add rcx,TR_SIZE
    dec rdx
    jmp .l
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; t_find(rdi = bytes, esi = length) -> rax = tensor record or 0
t_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    call name_hash
    lea rcx,[rel t_hash]
    mov ebx,[rcx+rax*4]
.l: test ebx,ebx
    jz .no
    dec ebx
    imul rax,rbx,TR_SIZE
    lea rcx,[rel t_rec]
    add rax,rcx
    cmp [rax+TR_NLEN],r13d
    jne .n
    mov rsi,[rax+TR_NAME]
    mov rdi,r12
    mov ecx,r13d
    push rax
    repe cmpsb
    pop rax
    je .r
.n: mov ebx,[rax+TR_NEXT]
    jmp .l
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; kv_find(rdi = NUL-terminated key; '@' = "<arch>.") -> rax = value, edx =
; type; rax 0 when absent
kv_find:
    push rbx
    push r12
    push r13
    ; the full key in g_key_buf
    lea r12,[rel g_key_buf]
    mov rsi,rdi
    mov rdi,r12
    cmp byte [rsi],'@'
    jne .cp
    inc rsi
    mov r8,[rel g_arch]
.ca:
    mov al,[r8]
    test al,al
    jz .cd
    mov [rdi],al
    inc rdi
    inc r8
    jmp .ca
.cd:
    mov byte [rdi],'.'
    inc rdi
.cp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .cp_d
    inc rdi
    inc rsi
    jmp .cp
.cp_d:
    sub rdi,r12
    mov r13,rdi                         ; length
    xor ebx,ebx
.l: cmp rbx,[rel g_nkv]
    jae .no
    lea rax,[rel kv_key]
    mov rax,[rax+rbx*8]
    cmp [rax],r13
    jne .n
    lea rsi,[rax+8]
    mov rdi,r12
    mov rcx,r13
    repe cmpsb
    jne .n
    lea rax,[rel kv_val]
    mov rax,[rax+rbx*8]
    lea rdx,[rel kv_type]
    mov edx,[rdx+rbx*4]
    jmp .r
.n: inc rbx
    jmp .l
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; kv_find_typed(rdi = key) -> rax = the value's type field, or 0
kv_find_typed:
    call kv_find
    test rax,rax
    jz .r
    sub rax,4
.r: ret

; meta_value(rdi = key) -> rax = u32 or f32 bits, CF = 0; CF = 1 absent. A BOOL
; array of at most 64 entries: its bits, entry i as bit i
prog_gguf_meta:
meta_value:
    call kv_find
    test rax,rax
    jz .no
    cmp edx,9
    je .bits
    cmp edx,6
    je .f32
    cmp edx,12
    je .f64
    cmp edx,7
    je .b
    cmp edx,0
    je .b
    cmp edx,1
    je .b
    cmp edx,2
    je .w
    cmp edx,3
    je .w
    cmp edx,10
    je .q
    cmp edx,11
    je .q
    cmp edx,4
    je .d
    cmp edx,5
    je .d
    jmp .no
.d: mov eax,[rax]
    clc
    ret
.q: mov rax,[rax]
    clc
    ret
.w: movzx eax,word [rax]
    clc
    ret
.b: movzx eax,byte [rax]
    clc
    ret
.f32:
    mov eax,[rax]
    clc
    ret
.f64:
    cvtsd2ss xmm0,[rax]
    movd eax,xmm0
    clc
    ret
.bits:
    cmp dword [rax],7
    jne .no
    mov rcx,[rax+4]
    cmp rcx,64
    ja .no
    lea rdx,[rax+12]
    xor eax,eax
.bit:
    dec rcx
    js .bdone
    add rax,rax
    cmp byte [rdx+rcx],0
    je .bit
    inc rax
    jmp .bit
.bdone:
    clc
    ret
.no:
    stc
    ret

; pick_program() -> rax = program header whose arch list names the GGUF's
pick_program:
    push rbx
    push r12
    push r13
    lea rbx,[rel prog_table]
.p: lea rax,[rel prog_table_end]
    cmp rbx,rax
    jae .no
    mov r12,[rbx]                       ; program
    xor r13d,r13d
.a: cmp r13d,[r12+PH_NARCH]
    jae .np
    mov eax,[r12+PH_ARCH]
    add rax,r12
    mov eax,[rax+r13*4]
    mov rdi,r12
    call prog_str
    mov rsi,[rel g_arch]
.cmp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .na
    test al,al
    jz .yes
    inc rdi
    inc rsi
    jmp .cmp
.na:
    inc r13d
    jmp .a
.np:
    add rbx,8
    jmp .p
.yes:
    mov eax,[r12+PH_EXT]                ; requires E: E over the file's metadata
    test eax,eax
    jz .take
    cmp dword [r12+rax],3
    jb .take
    mov edi,[r12+rax+EXT_REQ]
    cmp edi,-1
    je .take
    mov r13,[rel g_prog]                ; (r13: the next program starts it again)
    mov [rel g_prog],r12
    call eval
    mov [rel g_prog],r13
    test eax,eax
    jz .np
.take:
    mov rax,r12
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; prog_str(rdi = program, eax = string id) -> rdi = NUL-terminated
prog_str:
    mov ecx,[rdi+PH_STRTAB]
    add rcx,rdi
    mov ecx,[rcx+rax*4]
    mov edx,[rdi+PH_STRDAT]
    add rdx,rcx
    add rdi,rdx
    ret

; ===========================================================================
; Expressions (opg.inc's byte codes) -> rax
; ===========================================================================
%define E_END    0
%define E_U32    1
%define E_F32    2
%define E_META   3
%define E_META_OR 4
%define E_SCALAR 5
%define E_LAYER  6
%define E_ROWS   7
%define E_COLS   8
%define E_HAS    9
%define E_BROWS  10
%define E_WTS    11
%define E_MAXSEQ 12
%define E_EXACT  13
%define E_CHUNK  14
%define E_COUNT  15
%define E_ENDS   0x26
%define E_DRAFT  0x27
%define E_VISIT  0x29
%define E_STEER  0x2b
%define E_META_MAX 0x24
%define E_META_SUM 0x25
%define E_SERVES 0x28

; eval(edi = expression id) -> rax; ops_err 9 on an absent key
eval:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8*34
    mov r12,[rel g_prog]
    mov eax,[r12+PH_EXTAB]
    add rax,r12
    mov eax,[rax+rdi*4]
    mov ecx,[r12+PH_EXDAT]
    add rax,rcx
    lea rbx,[r12+rax]                   ; code
    xor r13d,r13d                       ; depth
%macro PUSHV 1
    mov [rsp+r13*8],%1
    inc r13d
%endmacro
%macro POP2 0                           ; rcx = a (below), rdx = b (top)
    dec r13d
    mov rdx,[rsp+r13*8]
    dec r13d
    mov rcx,[rsp+r13*8]
%endmacro
.l: movzx eax,byte [rbx]
    inc rbx
    cmp eax,E_END
    je .done
    cmp eax,E_U32
    je .imm
    cmp eax,E_F32
    je .imm
    cmp eax,E_META
    je .meta
    cmp eax,E_META_OR
    je .meta_or
    cmp eax,E_META_MAX
    je .meta_arr
    cmp eax,E_META_SUM
    je .meta_arr
    cmp eax,E_SCALAR
    je .scalar
    cmp eax,E_LAYER
    je .layer
    cmp eax,E_ROWS
    je .trows
    cmp eax,E_COLS
    je .tcols
    cmp eax,E_HAS
    je .thas
    cmp eax,E_BROWS
    je .brows
    cmp eax,E_WTS
    je .wts
    cmp eax,E_MAXSEQ
    je .maxseq
    cmp eax,E_EXACT
    je .exact
    cmp eax,E_CHUNK
    je .chunk
    cmp eax,E_COUNT
    je .count
    cmp eax,E_ENDS
    je .ends
    cmp eax,E_SERVES
    je .serves
    cmp eax,E_DRAFT
    je .draft
    cmp eax,E_VISIT
    je .visit
    cmp eax,E_STEER
    je .steer
    cmp eax,0x1d
    je .not
    cmp eax,0x1e
    je .sel
    cmp eax,0x34
    je .u2f
    cmp eax,0x35
    je .f2u
    cmp eax,0x36
    je .fsqrt
    cmp eax,0x39
    je .fdiv64
    cmp eax,0x23
    je .ring
    ; binary
    mov r14d,eax
    POP2
    cmp r14d,0x30
    jae .fbin
    mov rax,rcx
    cmp r14d,0x10
    jne .b1
    add rax,rdx
    jmp .bpush
.b1: cmp r14d,0x11
    jne .b2
    sub rax,rdx
    jmp .bpush
.b2: cmp r14d,0x12
    jne .b3
    mul rdx                             ; (no product of a model's numbers comes near 2^40, and what multiplies one by a context,
    jc .bad                             ; a chunk or slots counts on that: a file's numbers that do are refused here)
    mov rdx,rax
    shr rdx,40
    jnz .bad
    jmp .bpush
.b3: cmp r14d,0x13
    jne .b4
    mov r8,rdx
    test r8,r8
    jz .divz
    xor edx,edx
    div r8
    jmp .bpush
.b4: cmp r14d,0x14
    jne .b5
    mov r8,rdx
    test r8,r8
    jz .divz
    xor edx,edx
    div r8
    mov rax,rdx
    jmp .bpush
.b5: xor r8d,r8d
    cmp r14d,0x15
    jne .b6
    cmp rcx,rdx
    sete r8b
    jmp .bset
.b6: cmp r14d,0x16
    jne .b7
    cmp rcx,rdx
    setne r8b
    jmp .bset
.b7: cmp r14d,0x17
    jne .b8
    cmp rcx,rdx
    setb r8b
    jmp .bset
.b8: cmp r14d,0x18
    jne .b9
    cmp rcx,rdx
    setbe r8b
    jmp .bset
.b9: cmp r14d,0x19
    jne .ba
    cmp rcx,rdx
    seta r8b
    jmp .bset
.ba: cmp r14d,0x1a
    jne .bb
    cmp rcx,rdx
    setae r8b
    jmp .bset
.bb: cmp r14d,0x1b
    jne .bc
    test rcx,rcx
    setnz r8b
    test rdx,rdx
    setnz r9b
    and r8b,r9b
    jmp .bset
.bc: cmp r14d,0x1c
    jne .bd
    or rcx,rdx
    setnz r8b
    jmp .bset
.bd: cmp r14d,0x1f
    jne .be
    cmp rcx,rdx
    cmova rcx,rdx
    mov rax,rcx
    jmp .bpush
.be: cmp r14d,0x20
    jne .bf
    cmp rcx,rdx
    cmovb rcx,rdx
    mov rax,rcx
    jmp .bpush
.bf: cmp r14d,0x21
    jne .bg
    mov rax,rcx
    mov ecx,edx
    shl rax,cl
    jmp .bpush
.bg: cmp r14d,0x22
    jne .bad
    mov rax,rcx
    mov ecx,edx
    shr rax,cl
    jmp .bpush
.bset:
    movzx eax,r8b
.bpush:
    PUSHV rax
    jmp .l
.fbin:
    movd xmm0,ecx
    movd xmm1,edx
    cmp r14d,0x30
    jne .f1
    addss xmm0,xmm1
    jmp .fpush
.f1: cmp r14d,0x31
    jne .f2
    subss xmm0,xmm1
    jmp .fpush
.f2: cmp r14d,0x32
    jne .f3
    mulss xmm0,xmm1
    jmp .fpush
.f3: cmp r14d,0x33
    jne .f4
    divss xmm0,xmm1
    jmp .fpush
.f4: cmp r14d,0x37
    jne .f5
    movaps xmm2,xmm0                    ; a < b is b > a
    movaps xmm0,xmm1
    movaps xmm1,xmm2
.f5: xor eax,eax                         ; (a NaN is neither)
    comiss xmm0,xmm1
    seta al
    PUSHV rax
    jmp .l
.fpush:
    movd eax,xmm0
    PUSHV rax
    jmp .l
.imm:
    mov eax,[rbx]
    add rbx,4
    PUSHV rax
    jmp .l
.meta:
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call meta_value
    jc .absent
    mov r14,rax
    shr rax,32
    jz .meta_ok
    mov eax,[rbx-4]                     ; past 32 bits: no number a model has, but a BOOL
    mov rdi,r12                         ; array's bits go there
    call prog_str
    call kv_find
    cmp edx,9
    jne .absent
.meta_ok:
    PUSHV r14
    jmp .l
.count:                                 ; the entries of an array
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call kv_find
    test rax,rax
    jz .absent
    cmp edx,9
    jne .absent
    mov rax,[rax+4]
    PUSHV rax
    jmp .l
.ends:                                  ; the largest a[i] + b[i] of two arrays
    mov eax,[rbx]
    mov rdi,r12
    call prog_str
    call kv_find
    test rax,rax
    jz .absent
    cmp edx,9
    jne .absent
    mov r14,rax
    mov eax,[rbx+4]
    add rbx,8
    mov rdi,r12
    call prog_str
    call kv_find
    test rax,rax
    jz .absent
    cmp edx,9
    jne .absent
    mov r15,rax
    call array_ends
    PUSHV rax
    jmp .l
.meta_or:
    ; the default was pushed first: the key's value replaces it when present
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call meta_value
    jc .l
    mov rcx,rax
    shr rcx,32
    jnz .l
    mov [rsp+r13*8-8],rax
    jmp .l
.scalar:
    mov eax,[rbx]
    add rbx,4
    lea rcx,[rel g_sc]
    mov rax,[rcx+rax*8]
    PUSHV rax
    jmp .l
.layer:
    mov eax,[rel g_L]
    PUSHV rax
    jmp .l
.visit:
    mov eax,[rel g_V]
    PUSHV rax
    jmp .l
.brows:
    mov eax,[rel g_rows]
    PUSHV rax
    jmp .l
.wts:
    mov rax,[rel g_wts_bytes]
    PUSHV rax
    jmp .l
.maxseq:
    mov rax,[rel g_max_seq]
    PUSHV rax
    jmp .l
.exact:                                 ; 1 in exact mode (the KV cache's 32 bits)
    xor eax,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    setnz al
    PUSHV rax
    jmp .l
.serves:                                ; 1 when the pack has a row for the op
    mov r14d,[rbx]
    add rbx,4
    sub rsp,OPA_SIZE
    mov rdi,rsp
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    mov [rsp+OPA_OP],r14d
    mov dword [rsp+OPA_WT],WT_NONE
    mov eax,[rel ops_ctx+OC_B]
    mov [rsp+OPA_ROWS],eax
    push qword [rel ops_why]            ; (a predicate may leave its reason)
    lea rdi,[rsp+8]
    mov esi,[rel ops_mode]
    call ops_row_in
    pop qword [rel ops_why]
    add rsp,OPA_SIZE
    test rax,rax
    setnz al
    movzx eax,al
    PUSHV rax
    jmp .l
.draft:                                 ; 1 while the draft block is recorded (draft.inc)
    mov eax,[rel g_draft]
    PUSHV rax
    jmp .l
.steer:                                 ; the places where this layer is steered, or 0 (steer.inc)
    call steer_at
    PUSHV rdx
    jmp .l
.chunk:                                 ; 1 while a prompt chunk's graph is recorded
    mov eax,[rel g_chunk]
    PUSHV rax
    jmp .l
.trows:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    jz .absent
    mov rax,[rax+TR_NE1]
    PUSHV rax
    jmp .l
.tcols:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    jz .absent
    mov rax,[rax+TR_NE0]
    PUSHV rax
    jmp .l
.meta_arr:                              ; a per-layer u32 / i32 key's largest, or sum
    mov r14d,eax
    mov eax,[rbx]
    add rbx,4
    mov rdi,r12
    call prog_str
    call kv_find
    test rax,rax
    jz .absent
    cmp edx,9
    je .mar
    sub edx,4                           ; one value for every layer
    cmp edx,1
    ja .absent
    mov esi,[rax]
    PUSHV rsi
    jmp .l
.mar:
    mov ecx,[rax]
    sub ecx,4
    cmp ecx,1
    ja .absent
    mov rcx,[rax+4]
    xor esi,esi                         ; the sum
    xor edi,edi                         ; the largest
.ma:
    test rcx,rcx
    jz .mad
    mov edx,[rax+12]
    add rsi,rdx
    cmp rdx,rdi
    cmova rdi,rdx
    add rax,4
    dec rcx
    jmp .ma
.mad:
    cmp r14d,E_META_MAX
    cmove rsi,rdi
    PUSHV rsi
    jmp .l
.thas:
    mov edi,[rbx]
    add rbx,4
    call tref_rec
    test rax,rax
    setnz al
    movzx eax,al
    PUSHV rax
    jmp .l
.not:
    dec r13d
    mov rax,[rsp+r13*8]
    test rax,rax
    sete al
    movzx eax,al
    PUSHV rax
    jmp .l
.sel:                                   ; c ? a : b -> stack c, a, b
    dec r13d
    mov rdx,[rsp+r13*8]
    dec r13d
    mov rcx,[rsp+r13*8]
    dec r13d
    mov rax,[rsp+r13*8]
    test rax,rax
    cmovz rcx,rdx
    PUSHV rcx
    jmp .l
.u2f:
    dec r13d
    mov rax,[rsp+r13*8]
    cvtsi2ss xmm0,rax
    movd eax,xmm0
    PUSHV rax
    jmp .l
.f2u:
    dec r13d
    mov eax,[rsp+r13*8]
    movd xmm0,eax
    cvttss2si rax,xmm0
    PUSHV rax
    jmp .l
.fsqrt:
    dec r13d
    mov eax,[rsp+r13*8]
    movd xmm0,eax
    sqrtss xmm0,xmm0
    movd eax,xmm0
    PUSHV rax
    jmp .l
.fdiv64:                                ; fdiv64(a, b, c) = (float)(a / (b c)) in
    sub r13d,3                          ; binary64, rounded once (the CPU engines'
    cvtss2sd xmm0,[rsp+r13*8]           ; gg_granite)
    cvtss2sd xmm1,[rsp+r13*8+8]
    cvtss2sd xmm2,[rsp+r13*8+16]
    mulsd xmm1,xmm2
    divsd xmm0,xmm1
    cvtsd2ss xmm0,xmm0
    movd eax,xmm0
    PUSHV rax
    jmp .l
.ring:                                  ; ring(w): the rows of a cache read through
    dec r13d                            ; a window of w positions. A chunk's rows are
    mov rax,[rsp+r13*8]                 ; all written before its first is read
    mov rdx,[rel g_max_seq]
    test rax,rax
    jz .ring_all
    add rax,[rel g_chunk_max]
    sub rax,2                           ; w - 1 + the chunk, up to a power of two
    bsr rcx,rax                         ; (at least 1: g_chunk_max is, w is; 0 leaves 1)
    mov eax,1
    jz .ring_n
    inc ecx
    shl rax,cl
.ring_n:
    mov rcx,[rsp+r13*8]
    call pfx_room
    cmp rax,rdx
    cmova rax,rdx
    jmp .ring_p
.ring_all:
    mov rax,rdx
.ring_p:
    PUSHV rax
    jmp .l
.divz:
    xor eax,eax
    jmp .bpush
.absent:
    mov dword [rel ops_err],9
    xor eax,eax
    PUSHV rax
    jmp .l
.bad:
    mov dword [rel ops_err],10
.done:
    xor eax,eax
    test r13d,r13d
    jz .r
    dec r13d
    mov rax,[rsp+r13*8]
.r: add rsp,8*34
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; array_ends(r14, r15 = two arrays of whole numbers, at their element types) -> rax the largest
; a[i] + b[i]; 2^63 when a sum has more than 32 bits, a b[i] is 0, one is negative, or the arrays are not of one
; length. Clobbers rcx, rdx, rsi, rdi, r8, r9
array_ends:
    mov rcx,[r14+4]
    cmp rcx,[r15+4]
    jne .bad
    xor r8d,r8d                         ; the largest
    xor r9d,r9d                         ; i
.l: cmp r9,rcx
    jae .d
    mov rdi,r14
    call .at
    jc .bad
    mov rsi,rax
    mov rdi,r15
    call .at
    jc .bad
    test rax,rax
    jz .bad
    add rsi,rax
    mov rax,rsi
    shr rax,32
    jnz .bad
    cmp rsi,r8
    cmova r8,rsi
    inc r9
    jmp .l
.d: mov rax,r8
    ret
.bad:
    mov eax,1
    shl rax,63
    ret
.at:                                    ; rdi[r9] -> rax, CF: not 32 bits, negative, or not a whole number
    mov edx,[rdi]
    and edx,~1
    cmp edx,4                           ; UINT32, INT32
    je .w
    cmp edx,10                          ; UINT64, INT64
    jne .cf
    mov rax,[rdi+12+r9*8]
    mov rdx,rax
    shr rdx,32
    jnz .cf
    clc
    ret
.w: mov eax,[rdi+12+r9*4]
    mov edx,[rdi]                       ; (INT32: its bit 0)
    shl edx,31
    test eax,edx
    jnz .cf
    clc
    ret
.cf:
    stc
    ret

; check_file() -> rax 0 | -1: do the file's keys and shapes fit together? The program's check over
; its scalars, then every tensor it names, in every layer, against the shape its declaration
; gives (opg.inc: check, shape). Everything after this takes the sizes of buffers from the
; scalars and those of copies and launches from the tensors: a file that fails here would write
; past the one with the other. g_miss: the tensor's name, or 0 (the check)
check_file:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov qword [rel g_miss],0
    mov r12,[rel g_prog]
    mov eax,[r12+PH_EXT]
    test eax,eax
    jz .bad
    lea r13,[r12+rax]
    cmp dword [r13],7
    jb .bad                             ; (opg.inc gives every program one)
    mov edi,[r12+PH_CAP]                ; a context of 0 positions
    call eval
    test rax,rax
    jz .bad
    mov edi,[r13+EXT_CHK]
    cmp edi,-1
    je .shapes
    call eval
    test rax,rax
    jz .bad
    cmp dword [rel ops_err],0
    jne .bad
.shapes:
    mov eax,[r13+EXT_SHP]
    test eax,eax
    jz .bad
    lea r13,[r12+rax]
    xor ebx,ebx                         ; tensor decl
.d: cmp ebx,[r12+PH_NTE]
    jae .ok
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    xor r14d,r14d                       ; layer
    mov r15d,1                          ; layers
    cmp dword [r12+rax+4],0
    je .lay
    mov r15d,MAX_LAYERS
.lay:
    mov [rel g_L],r14d
    mov edi,ebx
    call tensor_rec
    test rax,rax
    jz .n
    push rax
    mov edi,[r13+rbx*8]
    call eval
    pop rcx
    test rax,rax
    jz .miss
    cmp rax,[rcx+TR_NE0]
    jne .miss
    mov eax,1
    mov edi,[r13+rbx*8+4]
    cmp edi,-1
    je .rows
    push rcx
    call eval
    pop rcx
.rows:
    test rax,rax
    jz .miss
    cmp rax,[rcx+TR_NE1]
    jne .miss
    cmp dword [rel ops_err],0
    jne .miss
.n: inc r14d
    cmp r14d,r15d
    jb .lay
    inc ebx
    jmp .d
.miss:
    mov edi,ebx                         ; its name, with the layer: g_name_buf
    call tensor_find
    lea rdi,[rel g_name_buf]
    mov [rel g_miss],rdi
.bad:
    mov rax,-1
    jmp .r
.ok:
    mov dword [rel g_L],0
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; eval_scalars() -> rax 0 | -1
eval_scalars:
    push rbx
    push r12
    mov dword [rel ops_err],0
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NSC]
    jae .d
    cmp ebx,MAX_SC
    jae .bad
    mov eax,[r12+PH_SC]
    add rax,r12
    mov edi,[rax+rbx*8]
    call eval
    lea rcx,[rel g_sc]
    mov [rcx+rbx*8],rax
    cmp dword [rel ops_err],0
    jne .bad
    inc ebx
    jmp .l
.d: call lay_trunk                      ; (the next steps of a start ask which layers every token goes through)
    xor eax,eax
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    pop r12
    pop rbx
    ret

; tref_rec(edi = tensor ref id) -> rax = the tensor record at g_L, or its
; fallback's, or 0
tref_rec:
    push rbx
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_TR]
    lea rbx,[rax+rcx]
    lea rbx,[rbx+rdi*8]
    mov edi,[rbx]
    call tensor_rec
    test rax,rax
    jnz .r
    mov edi,[rbx+4]
    cmp edi,-1
    je .r
    call tensor_rec
.r: pop rbx
    ret

; tensor_rec(edi = tensor id) -> rax = the GGUF record of that tensor at g_L
; (its name with %d replaced by the layer), or 0; remembered per (id, layer)
tensor_rec:
    cmp edi,MAX_TDECL
    jae tensor_find
    mov eax,[rel g_L]
    cmp eax,MAX_LAYERS
    jae tensor_find
    imul ecx,edi,MAX_LAYERS
    add ecx,eax
    lea rdx,[rel g_tcache]
    mov rax,[rdx+rcx*8]
    test rax,rax
    jz .fill
    cmp rax,1                           ; 1: known absent
    jne .r
    xor eax,eax
.r: ret
.fill:
    push rcx
    push rdx
    call tensor_find
    pop rdx
    pop rcx
    mov r8,rax
    test r8,r8
    jnz .st
    mov r8d,1
.st:
    mov [rdx+rcx*8],r8
    ret

tensor_find:
    push rbx
    push r12
    mov r12,[rel g_prog]
    mov eax,[r12+PH_TE]
    imul ecx,edi,12
    add rax,rcx
    lea rbx,[r12+rax]
    mov eax,[rbx]
    mov rdi,r12
    call prog_str                       ; rdi = template
    lea rsi,[rel g_name_buf]
.c: mov al,[rdi]
    test al,al
    jz .cd
    cmp al,'%'
    jne .ch
    cmp byte [rdi+1],'d'
    jne .ch
    add rdi,2
    ; the layer in decimal
    mov eax,[rel g_L]
    sub rsp,16
    lea r8,[rsp+15]
    mov ecx,10
.dg:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [r8],dl
    dec r8
    test eax,eax
    jnz .dg
    inc r8
.dc:
    lea r9,[rsp+16]
    cmp r8,r9
    jae .dd
    mov al,[r8]
    mov [rsi],al
    inc rsi
    inc r8
    jmp .dc
.dd:
    add rsp,16
    jmp .c
.ch:
    mov [rsi],al
    inc rsi
    inc rdi
    jmp .c
.cd:
    mov byte [rsi],0                    ; (check_file says it)
    lea rdi,[rel g_name_buf]
    sub rsi,rdi
    call t_find
    pop r12
    pop rbx
    ret

; ===========================================================================
; Tensors and weights
; ===========================================================================
; prog_asks(rdi = a key, as a program has it) -> ZF: the file's program reads that key
prog_asks:
    push rbx
    push r12
    mov r12,rdi
    xor ebx,ebx
.s: mov rdi,[rel g_prog]
    cmp ebx,[rdi+PH_NSTR]
    jae .no
    mov eax,ebx
    call prog_str
    mov rsi,r12
.c: mov al,[rsi]
    cmp al,[rdi]
    jne .n
    inc rsi
    inc rdi
    test al,al
    jnz .c
    jmp .r                              ; (ZF)
.n: inc ebx
    jmp .s
.no:
    test rdi,rdi                        ; (a program's address: ZF clear)
.r: pop r12
    pop rbx
    ret

; lay_trunk(): g_ltrunk, the layers that every token goes through: block_count without the layers for drafts behind them
; (nextn_predict_layers).  A file that says neither, or more of these than it has: no limit.  Nor in a family whose program doesn't ask for
; that number: such models have no layers for drafts, whatever a file says, and every engine runs block_count of them
lay_trunk:
    push rbx
    mov dword [rel g_ltrunk],-1
%ifdef OPS_MTP
    mov dword [rel dr_refused],0
%endif
    lea rdi,[rel s_k_nextn]
    call prog_asks
    jne .r
    lea rdi,[rel s_k_nextn]
    call meta_value
    jc .r
    mov ebx,eax
    test eax,eax
    jz .r
    lea rdi,[rel k_blocks]
    call meta_value
    jc .r
    sub eax,ebx
    jbe .r
    mov [rel g_ltrunk],eax
.r: pop rbx
    ret

; pack_reads_file() -> ZF clear: a row of the pack is for a tensor as the file has it (LAY_GGUF).  Keeps eax
pack_reads_file:
    lea rcx,[rel pack_table]
.l: lea rdx,[rel pack_table_end]
    cmp rcx,rdx
    jae .r                              ; (ZF set)
    cmp dword [rcx+PE_LAYOUT],LAY_GGUF
    je .has
    add rcx,PE_SIZE
    jmp .l
.has:
    or rcx,rcx
.r: ret

; pack_has(edi = an operation) -> ZF clear: the pack has a row for it, whatever its type and shape
pack_has:
    lea rcx,[rel pack_table]
.l: lea rdx,[rel pack_table_end]
    cmp rcx,rdx
    jae .r
    cmp [rcx+PE_OP],edi
    je .has
    add rcx,PE_SIZE
    jmp .l
.has:
    or rcx,rcx
.r: ret

; plan_tensors() -> rax 0 | -1: each tensor the program reads gets its
; layout, device row stride and device offset (pack layouts: program
; order, a declared group of per-layer tensors layer by layer; the file's
; layout: its offset in the data region, uploaded whole)
plan_tensors:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
%ifdef OPS_MTP
    call dr_can                         ; (a layer that nobody here runs takes no memory)
    mov [rel dr_may],eax
%endif
    mov eax,[r12+PH_LAY]
    cmp eax,LAY_GGUF                    ; the file's bytes as they lie, for a pack that has rows for them
    jne .rows
    call pack_reads_file
    jnz .rows
    mov eax,LAY_PACK
.rows:
    mov [rel g_lay],eax
    mov qword [rel g_wts_bytes],0
    mov dword [rel rc_any],0
    cmp eax,LAY_GGUF
    jne .pack
    mov rax,[rel g_data_bytes]
    mov [rel g_wts_bytes],rax
.pack:
    xor ebx,ebx                         ; tensor decl
.d: cmp ebx,[r12+PH_NTE]
    jae .ok
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    cmp dword [r12+rax+4],0             ; per layer?
    jne .grp
    mov dword [rel g_L],0
    mov edi,ebx
    call tensor_rec
    test rax,rax
    jnz .g1
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    cmp dword [r12+rax+8],0             ; optional
    jne .gn
    jmp .miss
.g1:
    mov rdi,rax
    mov esi,ebx
    mov [rel g_pdecl],esi
    call type_ok
    test eax,eax
    jz .bad
    call place
    test rax,rax
    jnz .bad
.gn:
    inc ebx
    jmp .d
.grp:
    ; the group: decls ebx .. r13-1 are per layer
    mov r13d,ebx
.ge:
    inc r13d
    cmp r13d,[r12+PH_NTE]
    jae .gl
    mov eax,[r12+PH_TE]
    imul ecx,r13d,12
    add rax,rcx
    cmp dword [r12+rax+4],0
    jne .ge
.gl:
    xor r14d,r14d                       ; layer
.lay:
    mov [rel g_L],r14d
    cmp r14d,[rel g_ltrunk]             ; the layer for drafts behind the others: only where it runs, and no file is refused for it
    jb .trunk
%ifdef OPS_MTP
    ja .gend
    cmp dword [rel dr_may],0
    je .gend
%else
    jmp .gend
%endif
.trunk:
    mov edi,ebx                         ; the group's first: its absence ends it
    call tensor_rec
    test rax,rax
    jz .gend
    mov r15d,ebx
.gt:
    cmp r15d,r13d
    jae .gnext
    mov edi,r15d
    call tensor_rec
    test rax,rax
    jnz .gp
    mov eax,[r12+PH_TE]
    imul ecx,r15d,12
    add rax,rcx
    cmp dword [r12+rax+8],0
    jne .gs
%ifdef OPS_MTP
    cmp r14d,[rel g_ltrunk]
    jae .undrafted
%endif
    jmp .miss
.gp:
    mov rdi,rax
    mov esi,r15d
    mov [rel g_pdecl],esi
%ifdef OPS_MTP
    cmp r14d,[rel g_ltrunk]             ; (it is recorded with the rows under test: dr_block)
    jb .typed
    push qword [rel ops_mode]
    push rax
    or dword [rel ops_mode],PM_XTEST
    call type_ok
    pop rcx
    pop qword [rel ops_mode]
    test eax,eax
    jz .undrafted
    call place
    test rax,rax
    jz .gs
.undrafted:                             ; (what of it was placed is the file's, or a few unread rows)
    mov dword [rel dr_refused],1
    jmp .gend
.typed:
%endif
    call type_ok
    test eax,eax
    jz .bad
    call place
    test rax,rax
    jnz .bad
.gs:
    inc r15d
    jmp .gt
.gnext:
    inc r14d
    cmp r14d,MAX_LAYERS
    jb .lay
.gend:
    mov [rel g_nlayers],r14d
    mov ebx,r13d
    jmp .d
.ok:
    cmp dword [rel g_lay],LAY_GGUF      ; (not the program's word: with a pack that has rows of its own for them, each tensor
    jne .done                           ; has its place already, and as many bytes as its rows there take)
    cmp dword [rel rc_any],0
    je .done
    call plan_file
.done:
    xor eax,eax
    jmp .ret
.miss:
    mov eax,[r12+PH_TE]
    imul ecx,ebx,12
    add rax,rcx
    mov eax,[r12+rax]
    mov rdi,r12
    call prog_str
    mov [rel g_miss],rdi
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; type_ok(rdi = tensor record, esi = its decl) -> eax 1 when the program
; serves its GGUF type (rdi kept); else g_miss = its name, g_bad_type = 1
type_ok:
    mov r8,[rel g_prog]
    mov eax,[r8+PH_TMASK]
    add rax,r8
    mov eax,[rax+rsi*4]
    test eax,eax
    jz .ok
    mov ecx,[r8+PH_EXT]                 ; without the types that only rows under test read
    test ecx,ecx
    jz .mask
    cmp dword [r8+rcx],7
    jb .mask
    mov ecx,[r8+rcx+EXT_TT]
    test ecx,ecx
    jz .mask
    add rcx,r8
    mov ecx,[rcx+rsi*4]
    test dword [rel ops_mode],PM_FTEST
    jnz .mask
    test dword [rel ops_mode],PM_XTEST
    jz .tt
    and ecx,(1 << WT_IQ4_XS) | (1 << WT_IQ4_NL)     ; (whose rows under test are fast mode's alone)
.tt:
    not ecx
    and eax,ecx
.mask:
    call lone_half
    jc .no
    mov ecx,[rdi+TR_TYPE]
    cmp ecx,WT_MXFP4                    ; (in the masks' bit 31)
    je .mx
    cmp ecx,WT_NVFP4                    ; (in bit 5: a type that ggml took back)
    je .nv
    cmp ecx,5
    je .no
    cmp ecx,31
    jae .no
    jmp .bit
.nv:
    mov ecx,5
    jmp .bit
.mx:
    mov ecx,31
.bit:
    bt eax,ecx
    jnc .no
.ok:
    mov eax,1
    ret
.no:
    call stand_in                       ; another type that its place takes (recode.inc)
    test eax,eax
    jnz .ok
    call type_said
    xor eax,eax
    ret

; type_said(rdi = tensor record): g_miss = its name and that it is the type, g_bad_type = 1.  Keeps rdi, rsi
type_said:
    push rdi
    push rsi
    mov rsi,[rdi+TR_NAME]
    mov ecx,[rdi+TR_NLEN]
    cmp ecx,120
    jbe .cp
    mov ecx,120
.cp:
    lea rdi,[rel g_miss_buf]
    mov [rel g_miss],rdi
    rep movsb
    mov dword [rdi],' (ty'
    mov dword [rdi+4],'pe) '
    mov byte [rdi+8],0
    pop rsi
    pop rdi
    mov byte [rel g_bad_type],1
    ret

; place(rdi = tensor record) -> rax 0 | -1: layout, stride, offset
place:
    push rbx
    mov rbx,rdi
    cmp dword [rbx+TR_STRIDE],0
    jne .ok                             ; placed already (a tensor read twice)
    mov dword [rbx+TR_USED],1
    mov eax,[rel g_lay]
    mov [rbx+TR_LAY],eax
    cmp eax,LAY_GGUF
    jne .pk
    mov eax,[rbx+TR_SRCSTR]
    test eax,eax
    jz .bad
    cmp eax,STAGE_BYTES
    ja .bad
    mov [rbx+TR_STRIDE],eax
    mov rax,[rbx+TR_OFF]
    mov [rbx+TR_VA],rax                 ; an offset until the upload (plan_file)
%ifndef AMD_OPS                         ; (AMD's packs have layouts of their own, and never come here)
    call q8_rows
%endif
    jmp .placed
.pk:
    cmp qword [rbx+TR_NE0],1            ; a vector the file has as H rows of one f32
    jne .pads                           ; (Mamba-2's ssm_a, ssm_d): one row of H
    cmp dword [rbx+TR_TYPE],WT_F32
    jne .pads
    mov rax,[rbx+TR_NE1]
    mov [rbx+TR_NE0],rax
    mov qword [rbx+TR_NE1],1
    shl eax,2
    mov [rbx+TR_SRCSTR],eax
.pads:
    call plan_pad
    test eax,eax
    jnz .bad
    call tx_kind                        ; an expert stack (perm experts): the layout
    mov edi,[rbx+TR_TYPE]               ; for its type there, where the pack has one
    cmp eax,5                           ; (perm floats: a BF16 matrix's)
    jne .ex
    cmp edi,WT_BF16
    jne .pl
    mov eax,3
.ex:
    cmp eax,3
    jne .pl
    cmp edi,WT_Q5_1                     ; (rows for fast mode's kernels alone)
    jne .exl
    test dword [rel ops_mode],PM_FTEST | PM_GMQ
    jz .pl
.exl:
    or edi,WT_EXPERTS
    call layout_of
    test rax,rax
    jz .pl
    mov ecx,[rbx+TR_TYPE]
    mov r8,rax
    or ecx,WT_EXPERTS
    mov [rbx+TR_FTYPE],ecx
    mov eax,[r8+PL_AS]
    mov [rbx+TR_TYPE],eax
    cmp eax,WT_Q4_K                     ; its rows are the file's blocks
    jne .own
    mov dword [rbx+TR_LAY],LAY_GGUF
    jmp .own
.pl:
    mov edi,[rbx+TR_TYPE]
    call layout_of
    test rax,rax
    jz .bad
    jmp .rows
.rows:                                  ; rows of its own: rax = their layout
    mov r8,rax
    mov eax,[r8+PL_AS]                  ; rows of another type from here on
    test eax,eax
    jz .own
    mov ecx,[rbx+TR_TYPE]
    mov [rbx+TR_FTYPE],ecx
    mov [rbx+TR_TYPE],eax
.own:
    mov rax,[rbx+TR_NE0]
    xor edx,edx
    mov ecx,[r8+PL_BLK_ELEMS]
    div rcx
    test rdx,rdx
    jnz .bad
    mov ecx,[r8+PL_DST_BYTES]
    imul rax,rcx
    mov ecx,[r8+PL_ROW_ALIGN]
    dec rcx
    add rax,rcx
    not rcx
    and rax,rcx
    cmp rax,STAGE_BYTES                 ; up_one's staging buffer takes whole rows
    ja .bad
    mov [rbx+TR_STRIDE],eax
    imul rax,[rbx+TR_NE1]
    mov rcx,[rel g_wts_bytes]
    add rcx,255
    and rcx,-256
    mov [rbx+TR_VA],rcx                 ; an offset until the upload
    add rcx,rax
    mov [rel g_wts_bytes],rcx
.placed:
    call plan_perm
    test eax,eax
    jnz .bad
.ok:
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rdi,rbx
    call type_said
    mov rax,-1
    pop rbx
    ret

%ifndef AMD_OPS
; q8_rows(rbx = tensor record of a weights gguf program): a Q8_0 matrix of a dense Qwen3.5 file, its embedding and head too, gets the
; form that this family's kernels read, K codes and then the K / 32 scales, in its own place (it's as long): upload_weights writes
; it.  A mixture's are made on the GPU (pack_derive).  Not ssm_alpha and ssm_beta, whose kernels read the file's blocks
%ifdef OPS_MTP
extern of_drafts                        ; (the pack's: draft_args.inc)
%endif
%define Q8_ROWS_MIN     64              ; (more rows than these have: exact_q35_args.inc X35_ABM)
q8_rows:
    cmp dword [rbx+TR_TYPE],WT_Q8_0
    jne .r
    mov rax,[rel g_arch]
    cmp dword [rax],'qwen'
    jne .r
    cmp word [rax+4],'35'
    jne .r
    cmp byte [rax+6],0
    jne .r
    cmp qword [rbx+TR_NE1],Q8_ROWS_MIN
    jbe .r
    test dword [rbx+TR_NE0],255
    jnz .r
%ifdef OPS_MTP
    push rdi
    mov rdi,rbx
    call of_drafts                      ; (the layer for drafts reads exact mode's rows in either mode)
    pop rdi
    mov eax,LAY_Q8ROWS
    jnc .lay
%endif
    mov eax,LAY_Q8PLANAR
    mov ecx,LAY_Q8ROWS
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    cmovnz eax,ecx
.lay:
    mov [rbx+TR_LAY],eax
.r: ret
%endif

; plan_file(): a weights gguf program's file with stand-ins: the offsets of its
; tensors on the device, the file's own first, without the rewritten ones, then
; these (a tensor that no declaration reads keeps its place among the first:
; derived copies may read any)
plan_file:
    push rbx
    push r12
    push r13
    push r14
    xor r12d,r12d                       ; bytes so far
    xor r14d,r14d                       ; 0: the file's own, 1: the rewritten
.pass:
    xor r13d,r13d
.t: cmp r13,[rel g_nt]
    jae .d
    imul rbx,r13,TR_SIZE
    lea rax,[rel t_rec]
    add rbx,rax
    inc r13
    xor eax,eax
    xor ecx,ecx
    cmp [rbx+TR_SRCT],eax
    setne cl
    cmp ecx,r14d
    jne .t
    cmp dword [rbx+TR_LAY],LAY_HOST
    je .t
    mov [rbx+TR_VA],r12
    mov eax,[rbx+TR_SRCSTR]
    imul rax,[rbx+TR_NE1]
    lea r12,[r12+rax+255]
    and r12,-256
    jmp .t
.d: inc r14d
    cmp r14d,2
    jb .pass
    mov [rel g_wts_bytes],r12
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; plan_pad(rbx = tensor record, g_pdecl = its decl) -> eax 0 | -1: the program's
; perm pad to=E: rows of zeros after the file's, up to a multiple of E (a GEMM's
; tile), which the tensor has from here on (TR_NE1); TR_PROWS the file's
plan_pad:
    push r12
    push r13
    push r14
    mov r12,[rel g_prog]
    mov eax,[r12+PH_EXT]
    test eax,eax
    jz .none
    cmp dword [r12+rax],2
    jb .none
    mov eax,[r12+rax+EXT_TX]
    test eax,eax
    jz .none
    mov ecx,[rel g_pdecl]
    shl ecx,4
    add eax,ecx
    lea r13,[r12+rax]
    cmp dword [r13],4
    jne .none
    mov edi,[r13+4]
    call eval
    mov ecx,eax
    test ecx,ecx
    jz .bad
    mov rax,[rbx+TR_NE1]
    mov [rbx+TR_PROWS],eax
    add rax,rcx
    dec rax
    xor edx,edx
    div rcx
    imul rax,rcx
    mov [rbx+TR_NE1],rax
    mov dword [rbx+TR_PERM],4
.none:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    ret
.bad:
    mov eax,-1
    pop r14
    pop r13
    pop r12
    ret

; tx_kind(g_pdecl = a tensor's decl) -> eax: its row order's kind, 0: none
tx_kind:
    mov rdx,[rel g_prog]
    mov eax,[rdx+PH_EXT]
    test eax,eax
    jz .r
    cmp dword [rdx+rax],2
    jb .no
    mov eax,[rdx+rax+EXT_TX]
    test eax,eax
    jz .r
    mov ecx,[rel g_pdecl]
    shl ecx,4
    add eax,ecx
    mov eax,[rdx+rax]
.r: ret
.no:
    xor eax,eax
    ret

; plan_perm(rbx = tensor record, g_pdecl = its decl) -> eax 0 | -1: the
; device order of its rows (TR_PERM, TR_PHD, TR_PROT, TR_PROWS) when the
; program asks for one (perm, the extensions' row orders) and its hd
; evaluates to more than 0. pairs: per group of hd rows, row j < hd/2 is the
; file's row 2j and row hd/2 + j the file's 2j + 1 (llama.cpp's llama q / k
; rows, for the kernels' RoPE on halves). partial: in the first rows rows,
; per group of hd (r = rot/2, h = hd/2), rows j < r and h + j (j < r) the
; file's j and r + j (the NeoX halves of the rotary dims), the other rows of
; the group the file's rot .. hd - 1 in order (pairs the kernels' RoPE turns
; by angle 0: the RoPE table's cos 1, sin 0 past rot / 2)
plan_perm:
    push r12
    push r13
    cmp dword [rbx+TR_PERM],4           ; (plan_pad's)
    je .none
    mov dword [rbx+TR_PERM],0
    mov r12,[rel g_prog]
    mov eax,[r12+PH_EXT]
    test eax,eax
    jz .none
    cmp dword [r12+rax],2
    jb .none
    mov eax,[r12+rax+EXT_TX]
    test eax,eax
    jz .none
    mov ecx,[rel g_pdecl]
    shl ecx,4
    add eax,ecx
    lea r13,[r12+rax]
    cmp dword [r13],0
    je .none
    cmp dword [r13],3                   ; (place's)
    je .none
    cmp dword [r13],5
    je .none
    cmp dword [r13],4                   ; pad, of a tensor read in place: no room
    je .bad
    mov edi,[r13+4]
    call eval
    test eax,eax
    jz .none
    mov [rbx+TR_PHD],eax
    test eax,1
    jnz .bad
    mov ecx,eax
    mov rax,[rbx+TR_NE1]
    mov [rbx+TR_PROWS],eax
    mov [rbx+TR_PROT],ecx
    cmp dword [r13],2
    jne .chk
    mov edi,[r13+8]
    call eval
    mov [rbx+TR_PROT],eax
    test eax,1
    jnz .bad
    cmp eax,[rbx+TR_PHD]
    ja .bad
    mov edi,[r13+12]
    call eval
    cmp rax,[rbx+TR_NE1]
    ja .bad
    mov [rbx+TR_PROWS],eax
.chk:
    mov eax,[rbx+TR_PROWS]
    xor edx,edx
    div dword [rbx+TR_PHD]
    test edx,edx
    jnz .bad
    mov eax,[r13]
    mov [rbx+TR_PERM],eax
.none:
    xor eax,eax
    pop r13
    pop r12
    ret
.bad:
    mov eax,-1
    pop r13
    pop r12
    ret

; perm_src(rbx = tensor record, rax = device row) -> rax = the file's row
; at it (TR_PERM). Clobbers rcx, rdx, r8 - r10.
perm_src:
    mov r8d,[rbx+TR_PERM]
    test r8d,r8d
    jz .r
    cmp eax,[rbx+TR_PROWS]
    jae .r
    xor edx,edx
    mov ecx,[rbx+TR_PHD]
    div rcx                             ; rax group, rdx j
    imul rax,rcx                        ; the group's first row
    shr ecx,1                           ; h
    cmp r8d,1
    jne .partial
    cmp edx,ecx
    jae .odd
    lea rax,[rax+rdx*2]
    ret
.odd:
    sub edx,ecx
    lea rax,[rax+rdx*2+1]
    ret
.partial:
    mov r9d,[rbx+TR_PROT]
    mov r10d,r9d
    shr r10d,1                          ; r
    cmp edx,ecx
    jae .hi
    cmp edx,r10d
    jb .same                            ; j < r: j
    sub edx,r10d
    add edx,r9d                         ; r <= j < h: rot + (j - r)
    jmp .same
.hi:
    sub edx,ecx                         ; i = j - h
    cmp edx,r10d
    jae .rest
    add edx,r10d                        ; i < r: r + i
    jmp .same
.rest:
    sub edx,r10d
    add edx,r9d
    add edx,ecx
    sub edx,r10d                        ; rot + (h - r) + (i - r)
.same:
    add rax,rdx
.r: ret

; layout_of(edi = type) -> rax = pack layout row or 0
layout_of:
    lea rax,[rel pack_layouts]
.l: lea rcx,[rel pack_layouts_end]
    cmp rax,rcx
    jae .no
    cmp [rax+PL_WT],edi
    je .r
    add rax,PL_SIZE
    jmp .l
.no:
    xor eax,eax
.r: ret

; mark_groups: exact mode of the dense families reads a layer's q, k and v, and
; its gate and up, as the CPU engines' loaders keep them (docs/EXACT.md, "Which
; Q6_K matrices"): the file's rows where a group has one type, or v is Q6_K
; beside Q4_K q and k; else the Q8_0 rows of each, in every call (TR_ONLY2)
mark_groups:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN3
    jne .r
    xor ebx,ebx
.l: cmp rbx,[rel g_nt]
    jae .r
    imul r12,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r12,rax
    inc rbx
    mov ebp,[r12+TR_NLEN]
    cmp ebp,16
    jb .l
    cmp ebp,MG_NAME
    ja .l
    mov rsi,[r12+TR_NAME]
    cmp dword [rsi],'blk.'
    jne .l
    lea rdi,[rel g_mgname]
    mov ecx,ebp
    rep movsb
    lea r14,[rel g_mgname]
    add r14,rbp                         ; past the name
    cmp dword [rel g_arch_buf],'gemm'
    je .gemma
    cmp dword [rel g_arch_buf],'muse'
    je .muse
    cmp dword [r12+TR_TYPE],WT_Q6_K     ; a Mamba-2 mixer's Q6_K matrices: read as
    jne .nssm                           ; Q8_0 rows alone (the same table)
    mov rax,'ssm_in.w'
    cmp [r14-13],rax
    je .ssm
    mov rax,'ssm_out.'
    cmp [r14-14],rax
    jne .nssm
.ssm:
    mov dword [r12+TR_ONLY2],1
    jmp .l
.nssm:
    mov rax,'q.weight'
    cmp [r14-8],rax
    je .qkv
    mov rax,'e.weight'
    cmp [r14-8],rax
    jne .l
    mov rax,'ffn_gate'
    cmp [r14-15],rax
    jne .l
    ; gate and up: "ffn_up.weight" is two bytes shorter
    mov dword [r14-11],'up.w'
    mov dword [r14-7],'eigh'
    mov byte [r14-3],'t'
    lea rdi,[rel g_mgname]
    lea esi,[rbp-2]
    call t_find
    test rax,rax
    jz .l
    mov ecx,[r12+TR_TYPE]
    cmp ecx,[rax+TR_TYPE]
    je .l
    mov dword [r12+TR_ONLY2],1
    mov dword [rax+TR_ONLY2],1
    jmp .l
.qkv:
    mov rax,'n_q.weig'
    cmp [r14-10],rax
    jne .l
    mov byte [r14-8],'k'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    test rax,rax
    jz .l
    mov r13,rax
    mov byte [r14-8],'v'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    test rax,rax
    jz .l
    mov ecx,[r12+TR_TYPE]
    mov edx,[rax+TR_TYPE]
    cmp ecx,[r13+TR_TYPE]
    jne .mix
    cmp ecx,edx
    je .l
    cmp ecx,WT_Q4_K
    jne .mix
    cmp edx,WT_Q6_K
    je .l
.mix:
    mov dword [r12+TR_ONLY2],1
    mov dword [r13+TR_ONLY2],1
    mov dword [rax+TR_ONLY2],1
    jmp .l
.gemma:
    call mark_gemma
    jmp .l
.muse:
    mov rax,'q.weight'
    cmp [r14-8],rax
    jne .gemma
    call mark_muse
    jmp .l
.r: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; mark_gemma(r12 = tensor record, rbp = its name's length, r14 = past its name
; in g_mgname): Gemma 4's rows of the same table: q, k (and v, which a global
; layer has not) as the file has them where all are Q4_K; v is generated from
; in Q6_K beside Q4_K q and k in a sliding-window layer alone (heads of
; key_length_swa); no Q6_K attn_output, ffn_gate or ffn_up. ffn_down as in the
; other families. A layer that reads another one's cache has its q alone. Clobbers r13
mark_gemma:
    push rbx
    mov rax,'t.weight'
    cmp [r14-8],rax                     ; attn_output
    je .six
    mov rax,'p.weight'
    cmp [r14-8],rax                     ; ffn_up
    je .six
    mov rax,'e.weight'
    cmp [r14-8],rax                     ; ffn_gate, with ffn_up
    jne .q
    mov rax,'ffn_gate'
    cmp [r14-15],rax
    jne .r
    mov dword [r14-11],'up.w'
    mov dword [r14-7],'eigh'
    mov byte [r14-3],'t'
    lea rdi,[rel g_mgname]
    lea esi,[rbp-2]
    call t_find
    test rax,rax
    jz .r
    mov ecx,[r12+TR_TYPE]
    cmp ecx,[rax+TR_TYPE]
    je .six
    mov dword [rax+TR_ONLY2],1
    jmp .mark
.six:
    cmp dword [r12+TR_TYPE],WT_Q6_K
    jne .r
.mark:
    mov dword [r12+TR_ONLY2],1
.r: pop rbx
    ret
.q: mov rax,'n_q.weig'
    cmp [r14-10],rax
    jne .r
    call gm_reads
    jc .six                             ; (q alone, whatever types the file's k and v there have)
    mov byte [r14-8],'k'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    test rax,rax
    jz .r
    mov r13,rax
    mov byte [r14-8],'v'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    mov rbx,rax                         ; v, or 0
    mov ecx,[r12+TR_TYPE]
    cmp ecx,[r13+TR_TYPE]
    jne .mix
    mov edx,ecx
    test rbx,rbx
    jz .v
    mov edx,[rbx+TR_TYPE]
.v: cmp ecx,WT_Q6_K                     ; all Q6_K: read as Q8_0 rows
    je .mix
    cmp ecx,edx
    je .r
    cmp ecx,WT_Q4_K
    jne .mix
    cmp edx,WT_Q6_K
    jne .mix
    lea rdi,[rel k_hswa]                ; beside a Q6_K v: a sliding-window layer
    call meta_value
    jc .mix
    push rax
    lea rdi,[rel k_heads]
    call meta_value
    pop rcx
    jc .mix
    imul rax,rcx
    cmp rax,[r12+TR_NE1]
    je .r
.mix:
    mov dword [r13+TR_ONLY2],1
    test rbx,rbx
    jz .mark
    mov dword [rbx+TR_ONLY2],1
    jmp .mark

; gm_reads(g_mgname = a layer's tensor) -> CF = 1: the layer reads the KV cache of an earlier one (E2B's and E4B's last
; layers).  Its q is a matrix alone: the CPU engines and the graph read no k and v there, though the files have them
gm_reads:
    lea rdi,[rel k_shared]
    call meta_value
    jc .no
    push rax
    lea rdi,[rel k_blocks]
    call meta_value
    pop rcx
    jc .no
    sub eax,ecx                         ; the first one
    jb .no
    lea rsi,[rel g_mgname+4]            ; "blk.N."
    xor edx,edx
.d: movzx ecx,byte [rsi]
    sub ecx,'0'
    cmp ecx,9
    ja .n
    imul edx,edx,10
    add edx,ecx
    inc rsi
    jmp .d
.n: cmp edx,eax
    cmc
    ret
.no:
    clc
    ret

; beside_q6(rdi = the record of a Q4_K matrix) -> eax = 1: an attn_q or attn_k that exact mode's prompts read as Q8_0 rows,
; because its layer reads a Q6_K attn_v with it (the packs' pack_derive_alt); 0: it's read as the file has it
beside_q6:
    push rbx
    mov ebx,[rdi+TR_NLEN]
    cmp ebx,14
    jb .no
    cmp ebx,MG_NAME
    ja .no
    mov rsi,[rdi+TR_NAME]
    lea rdi,[rel g_mgname]
    mov ecx,ebx
    rep movsb
    lea rsi,[rdi-14]                    ; ".attn_q.weight" / ".attn_k.weight"
    cmp dword [rsi],'.att'
    jne .no
    cmp word [rsi+4],'n_'
    jne .no
    mov al,[rsi+6]
    cmp al,'q'
    je .qk
    cmp al,'k'
    jne .no
.qk:
    cmp dword [rsi+7],'.wei'
    jne .no
    mov byte [rsi+6],'v'
    lea rdi,[rel g_mgname]
    mov esi,ebx
    call t_find
    test rax,rax
    jz .no
    cmp dword [rax+TR_TYPE],WT_Q6_K
    jne .no
    call gm_reads
    jc .no
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; mark_muse(r12 = an attn_q's record, rbp, r14 as mark_gemma's): Muse Glimmer's
; q, k, v and attn_gate are one matrix to the CPU engines: the file's rows
; where all four are Q4_K, else the Q8_0 rows of each. The rest: mark_gemma
mark_muse:
    push rbx
    push r15
    mov rax,'n_q.weig'
    cmp [r14-10],rax
    jne .r
    mov byte [r14-8],'k'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    test rax,rax
    jz .r
    mov r13,rax
    mov byte [r14-8],'v'
    lea rdi,[rel g_mgname]
    mov esi,ebp
    call t_find
    test rax,rax
    jz .r
    mov rbx,rax
    mov rax,'gate.wei'                  ; "attn_gate.weight": three bytes longer
    mov [r14-8],rax
    mov word [r14],'gh'
    mov byte [r14+2],'t'
    lea rdi,[rel g_mgname]
    lea esi,[rbp+3]
    call t_find
    test rax,rax
    jz .r
    mov r15,rax
    cmp dword [r12+TR_TYPE],WT_Q4_K
    jne .mix
    cmp dword [r13+TR_TYPE],WT_Q4_K
    jne .mix
    cmp dword [rbx+TR_TYPE],WT_Q4_K
    jne .mix
    cmp dword [r15+TR_TYPE],WT_Q4_K
    je .r
.mix:
    mov dword [r12+TR_ONLY2],1
    mov dword [r13+TR_ONLY2],1
    mov dword [rbx+TR_ONLY2],1
    mov dword [r15+TR_ONLY2],1
.r: pop r15
    pop rbx
    ret

%define FIT_OVER_F      ((610 - 240) << 20)
%define FIT_OVER_X      ((610 - 350) << 20)
%define FIT_XPOS        4096
%define LEAST_F         (30 << 20)      ; what is allocated whatever a file's widths (least_bytes)
%define LEAST_X         (165 << 20)     ; ... with exact mode's forms
%define LEAST_FORMS     6               ; the pack's forms of a chunk's widest rows, bytes a value, all kinds together
%define FIT_SLOTS       (80 << 20)
%define CTX_SHIFT       9
%define CTX_STEP        (1 << CTX_SHIFT)
%define CTX_OWN         262144          ; the most a file gets of its own context, and any program: prefix.inc has room for the ids of as many
%define CTX_X           40960           ; exact mode's choice: past it older kernels read the cache
%define CTX_X_GEMMA     32768           ; (Gemma's)
%define CTX_X_GO        49152           ; (gpt-oss's: 96 chunks of 512, heads_args.inc p_h_att_bw; past them, whatever the prompt, those of a token a CTA)
%define CTX_X_MOST      48128           ; (Muse's and Lightning's: ops_pack.asm pack_ctx_max, there are none past it)
%define CTX_WANT        16384
%define CTX_LEAST       8192
; size_context: positions for the KV cache. A host's context (bm_env
; QE_MAX_SEQ: asm-llm-ops --max-seq) bounded by the program's cap, as asked, fit or not;
; the containers' (QE_SEQ_FIT, the server's TIE_CTX_LEN) in whole steps of CTX_STEP, 2,048 at least, as far as it fits;
; else the largest that fits, g_ctx_auto at most (ctx_best)
size_context:
    push rbx
    push r12
    mov r12,[rel g_prog]
    mov edi,[r12+PH_CAP]
    call eval
    mov ecx,CTX_OWN
    cmp rax,rcx
    cmova rax,rcx
    call lr_cap                         ; (longrope.inc)
    mov [rel g_ctx_cap],rax
    mov [rel g_ctx_auto],rax
%ifdef OPS_DRAFT
    call ctx_own                        ; (sm86: the model's own, past the program's cap)
%endif
    push rax
    sub rsp,8
    call pack_ctx_max                   ; and the pack's rows' last position
    add rsp,8
    pop rcx
    mov qword [rel g_ctx_top],0
    test rax,rax
    cmovz rax,rcx
    cmp rax,rcx
    cmova rax,rcx
    jae .top
    mov [rel g_ctx_top],rax             ; the pack's, below the model's
.top:
    mov [rel g_ctx_most],rax
    mov rcx,[rel g_env]
    mov rdx,[rcx+QE_MAX_SEQ]
    mov qword [rel g_ctx_ask],0
    btr rdx,QE_SEQ_FIT
    jc .ask
    test rdx,rdx
    jz .c0
    cmp rax,rdx
    cmova rax,rdx
    mov rbx,rax                         ; the host's, as asked
    mov rdx,[rel g_ctx_fours]
    test rdx,rdx
    jz .pick
    cmp rbx,rdx                         ; but in whole fours of positions where the pack has it so
    jbe .pick
    and rbx,-4
    jmp .pick
.ask:                                   ; its user's number: that many at most
    test rdx,rdx
    jz .c0
    mov [rel g_ctx_ask],rdx
    add rdx,CTX_STEP-1
    and rdx,-CTX_STEP
    mov ecx,2048
    cmp rdx,rcx
    cmovb rdx,rcx
    cmp rax,rdx
    jbe .c1
    mov rax,rdx
    mov qword [rel g_ctx_top],0
    jmp .c1
.c0:                                    ; its own choice: g_ctx_auto at most
    cmp rax,[rel g_ctx_auto]
    jbe .c1
    mov rax,[rel g_ctx_auto]
    mov qword [rel g_ctx_top],0
.c1:
    cmp rax,2048
    jb .c2
    and rax,-CTX_STEP
.c2:
    mov rbx,rax
    cmp qword [rel g_ctx_top],0
    je .rv
    mov [rel g_ctx_top],rbx
.rv:
    mov [rel g_ctx_lim],rbx
%ifdef OPS_SLOTS
    call sl_alone
%endif
    call ctx_best
.pick:
    mov [rel g_max_seq],rbx
    call lr_ready
    cmp qword [rel g_ctx_ask],0
    jne .asked
    cmp rbx,[rel g_ctx_top]
    je .say
    mov rcx,[rel g_env]                 ; its own choice: said too
    mov rdx,[rcx+QE_MAX_SEQ]
    btr rdx,QE_SEQ_FIT
    test rdx,rdx
    jne .r
    jmp .say
.asked:                                 ; as many as asked for: the host says so (READY)
    cmp rbx,[rel g_ctx_ask]
    jae .r
    cmp rbx,[rel g_ctx_lim]
    jb .short
    cmp rbx,[rel g_ctx_top]
    je .say
    jmp .r                              ; (the model's own: the host's to say)
.short:
    lea rdi,[rel s_ctx_top]
    call say
    mov rdi,rbx
    call say_dec
    lea rdi,[rel s_ctx_short]
    call say
    mov rdi,[rel g_ctx_ask]
    call say_dec
    lea rdi,[rel s_ctx_short2]
    call say
    jmp .r
.say:
    lea rdi,[rel s_ctx_top]
    call say
    mov rdi,rbx
    call say_dec
    lea rdi,[rel s_ctx_top_of]
    cmp rbx,[rel g_ctx_top]
    je .end
    mov rax,[rel g_ctx_auto]            ; the most it takes by itself: how far a host's goes
    and rax,-CTX_STEP
    cmp rbx,rax
    jne .nl
    cmp rbx,[rel g_ctx_most]
    jae .nl
    mov rcx,[rel g_env]                 ; (a host that has TIE_CTX_LEN)
    bt qword [rcx+QE_MAX_SEQ],QE_SEQ_FIT
    jnc .nl
    lea rdi,[rel s_ctx_more]
    call say
    mov rdi,[rel g_ctx_most]
    call say_dec
    lea rdi,[rel s_ctx_slow]
    cmp rbx,[rel g_ctx_cap]             ; (at a cap of 65,536 the older kernels read it already)
    jne .end
    cmp rbx,CTX_X_MOST
    jb .end
.nl:
    lea rdi,[rel s_nl]
.end:
    call say
.r:
%ifdef OPS_BIG
    cmp dword [rel g_rows_fit],0
    je .rf
    sub rsp,8
    call rows_fit
    add rsp,8
.rf:
    sub rsp,8
    call xatt_fit
    add rsp,8
%endif
    pop r12
    pop rbx
    ret

; ctx_best(rbx = positions at most, r12 = the program) -> rbx: as many of them, in steps of CTX_STEP, as fit beside
; the program's reserve and what the pack makes at load; 2,048 at least.  A file whose chunks may be larger (rows_fit)
; has the largest that leave seven eighths of the power of two that fits beside the whole reserve with small ones, so
; that a longer context makes no chunk smaller; exact mode's leave CTX_WANT positions too, or CTX_LEAST below the largest.
; A number that was asked for (g_ctx_ask) gives up nothing for larger chunks, whatever the file
ctx_best:
    push r13
    push r14
    push r15
    push rbp
    sub rsp,40                          ; [rsp] a chunk's tokens, [rsp+4] rows_max's, [rsp+8] the largest, [rsp+16] the positions at most,
    mov [rsp+16],rbx                    ; [rsp+24] those with small chunks, [rsp+32] those that a larger chunk must leave
    cmp rbx,2048
    jb .r
%ifdef OPS_BIG
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rsp+4],eax
%endif
.again:
    call reserve_bytes
    mov r13,rax
    call der_bytes                      ; and the copies the pack derives
    add r13,rax
    call alt_bytes                      ; and the Q8_0 rows it makes (exact mode's prompt rows, Qwen4's BF16)
    add r13,rax
    xor r15d,r15d                       ; exact mode's more a position (rows_fit)
    test dword [rel ops_mode],PM_EXACT
    jz .res
    mov r15d,FIT_XPOS
.res:
%ifdef OPS_BIG
    mov eax,[rsp+4]
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    cmp dword [rel g_rows_fit],0
    je .one
    mov dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK
    push r15
    push r15
    xor r15d,r15d
    mov rdi,[rsp+32]
    cmp rdi,[rel g_ctx_cap]
    cmova rdi,[rel g_ctx_cap]
    call ctx_at                         ; beside the whole reserve
    pop r15
    pop r15
    mov eax,2048
    cmp rbx,rax
    cmovb rbx,rax
    bsr rcx,rbx
    mov edx,7
    shl rdx,cl
    shr rdx,3
    cmp rax,rdx
    cmovb rax,rdx
    mov [rsp+32],rax
    call fit_over
    sub r13,rax
%endif
.one:
    mov rdi,[rsp+16]
    call ctx_at
%ifdef OPS_BIG
    cmp dword [rel g_rows_fit],0
    jne .larger
    cmp qword [rel g_ctx_ask],0         ; a number asked for that large chunks leave no room for: smaller ones
    je .min
    cmp rbx,[rsp+16]
    jae .min
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    cmp eax,MAX_CHUNK
    jbe .min
    shr eax,1
    mov ecx,MAX_CHUNK
    cmp eax,ecx
    cmovb eax,ecx
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    jmp .one
.larger:
    cmp rbx,2048
    jb .min
    mov [rsp+24],rbx
    cmp qword [rel g_ctx_ask],0
    je .own
    mov [rsp+32],rbx
.own:
%ifdef OPS_SLOTS
    cmp dword [rel sl_n],2              ; (no larger chunks in the place of a request)
    jb .big
    call sl_floor
    cmp [rsp+24],rcx
    jb .big
    cmp [rsp+32],rcx
    jae .big
    mov [rsp+32],rcx
.big:
%endif
    mov eax,[rel g_dn_big]
    mov ecx,BIG_CHUNK
    test eax,eax
    cmovz eax,ecx
    mov [rsp],eax
    mov [rsp+8],eax
.c: mov eax,[rsp]
    cmp eax,MAX_CHUNK
    jbe .small
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    mov rdi,[rsp+16]
    call ctx_at
    mov rax,[rsp+32]
    test dword [rel ops_mode],PM_EXACT
    jz .enough
    mov ecx,CTX_WANT
    mov edx,[rsp]
    cmp edx,[rsp+8]
    je .want
    mov ecx,CTX_LEAST
.want:
    cmp rcx,[rsp+24]                    ; (as many as there are with small chunks do too)
    cmova rcx,[rsp+24]
    cmp rax,rcx
    cmovb rax,rcx
.enough:
    cmp rbx,rax
    jae .fit
    shr dword [rsp],1
    jmp .c
.small:
    mov rbx,[rsp+24]
.fit:
    mov dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK  ; (rows_fit's to say)
.min:
%endif
    mov ecx,2048
%ifdef OPS_SLOTS
    call sl_floor                       ; several requests at a time: more for each of them
%endif
    cmp rbx,rcx
    jae .r
%ifdef OPS_SLOTS
%ifdef OPS_BIG
    cmp dword [rel g_rows_fit],0        ; so many requests as somebody asked for: shorter chunks first (a sliding window's caches have
    jne .fewer                          ; room for one, each request's)
    cmp dword [rel sl_n],2
    jb .fewer
    cmp byte [rel sl_auto],0
    jne .fewer
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    shr eax,1
    cmp eax,MAX_CHUNK
    jb .fewer
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    mov rcx,[rel g_chunk_max]           ; (ring(w) counts with it)
    cmp qword [rel sl_chunk],0
    jne .first
    mov [rel sl_chunk],rcx
.first:
    cmp rcx,rax
    jbe .one
    mov [rel g_chunk_max],rax
    jmp .one
.fewer:
    mov rax,[rel sl_chunk]
    test rax,rax
    jz .whole
    mov [rel g_chunk_max],rax
.whole:
%endif
    call sl_fewer                       ; not that many for so many requests at a time: for fewer
    mov rbx,[rsp+16]
    jnc .again
%endif
    mov ebx,2048
.r:
%ifdef OPS_BIG
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]  ; smaller ones than rows_max's: said
    cmp dword [rel g_rows_fit],0
    jne .x
%ifdef OPS_SLOTS
    cmp dword [rel sl_try],0
    jne .x
    cmp dword [rel sl_n],2
    jae .less
%endif
    cmp qword [rel g_ctx_ask],0
    je .x
.less:
    mov rcx,[rel g_chunk_max]
%ifdef OPS_SLOTS
    cmp rcx,[rel sl_chunk]
    cmovb rcx,[rel sl_chunk]
%endif
    cmp rcx,rax
    jbe .x
    mov [rel g_chunk_max],rax
    lea rdi,[rel s_chunks]
    call say
    mov rdi,[rel g_chunk_max]
    call say_dec
    lea rdi,[rel s_chunks_of]
    call say
.x:
%endif
    add rsp,40
    pop rbp
    pop r15
    pop r14
    pop r13
    ret

; ctx_at(rdi = positions at most, r13 = bytes taken before them, r15 = bytes more a position) -> rbx: the most, in
; steps of CTX_STEP, that fit with chunks of OC_MAX_CHUNK; 0: none.  Takes r14, rbp
ctx_at:
    push rdi
    mov rcx,[rel g_env]
    mov r14,[rcx+QE_VRAM_FREE]
    sub r14,r13                         ; for the context and the rows
    jbe .none
%ifdef OPS_BIG
    mov rbx,rdi
    call rows_bytes
    sub r14,rax
    jbe .none
%endif
    mov rbp,[rsp]                       ; steps: rbp at most, and the first bits of rbx fit
    shr rbp,CTX_SHIFT
    jz .none
    xor ebx,ebx
    bsr rcx,rbp
    mov eax,1
    shl rax,cl
.b: push rax                            ; the next bit
    add rax,rbx
    cmp rax,rbp
    ja .big
    push rbx
    mov rbx,rax
    shl rbx,CTX_SHIFT
    call ctx_bytes
    mov rcx,rbx
    imul rcx,r15
    add rax,rcx
    pop rbx
    cmp rax,r14
    ja .big
    add rbx,[rsp]
.big:
    pop rax
    shr rax,1
    jnz .b
    shl rbx,CTX_SHIFT
    pop rdi
    ret
.none:
    xor ebx,ebx
    pop rdi
    ret

; reserve_bytes() -> rax: the program's reserve, with the weights: a number that somebody measured, or a sum of a file's widths.  Never
; less than what this file's own widths take (least_bytes), whatever the program looks at
reserve_bytes:
    sub rsp,8
    mov rcx,[rel g_prog]
    mov edi,[rcx+PH_RESERVE]
    call eval
    mov [rsp],rax
    call least_bytes
    pop rcx
    cmp rax,rcx
    cmovb rax,rcx
    ret

; least_bytes() -> rax: the weights, the activations of a chunk of MAX_CHUNK tokens and the states of a fixed size as alloc_buffers makes
; them, the pack's forms of its widest rows, and what every file takes.  What grows with the context is per_pos's and the caches'
least_bytes:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push qword [rel g_max_seq]
    sub rsp,8
    mov qword [rel g_max_seq],2048
    mov r12,[rel g_prog]
    mov r14,[rel g_wts_bytes]
    xor r15d,r15d                       ; the widest row
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    inc ebx
    cmp dword [r13+4],2                 ; (a view)
    je .a
    mov edi,[r13]
    call eval
    cmp dword [r13+4],1
    jne .one
    cmp rax,r15
    cmova r15,rax
    imul rax,rax,MAX_CHUNK+1            ; (and its one row: g_act_one)
.one:
    lea r14,[r14+rax*4+512]
    jmp .a
.d: mov edi,[r12+PH_SCRATCH]
    cmp edi,-1
    je .k
    call eval
    mov r15,rax
.k: mov qword [rel g_max_seq],0         ; (a state that grows with the context is none at 0)
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .s_d
    mov eax,[r12+PH_ST]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    inc ebx
    mov qword [rsp],0                   ; the visit
.l: call visits_n
    cmp [rsp],eax
    jae .s
    mov eax,[rsp]
    call visit_set
    mov edi,[r13+4]
    cmp edi,-1
    je .on
    call eval
    test rax,rax
    jz .off
.on:
    mov edi,[r13]
    call eval
    lea r14,[r14+rax+255]
    and r14,-256
.off:
    inc dword [rsp]
    jmp .l
.s_d:
    xor eax,eax
    call visit_at0
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_forms                     ; exact mode's forms and its experts' lists, which fast mode reads some files' experts with too
%ifdef OPS_READ8
    extern r8_bytes                     ; (and Blackwell's 8-bit rows)
    mov ebx,eax
    mov rdi,r15
    call r8_bytes
    imul rax,rax,MAX_CHUNK
    add rax,rdx
    add r14,rax
    mov eax,ebx
%endif
    imul r15,r15,LEAST_FORMS * MAX_CHUNK
    lea r15,[r14+r15+LEAST_F]
    test eax,FMT_Q8E
    lea rax,[r15+LEAST_X-LEAST_F]
    cmovz rax,r15
    add rsp,8
    pop qword [rel g_max_seq]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef OPS_BIG
; fit_over() -> rax: what a program's reserve has more than is allocated, in a file of a mixture's size (rows_fit), or 0
fit_over:
    lea rdi,[rel s_k_dim]
    call meta_value
    jc .no
    cmp rax,2048
    ja .no
    cmp dword [rel g_nlayers],40
    ja .no
    mov eax,FIT_OVER_F
    test dword [rel ops_mode],PM_EXACT
    jz .r
    mov eax,FIT_OVER_X
.r:
%ifdef OPS_SLOTS
    cmp dword [rel sl_n],2              ; (several requests: a few MiB more, scripts/gpu/test_slots_memory.py)
    jb .one
    sub eax,FIT_SLOTS
.one:
%endif
    push rax                            ; as much as that only where this file's widths leave it
    call reserve_bytes
    push rax
    sub rsp,8
    call least_bytes
    add rsp,8
    pop rcx
    sub rcx,rax
    pop rax
    cmp rax,rcx
    cmova rax,rcx
    ret
.no:
    xor eax,eax
    ret
%endif

%ifdef OPS_DRAFT
; ctx_own(rax = the program's cap) -> rax: the positions a host may ask for: the model's own context, CTX_OWN of it at
; most, but for LongRoPE without the long factors (longrope.inc); and g_ctx_auto, what the engine takes by itself: in fast
; mode as many, whose kernels are the same at every length; in exact mode as many as the kernels for shorter caches read,
; and never fewer than the cap, but for gpt-oss
ctx_own:
    push rbx
    mov rbx,rax
    mov r8,[rel g_arch]
    cmp dword [rel lr_short],0          ; (longrope.inc)
    jne .r
    push r8
    lea rdi,[rel k_ownctx]
    call meta_value
    pop r8
    jc .r
    mov eax,eax
    mov ecx,CTX_OWN
    cmp rax,rcx
    cmova rax,rcx
    cmp rax,rbx
    jbe .r                              ; (the cap has it)
    mov ecx,eax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .auto
    mov ecx,CTX_X_GO                    ; (fewer than the cap)
    cmp rcx,rax
    cmova rcx,rax
    cmp dword [r8],'gpt-'
    je .auto
    mov ecx,CTX_X_MOST
    cmp dword [r8],'muse'
    je .least
    cmp dword [r8+10],'_moe'            ; nemotron_h_moe
    je .least
    mov ecx,CTX_X_GEMMA
    cmp dword [r8],'gemm'
    je .least
    mov ecx,CTX_X
.least:
    cmp rcx,rax
    cmova rcx,rax
    cmp rcx,rbx
    cmovb rcx,rbx
.auto:
    mov [rel g_ctx_auto],rcx
    mov rbx,rax
.r: mov rax,rbx
    pop rbx
    ret
%endif

; ctx_bytes(rbx = positions) -> rax: what a context of them takes of the device:
; per_pos for each, and each layer's cache (the context's cache expression)
; with MAXSEQ the positions asked about
ctx_bytes:
    push rbx
    push r12
    push r13
    mov [rel g_max_seq],rbx
    mov r12,[rel g_prog]
    mov edi,[r12+PH_PERPOS]
    call eval
    imul rbx,rax
    mov eax,[r12+PH_EXT]
    test eax,eax
    jz .d
    cmp dword [r12+rax],7
    jb .d
    mov r13d,[r12+rax+EXT_CACHE]
    cmp r13d,-1
    je .d
    xor r12d,r12d
.l: call visits_n
    cmp r12d,eax
    jae .z
    mov eax,r12d
    call visit_set
    mov edi,r13d
    call eval
    add rbx,rax
    inc r12d
    jmp .l
.z: xor eax,eax
    call visit_at0
.d: mov rax,rbx
%ifdef OPS_SLOTS
    mov r12,[rel g_prog]
    call sl_states                      ; and the other requests' states
%endif
    pop r13
    pop r12
    pop rbx
    ret

; visits_n() -> eax: a loop's turns over the layers: as many as there are, or as the
; program says (visits: a layer may come more than once)
visits_n:
    mov rcx,[rel g_prog]
    mov eax,[rcx+PH_EXT]
    test eax,eax
    jz .l
    add rcx,rax
    cmp dword [rcx],9
    jb .l
    mov edi,[rcx+EXT_VIS]
    jmp eval
.l: mov eax,[rel g_nlayers]
    ret

; visit_set(eax = a visit): it is the one at hand, and its layer (g_V, g_L)
visit_set:
    mov [rel g_V],eax
    mov rcx,[rel g_prog]
    mov edx,[rcx+PH_EXT]
    test edx,edx
    jz .l
    add rcx,rdx
    cmp dword [rcx],9
    jb .l
    mov edi,[rcx+EXT_VIS+4]
    sub rsp,8
    call eval
    add rsp,8
.l: mov [rel g_L],eax
    ret
; none at hand (eax 0)
visit_at0:
    mov [rel g_V],eax
    mov [rel g_L],eax
    ret

; used_tensor(rbx = a tensor's number) -> rdi = its record; ZF set: the program reads no such tensor (place).  Then nothing is
; made of it: it may have no memory on the card, or share a used one's.  Keeps the others but rax
used_tensor:
    imul rdi,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add rdi,rax
    cmp dword [rdi+TR_USED],0
    ret

; der_bytes() -> rax: the bytes derive_weights allocates for the layouts
; the pack derives (pack_derive: Qwen3.5's planar Q8_0 copies)
der_bytes:
    push rbx
    push r13
    sub rsp,8
    xor r13d,r13d
    xor ebx,ebx
.l: cmp rbx,[rel g_nt]
    jae .d
    call used_tensor
    jz .n
    mov esi,[rel ops_ctx+OC_FAM]
    call pack_derive
    test eax,eax
    jz .n
    test ecx,1                          ; in place: none
    jnz .n
    add r13,rdx
.n: inc rbx
    jmp .l
.d: mov rax,r13
    add rsp,8
    pop r13
    pop rbx
    ret

; alt_bytes() -> rax: the bytes derive_weights allocates for exact mode's
; prompt rows (pack_derive_alt), each piece 256-aligned
alt_bytes:
    push rbx
    push r13
    sub rsp,8
    xor r13d,r13d
    xor ebx,ebx
.l: cmp rbx,[rel g_nt]
    jae .d
    call used_tensor
    jz .n
    mov esi,[rel ops_ctx+OC_FAM]
    call pack_derive_alt
    test eax,eax
    jz .n
    add rdx,255
    and rdx,-256
    add r13,rdx
.n: inc rbx
    jmp .l
.d: mov rax,r13
    add rsp,8
    pop r13
    pop rbx
    ret

%ifdef OPS_BIG
; rows_bytes(rbx = positions) -> rax: what a chunk's rows past MAX_CHUNK take: the activations'
; (alloc_buffers), the pack's int8 rows and the experts' lists (pack_forms_alloc, moe_alloc)
rows_bytes:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [rel g_max_seq],rbx
    mov r12,[rel g_prog]
    xor r14d,r14d                       ; values a row
    xor r15d,r15d                       ; the longest
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    inc ebx
    cmp dword [r13+4],1
    jne .a
    mov edi,[r13]
    call eval
    add r14,rax
    cmp rax,r15
    cmova r15,rax
    jmp .a
.d: lea rax,[r15+r14*2]
    mov rcx,[rel g_arch]                ; (Gemma and Inkling have two forms, one of them twice)
    cmp dword [rcx],'inkl'
    je .two
    cmp dword [rcx],'gemm'
    jne .g
.two:
    add rax,r15
.g: lea rax,[rax*2+16384]
%ifdef OPS_READ8
    push rax
    mov rdi,r15
    call r8_bytes
    pop rcx
    add rax,rcx
%endif
    mov ecx,[rel ops_ctx+OC_MAX_CHUNK]
    sub ecx,MAX_CHUNK
    imul rax,rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

%ifdef OPS_DRAFT
; gm_mode(): PM_GMF, or PM_GMX in exact mode, for a Gemma file on a GPU that has run it with the
; newer kernels (gemma_rows.inc GROW, GXROW), the larger chunks and the branches side by side
gm_mode:
    mov rcx,[rel g_arch]
    cmp dword [rcx],'gemm'
    jne .r
    lea rdi,[rel s_k_dim]
    call meta_value
    jc .r
    mov edx,[rel gpu_sm_count]          ; (what may start: cards.inc)
    lea rcx,[rel gm_sms]
.l: cmp dword [rcx],0
    je .r
    cmp eax,[rcx]
    jne .n
    cmp edx,[rcx+4]
    je .y
.n: add rcx,12
    jmp .l
.y: mov eax,[rcx+8]
    test dword [rel ops_mode],PM_EXACT
    jz .set
    mov eax,PM_GMX
.set:
    or [rel ops_mode],eax
.r: ret
%endif

%ifdef OPS_BIG
; rows_fit(rbx = positions, r12 = the program) -> rbx: OC_MAX_CHUNK and g_chunk_max: BIG_CHUNK, or half
; of it, if the buffers for that many rows fit into what the context leaves free, else MAX_CHUNK.
; The engine's own choice has left room for them (ctx_best).
; The program's reserve is a round number, more than what is allocated beside the weights, and
; a context is chosen with it.  What is left over goes by what the engine did allocate for
; Qwen3.6-35B-A3B at 512 rows (scripts/gpu/trace): 210 MiB in fast mode and 311 in exact mode,
; whose attention may ask for 2.5 KiB a position more (exact_args.inc x_keep, on 80 SMs).  A larger model
; goes by the reserve
rows_fit:
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    call reserve_bytes
    mov r13,rax
    call der_bytes
    add r13,rax
    call alt_bytes
    add r13,rax
    xor r15d,r15d                       ; exact mode's more a position
    call fit_over
    test eax,eax
    jz .avail
    sub r13,rax
    test dword [rel ops_mode],PM_EXACT
    jz .avail
    mov r15d,FIT_XPOS
.avail:
    mov rcx,[rel g_env]
    mov r14,[rcx+QE_VRAM_FREE]
    sub r14,r13                         ; for the context and the rows
    jbe .r
    mov ecx,[rel g_dn_big]
    mov edx,BIG_CHUNK
    test ecx,ecx
    cmovz ecx,edx
    mov [rel ops_ctx+OC_MAX_CHUNK],ecx
.t: call rows_bytes                     ; (0 for MAX_CHUNK)
    mov rbp,rax
    call ctx_bytes
    mov rcx,rbx
    imul rcx,r15
    add rax,rcx
    add rax,rbp
    cmp rax,r14
    jbe .ok
    cmp dword [rel ops_ctx+OC_MAX_CHUNK],MAX_CHUNK
    jbe .ok
    shr dword [rel ops_ctx+OC_MAX_CHUNK],1
    jmp .t
.ok:
    mov [rel g_max_seq],rbx
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    mov [rel g_chunk_max],rax
    cmp eax,MAX_CHUNK
    je .r
    lea rdi,[rel s_chunks]
    call say
    mov rdi,[rel g_chunk_max]
    call say_dec
    lea rdi,[rel s_chunks_of]
    call say
.r: mov [rel g_max_seq],rbx
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    ret
%endif

; rows_max(): the tokens a prompt chunk has at most: OC_MAX_CHUNK, which the buffers are made
; for, and g_chunk_max (TIE_CHUNK=N: at most N). MAX_CHUNK; for Qwen4 on the sm86
; pack BIG_CHUNK: 512 tokens go to nearly all of a layer's 256 experts, whose weights are most
; of what a chunk reads, and more tokens read them only once too. So for Nemotron's files with
; experts (128), and for Gemma 4's, with experts (128) or without, on the GPUs of gm_mode,
; and for Inkling 2's under test. Nemotron's without experts have it for the SMs that a matrix's
; last tiles leave idle: 512 tokens make 1.4 tiles for each of an L40S's, 2,048 make 5.5. For
; Qwen3.5's mixtures too, and Qwen3's in fast mode, if they fit (rows_fit: such a file fills a card of 24 GB, and the context goes first), or
; TIE_CHUNK's, fit or not. For gpt-oss in fast mode, too (sm86): an L40S read 8,192 tokens 23% faster than in chunks of 512.
; And for dense files in fast mode, up to as many as dense.inc's rule says. On Blackwell for the
; same mixtures, Nemotron's files and gpt-oss (big120)
rows_max:
%ifdef OPS_DRAFT
    call gm_mode
%endif
    mov eax,MAX_CHUNK
%ifdef OPS_BIG
    cmp dword [rel pack_name],'sm90'
    je .b120
    cmp dword [rel pack_name],'sm12'
    jne .nv
.b120:
    mov rcx,[rel g_arch]
    call big120
    jnz .mix
    cmp dword [rel g_card],CARD_SPARK   ; a card whose mixtures don't have them yet: its dense files, by the rule
    je .set
    cmp qword [rel g_fam_send],0
    jne .set
    call dn_chunks
    test edx,edx
    jnz .fit
    jmp .set
.mix:
    cmp dword [rcx],'gpt-'
    je .big
    cmp dword [rcx],'gemm'
    je .big
.nv:
    mov rcx,[rel g_arch]
    mov rdx,'nemotron'
    cmp [rcx],rdx
    je .big
    mov rcx,[rel g_arch]
    mov rdx,'qwen35mo'
    cmp [rcx],rdx
    jne .q3
.fit:
    cmp dword [rel g_rows_fit],0        ; (a second start: g_chunk_max is the first's)
    jne .set
    mov rcx,[rel g_chunk_max]
    test rcx,rcx
    jnz .asked
    mov dword [rel g_rows_fit],1
    jmp .set
.asked:
    cmp rcx,rax
    jbe .set
    lea eax,[rcx+127]                   ; (whole tiles of the kernels that read most tokens at once: they fill the last one)
    and eax,-128
    jmp .set
.q3:                                    ; (Qwen3-30B-A3B in fast mode)
    mov rdx,'qwen3moe'
    cmp [rcx],rdx
    jne .q4
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fit
    jmp .set
.q4:
    mov rdx,'qwen4exp'
    cmp [rcx],rdx
    je .big
%ifdef OPS_DRAFT                       ; (sm86)
    cmp dword [rcx],'gpt-'              ; (gpt-oss in fast mode)
    jne .dense
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fit
    jmp .set
.dense:
%endif
    call dn_chunks
    test edx,edx
    jnz .fit
    mov rdx,'inkling2'                  ; (its 128 experts: under test)
    cmp [rcx],rdx
    je .ink
    cmp dword [rcx],'gemm'
    jne .set
    test dword [rel ops_mode],PM_FTEST | PM_XTEST | PM_GMF | PM_GMX
    jz .set
    jmp .big
.ink:
    test dword [rel ops_mode],PM_FTEST | PM_XTEST
    jz .set
.big:
    mov eax,BIG_CHUNK
.set:
%endif
%ifdef OPS_TIGHT                        ; a test's (scripts/gpu/test_kernel_widths.py): buffers for TIE_CHUNK's tokens and no more, so that a
    mov rcx,[rel g_chunk_max]           ; chunk of them ends where its buffers do
    add ecx,127                         ; (whole tiles: kernels fill the last one)
    and ecx,-128
    cmovnz eax,ecx
%endif
    mov [rel ops_ctx+OC_MAX_CHUNK],eax
    mov rcx,[rel g_chunk_max]
    dec rcx                             ; (0: not set)
    cmp rcx,rax
    jb .r
    mov [rel g_chunk_max],rax
.r: ret

%include "cards120.inc"
%ifdef OPS_BIG
; big120() -> ZF clear: a Blackwell card that takes chunks of more than MAX_CHUNK tokens (cards120.inc),
; or rows under test were asked for. Never confidential mode, where the server copies the chunk's words (gpu/bm/cc). Nor
; a DGX Spark's 48, whose launches are gpu/arm64's, but with TIE_CHUNK and the rows under test: what engine_test.py
; compares that engine's launches with (HOW_LONG). Keeps eax
big120:
    cmp dword [rel g_card],CARD_SPARK
    je .spark
    cmp qword [rel g_fam_send],0
    jne .no
    test dword [rel ops_mode],PM_FTEST | PM_XTEST
    jnz .r
    push rdx
    call card120
    cmp dword [rdx+4],MAX_CHUNK
    pop rdx
    ja .yes
.no:
    cmp eax,eax
    ret
.spark:
    cmp qword [rel g_chunk_max],MAX_CHUNK
    jbe .no
    test dword [rel ops_mode],PM_FTEST | PM_XTEST
    ret
.yes:
    test esp,esp                        ; (never 0)
.r: ret

; xatt_fit(rbx = the context's positions, r12 = the program): k_x_attn_p's memory for a Qwen3 file in exact mode: OC_XATT_N,
; a slot for each 4 query heads, token and chunk of 512 positions, up to XATT_MOST (exact_attnp.inc), and
; PM_XATT, which takes its row, on a GPU that has run it and gains by it (xatt_sms) and where the context leaves
; room: no context is smaller for it. With rows under test (TIE_EXACT=t) for any file, where there is room
xatt_fit:
    push r13
    push r14
    sub rsp,8
    mov dword [rel ops_ctx+OC_XATT_N],0
    and dword [rel ops_mode],~PM_XATT
    test dword [rel ops_mode],PM_EXACT
    jz .r
    lea rdi,[rel k_heads]
    call meta_value
    jc .r
    mov r13d,eax
    shr r13d,2
    lea rax,[rbx+MAX_CHUNK-1]
    and rax,-MAX_CHUNK
    imul r13,rax
    mov eax,XATT_MOST
    cmp r13,rax
    cmova r13,rax
    test dword [rel ops_mode],PM_XTEST
    jnz .fit
    mov rcx,[rel g_arch]
    mov eax,[rcx+4]                     ; "qwen3" and its end
    and eax,0xffff
    cmp dword [rcx],'qwen'
    jne .r
    cmp eax,'3'
    jne .r
    mov edx,[rel g_card]
    mov eax,[rel pack_name]
    lea rcx,[rel xatt_sms]
.l: cmp dword [rcx],0
    je .r
    cmp eax,[rcx]
    jne .n
    cmp edx,[rcx+4]
    je .fit
.n: add rcx,8
    jmp .l
.fit:
    call reserve_bytes
    mov r14,rax
    call der_bytes
    add r14,rax
    call alt_bytes
    add r14,rax
    call rows_bytes
    add r14,rax
    call ctx_bytes
    add r14,rax
    imul rax,r13,XATT_SLOT
    add r14,rax
    mov rcx,[rel g_env]
    cmp r14,[rcx+QE_VRAM_FREE]
    ja .r
    mov [rel ops_ctx+OC_XATT_N],r13d
    test dword [rel ops_mode],PM_XTEST
    jnz .r
    or dword [rel ops_mode],PM_XATT
.r: mov [rel g_max_seq],rbx
    add rsp,8
    pop r14
    pop r13
    ret
%endif

%ifdef OPS_BIG
%include "dense.inc"
%endif

; alloc_runtime() -> rax 0 | -1: staging, the op runtime and its code
alloc_runtime:
    mov edi,STAGE_BYTES
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_stage],rax
    mov rsi,rax
    call ops_init
    test rax,rax
    jnz .oom
    call ops_upload_code
    test rax,rax
    jnz .oom
    xor eax,eax
    ret
.oom:
    mov rax,-1
    ret

; upload_weights() -> rax 0 | -1
upload_weights:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call fin_init
    mov rdi,[rel g_wts_bytes]
    test rdi,rdi
    jz .ok
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_wts_va],rax
    ; every placed tensor's offset becomes its VA
    xor ebx,ebx
.va:
    cmp rbx,[rel g_nt]
    jae .va_d
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    je .va_n
    cmp dword [rcx+TR_LAY],LAY_HOST     ; a second GGUF's: in host memory
    je .va_n
    mov rax,[rel g_wts_va]
    add [rcx+TR_VA],rax
.va_n:
    inc rbx
    jmp .va
.va_d:
%ifdef PLAN_ONLY                        ; (a test's, without a card: does a file start?  Its weights stay where they are)
    jmp .ok
%endif
    cmp dword [rel g_lay],LAY_GGUF
    jne .pack
    ; the file's layout: every tensor at its offset (derived copies may read any)
    xor ebx,ebx
.ga:
    cmp rbx,[rel g_nt]
    jae .gd
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    jne .gn
    mov eax,[rcx+TR_SRCSTR]
    mov [rcx+TR_STRIDE],eax
    mov dword [rcx+TR_LAY],LAY_GGUF
    mov rax,[rcx+TR_OFF]
    cmp dword [rel rc_any],0
    je .gv
    mov rax,[rcx+TR_VA]                 ; (plan_file's)
.gv:
    add rax,[rel g_wts_va]
    mov [rcx+TR_VA],rax
.gn:
    inc rbx
    jmp .ga
.gd:
    cmp dword [rel rc_any],0
    jne .each
    ; the data region, whole, in staging-sized pieces
    mov r12,[rel g_data]
    mov r13,[rel g_wts_va]
    mov r14,[rel g_data_bytes]
.g: test r14,r14
    jz .rc
    mov r15d,STAGE_BYTES
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[rel g_stage]
    mov rsi,r12
    mov rdx,r15
    call stream
    mov rdi,r12
    mov rsi,r15
    call fin_range
    mov rdi,r13
    mov rsi,[rel g_stage]
    mov rdx,r15
    call fam_dma
    add r12,r15
    add r13,r15
    sub r14,r15
    jmp .g
.each:                                  ; tensor by tensor, at plan_file's offsets
.rc:                                    ; then those that get other rows (sl_head_rows, q8_rows)
    xor ebp,ebp
.rcl:
    cmp rbp,[rel g_nt]
    jae .ok
    imul rbx,rbp,TR_SIZE
    lea rdx,[rel t_rec]
    add rbx,rdx
    inc rbp
    cmp dword [rbx+TR_STRIDE],0         ; (of a type that nothing reads)
    je .rcl
    cmp dword [rbx+TR_LAY],LAY_HOST
    je .rcl
    cmp dword [rbx+TR_LAY],LAY_GGUF
    jne .rco
    cmp dword [rel rc_any],0
    je .rcl
.rco:
    call up_one
    test rax,rax
    jnz .oom
    jmp .rcl
.pack:
    ; tensors in device order (their VAs ascending): each converted on the
    ; CPU, whole rows per staging chunk
    mov qword [rel g_cur_va],0
.next:
    ; the placed tensor with the lowest VA above g_cur_va
    xor ebp,ebp
    mov r8,-1
    xor ebx,ebx
.sc:
    cmp rbx,[rel g_nt]
    jae .sc_d
    imul rcx,rbx,TR_SIZE
    lea rdx,[rel t_rec]
    add rcx,rdx
    cmp dword [rcx+TR_STRIDE],0
    je .sc_n
    mov rax,[rcx+TR_VA]
    cmp rax,[rel g_cur_va]
    jb .sc_n
    cmp rax,r8
    jae .sc_n
    mov r8,rax
    mov rbp,rcx
.sc_n:
    inc rbx
    jmp .sc
.sc_d:
    test rbp,rbp
    jz .ok
    mov rax,[rbp+TR_VA]
    inc rax
    mov [rel g_cur_va],rax
    mov rbx,rbp
    call up_one
    test rax,rax
    jnz .oom
    jmp .next
.ok:
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; up_one(rbx = tensor record) -> rax 0: converted rows through staging
up_one:
    push r12
    push r13
    push r14
    push r15
    call src_stride
    mov [rel g_ustr],rax
    cmp dword [rel g_lay],LAY_GGUF
    jne .lays
    lea rax,[rel rc_file]               ; the file's own, but for sl_head_rows' and q8_rows'
    cmp dword [rbx+TR_LAY],LAY_GGUF
    je .lay
.lays:
    mov edi,[rbx+TR_FTYPE]
    test edi,edi
    jnz .ft
    mov edi,[rbx+TR_TYPE]
.ft:
    call layout_of
.lay:
    mov r15,rax
    mov r12,[rbx+TR_OFF]
    add r12,[rel g_data]                ; source row
    mov r13,[rbx+TR_VA]                 ; device row
    mov r14,[rbx+TR_NE1]
    mov qword [rel g_urow],0
.chunk:
    test r14,r14
    jz .done
    mov eax,STAGE_BYTES
    xor edx,edx
    mov ecx,[rbx+TR_STRIDE]
    div rcx
    cmp rax,r14
    cmova rax,r14
    push rax
    push rax
    mov rcx,rax
    mov rdi,[rel g_stage]
.row:
    push rcx
    push rdi
    mov rsi,r12
    cmp dword [rbx+TR_PERM],0           ; the program's row order (plan_perm)
    je .cv
    mov rax,[rel g_urow]
    cmp dword [rbx+TR_PERM],4
    jne .perm
    cmp eax,[rbx+TR_PROWS]              ; pad: the file's rows, then zeros
    jb .cv
    mov ecx,[rbx+TR_STRIDE]
    xor eax,eax
    rep stosb
    jmp .cvd
.perm:
    call perm_src
    imul rax,[rel g_ustr]
    add rax,[rbx+TR_OFF]
    add rax,[rel g_data]
    mov rsi,rax
    mov rdi,[rsp]
.cv:
    mov rax,[rel g_urow]                ; (an embedding's rows are never reordered)
    call fin_up
    cmp dword [rbx+TR_SRCT],0
    je .same
    call rc_one
.same:
    mov rdx,[rbx+TR_NE0]
    call [r15+PL_CONVERT]
.cvd:
    inc qword [rel g_urow]
    pop rdi
    pop rcx
    mov eax,[rbx+TR_STRIDE]
    add rdi,rax
    add r12,[rel g_ustr]
    dec rcx
    jnz .row
    sfence
    mov rdx,[rsp]
    mov eax,[rbx+TR_STRIDE]
    imul rdx,rax
    push rdx
    mov rdi,r13
    mov rsi,[rel g_stage]
    call fam_dma
    pop rdx
    add r13,rdx
    pop rax
    pop rax
    sub r14,rax
    jmp .chunk
.done:
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    ret

%include "pass.inc"
%include "finite.inc"
%ifdef OPS_SLOTS
%define PFX_SLOTS       16              ; (SL_MAX)
%endif
%include "longrope.inc"
%ifdef OPS_MTP
%include "../../../../shared/guess.inc"        ; (drafts are weighed with the numbers of the CPU engines' rule, GR_L*)
%endif
%include "rings.inc"
%if KEPT
%include "prefix.inc"
%else
%include "prefixnone.inc"
%endif
%include "recode.inc"
%if STEERING
%include "steer.inc"
%else
%include "steernone.inc"
%endif

; stream(rdi = dst, rsi = src, rdx = bytes): non-temporal copy
stream:
    mov rcx,rdx
    shr rcx,6
    jz .t
.l: movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .l
.t: mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

%ifdef OPS_KEEP
; keep_rows() -> rax 0 | -1: the experts' matrices whose Q8_0 rows exact mode would make anew for every
; chunk (pack_keep_of), made once and kept beside the model: as many, in the file's order, as fit into what
; the context, the chunks' rows and the reserve leave of the card, a GiB aside.  Without the room for one:
; as before
%define KEEP_SPARE      (1 << 30)
%define KEEP_XPOS       4096            ; exact mode's more a position (rows_fit)
keep_rows:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .ok
    mov r12,[rel g_prog]
    call reserve_bytes
    mov r13,rax
    call der_bytes
    add r13,rax
    call alt_bytes
    add r13,rax
    mov rbx,[rel g_max_seq]
    call rows_bytes
    add r13,rax
    call ctx_bytes
    add r13,rax
    imul rax,rbx,KEEP_XPOS
    lea r13,[r13+rax+KEEP_SPARE]
    mov rcx,[rel g_env]
    mov r14,[rcx+QE_VRAM_FREE]
    sub r14,r13
    jbe .ok
    mov eax,[rel ops_keep_mb]           ; the host's limit (TIE_KEEP_MB), + 1
    test eax,eax
    jz .room
    dec eax
    shl rax,20
    cmp r14,rax
    cmova r14,rax
.room:
    ; which: its offset + 1 in keep_off
    xor r15d,r15d                       ; bytes
    xor ebx,ebx
.w: cmp rbx,[rel g_nt]
    jae .w_d
    lea rsi,[rel keep_off]
    mov qword [rsi+rbx*8],0
    call used_tensor
    jz .w_n
    call pack_keep_of                   ; -> eax 0: none; rdx bytes, ecx stride
    lea rsi,[rel keep_off]
    test eax,eax
    jz .w_n
    add rdx,255
    and rdx,-256
    add rdx,r15
    cmp rdx,r14
    ja .w_n
    lea rax,[r15+1]
    mov [rsi+rbx*8],rax
    mov r15,rdx
.w_n:
    inc rbx
    jmp .w
.w_d:
    test r15,r15
    jz .ok
    mov rdi,r15
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .ok
    mov r13,rax
    lea rdi,[rel s_kept]
    call say
    mov rdi,r15
    shr rdi,20
    call say_dec
    lea rdi,[rel s_kept_of]
    call say
    mov dword [rel ops_ctx+OC_B],1
    mov dword [rel g_rows],1
    lea rdi,[rel g_prep]
    mov esi,GK_DECODE
    mov edx,1
    call ops_begin
    xor ebx,ebx
.m: cmp rbx,[rel g_nt]
    jae .m_d
    lea rax,[rel keep_off]
    mov rbp,[rax+rbx*8]
    test rbp,rbp
    jz .m_n
    lea rbp,[r13+rbp-1]                 ; the rows
    imul r12,rbx,TR_SIZE
    lea rax,[rel t_rec]
    add r12,rax
    mov rdi,r12
    call pack_keep_of
    mov r15d,ecx
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_QUANT
    mov eax,[r12+TR_TYPE]
    mov [rel g_opa+OPA_WT],eax
    mov dword [rel g_opa+OPA_WLAY],LAY_Q8ROWS
    mov dword [rel g_opa+OPA_M1],1      ; (whole matrices: p_x_keep)
    mov [rel g_opa+OPA_W],rbp
    mov rax,[r12+TR_VA]
    mov [rel g_opa+OPA_W1],rax
    mov eax,[r12+TR_STRIDE]
    mov [rel g_opa+OPA_WSTRIDE],eax
    mov [rel g_opa+OPA_LDY],r15d
    mov rax,[r12+TR_NE1]
    mov [rel g_opa+OPA_M],eax
    mov rax,[r12+TR_NE0]
    mov [rel g_opa+OPA_K],eax
    mov dword [rel g_opa+OPA_ROWS],1
    lea rdi,[rel g_opa]
    call ops_record
    test rax,rax
    jnz .bad
    mov rdi,[r12+TR_VA]
    mov rsi,rbp
    call pack_keep_add
.m_n:
    inc rbx
    jmp .m
.m_d:
    call ops_end
    test rax,rax
    jnz .bad
    lea rdi,[rel g_prep]
    call ops_run
.ok:
    xor eax,eax
    jmp .r
.bad:
    mov rax,-1
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; exact_rows_mode(): the mode in which exact mode's rows are made: exact mode as it is, under test too; in fast mode
; (the layer for drafts) as that layer is recorded, dr_block
exact_rows_mode:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .r
    mov dword [rel ops_mode],PM_EXACT | PM_XTEST
.r: ret

; derive_weights() -> rax 0 | -1: copies of tensors in a layout the pack
; makes on the GPU (pack_derive: layout, bytes, and an OP_QUANT-free relayout
; row run once), in file order, in one allocation; a layout the pack makes in
; place (pack_derive's ecx bit 0) replaces the file's rows where they are,
; through a scratch of the largest such tensor (the largest activation
; buffer, no graph having run yet, when it is large enough)
derive_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r13d,r13d                       ; bytes
    mov qword [rel g_inpl],0            ; the largest in-place tensor
    xor ebx,ebx
.sz:
    cmp rbx,[rel g_nt]
    jae .sz_d
    call used_tensor
    jz .sz_n
    mov r12,rdi
    mov esi,[rel ops_ctx+OC_FAM]
    call pack_derive                    ; -> eax layout (0: none), rdx bytes, ecx
    test eax,eax
    jz .sz_a
    mov [r12+TR_LAY],eax
    test ecx,1
    jz .sz_c
                                        ; in place: no copy (and no other tensor has bytes there: the gate)
    lea rcx,[rel t_dofs]
    mov qword [rcx+rbx*8],-1
    cmp rdx,[rel g_inpl]
    jbe .sz_a
    mov [rel g_inpl],rdx
    jmp .sz_a
.sz_c:
    mov [rel g_dtmp],rdx
    ; offset + 1 in the derived table
    lea rcx,[rel t_dofs]
    lea rax,[r13+1]
    mov [rcx+rbx*8],rax
    add r13,[rel g_dtmp]
.sz_a:
    ; a second form for exact mode's prompts (pack_derive_alt): its offset
    ; + 1 in TR_VA2 until the allocation
    mov rdi,r12
    mov esi,[rel ops_ctx+OC_FAM]
    call pack_derive_alt                ; -> eax layout (0: none), rdx bytes, ecx stride
    test eax,eax
    jz .sz_n
    mov [r12+TR_LAY2],eax
    mov [r12+TR_STRIDE2],ecx
    add r13,255
    and r13,-256
    lea rax,[r13+1]
    mov [r12+TR_VA2],rax
    add rdx,255
    and rdx,-256
    add r13,rdx
.sz_n:
    inc rbx
    jmp .sz
.sz_d:
    mov rax,r13
    or rax,[rel g_inpl]
    jz .ok
    xor r14d,r14d
    test r13,r13
    jz .sz_s
    mov rdi,r13
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
    mov r14,rax
.sz_s:
    mov rax,[rel g_big_va]              ; the in-place layouts' scratch
    mov rdx,[rel g_inpl]
    test rdx,rdx
    jz .sz_g
    cmp rdx,[rel g_big_bytes]
    jbe .sz_v
    mov rdi,rdx
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .bad
.sz_v:
    mov [rel g_inpl_va],rax
.sz_g:
    ; one dynamic graph of relayout launches
    mov dword [rel ops_ctx+OC_B],1
    mov dword [rel g_rows],1
    lea rdi,[rel g_prep]
    mov esi,GK_DECODE
    mov edx,1
    call ops_begin
    xor ebx,ebx
.pk:
    cmp rbx,[rel g_nt]
    jae .pk_d
    imul r12,rbx,TR_SIZE
    lea rcx,[rel t_rec]
    add r12,rcx
    cmp qword [r12+TR_VA2],0
    je .pk_p
    ; exact mode's prompt rows: the relayout call reads the tensor as uploaded
    mov rax,[r12+TR_VA2]
    lea r15,[r14+rax-1]
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_QUANT
    mov eax,[r12+TR_TYPE]
    mov [rel g_opa+OPA_WT],eax
    mov eax,[r12+TR_LAY2]
    mov [rel g_opa+OPA_WLAY],eax
    mov [rel g_opa+OPA_W],r15
    mov rax,[r12+TR_VA]
    mov [rel g_opa+OPA_W1],rax
    mov eax,[r12+TR_STRIDE]
    mov [rel g_opa+OPA_WSTRIDE],eax
    mov eax,[r12+TR_STRIDE2]
    mov [rel g_opa+OPA_LDY],eax
    mov rax,[r12+TR_NE1]
    mov [rel g_opa+OPA_M],eax
    mov rax,[r12+TR_NE0]
    mov [rel g_opa+OPA_K],eax
    mov dword [rel g_opa+OPA_ROWS],1
    push qword [rel ops_mode]
    push r15
    mov eax,[r12+TR_LAY2]
    cmp eax,LAY_Q8ROWS                  ; (as below)
    je .pk_x
    cmp eax,LAY_Q4ROWS
    jne .pk_f
.pk_x:
    call exact_rows_mode
.pk_f:
    lea rdi,[rel g_opa]
    call ops_record
    pop r15
    pop rcx
    mov [rel ops_mode],ecx
    test rax,rax
    jnz .bad
    mov [r12+TR_VA2],r15
.pk_p:
    lea rcx,[rel t_dofs]
    mov rax,[rcx+rbx*8]
    test rax,rax
    jz .pk_n
    imul r12,rbx,TR_SIZE
    lea rcx,[rel t_rec]
    add r12,rcx
    lea r15,[r14+rax-1]                 ; the copy
    cmp rax,-1
    jne .pk_c
    mov r15,[r12+TR_VA]                 ; in place: W = W1, the scratch in W2
.pk_c:
    ; the relayout call: OP_QUANT on a weight (W0 the copy, W1 the file's)
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_QUANT
    mov eax,[r12+TR_TYPE]
    mov [rel g_opa+OPA_WT],eax
    mov eax,[r12+TR_LAY]
    mov [rel g_opa+OPA_WLAY],eax
    mov [rel g_opa+OPA_W],r15
    mov rax,[r12+TR_VA]
    mov [rel g_opa+OPA_W1],rax
    mov eax,[r12+TR_SRCSTR]
    mov [rel g_opa+OPA_WSTRIDE],eax
    mov rax,[r12+TR_NE1]
    mov [rel g_opa+OPA_M],eax
    mov rax,[r12+TR_NE0]
    mov [rel g_opa+OPA_K],eax
    mov dword [rel g_opa+OPA_ROWS],1
    mov rax,[rel g_inpl_va]
    mov [rel g_opa+OPA_W2],rax
    push r15
    push qword [rel ops_mode]
    cmp dword [r12+TR_LAY],LAY_Q8ROWS   ; (exact mode's rows, which the layer for drafts reads in fast mode, too)
    jne .pk_m
    call exact_rows_mode
.pk_m:
    lea rdi,[rel g_opa]
    call ops_record
    pop rcx
    mov [rel ops_mode],ecx
    pop r15
    test rax,rax
    jnz .bad
    mov [r12+TR_VA],r15
.pk_n:
    inc rbx
    jmp .pk
.pk_d:
    call ops_end
    test rax,rax
    jnz .bad
    lea rdi,[rel g_prep]
    call ops_run
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; opa_clear(rdi = OPA): zero, no activations, rows 1
opa_clear:
    push rdi
    xor eax,eax
    mov ecx,OPA_SIZE
    rep stosb
    pop rdi
    mov dword [rdi+OPA_IN],NO_ACT
    mov dword [rdi+OPA_IN2],NO_ACT
    mov dword [rdi+OPA_OUT],NO_ACT
    mov dword [rdi+OPA_A3],NO_ACT
    mov dword [rdi+OPA_A3+4],NO_ACT
    mov dword [rdi+OPA_A3+8],NO_ACT
    mov dword [rdi+OPA_A3+12],NO_ACT
    mov dword [rdi+OPA_A3+16],NO_ACT
    mov dword [rdi+OPA_WT],WT_NONE
    ret

; ===========================================================================
; Activations, state, RoPE tables, scratch forms
; ===========================================================================
; alloc_buffers() -> rax 0 | -1
alloc_buffers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
    call ops_reset_acts
    mov dword [rel g_nviews],0
    mov qword [rel g_maxk],0
    mov qword [rel g_big_bytes],0
    ; activations (handles = their indices). One with rows has two buffers:
    ; MAX_CHUNK rows for a prompt chunk's forward graph, one row for a
    ; decode step's and for every head (acts_mode)
    xor ebx,ebx
.a: cmp ebx,[r12+PH_NACT]
    jae .a_d
    mov eax,[r12+PH_AC]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    mov edi,[r13]
    call eval
    cmp dword [r13+4],2
    je .view
    cmp rax,[rel g_maxk]
    jbe .mk
    mov [rel g_maxk],rax
.mk:
    shl rax,2
    mov r14,rax                         ; a row's bytes
    cmp dword [r13+4],1
    jne .one
    lea rdi,[r14+255]
    and rdi,-256
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_act_one]
    mov [rcx+rbx*8],rax
    mov eax,[rel ops_ctx+OC_MAX_CHUNK]
    imul rax,r14
    jmp .rows
.one:
%ifdef OPS_SLOTS
    call sl_whole
%endif
.rows:
    add rax,255
    and rax,-256
    mov rdi,rax
    mov r15,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_act_va]
    mov [rcx+rbx*8],rax
    cmp r15,[rel g_big_bytes]           ; the largest buffer (derive_weights' scratch)
    jbe .big
    mov [rel g_big_bytes],r15
    mov [rel g_big_va],rax
.big:
    cmp dword [r13+4],1
    je .reg
    lea rcx,[rel g_act_one]             ; without rows: the one buffer
    mov [rcx+rbx*8],rax
    jmp .reg
.view:
    shl rax,2
    mov ecx,[r13+8]                     ; the activation it views
    lea rdx,[rel g_act_va]
    mov r8,[rdx+rcx*8]
    add r8,rax
    mov [rdx+rbx*8],r8
    lea rdx,[rel g_act_one]
    mov r8,[rdx+rcx*8]
    add r8,rax
    mov [rdx+rbx*8],r8
.reg:
    lea rcx,[rel g_act_va]
    mov rdi,[rcx+rbx*8]
    call ops_act
    inc ebx
    jmp .a
.a_d:
    ; a second handle on each activation's chunk buffer, whatever the mode:
    ; a head's last_row reads its forward's rows
    xor ebx,ebx
.rh:
    cmp ebx,[r12+PH_NACT]
    jae .rh_d
    lea rcx,[rel g_act_va]
    mov rdi,[rcx+rbx*8]
    call ops_act
    lea rcx,[rel g_act_rh]
    mov [rcx+rbx*4],eax
    inc ebx
    jmp .rh
.rh_d:
    mov eax,[r12+PH_NACT]
    add eax,eax
    mov [rel g_nacts_base],eax
    mov dword [rel g_mode],0            ; the handles hold the chunk buffers
    ; per-layer state: one allocation per state, a part per layer it is on, of
    ; the size its expression gives for that layer
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .s_d
    mov eax,[r12+PH_ST]
    lea r13,[r12+rax]
    imul eax,ebx,12
    add r13,rax
    xor r14d,r14d                       ; layer
    xor r15d,r15d                       ; bytes
.sl:
    call visits_n
    cmp r14d,eax
    jae .sl_d
    mov eax,r14d
    call visit_set
    mov eax,1
    cmp dword [r13+4],-1
    je .on
    mov edi,[r13+4]
    call eval
.on:
    test rax,rax
    mov rax,-1
    jz .off
    mov edi,[r13]
    call eval
    add rax,255
    and rax,-256
    xchg rax,r15                        ; its offset, and the next one's
    add r15,rax
.off:
    imul ecx,ebx,MAX_LAYERS
    add ecx,r14d
    lea rdx,[rel g_st_off]
    mov [rdx+rcx*8],rax
    mov rdi,r15                         ; (0: the layer has none)
    sub rdi,rax
    cmp rax,-1
    mov eax,0
    cmove rdi,rax
    lea rdx,[rel g_st_len]
    mov [rdx+rcx*8],rdi
    inc r14d
    jmp .sl
.sl_d:
    mov rdi,r15
    lea rcx,[rel g_st_bytes]
    mov [rcx+rbx*8],rdi
    test rdi,rdi
    jz .s_n
%ifdef OPS_SLOTS
    call sl_times                       ; one after the other, a request's each
%endif
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    lea rcx,[rel g_st_va]
    mov [rcx+rbx*8],rax
.s_n:
    inc ebx
    jmp .s
.s_d:
    call alloc_ropes
    test rax,rax
    jnz .oom
    call alloc_forms
    test rax,rax
    jnz .oom
    ; the logits: the head's argmax input (an activation named by the program)
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; alloc_forms() -> rax 0 | -1: the scratch forms the pack's rows for this
; family read (pack_forms), the state block and the prompt ids
alloc_forms:
    push rbx
    push r12
    mov rax,[rel g_prog]
    mov edi,[rax+PH_SCRATCH]
    cmp edi,-1
    je .mk
    call eval
    mov [rel g_maxk],rax
.mk:
    mov r12,[rel g_maxk]
    lea rbx,[rel ops_ctx]
    ; the state block and ids: coherent system memory; STATE_VRAM (ops.sh,
    ; ops_sm120.sh, ops_sm70.sh): VRAM the CPU writes through the BAR, as upstream's Volta
    ; engine mirrors its state there (GMOD_VA_VRAM_STATE): a prompt chunk's
    ; kernels read it from every CTA, over PCIe from system memory (a V100's
    ; 512-token prefill: 286 ms there, 92 ms in VRAM)
    mov edi,16384
    mov esi,ALLOC_SYS
%ifdef STATE_VRAM
    cmp qword [rel g_fam_send],0        ; (a card in confidential mode: the CPU can't write its
    jne .state                          ; memory, and the server copies the block, gpu/bm/cc)
    mov esi,ALLOC_BARVRAM & ~8
.state:
%endif
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_STATE],rax
    lea rcx,[rax+0x1000]
    mov [rbx+OC_IDS],rcx
    mov rcx,[rel g_fam_back]
    test rcx,rcx
    jz .own
    mov rdi,rax                         ; the token the GPU chose (pack_out_tok)
    mov esi,STATE_BYTES
    call rcx
    mov rdi,[rbx+OC_STATE]              ; and that its looks at the rows ran (pass.inc)
    add rdi,ST_LOOKS
    mov esi,4*ST_LOOKS_N
    call [rel g_fam_back]
%ifdef OPS_SLOTS
    call sl_come_back                   ; (and those that it chooses in a pass of several requests)
%endif
.own:
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_forms                     ; -> eax FMT_* set (and PF_SHARE_Q81)
    mov r12d,eax
    test r12d,FMT_Q8_1
    jz .f16
    test r12d,PF_SHARE_Q81
    jnz .f16
    mov rdi,[rel g_maxk]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q81],rax
    mov rdi,[rel g_maxk]
    shr rdi,2
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q81_DS],rax
.f16:
    test r12d,FMT_F16P
    jz .q8
    mov rdi,[rel g_maxk]
    mov eax,[rbx+OC_MAX_CHUNK]
    imul rdi,rax
    add rdi,rdi
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_F16P],rax
.q8:
    test r12d,FMT_Q8
    jz .q8x
    mov rdi,[rel g_maxk]
    mov eax,[rbx+OC_MAX_CHUNK]
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B],rax
    mov rdi,[rel g_maxk]
    mov eax,[rbx+OC_MAX_CHUNK]
    shr eax,3
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B_SC],rax
    mov rdi,[rel g_maxk]                ; the IMMA GEMMs' activation scales and
    mov eax,[rbx+OC_MAX_CHUNK]          ; block sums, 16 bytes per 64 (PX_SS)
    shr eax,2
    imul rdi,rax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_Q8B_SS],rax
    mov edi,KQ_FX_BYTES                 ; stream-K partial tiles of its GEMMs
    mov eax,[rel ops_ctx+OC_SMS]        ; (a tile of 128 x 128 for each SM: q_nh80)
    shl eax,16
    cmp eax,edi
    cmova edi,eax
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_FX],rax
    test r12d,PF_SHARE_Q81              ; the Q8_1 row in the Q8 rows' storage
    jz .q8x
    mov rax,[rbx+OC_Q8B]
    mov [rbx+OC_Q81],rax
    mov rax,[rbx+OC_Q8B_SC]
    mov [rbx+OC_Q81_DS],rax
    mov dword [rel ops_share_q81],1
.q8x:
    test r12d,FMT_Q8XS | FMT_Q8E
    jz .fx
    ; the pack sizes its own GGUF-block GEMM forms
    mov eax,[rel g_max_seq]
    mov [rel ops_ctx+OC_SEQ],eax
    mov edi,[rel ops_ctx+OC_FAM]
    mov rsi,[rel g_maxk]
    call pack_forms_alloc
    test rax,rax
    jnz .oom
.fx:
%ifdef OPS_READ8
    extern r8_alloc
    mov rdi,[rel g_maxk]
    call r8_alloc
%endif
%ifdef OPS_SLOTS
    cmp dword [rel sl_n],2              ; several requests: fast mode's rows are read by exact mode's products
    jb .one                             ; (ops_rows_x)
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .one
    push qword [rel ops_mode]
    push rbx
    mov dword [rel ops_mode],PM_EXACT
    mov edi,[rel ops_ctx+OC_FAM]
    mov rsi,[rel g_maxk]
    call pack_forms_alloc
    pop rbx
    pop rcx
    mov [rel ops_mode],ecx
    test rax,rax
    jnz .oom
.one:
%endif
    ; argmax scratch, LANE_SCRATCH bytes of device memory a lane (draft.inc)
    mov edi,LANE_SCRATCH * DR_LANES
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rbx+OC_SCRATCH],rax
    xor eax,eax
    pop r12
    pop rbx
    ret
.oom:
    mov rax,-1
    pop r12
    pop rbx
    ret

extern pack_forms_alloc

; alloc_ropes() -> rax 0 | -1: each RoPE table of the program. static:
; cos and sin [max_seq][dims/2], shared/math.asm's FP64 math rounded to FP32;
; angles: a per-run table of [MAX_CHUNK] rows the host writes (OC_ROPE)
alloc_ropes:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[rel g_prog]
    xor ebx,ebx
.r: cmp ebx,[r12+PH_NRO]
    jae .ok
    call lr_table                       ; (longrope.inc)
    je .n
    mov eax,[r12+PH_RO]
    imul ecx,ebx,12
    add rax,rcx
    lea r13,[r12+rax]
    mov edi,[r13+4]
    call eval
    mov [rel g_rope_theta],eax
    mov edi,[r13+8]
    call eval
    mov [rel g_rope_dims],rax
    cmp dword [r13],3
    je .logs
    lea rcx,[rax-2]                     ; 2 .. MAX_ROPE, even: what inv_freq, rope_freq, rope_cache
    cmp rcx,MAX_ROPE-2                  ; and rope_host hold
    ja .bad
    test eax,1
    jnz .bad
    cmp dword [r13],1
    jne .angles
    mov [rel g_ro_idx],ebx
    call rope_static
    test rax,rax
    jnz .bad
    lea rcx,[rel g_ro_cos]
    mov rax,[rel g_tmp_cos]
    mov [rcx+rbx*8],rax
    lea rcx,[rel g_ro_sin]
    mov rax,[rel g_tmp_sin]
    mov [rcx+rbx*8],rax
    jmp .n
.angles:
    call rope_angles_init
    test rax,rax
    jnz .bad
    lea rcx,[rel g_ro_cos]
    mov rax,[rel g_angles_va]
    mov [rcx+rbx*8],rax
    lea rcx,[rel g_ro_sin]
    mov [rcx+rbx*8],rax
.n: inc ebx
    jmp .r
.logs:
    call logscale
    test rax,rax
    jz .bad
    lea rcx,[rel g_ro_cos]
    mov [rcx+rbx*8],rax
    lea rcx,[rel g_ro_sin]
    mov [rcx+rbx*8],rax
    jmp .n
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; logscale() -> rax VA | 0: f32 [max_seq]: (float)(1 + double(theta) log(double(p + 1) /
; double(dims))) for position p from dims on, 1 before (docs/EXACT.md "Inkling 2")
logscale:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp qword [rel g_rope_dims],0
    je .oom
    mov rdi,[rel g_max_seq]
    shl rdi,2
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov r15,rax
    xor r12d,r12d                       ; position
.piece:
    mov r13,r12
    xor ebx,ebx                         ; in this piece
.p: cmp r12,[rel g_max_seq]
    jae .send
    cmp ebx,STAGE_BYTES / 4
    jae .send
    mov eax,0x3f800000
    lea r14,[r12+1]
    cmp r14,[rel g_rope_dims]
    jbe .put
    cvtsi2sd xmm0,r14
    cvtsi2sd xmm1,qword [rel g_rope_dims]
    divsd xmm0,xmm1
    call log_f64
    cvtss2sd xmm1,dword [rel g_rope_theta]
    mulsd xmm0,xmm1
    mov eax,1
    cvtsi2sd xmm1,eax
    addsd xmm0,xmm1
    cvtsd2ss xmm0,xmm0
    movd eax,xmm0
.put:
    mov rcx,[rel g_stage]
    mov [rcx+rbx*4],eax
    inc rbx
    inc r12
    jmp .p
.send:
    test ebx,ebx
    jz .d
    sfence
    lea rdi,[r15+r13*4]
    mov rsi,[rel g_stage]
    lea rdx,[rbx*4]
    call fam_dma
    jmp .piece
.d: mov rax,r15
    jmp .r
.oom:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rope_static() -> rax 0 | -1: g_tmp_cos / g_tmp_sin (the dense engine's
; tables), [max_seq][dims/2]. The table's extras (g_ro_idx; the CPU engines'
; arch_rope_freqs and arch_rope_cs): rot, the frequencies over the first rot
; dims (theta ^ (-2i / rot)) and cos 1, sin 0 in the columns past rot / 2;
; rot = 0, no frequencies: every cos 1 and sin 0, for a layer without RoPE;
; freqs, each inverse frequency divided (binary64) by the tensor's f32
; value; factor, cos and sin times it (binary32) unless it is 0 or 1
rope_static:
    push rbx
    push r12
    push r13
    push r14
    push r15
    call rope_extras
    test rax,rax
    jnz .oom
    cmp qword [rel g_rope_rot],0
    je .nodivs
    lea rdi,[rel inv_freq]
    mov rsi,[rel g_rope_rot]
    test rsi,rsi
    jz .nodiv
    movd xmm0,[rel g_rope_theta]
    call init_rope_freqs
    mov rsi,[rel g_rope_div]            ; the frequencies' divisors
    test rsi,rsi
    jz .nodiv
    lea rdi,[rel inv_freq]
    mov rcx,[rel g_rope_rot]
    shr rcx,1
    jz .nodiv
.div:
    cvtss2sd xmm0,[rsi]
    movsd xmm1,[rdi]
    divsd xmm1,xmm0
    movsd [rdi],xmm1
    add rsi,4
    add rdi,8
    dec rcx
    jnz .div
.nodiv:
    call rope_yarn
    test rax,rax
    jnz .oom
.nodivs:
    mov r12,[rel g_rope_dims]
    shl r12,1                           ; bytes per position (dims/2 x 4)
    mov r13,r12
    imul r13,[rel g_max_seq]
    lea rdi,[r13*2+r12]                 ; (a row behind them: k_h_attn_l reads the one after its position, too, and leaves it)
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_tmp_cos],rax
    add rax,r13
    mov [rel g_tmp_sin],rax
    mov rax,STAGE_BYTES / 2
    xor edx,edx
    div r12
    mov r14,rax                         ; positions per piece
    xor r15d,r15d
.piece:
    cmp r15,[rel g_max_seq]
    jae .done
    mov rax,[rel g_max_seq]
    sub rax,r15
    cmp rax,r14
    cmova rax,r14
    push rax
    push rax
    xor ecx,ecx
.pos:
    cmp rcx,[rsp]
    jae .copy
    push rcx
    mov rax,rcx
    imul rax,r12
    mov rdi,[rel g_stage]
    add rdi,rax
    lea rsi,[rdi+STAGE_BYTES/2]
    push rdi
    push rsi
    lea rdx,[rel inv_freq]
    lea r8,[r15+rcx]
    mov rcx,[rel g_rope_rot]
    shr rcx,1
    jz .cs0
    call compute_rope_cs
.cs0:
    pop rsi
    pop rdi
    mov rcx,[rel g_rope_rot]
    shr rcx,1                           ; the rotary columns
    mov eax,[rel g_rope_af]
    test eax,eax
    jz .ident
    movd xmm0,eax
    xor edx,edx
.af:
    cmp rdx,rcx
    jae .ident
    movss xmm1,[rdi+rdx*4]
    mulss xmm1,xmm0
    movss [rdi+rdx*4],xmm1
    movss xmm1,[rsi+rdx*4]
    mulss xmm1,xmm0
    movss [rsi+rdx*4],xmm1
    inc rdx
    jmp .af
.ident:
    mov rdx,[rel g_rope_dims]
    shr rdx,1
.id:
    cmp rcx,rdx
    jae .idd
    mov dword [rdi+rcx*4],0x3f800000    ; cos 1, sin 0: the columns past rot / 2
    mov dword [rsi+rcx*4],0
    inc rcx
    jmp .id
.idd:
    pop rcx
    inc rcx
    jmp .pos
.copy:
    sfence
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel g_tmp_cos]
    mov rsi,[rel g_stage]
    call fam_dma
    mov rdx,[rsp]
    imul rdx,r12
    mov rdi,r15
    imul rdi,r12
    add rdi,[rel g_tmp_sin]
    mov rsi,[rel g_stage]
    add rsi,STAGE_BYTES/2
    call fam_dma
    pop rax
    pop rax
    add r15,rax
    jmp .piece
.done:
    xor eax,eax
    jmp .ret
.oom:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rope_yarn() -> rax 0 | -1: a qwen3 file's YaRN scaling (rope.scaling: type
; yarn, a factor above 1, the original context), as the CPU engine applies it:
; the frequencies in inv_freq, and g_rope_af. Another type, or yarn without
; the two, is refused as there
%include "../../../../shared/yarn.inc"
rope_yarn:
    push rbx
    mov rax,[rel g_arch]
    cmp dword [rax],'gpt-'
    je .go
    cmp dword [rax],'qwen'
    jne .no
    cmp word [rax+4],'3'                ; (and its NUL)
    jne .no
    lea rdi,[rel k_ystype]
    call kv_find
    test rax,rax
    jz .no
    cmp edx,8
    jne .bad
    cmp qword [rax],4
    jne .bad
    cmp dword [rax+8],'none'
    je .no
    cmp dword [rax+8],'yarn'
    jne .bad
    lea rdi,[rel k_ysfac]
    call meta_value
    jc .bad
    cmp eax,0x3f800000
    jbe .bad
    cmp eax,0x7f800000
    jae .bad
    mov ebx,eax
    lea rdi,[rel k_ysctx]
    call meta_value
    jc .bad
    mov eax,eax
    test rax,rax
    jz .bad
    vcvtsi2sd xmm9,xmm9,rax
    vmovd xmm0,ebx
    vcvtss2sd xmm8,xmm8,xmm0
    vcvtss2sd xmm10,xmm10,[rel g_rope_theta]
    lea rdi,[rel inv_freq]
    mov r8,[rel g_rope_rot]
    ROPE_YARN .no
    vmovd [rel g_rope_af],xmm3
.no:
    xor eax,eax
    pop rbx
    ret
.bad:
    lea rdi,[rel s_yarn]
    call say
    mov rax,-1
    pop rbx
    ret

;
; .go: a gpt-oss file's (docs/EXACT.md "gpt-oss"; shared/gptoss.inc go_setup,
; operation for operation): YaRN by correction dimensions, in binary64:
; corr(b) = hd ln(n / (b 2 pi)) / (2 ln theta), lo = max(floor(corr(fast)), 0),
; hi = min(ceil(corr(slow)), hd - 1), t_i = (i - lo) / max(hi - lo, 0.001) held
; to 0 .. 1, inv_i *= (1 / f) (1 - (1 - t_i)) + (1 - t_i); cos and sin times
; (float)(0.1 ln f + 1). [rsp] 2 ln theta, +8 lo, +16 span, +24 1 / f, +32 f
rope_yarn.go:
    sub rsp,48
    lea rdi,[rel k_ystype]
    call kv_find
    test rax,rax
    jz .gret                            ; no scaling
    cmp edx,8
    jne .gbad
    cmp qword [rax],4
    jne .gbad
    cmp dword [rax+8],'none'
    je .gret
    cmp dword [rax+8],'yarn'
    jne .gbad
    lea rdi,[rel k_ysfac]
    call meta_value
    jc .gbad
    cmp eax,0x3f800000                  ; the factor: 1 or more, finite
    jb .gbad
    cmp eax,0x7f800000
    jae .gbad
    movd xmm0,eax
    cvtss2sd xmm0,xmm0
    movsd [rsp+32],xmm0
    movsd xmm1,[rel yg_one]
    divsd xmm1,xmm0
    movsd [rsp+24],xmm1
    movd xmm0,[rel g_rope_theta]
    cvtss2sd xmm0,xmm0
    call log_f64
    addsd xmm0,xmm0
    movsd [rsp],xmm0
    lea rdi,[rel k_ysfast]
    mov eax,0x42000000                  ; 32 and 1 where the file has none
    call .corr
    jc .gbad
    roundsd xmm0,xmm0,9
    xorpd xmm1,xmm1
    maxsd xmm0,xmm1
    movsd [rsp+8],xmm0
    lea rdi,[rel k_ysslow]
    mov eax,0x3f800000
    call .corr
    jc .gbad
    roundsd xmm0,xmm0,10
    mov rax,[rel g_rope_rot]
    dec rax
    cvtsi2sd xmm1,rax
    minsd xmm0,xmm1
    subsd xmm0,[rsp+8]
    maxsd xmm0,[rel yg_min]
    movsd [rsp+16],xmm0
    lea rdi,[rel inv_freq]
    mov rcx,[rel g_rope_rot]
    shr rcx,1
    xor edx,edx
    movsd xmm3,[rel yg_one]
    xorpd xmm4,xmm4
.gmix:
    cvtsi2sd xmm0,rdx
    subsd xmm0,[rsp+8]
    divsd xmm0,[rsp+16]
    maxsd xmm0,xmm4                     ; t
    minsd xmm0,xmm3
    movapd xmm1,xmm3
    subsd xmm1,xmm0                     ; 1 - t
    movapd xmm2,xmm3
    subsd xmm2,xmm1
    mulsd xmm2,[rsp+24]
    addsd xmm2,xmm1
    mulsd xmm2,[rdi+rdx*8]
    movsd [rdi+rdx*8],xmm2
    inc rdx
    cmp rdx,rcx
    jb .gmix
    movsd xmm0,[rsp+32]
    call log_f64
    mulsd xmm0,[rel yg_tenth]
    addsd xmm0,[rel yg_one]
    cvtsd2ss xmm0,xmm0
    movd [rel g_rope_af],xmm0
.gret:
    add rsp,48
    jmp rope_yarn.no
.gbad:
    add rsp,48
    jmp rope_yarn.bad
; .corr(rdi = beta's key, eax = its default) -> xmm0, CF 1: a beta or an original
; context that is none
.corr:
    push rax
    call meta_value
    jc .cd
    mov [rsp],rax
.cd:
    pop rax
    mov eax,eax
    test eax,eax
    jz .cbad
    cmp eax,0x7f800000
    jae .cbad
    push rax
    lea rdi,[rel k_ysctx]
    call meta_value
    pop rcx
    jc .cbad
    mov eax,eax
    test rax,rax
    jz .cbad
    cvtsi2sd xmm1,rax
    movd xmm0,ecx
    cvtss2sd xmm0,xmm0
    mulsd xmm0,[rel yg_2pi]
    divsd xmm1,xmm0
    movapd xmm0,xmm1
    sub rsp,8
    call log_f64
    add rsp,8
    cvtsi2sd xmm1,qword [rel g_rope_dims]
    mulsd xmm0,xmm1
    divsd xmm0,[rsp+8]
    clc
    ret
.cbad:
    stc
    ret

; rope_extras() -> rax 0 | -1: RoPE table g_ro_idx's extras (the
; extensions' RX record: rot, freqs, factor) into g_rope_rot (default: dims),
; g_rope_div (the host's copy of the divisors in the GGUF, or 0) and
; g_rope_af (f32 bits; 0: none)
rope_extras:
    push rbx
    mov rax,[rel g_rope_dims]
    mov [rel g_rope_rot],rax
    mov qword [rel g_rope_div],0
    mov dword [rel g_rope_af],0
    mov rbx,[rel g_prog]
    mov eax,[rbx+PH_EXT]
    test eax,eax
    jz .ok
    cmp dword [rbx+rax],2
    jb .ok
    mov eax,[rbx+rax+EXT_RX]
    test eax,eax
    jz .ok
    imul ecx,[rel g_ro_idx],12
    add eax,ecx
    add rbx,rax                         ; rot, freqs, factor
    mov edi,[rbx]
    cmp edi,-1
    je .f
    call eval
    test eax,1                          ; (0: no rotation, cos 1 and sin 0 all through)
    jnz .bad
    cmp rax,[rel g_rope_dims]
    ja .bad
    mov [rel g_rope_rot],rax            ; (0: no RoPE)
.f: mov edi,[rbx+4]
    cmp edi,-1
    je .a
    mov dword [rel g_L],0
    call tref_rec
    test rax,rax
    jz .a                               ; an optional tensor the file lacks
    cmp dword [rax+TR_TYPE],WT_F32
    jne .bad
    mov rcx,[rel g_rope_rot]
    shr rcx,1
    cmp [rax+TR_NE0],rcx
    jb .bad
    mov rcx,[rax+TR_OFF]
    add rcx,[rel g_data]
    mov [rel g_rope_div],rcx
.a: mov edi,[rbx+8]
    cmp edi,-1
    je .ok
    call eval
    cmp eax,0x3f800000                  ; 1: nothing to scale (arch_rope_cs)
    je .ok
    mov [rel g_rope_af],eax
.ok:
    xor eax,eax
    pop rbx
    ret
.bad:
    mov rax,-1
    pop rbx
    ret

; rope_angles_init() -> rax 0 | -1: the per-run table (BAR VRAM, the CPU
; writes it), its frequencies and the cache of the first ROPE_CACHE_N
; positions (the qwen35 engine's x87 arithmetic: the same bytes)
rope_angles_init:
    push rbx
    mov edi,[rel ops_ctx+OC_MAX_CHUNK]
    shl edi,10
    add edi,4096                        ; (the indexer's rows after them)
    mov esi,ALLOC_BARVRAM & ~8
    call fam_alloc
    test rax,rax
    jz .oom
    mov [rel g_angles_va],rax
    mov [rel ops_ctx+OC_ROPE],rax
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fast
    ; exact mode: the CPU engines' binary64 frequencies, no cache
    lea rdi,[rel rope_freq]
    mov rsi,[rel g_rope_dims]
    movd xmm0,[rel g_rope_theta]
    call init_rope_freqs
    xor eax,eax
    pop rbx
    ret
.fast:
    ; frequencies: theta ^ (-2i / dims)
    xor ecx,ecx
.f: cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rel g_rope_dims]
    divss xmm0,xmm1
    movss [rel g_ftmp],xmm0
    fld dword [rel g_ftmp]
    fchs
    fld dword [rel g_rope_theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    lea rax,[rel rope_freq]
    fstp dword [rax+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rel g_rope_dims]
    jb .f
    ; the cache
    xor ebx,ebx
    lea rdi,[rel rope_cache]
    lea r8,[rel rope_freq]
    mov rdx,[rel g_rope_dims]
    shr rdx,1
.ct:
    cvtsi2ss xmm0,rbx
    xor ecx,ecx
.cp:
    movss xmm1,[r8+rcx*4]
    mulss xmm1,xmm0
    movss [rel g_ftmp],xmm1
    fld dword [rel g_ftmp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r9,[rdi+rdx*4]
    fstp dword [r9+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .cp
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,ROPE_CACHE_N
    jb .ct
    xor eax,eax
    pop rbx
    ret
.oom:
    mov rax,-1
    pop rbx
    ret

; rope_angles(edi = start, esi = rows): the rows' angles into the table. For Qwen4's indexer one row more, the
; first position's of the block that the rows find begun; and after two to DR_LANES rows, which can be tokens side by side
; (draft.inc), each one's two as a call of its own has them (exact_q4_args.inc q4_angles)
rope_angles:
    cmp qword [rel g_angles_va],0
    je .r
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .exact
    lea eax,[r12+r13]
    cmp eax,ROPE_CACHE_N
    ja .live
    mov rdx,[rel g_rope_dims]
    shl rdx,2
    mov eax,r12d
    imul rax,rdx
    lea rsi,[rel rope_cache]
    add rsi,rax
    mov eax,r13d
    imul rdx,rax
    mov rdi,[rel g_angles_va]
    call stream
    jmp .d
.live:
    xor ebx,ebx
    lea rdi,[rel rope_host]
.at:
    lea eax,[r12+rbx]
    call rope_live
    inc ebx
    cmp ebx,r13d
    jb .at
    mov rdx,rdi
    lea rsi,[rel rope_host]
    sub rdx,rsi
    mov rdi,[rel g_angles_va]
    call stream
.d: call rope_begun
    jne .sent
    lea rdi,[rel rope_host]
    xor ebx,ebx
.more:
    call .index
    call rope_live
    inc ebx
    call .lanes
    jb .more
    mov rdx,rdi
    lea rsi,[rel rope_host]
    sub rdx,rsi
    mov eax,r13d
    imul rax,[rel g_rope_dims]
    mov rdi,[rel g_angles_va]
    lea rdi,[rdi+rax*4]
    call stream
    add r13d,ebx
.sent:
    mov rdi,[rel g_angles_va]
    mov esi,r13d
    imul rsi,[rel g_rope_dims]
    shl rsi,2
    call fam_send
    pop r13
    pop r12
    pop rbx
.r: ret
.lanes:                                 ; ebx = rows after the call's so far -> CF: there are more
    lea eax,[r13-2]
    cmp eax,DR_LANES - 2
    ja .l1
    lea eax,[r13*2+1]
    cmp ebx,eax
    ret
.l1:
    cmp ebx,1
    ret
.index:                                 ; ebx = the row after the call's -> eax: its position
    lea eax,[rbx-1]
    shr eax,1                           ; (1, 2: the first token's own and its block's; 3, 4 the second's)
    test ebx,ebx
    jnz .i1
    xor eax,eax
.i1:
    add eax,r12d
    test ebx,1
    jnz .i2
    and eax,-4
.i2:
    ret
.exact:                                 ; cos and sin as the CPU engines' tables
    xor ebx,ebx
.xp:
    mov rcx,[rel g_rope_dims]
    mov eax,ebx
    imul rax,rcx
    shr rcx,1
    lea rdi,[rel rope_host]
    lea rdi,[rdi+rax*4]
    lea rsi,[rdi+rcx*4]
    lea rdx,[rel rope_freq]
    lea r8d,[r12+rbx]
    call compute_rope_cs
    inc ebx
    cmp ebx,r13d
    jb .xp
    call rope_begun                     ; (the indexer's, as above)
    jne .all
    xor ebx,ebx
.xm:
    mov rcx,[rel g_rope_dims]
    lea eax,[r13+rbx]
    imul rax,rcx
    shr rcx,1
    lea rdi,[rel rope_host]
    lea rdi,[rdi+rax*4]
    lea rsi,[rdi+rcx*4]
    lea rdx,[rel rope_freq]
    call .index
    mov r8d,eax
    call compute_rope_cs
    inc ebx
    call .lanes
    jb .xm
    add r13d,ebx
.all:
    mov eax,r13d
    imul rax,[rel g_rope_dims]
    lea rdx,[rax*4]
    lea rsi,[rel rope_host]
    mov rdi,[rel g_angles_va]
    call stream
    jmp .sent

; rope_begun -> ZF set: a model whose indexer wants the angles of a block begun before the rows
rope_begun:
    mov rax,'qwen4exp'
    cmp [rel g_arch_buf],rax
    jne .r
    cmp qword [rel g_rope_dims],128
    ja .r
    cmp eax,eax
.r: ret

; rope_live(eax = position, rdi = its row) -> rdi the next row
rope_live:
    cvtsi2ss xmm0,rax
    lea r9,[rel rope_freq]
    xor ecx,ecx
    mov rdx,[rel g_rope_dims]
    shr rdx,1
.ap:
    movss xmm1,[r9+rcx*4]
    mulss xmm1,xmm0
    movss [rel g_ftmp],xmm1
    fld dword [rel g_ftmp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .ap
    lea rdi,[rdi+rdx*8]
    ret

; ===========================================================================
; The interpreter: a graph's code into op calls
; ===========================================================================
; run_code(rdi = code, esi = bytes) -> rax 0 | -1
run_code:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12d,esi
    add r12,rdi                         ; end
.l: cmp rbx,r12
    jae .ok
    movzx eax,byte [rbx]
    cmp eax,1
    je .op
    cmp eax,2
    je .for
    cmp eax,3
    je .if
    jmp .bad
.op:
    mov rdi,rbx
    call do_op
    test rax,rax
    jnz .bad
    movzx eax,word [rbx+2]
    lea rbx,[rbx+rax*8+4]
    jmp .l
.for:
    mov edi,[rbx+4]
    call eval
    cmp rax,MAX_LAYERS
    ja .bad                             ; (no more than the states' slots and the tensors' memory have)
    mov r13d,eax                        ; count
    mov r14d,[rbx+8]                    ; body bytes
    lea r15,[rbx+12]                    ; body
    push qword [rel g_L]
    push qword [rel g_V]
    xor ecx,ecx
.fl:
    cmp ecx,r13d
    jae .fd
    push rcx
    push rcx
    mov eax,ecx
    call visit_set
    cmp rbx,[rel fin_for]               ; the forward's layers: what goes into one of them (finite.inc)
    jne .fb
    mov edi,[rsp]
    mov esi,r13d
    call fin_layer
    test rax,rax
    jnz .fp
.fb:
    mov rdi,r15
    mov esi,r14d
    call run_code
.fp:
    pop rcx
    pop rcx
    test rax,rax
    jnz .bad_pop
    inc ecx
    jmp .fl
.fd:
    pop rax
    mov [rel g_V],eax
    pop rax
    mov [rel g_L],eax
    lea rbx,[r15+r14]
    jmp .l
.bad_pop:
    pop rax
    mov [rel g_V],eax
    pop rax
    mov [rel g_L],eax
    jmp .bad
.if:
    mov edi,[rbx+4]
    call eval
    mov r13d,[rbx+8]                    ; then bytes
    mov r14d,[rbx+12]                   ; else bytes
    lea r15,[rbx+16]
    test rax,rax
    jz .else
    mov rdi,r15
    mov esi,r13d
    call run_code
    jmp .ifd
.else:
    lea rdi,[r15+r13]
    mov esi,r14d
    call run_code
.ifd:
    test rax,rax
    jnz .bad
    lea rbx,[r15+r13]
    add rbx,r14
    jmp .l
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; wsel(rdi = tensor record, esi = the call's rows) -> rax VA, edx type, ecx
; stride, r8d layout: the form of the weight this call reads. Exact mode's
; prompt chunks (rows > 1, or a one-token chunk recorded as a batch; not
; the head) read a tensor's prompt rows when it has them (TR_VA2: Q8_0),
; everything else its own (docs/EXACT.md: the CPU engines' loaders' choice);
; a Q5_K tensor's Q8_0 rows, and any a phi3 file's tensor has, are all
; exact mode reads of it. In either mode one token's matmul reads a Q5_0
; tensor's rows of five bits when the pack made them (LAY_Q5ROWS).
; The layer for drafts takes exact mode's kernels in fast mode too, where a Q8_0 output matrix or embedding was made for
; fast mode's: the same bytes, by the name that those kernels know
wsel:
%ifdef OPS_MTP
    call wsel_as
    cmp r8d,LAY_Q8PLANAR
    jne .named
    cmp dword [rel g_draft],0
    je .named
    mov r8d,LAY_Q8ROWS
.named:
    ret
wsel_as:
%endif
    mov rax,[rdi+TR_VA]
    mov edx,[rdi+TR_TYPE]
    mov ecx,[rdi+TR_STRIDE]
    mov r8d,[rdi+TR_LAY]
    cmp qword [rdi+TR_VA2],0
    je .r
    cmp dword [rdi+TR_LAY2],LAY_Q5ROWS
    je .q5
    cmp edx,WT_BF16                     ; read as Q8_0 rows alone, in fast mode too
    je .alt
    cmp dword [rdi+TR_LAY2],LAY_Q8PLANAR ; (what a pack makes for fast mode)
    je .alt
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .r
    cmp edx,WT_Q5_K                     ; read as Q8_0 rows alone (decode too)
    je .alt
    cmp dword [rdi+TR_ONLY2],0          ; and so are q, k and v, or gate and up, of
    jne .alt                            ; types the CPU engines do not mix
    cmp dword [rel g_arch_buf],'phi3'   ; the CPU engines' loader keeps no Q6_K
    je .alt                             ; rows of a phi3 file (gg_layer_q6)
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35   ; the GGUF's blocks: the made
    je .alt                             ; rows are all exact mode reads
    cmp dword [rel g_head_mode],0
    je .layer
    push rax                            ; the head's graph: the LM head is the file's rows in each
    mov rax,[rdi+TR_NAME]
    cmp dword [rax],'blk.'
    pop rax
    jne .r
    cmp dword [rel g_chunk],0           ; a layer in it (E2B's and E4B's last ones) goes by what the graph is of: a prompt,
    jne .alt                            ; though a row of it is left, or a written token
    jmp .r
.layer:
%ifdef OPS_SLOTS
%ifndef SL_PLANT                        ; (test_slots.sh: without this its test has to fail)
    cmp dword [rel sl_on],0             ; in a pass by what the rows are, however many
    je .by_rows
    cmp dword [rel sl_kind],0
    je .r
    jmp .alt
.by_rows:
%endif
%endif
    cmp esi,1
    ja .alt
    cmp dword [rel ops_many],0
    je .r
.alt:
    mov rax,[rdi+TR_VA2]
    mov edx,WT_Q8_0
    mov ecx,[rdi+TR_STRIDE2]
    mov r8d,[rdi+TR_LAY2]
    cmp r8d,LAY_Q4ROWS                  ; the tensor's type, other rows
    jne .r
    mov edx,WT_Q4_K
.r: ret
.q5:
    cmp dword [rel g_opa+OPA_OP],OP_MATMUL
    jne .r
    cmp esi,1
    ja .r
    cmp dword [rel ops_many],0
    jne .r
    mov rax,[rdi+TR_VA2]
    mov edx,WT_Q5_0
    mov ecx,[rdi+TR_STRIDE2]
    mov r8d,LAY_Q5ROWS
    ret

%ifdef OPS_FAIL
; fail_here() -> CF set: this operation has no kernel (scripts/gpu/test_early_end.py).  File descriptor 9 has a u32: 0 none, else how many
; operations from now on.  Keeps rdi
fail_here:
    push rdi
    sub rsp,16
    mov edi,9
    mov rsi,rsp
    mov edx,4
    xor r10d,r10d
    mov eax,17                          ; pread64
    syscall
    cmp eax,4
    jne .none
    cmp dword [rsp],0
    je .none
    dec dword [rsp]
    mov edi,9
    mov rsi,rsp
    mov edx,4
    xor r10d,r10d
    mov eax,18                          ; pwrite64
    syscall
    cmp dword [rsp],0
    jne .none
    stc
    jmp .r
.none:
    clc
.r: lea rsp,[rsp+16]
    pop rdi
    ret
%endif

; do_op(rdi = OP instruction) -> rax 0 | -1
do_op:
%ifdef OPS_FAIL
    call fail_here
    jc .planted
%endif
    cmp dword [rel g_xstop],0           ; (TIE_XSTOP=N: record N op calls, then none)
    je .go
    inc dword [rel g_xcount]
    mov eax,[rel g_xcount]
    cmp eax,[rel g_xstop]
    jbe .go0
    xor eax,eax
    ret
.go0:
    sub rsp,8
    call .go
    add rsp,8
    test rax,rax
    jnz .gr
    mov eax,[rel g_xcount]
    cmp eax,[rel g_xstop]
    jne .gr0
    cmp dword [rel g_xn],0
    je .gr0
    mov edi,[rel g_opa+OPA_OUT]
    mov [rel ops_watch],edi
    call ops_act_va
    mov [rel logits_va],rax
    mov eax,[rel g_xn]
    mov [rel vocab],rax
.gr0:
    xor eax,eax
.gr:
    ret
%ifdef OPS_FAIL
.planted:
    mov dword [rel ops_err],0x7f
    mov rax,-1
    ret
%endif
.go:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    lea r12,[rel g_opa]
    mov rdi,r12
    call opa_clear
    mov qword [rel g_kv_room],-1
%ifdef OPS_SLOTS
    mov dword [rel sl_nf],0
%endif
    movzx eax,byte [rbx+1]
    mov [r12+OPA_OP],eax
    mov eax,[rel g_lay]
    mov [r12+OPA_WLAY],eax
    mov eax,[rel g_rows]
    cmp dword [rel g_head_mode],0
    je .rows
    mov eax,1
.rows:
    mov [r12+OPA_ROWS],eax
    mov dword [rel g_stk_n],0
    movzx r13d,word [rbx+2]             ; fields
    lea r14,[rbx+4]
.f: test r13d,r13d
    jz .fd
    movzx r15d,word [r14]               ; offset
    movzx eax,byte [r14+2]              ; kind
    mov edi,[r14+4]                     ; value
    cmp eax,K_U32
    je .u32
    cmp eax,K_F32
    je .u32
    cmp eax,K_W0
    je .w0
    cmp eax,K_W1
    je .w1
    cmp eax,K_W2
    je .w2
    cmp eax,K_TVA
    je .tva
    cmp eax,K_ACT
    je .act
    cmp eax,K_STATE
    je .state
    cmp eax,K_ROPE
    je .rope
    jmp .bad
.u32:
    call eval
    mov [r12+r15],eax
    jmp .fn
.w0:
    call tref_rec
    test rax,rax
    jz .miss
    push rax
    mov rdi,rax
    mov esi,[r12+OPA_ROWS]
    call wsel
    mov [r12+OPA_W],rax
    mov [r12+OPA_WT],edx
    mov [r12+OPA_WSTRIDE],ecx
    mov [r12+OPA_WLAY],r8d
    pop rax
    mov rcx,[rax+TR_NE1]
    mov [r12+OPA_M],ecx
    mov rcx,[rax+TR_NE0]
    mov [r12+OPA_K],ecx
    mov [rel g_stk],rax
    mov dword [rel g_stk_n],1
    jmp .fn
.w1:
.w2:
    push rax
    call tref_rec
    pop rcx
    test rax,rax
    jz .miss
    push rcx
    push rax
    mov rdi,rax
    mov esi,[r12+OPA_ROWS]
    call wsel
    mov r9,rax
    pop rax
    pop rcx
    cmp ecx,K_W2
    je .w2s
    mov [r12+OPA_W1],r9
    mov [r12+OPA_WT1],edx
    mov rdx,[rax+TR_NE1]
    mov [r12+OPA_M1],edx
    mov [rel g_stk+8],rax
    mov dword [rel g_stk_n],2
    jmp .fn
.w2s:
    mov [r12+OPA_W2],r9
    mov [r12+OPA_WT2],edx
    mov [rel g_stk+16],rax
    mov dword [rel g_stk_n],3
    jmp .fn
.tva:                                   ; (a norm, a convolution: optional for some layers, and not for the one whose operation this is)
    call tref_rec
    test rax,rax
    jz .miss
    mov rcx,[rax+TR_VA]
    mov [r12+r15],rcx
    jmp .fn
.act:
    mov [r12+r15],edi
    jmp .fn
.state:
    mov eax,[r12+OPA_OP]                ; (ATA_KVOF: another layer's caches)
    xor ecx,ecx
    cmp eax,OP_ROPE_KV
    je .kvof
    cmp eax,OP_ATTENTION
    jne .st
.kvof:
    mov ecx,[r12+ATA_KVOF]
.st:
    dec ecx
    cmovs ecx,[rel g_V]
    cmp ecx,MAX_LAYERS
    jae .bad
    imul eax,edi,MAX_LAYERS
    add ecx,eax
    lea rdx,[rel g_st_off]
    mov rax,[rdx+rcx*8]
    cmp rax,-1
    je .bad
    lea rdx,[rel g_st_len]              ; the shortest of the call's: what its heads have to fit into
    mov rdx,[rdx+rcx*8]
    cmp rdx,[rel g_kv_room]
    jae .room
    mov [rel g_kv_room],rdx
.room:
    lea rdx,[rel g_st_va]
    add rax,[rdx+rdi*8]
%ifdef OPS_SLOTS
    call sl_state
%endif
    mov [r12+r15],rax
%ifdef OPS_MTP
    cmp dword [rel dr_noting],0
    je .fn
    cmp dword [r12+OPA_OP],OP_PLE_ROWS  ; (the host keeps that one's: pack_run_keep)
    je .fn
    call dr_note_state
%endif
    jmp .fn
.rope:
    mov ecx,edi
    and ecx,0x7fffffff
    add ecx,[rel lr_long]               ; (its long table stands behind it: longrope.inc)
    lea rdx,[rel g_ro_cos]
    test edi,edi
    jns .rc
    lea rdx,[rel g_ro_sin]
.rc:
    mov rax,[rdx+rcx*8]
    mov [r12+r15],rax
%ifdef OPS_SLOTS
    call sl_rope
%endif
.fn:
    add r14,8
    dec r13d
    jmp .f
.fd:
    mov eax,[r12+OPA_OP]                ; every KV head it says it has is in the caches it reads, which may be another layer's,
    cmp eax,OP_ROPE_KV                  ; whose file says other numbers than this one's
    je .heads
    cmp eax,OP_ATTENTION
    jne .headed
.heads:
    mov ecx,[r12+ATA_NKV]               ; and there are some, each read by as many heads
    test ecx,ecx
    jz .bad
    mov eax,[r12+ATA_NH]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .bad
    mov eax,ecx
    mov ecx,[r12+ATA_KVSTRIDE]
    imul rax,rcx
    cmp rax,[rel g_kv_room]
    ja .bad
.headed:
    cmp dword [r12+OPA_OP],OP_LAST_ROW  ; it reads the forward's rows (in a head:
    jne .nlr                            ; the chunk buffer)
    mov eax,[r12+OPA_IN]
    cmp eax,MAX_ACT
    jae .nlr
    lea rcx,[rel g_act_rh]
    mov eax,[rcx+rax*4]
    mov [r12+OPA_IN],eax
.nlr:
    cmp dword [r12+OPA_OP],OP_NORM      ; and a head's norm of the last row after a
    jne .nnl                            ; chunk (NRF_LAST)
    test dword [r12+NRA_FLAGS],NRF_LAST
    jz .nnl
    cmp dword [rel g_chunk],0
    je .nnl
    mov eax,[r12+OPA_IN]
    cmp eax,MAX_ACT
    jae .nnl
    lea rcx,[rel g_act_rh]
    mov eax,[rcx+rax*4]
    mov [r12+OPA_IN],eax
.nnl:
    cmp dword [r12+OPA_OP],OP_HC_PRE    ; Qwen4's head: the streams' last row
    jne .nhl                            ; after a chunk (HCA_FLAGS 1)
    test dword [r12+HCA_FLAGS],1
    jz .nhl
    cmp dword [rel g_chunk],0
    je .nhl
    mov eax,[r12+OPA_IN]
    cmp eax,MAX_ACT
    jae .nhl
    lea rcx,[rel g_act_rh]
    mov eax,[rcx+rax*4]
    mov [r12+OPA_IN],eax
.nhl:
    cmp dword [r12+OPA_OP],OP_FFN_GLU   ; a pack without a kernel for it: its two products and a swiglu
    jne .nglu
    mov edi,OP_FFN_GLU
    call pack_has
    jnz .nglu
    call rec_glu
    jmp .ret
.nglu:
    cmp dword [r12+OPA_OP],OP_MATMUL
    jne .rec
    cmp dword [rel g_stk_n],2
    jae .stacked
.rec:
    cmp dword [r12+OPA_OP],OP_ARGMAX
    jne .rec2
    mov edi,[r12+OPA_IN]
    call ops_act_va
    mov [rel logits_va],rax
    mov eax,[r12+OPA_M]
    mov [rel vocab],rax
    mov ecx,[rel ops_pick_n]            ; a row that is no token's isn't a choice, whatever its logit
    test ecx,ecx
    jz .rec2
    cmp eax,ecx
    cmova eax,ecx
    mov [r12+OPA_M],eax
.rec2:
    cmp dword [r12+OPA_OP],OP_STEER
    jne .rec2b
    call steer_fill
    jnz .bad
.rec2b:
    cmp dword [rel g_head_mode],0       ; a head's attention stands at the last row's position
    je .rec3
    mov eax,[r12+OPA_OP]
    cmp eax,OP_ROPE_KV
    je .hp
    cmp eax,OP_ATTENTION
    jne .rec3
.hp:
    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35
    je .rec3                            ; (its block has no second one, and a draft's head its own place)
    mov dword [r12+OPA_STATE],HEAD_STATE
.rec3:
%ifdef OPS_SLOTS
    mov rax,[rel g_stk]                 ; (a MATMUL's matrix)
    mov [rel sl_tr],rax
%endif
    mov rdi,r12
    call REC_CALL
    jmp .ret
.stacked:
    call record_stacked
    jmp .ret
.miss:                                  ; the tensor's name in this layer, for the line that refuses the file
    mov eax,[r14+4]
    mov rcx,[rel g_prog]
    mov edx,[rcx+PH_TR]
    add rcx,rdx
    mov edi,[rcx+rax*8]
    call tensor_find
    lea rax,[rel g_name_buf]
    mov [rel g_miss],rax
    mov dword [rel ops_err],15
    mov rax,-1
    jmp .ret
.bad:
    mov dword [rel ops_err],11
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rec_glu() -> rax 0 | -1: an OP_FFN_GLU (g_opa, g_stk) as the operations it is: gate and up side by side in its scratch
; (A3 [B, 2 M]), and silu(gate) * up
rec_glu:
    push rbx
    push r12
    push r13
    lea r12,[rel g_opa]
    mov ebx,[r12+OPA_OUT]
    mov r13d,[r12+OPA_A3]
    mov [r12+OPA_OUT],r13d
    mov dword [r12+OPA_A3],NO_ACT
    mov dword [r12+OPA_OP],OP_MATMUL
    push qword [r12+OPA_ROWS]
    push qword [r12+OPA_LANE]
    push qword [r12+OPA_M]
    call record_stacked
    test rax,rax
    jnz .no
    mov edi,r13d
    mov esi,[rsp]
    call view_of
    push rax
    mov rdi,r12
    call opa_clear
    pop rax
    mov [r12+OPA_IN2],eax
    pop rax
    mov [r12+OPA_M],eax
    mov [r12+OPA_K],eax
    add eax,eax
    mov [r12+OPA_LDY],eax
    pop rax
    mov [r12+OPA_LANE],eax
    pop rax
    mov [r12+OPA_ROWS],eax
    mov [r12+OPA_IN],r13d
    mov [r12+OPA_OUT],ebx
    mov dword [r12+OPA_OP],OP_SWIGLU
    mov rdi,r12
    call REC_CALL
    jmp .r
.no:
    add rsp,24
.r: pop r13
    pop r12
    pop rbx
    ret

; record_stacked() -> rax 0 | -1: a MATMUL over 2 or 3 stacked matrices
; (g_opa, g_stk): runs of matrices adjacent in device memory with one type
; and stride become one call; the output of each run starts at its first
; row's column, rows LDY apart (the given LDY, or the total M)
record_stacked:
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea r12,[rel g_opa]
    ; total M
    xor r13d,r13d
    xor ebx,ebx
.t: cmp ebx,[rel g_stk_n]
    jae .td
    lea rax,[rel g_stk]
    mov rax,[rax+rbx*8]
    add r13,[rax+TR_NE1]
    inc ebx
    jmp .t
.td:
    cmp dword [r12+OPA_LDY],0
    jne .ld
    ; one run? then LDY stays 0 (M); else the total
    mov dword [rel g_ldy_auto],1
.ld:
    mov r14d,[r12+OPA_OUT]              ; the output's handle
    xor ebx,ebx                         ; first matrix of the run
    xor r15d,r15d                       ; its column
.run:
    cmp ebx,[rel g_stk_n]
    jae .ok
    lea rax,[rel g_stk]
    mov rsi,[rax+rbx*8]
    mov rdx,[rsi+TR_NE1]                ; run rows
    lea ecx,[rbx+1]
.ext:
    cmp ecx,[rel g_stk_n]
    jae .emit
    lea rax,[rel g_stk]
    mov rdi,[rax+rcx*8]
    lea rax,[rel g_stk]
    mov r8,[rax+rcx*8-8]                ; the previous
%ifdef OPS_SLOTS
    call sl_apart                       ; (one that a pass reads in two forms: alone)
    jne .emit
%endif
    ; the two matrices' forms for this call (wsel): one type and stride, and
    ; the second right after the first
    push rcx
    push rdx
    push rdi
    mov rdi,r8
    mov esi,[r12+OPA_ROWS]
    push r8
    call wsel
    pop r8
    mov r10,[r8+TR_NE1]
    imul r10,rcx
    add r10,rax                         ; the first's end
    mov r11d,edx                        ; its type
    mov [rel g_wsel_str],ecx
    mov rdi,[rsp]
    mov esi,[r12+OPA_ROWS]
    call wsel
    pop rdi
    cmp edx,r11d
    jne .ext_no
    cmp ecx,[rel g_wsel_str]
    jne .ext_no
    cmp rax,r10
    jne .ext_no
    pop rdx
    pop rcx
    jmp .ext_yes
.ext_no:
    pop rdx
    pop rcx
    jmp .emit
.ext_yes:
    add rdx,[rdi+TR_NE1]
    inc ecx
    jmp .ext
.emit:
    push rcx
    push rdx
    ; the run's call
    lea rdi,[rel g_opa2]
    mov rsi,r12
    push rcx
    mov ecx,OPA_SIZE
    rep movsb
    pop rcx
    lea rax,[rel g_stk]
    mov rdi,[rax+rbx*8]
    mov esi,[r12+OPA_ROWS]
    call wsel
    lea rdi,[rel g_opa2]
    mov [rdi+OPA_W],rax
    mov [rdi+OPA_WT],edx
    mov [rdi+OPA_WSTRIDE],ecx
    mov [rdi+OPA_WLAY],r8d
    mov rax,[rsp]
    mov [rdi+OPA_M],eax
    mov qword [rdi+OPA_W1],0
    mov dword [rdi+OPA_WT1],0
    mov dword [rdi+OPA_M1],0
    mov qword [rdi+OPA_W2],0
    mov dword [rdi+OPA_WT2],0
    ; one run of all: the given LDY; several: LDY = total when not given
    cmp ebx,0
    jne .several
    mov rax,[rsp]
    cmp rax,r13
    je .out
.several:
    cmp dword [rel g_ldy_auto],0
    je .out
    mov [rdi+OPA_LDY],r13d
.out:
    test r15d,r15d
    jz .rec
    mov edi,r14d
    mov esi,r15d
    call view_of
    lea rdi,[rel g_opa2]
    mov [rdi+OPA_OUT],eax
.rec:
%ifdef OPS_SLOTS
    lea rax,[rel g_stk]
    mov rax,[rax+rbx*8]
    mov [rel sl_tr],rax
%endif
    lea rdi,[rel g_opa2]
    call REC_CALL
    pop rdx
    pop rcx
    test rax,rax
    jnz .bad
    add r15d,edx
    mov ebx,ecx
    jmp .run
.ok:
    xor eax,eax
    jmp .ret
.bad:
    mov rax,-1
.ret:
    mov dword [rel g_ldy_auto],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; view_of(edi = handle, esi = column) -> eax = a handle at that column (cached)
view_of:
    push rbx
    xor ebx,ebx
.l: cmp ebx,[rel g_nviews]
    jae .new
    lea rax,[rel g_views]
    cmp [rax+rbx*8],edi
    jne .n
    cmp [rax+rbx*8+4],esi
    jne .n
    lea rax,[rel g_view_h]
    mov eax,[rax+rbx*4]
    pop rbx
    ret
.n: inc ebx
    jmp .l
.new:
    cmp ebx,MAX_VIEWS
    jae .full
    lea rax,[rel g_views]
    mov [rax+rbx*8],edi
    mov [rax+rbx*8+4],esi
    push rsi
    call ops_act_va
    pop rsi
    lea rdi,[rax+rsi*4]
    call ops_act
    lea rcx,[rel g_view_h]
    mov [rcx+rbx*4],eax
    inc dword [rel g_nviews]
    pop rbx
    ret
.full:
    mov eax,NO_ACT
    pop rbx
    ret

; acts_mode(edi = 0 chunk | 1 one row) -> rax 0 | -1: the activations'
; buffers for the graph code recorded next (a prompt chunk's forward: the
; chunk buffers; a decode step's forward and every head: the one-row
; buffers). The views made by record_stacked go with the old ones.
acts_mode:
    cmp edi,[rel g_mode]
    je .same
    push rbx
    push r12
    push r13
    mov r13d,edi
    call ops_settle                     ; nothing held across the change
    test rax,rax
    jnz .r
    mov [rel g_mode],r13d
    mov r12,[rel g_prog]
    xor ebx,ebx
.l: cmp ebx,[r12+PH_NACT]
    jae .d
    lea rcx,[rel g_act_va]
    mov rsi,[rcx+rbx*8]
    test r13d,r13d
    jz .s
    lea rcx,[rel g_act_one]
    mov rsi,[rcx+rbx*8]
.s: mov edi,ebx
    call ops_act_set
    inc ebx
    jmp .l
.d: mov edi,[rel g_nacts_base]
    call ops_acts_keep
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.same:
    xor eax,eax
    ret

; ===========================================================================
; Graphs and runs
; ===========================================================================
; record_forward(edi = rows) -> rax 0 | -1: the forward code into the open graph
record_forward:
    mov [rel g_rows],edi
    mov [rel ops_ctx+OC_B],edi
    mov [rel ops_ctx+OC_CHUNK],edi
    mov rax,[rel g_prog]
    mov edi,[rax+PH_GF]
    mov esi,[rax+PH_GFLEN]
    add rdi,rax
    jmp run_code

; record_head() -> rax 0 | -1: the head code (rows 1; B the forward's)
record_head:
    mov eax,[rel g_rows]
    mov [rel g_head_b],eax
    mov rax,[rel g_prog]
    mov edi,[rax+PH_GH]
    mov esi,[rax+PH_GHLEN]
    add rdi,rax
    ; B in expressions stays the chunk's; ops record 1 row
    mov dword [rel g_head_mode],1
    call run_code
    mov dword [rel g_head_mode],0
    ret

; record_chunk(edi = rows, esi = 1: with the head) -> rax 0 | -1 (ops_err): a prompt's chunk at g_pos into the dynamic graph g_pf.  Runs
; nothing, but for the first part of a long graph (enc_split_at)
record_chunk:
    push rbx
    push r12
    sub rsp,8
    mov ebx,edi
    mov r12d,esi
    mov dword [rel g_chunk],1
    xor edi,edi
    call acts_mode
    test rax,rax
    jnz .r
    mov eax,[rel g_pos]
    mov [rel ops_ctx+OC_START],eax
    mov [rel ops_ctx+OC_B],ebx
    lea rdi,[rel g_pf]
    mov esi,GK_BATCH
    mov edx,1
    call ops_begin
    xor eax,eax
    cmp ebx,1
    sete al
    call ops_as_chunk                   ; B = 1: the chunk's rows all the same
    test rax,rax
    jnz .r
    xor edi,edi
    mov esi,ebx
    call fin_look                       ; (finite.inc)
    mov edi,ebx
    call record_forward
    mov dword [rel fin_rows],0
    test rax,rax
    jnz .r
    xor eax,eax                         ; (the head's one row; what the last layer still holds goes out before)
    call ops_as_chunk
    test rax,rax
    jnz .r
    test r12d,r12d
    jz .end
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .r
    call record_head
    test rax,rax
    jnz .r
.end:
    call ops_end
.r: add rsp,8
    pop r12
    pop rbx
    ret

; record_decode(edi = position) -> rax 0 | -1: the persistent decode graphs
; for the pack's regime at that position
record_decode:
    push rbx
    mov ebx,edi
    mov [rel ops_ctx+OC_START],ebx
    mov edi,ebx
    call pack_regime
    mov [rel g_regime],eax
    mov eax,[rel lr_long]
    mov [rel lr_dec],eax
    mov eax,[rel steer_act]
    mov [rel steer_dec],eax
    call ops_reset
%ifdef OPS_SLOTS
    inc dword [rel sg_epoch]            ; (slots_guess.inc: its graphs went with them)
%endif
    mov dword [rel g_chunk],0
    mov edi,1
    call acts_mode
    test rax,rax
    jnz .r
    ; forward + head
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_dec]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov edi,1
    call record_forward
    test rax,rax
    jnz .r
    call record_head
    test rax,rax
    jnz .r
    call ops_end
    test rax,rax
    jnz .r
    ; forward alone
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_fwd]
    mov esi,GK_DECODE
    xor edx,edx
    call ops_begin
    mov edi,1
    call record_forward
    test rax,rax
    jnz .r
    call ops_end
%ifdef OPS_MTP
    test rax,rax
    jnz .r
    call dr_record
%endif
.r: pop rbx
    test rax,rax
    jz .made
    mov dword [rel g_regime],-1         ; (not made whole: whoever wants one makes it again, and nobody runs this one)
.made:
    ret

; set_state(edi = token, esi = start, edx = rows): the pack's state block
; and the RoPE angles of the rows
set_state:
    cmp dword [rel ops_lost],0
    jne fam_no
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
    mov r13d,edx
    mov rdi,[rel ops_ctx+OC_STATE]
    mov esi,ebx
    mov edx,r12d
    mov ecx,r13d
    mov r8d,[rel ops_ctx+OC_FAM]
    call pack_state
    mov r8d,[rel ops_ctx+OC_FAM]
    cmp r8d,FAM_QWEN35
    je .one
    mov rdi,[rel ops_ctx+OC_STATE]      ; and the same for the last row alone (HEAD_STATE)
    add rdi,HEAD_STATE
    mov esi,ebx
    lea edx,[r12+r13-1]
    mov ecx,1
    call pack_state
.one:
    mov edi,r12d
    mov esi,r13d
    call rope_angles
    mov rdi,[rel ops_ctx+OC_STATE]
    mov dword [rdi+ST_FIN],0
    call pass_begin
    mov esi,STATE_BYTES
    call fam_send
    sfence
    pop r13
    pop r12
    pop rbx
    ret

; run_decode(edi = token, esi = 1 head | 0 forward alone) -> eax = token
run_decode:
    push rbx
    push r12
    mov r12d,esi
    push rdi
    mov rsi,rsp
    mov ecx,1
    call fin_tokens
    pop rbx                             ; the token
    mov edi,1
    call steer_lone
    mov edi,[rel g_pos]
    call pack_regime
    cmp eax,[rel g_regime]
    jne .again
    mov eax,[rel lr_long]
    cmp eax,[rel lr_dec]
    jne .again
    mov eax,[rel steer_act]             ; (steer.inc)
    cmp eax,[rel steer_dec]
    je .ok
.again:
    mov edi,[rel g_pos]
    call record_decode
    test rax,rax
    jz .ok
    ; no rows for the new regime (Qwen4 on sm86: past the indexer's dense
    ; context): the turn ends, nothing runs
    call say_graph
    call run_failed
    jmp .out
.ok:
    mov qword [rel ops_run_ids],0       ; the step's token is set_state's
    mov edi,ebx
    mov esi,[rel g_pos]
    mov edx,1
    call set_state
    lea rdi,[rel g_dec]
    test r12d,r12d
    jnz .run
    lea rdi,[rel g_fwd]
.run:
    call ops_run
    test eax,eax
    jnz .done
    call gpu_timeout
    jmp .out
.done:
%ifdef NULL_MODEL
    push rbx
    mov rdi,rsp
    mov esi,1
    mov edx,r12d
    call nm_run
    pop rbx
%endif
    inc dword [rel g_pos]
    PFX_STEPPED
%ifdef OPS_MTP
    call dr_one
%endif
.out:
    call fin_out
    test r12d,r12d                      ; (without a head: no token)
    jz .none
    call out_token
.none:
    pop r12
    pop rbx
    ret

; out_token() -> eax: the token the last head chose; where nobody wrote one (pass.inc), run_failed's, and ops_failed says so
out_token:
    call out_word
    cmp eax,PASS_NOBODY
    jne .r
    call pass_nobody
    call out_word
.r: ret

; out_word() -> eax: what is there
out_word:
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok                   ; -> eax offset in the state block
    mov rcx,[rel ops_ctx+OC_STATE]
    lfence                              ; (write-combined memory with STATE_VRAM: a read
    mov eax,[rcx+rax]                   ; there may run ahead of the wait before it)
    ret

gpu_timeout:                            ; a graph ran, and nobody saw its end
    push rbx
    call ops_lose
    lea rdi,[rel s_timeout]
    call say
    pop rbx
; run_failed(): there is no token: ops_failed says so until the next reset (the
; engine ends the request with an error), and a program that reads tokens alone
; (gpu/bm/linux) gets the one that ends the turn.  A part of the graph can be on the GPU already (enc_maybe_split): it
; ends before anything else is written or started
run_failed:
    push rbx
    mov dword [rel ops_failed],1
    mov dword [rel ops_failed_once],1
    call ops_drop                       ; (or the next prompt begins with what this one still held, and fails too)
    call enc_quiet
    mov dword [rel g_regime],-1         ; (a decode graph that wasn't made whole: made again before it runs)
    call pfx_drop
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov edx,[rel tok_im_end]
    mov [rcx+rax],edx                   ; end the turn
    pop rbx
    ret

; ===========================================================================
; llm_ops (System V; every one keeps rbx, rbp, r12-r15)
; ===========================================================================
lo_reset:
    cmp dword [rel ops_lost],0
    jne .lost
    push rbx
    push r12
    call text_new
%ifdef OPS_FAIL
    mov edi,[rel ops_ctx+OC_FAM]        ; (no GPU writes a token there: run_failed's would end the next request, too)
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov dword [rcx+rax],0
%endif
    call pfx_reset
%ifdef OPS_SLOTS
%ifdef OPS_MTP
    call mt_reset
%endif
%endif
    ; per-layer state back to zeros (the recurrent ones; KV is overwritten)
    mov r12,[rel g_prog]
    xor ebx,ebx
.s: cmp ebx,[r12+PH_NST]
    jae .d
    lea rcx,[rel g_st_bytes]
    mov rdx,[rcx+rbx*8]
    test rdx,rdx
    jz .n
    mov eax,[r12+PH_ST]
    add rax,r12
    imul ecx,ebx,12
    cmp dword [rax+rcx+8],0             ; zeroed at reset?
    je .n
    lea rcx,[rel g_st_va]
    mov rdi,[rcx+rbx*8]
%ifdef OPS_SLOTS
    call sl_zero_at
%endif
    call zero_dev
.n: inc ebx
    jmp .s
.d: pop r12
    pop rbx
    ret
.lost:                                  ; (ops_failed stays)
    mov dword [rel g_pos],0
    ret

; zero_dev(rdi = VA, rdx = bytes): device memory to zeros through staging
zero_dev:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rdx
    cmp byte [rel g_stage_zero],0
    jne .z
    mov rdi,[rel g_stage]
    xor eax,eax
    mov ecx,STAGE_BYTES / 8
    rep stosq
    sfence
    mov byte [rel g_stage_zero],1
.z: test r13,r13
    jz .d
    mov ebx,STAGE_BYTES
    cmp r13,rbx
    cmovb rbx,r13
    mov rdi,r12
    mov rsi,[rel g_stage]
    mov rdx,rbx
    call fam_dma
    add r12,rbx
    sub r13,rbx
    jmp .z
.d: pop r13
    pop r12
    pop rbx
    ret

; (rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
lo_encode:
    jmp tok_encode

; (edi = id) -> rax = bytes, rdx = length
lo_piece:
    jmp tok_piece

; (rdi = ids, rsi = count): KV and state for them, logits and token of the last
lo_prefill:
    cmp dword [rel ops_lost],0
    jne .lost
    call lr_pass
    test eax,eax
    jnz .lost
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [rel g_stage_zero],0
    mov r12,rdi
    mov r13,rsi
    mov [rel g_pf_n],rsi                ; the call's tokens
    test rsi,rsi
    jz .begun
    mov rdi,[rel ops_ctx+OC_STATE]      ; (each pass does it, too, but there may be none)
    call pass_begin
.begun:
%ifdef OPS_MTP
    test rsi,rsi
    jz .chunk
%ifdef OPS_SLOTS
    call mt_to_one                      ; (what waits since this text's last piece)
%endif
    mov edi,[r12]
    call dr_enter
%endif
.chunk:
    cmp dword [rel ops_lost],0          ; (what was just before it can have lost the GPU)
    jne .done
    test r13,r13
    jz .done
    mov r14,r13
    cmp r14,[rel g_chunk_run]
    jbe .sz
    mov r14,[rel g_chunk_run]
.sz:
    ; a prompt whose first chunk has to wait for a disk: a quarter of it first, so that the rest is read while
    ; the GPU has work (exact mode's bytes don't depend on the chunks)
    cmp r13,[rel g_pf_n]
    jne .warm
    test r14,-1024                      ; (a shorter one is over sooner in one piece)
    jz .warm
    mov rax,[rel ops_look]
    test rax,rax
    jz .warm
    call rax
    test eax,eax
    jz .warm
    mov rax,r14
    shr rax,2
    and rax,-128
    mov r14,rax
.warm:
%ifdef OPS_DRAFT
    mov rax,r14
    call ck_cut
    mov r14,rax
%endif
    mov eax,[rel g_pos]
    add rax,r14
    cmp rax,[rel g_max_seq]
    ja .long                            ; (the engine keeps prompts in the context)
    xor r15d,r15d
    cmp r14,r13
    sete r15b                           ; the last chunk: with the head
    and r15d,[rel lr_head]              ; (longrope.inc)
    cmp r14,1
    jne .batch
    ; exact mode: a one-token call is a prompt as much as a one-token tail
    ; (the CPU engines read every prompt token with their prompt rows: a
    ; layer's Q6_K matrices as the Q8_0 rows widened at load), so both take
    ; the B = 1 chunk graph where the pack runs one; fast mode: a one-token
    ; call is a decode step
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .tail
    cmp qword [rel g_pf_n],1            ; a one-token call: a decode step
    je .dec
.tail:
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_tail_batch                ; a one-token tail: the pack says
    test eax,eax
    jnz .batch
.dec:
    mov edi,[r12]
    mov esi,r15d
    call run_decode
%ifdef OPS_MTP
    cmp r13,r14
    je .next
    mov edi,[r12+4]                     ; the draft block reads it with the token after it
    call dr_enter
%endif
    jmp .next
.batch:
    mov rsi,r12
    mov rcx,r14
    call fin_tokens
    mov rdi,[rel ops_ctx+OC_IDS]
    mov rsi,r12
    mov rcx,r14
    rep movsd
    mov rdi,[rel ops_ctx+OC_IDS]
    lea rsi,[r14*4]
    call fam_send
    mov edi,r14d
    call steer_lone
    ; the state block and RoPE rows first: the encoder may start the
    ; graph's first segment while it records the rest (enc_maybe_split)
    mov [rel ops_run_ids],r12           ; the run's tokens (pack_state may read them: the
                                        ; caller's, OC_IDS may be the card's memory)
    xor edi,edi
    mov esi,[rel g_pos]
    mov edx,r14d
    call set_state
    mov edi,r14d
    mov esi,r15d
    call record_chunk
    test rax,rax
    jnz .fail
    lea rax,[r12+r14*4]                 ; the chunk after this one, for the pack to look at while this one runs (ops_while)
    mov [rel ops_next_ids],rax
    mov eax,[rel g_pos]
    add eax,r14d
    mov [rel ops_next_at],eax
    mov rax,r13
    sub rax,r14
    cmp rax,[rel g_chunk_max]
    cmova rax,[rel g_chunk_max]
    mov [rel ops_next_n],eax
    lea rdi,[rel g_pf]
    call ops_run
    mov dword [rel ops_next_n],0
    test eax,eax
    jnz .ok
    call gpu_timeout
    jmp .next
.ok:
%ifdef NULL_MODEL
    mov rdi,r12
    mov esi,r14d
    mov edx,r15d
    call nm_run
%endif
%ifdef OPS_MTP
    lea rdi,[r12+4]
    mov esi,r14d
    xor edx,edx
    cmp r13,r14
    setne dl
    call dr_chunk
%endif
    add [rel g_pos],r14d
    call fin_ran
    test eax,eax
    js .unseen
    mov rdi,r12
    mov esi,r14d
    call pfx_add
%ifdef OPS_DRAFT
    call ck_chunk
%endif
.next:
    cmp dword [rel ops_failed],0        ; nothing after a chunk that did not run
    jne .done
    lea r12,[r12+r14*4]
    sub r13,r14
    mov rax,[rel g_env]
    mov rax,[rax+QE_NET_POLL]
    test rax,rax
    jz .chunk
    call rax
    jmp .chunk
.fail:
    call say_graph
.long:                                  ; (what was read before it has no answer to give)
    call run_failed
    jmp .done
.unseen:
    call pass_nobody
.done:
    cmp qword [rel g_pf_n],0
    je .out
    cmp dword [rel lr_head],0
    je .out
    call out_token                      ; (there is one now, or the request ends)
.out:
    call fin_out
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.lost:
    ret

lo_head:
    jmp out_word                        ; (lo_prefill has looked at it)

; token_row(edi = token) -> CF clear, ZF clear: the embedding has no row for it, as for the -1 of a damaged file.  Clobbers rax, rcx
token_row:
    mov eax,edi
    mov rcx,[rel vocab]                 ; (0: a tool recorded no head)
    dec rcx
    cmp rax,rcx
    ret

; (edi = token) -> eax = the next; -1 behind one without a row (token_row), and nothing runs
lo_step:
    cmp dword [rel ops_lost],0
    jne out_token
    call token_row
    ja .none
    mov eax,[rel g_pos]
    cmp rax,[rel g_max_seq]
    jae .full
    call lr_token
    test eax,eax
    jnz out_token
%ifdef OPS_MTP
    cmp dword [rel dr_on],0
    je .one
    push rdi
    call dr_step
    pop rdi
    test edx,edx
    jnz .r
.one:
%endif
    mov esi,1
    jmp run_decode
%ifdef OPS_MTP
.r: ret
%endif
.full:
    mov eax,[rel tok_im_end]
    ret
.none:
    mov eax,-1
    ret

lo_commit:
    cmp dword [rel ops_lost],0
    jne out_token
    call token_row
    ja lo_step.none
    mov eax,[rel g_pos]
    cmp rax,[rel g_max_seq]
    jae .r
    call lr_token
    test eax,eax
    jnz .r
%ifdef OPS_MTP
    push rdi
    call dr_enter
    pop rdi
    cmp dword [rel ops_lost],0
    jne out_token
%endif
    xor esi,esi
    jmp run_decode
.r: ret

lo_info:
    push rbx
    mov rbx,rdi
    lea rdi,[rel k_name]
    call kv_find
    lea rcx,[rel s_noname]
    test rax,rax
    jz .nm
    cmp edx,8
    jne .nm
    mov rcx,[rax]
    cmp rcx,63
    jbe .cp
    mov ecx,63
.cp:
    lea rsi,[rax+8]
    lea rdi,[rel g_name]
.ch:
    sub ecx,1
    jc .ce
    lodsb                               ; the console and the API's JSON show it: what is no
    cmp al,' '                          ; printable ASCII, '"' and '\' as '?'
    jb .q
    cmp al,'~'
    ja .q
    cmp al,'"'
    je .q
    cmp al,'\'
    jne .put
.q: mov al,'?'
.put:
    stosb
    jmp .ch
.ce:
    mov byte [rdi],0
    lea rcx,[rel g_name]
.nm:
    mov [rbx+LI_NAME],rcx
    mov rax,[rel g_arch]
    mov [rbx+LI_ARCH],rax
    mov eax,[rel g_pos]
    mov [rbx+LI_CTX_POS],rax
    mov rax,[rel g_max_seq]
    mov [rbx+LI_CTX_MAX],rax
    mov eax,[rel g_nlayers]
    mov [rbx+LI_N_LAYERS],rax
    mov qword [rbx+LI_N_EXPERTS],0
    mov eax,[rel tok_im_start]
    mov [rbx+LI_IM_START],eax
    mov eax,[rel tok_im_end]
    mov [rbx+LI_IM_END],eax
    mov eax,[rel tok_think]
    mov [rbx+LI_THINK_S],eax
    mov eax,[rel tok_think_end]
    mov [rbx+LI_THINK_E],eax
    mov dword [rbx+LI_FAMILY],0
    mov rax,[rel g_prog]
    mov ecx,[rax+PH_FLAGS]
    mov [rbx+LI_FLAGS],ecx
    mov rdi,rax
    mov eax,[rdi+PH_SHORT]
    call prog_str
    mov [rbx+LI_SHORT],rdi
    mov rax,[rel g_wts_bytes]
    shr rax,20
    mov [rbx+LI_WTS_MB],rax
    xor eax,eax
    mov r8,[rel g_prog]
    xor ecx,ecx
.kv:
    cmp ecx,[r8+PH_NST]
    jae .kvd
    lea rdx,[rel g_st_bytes]
    add rax,[rdx+rcx*8]
    inc ecx
    jmp .kv
.kvd:
    shr rax,20
    mov [rbx+LI_KV_MB],rax
    pop rbx
    ret

; special_ids: the chat template's tokens through the tokenizer
special_ids:
    lea rdi,[rel k_im_start]
    call tok_special
    mov [rel tok_im_start],eax
    lea rdi,[rel k_im_end]
    call tok_special
    mov [rel tok_im_end],eax
    lea rdi,[rel k_think]
    call tok_special
    mov [rel tok_think],eax
    lea rdi,[rel k_think_end]
    call tok_special
    mov [rel tok_think_end],eax
    ret

; ops_dump_logits(rdi = host-visible VA of vocab floats) -> rax 0 | -1: the
; last head's logits copied there (a test harness's: tieops TIE_DUMP_LOGITS)
ops_dump_logits:
    cmp dword [rel ops_lost],0
    jne .lost
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov rdi,[rel logits_va]
    test rdi,rdi
    jz .bad
    call ops_act
    mov r12d,eax
    mov rdi,rbx
    call ops_act
    mov r13d,eax
    cmp r13d,r12d                       ; (no handle left: 0)
    jbe .bad
    mov dword [rel ops_ctx+OC_B],1
    lea rdi,[rel g_pf]
    mov esi,GK_DECODE
    mov edx,1
    call ops_begin
    lea rdi,[rel g_opa]
    call opa_clear
    mov dword [rel g_opa+OPA_OP],OP_LAST_ROW
    mov [rel g_opa+OPA_IN],r12d
    mov [rel g_opa+OPA_OUT],r13d
    mov eax,[rel vocab]
    mov [rel g_opa+OPA_K],eax
    mov [rel g_opa+OPA_M],eax
    mov dword [rel g_opa+OPA_AUX],1
    lea rdi,[rel g_opa]
    call ops_record
    test rax,rax
    jnz .bad
    call ops_end
    test rax,rax
    jnz .bad
    lea rdi,[rel g_pf]
    call ops_run
    test eax,eax
    jz .bad
    mov edi,r12d                        ; the two handles, for the next call
    call ops_acts_keep
    xor eax,eax
    jmp .r
.bad:
    mov rax,-1
.r: pop r13
    pop r12
    pop rbx
    ret

.lost:
    mov rax,-1
    ret

; ops_vocab() -> rax: the logits' length (engine.asm's sampler)
ops_vocab:
    mov rax,[rel vocab]
    ret

%include "prompt_check.inc"
%ifdef OPS_MTP
%include "draft.inc"
%endif
%include "text.inc"
%ifdef OPS_SLOTS
%include "slots.inc"
%include "slots_check.inc"
%elifdef NULL_MODEL
%define SL_MAX 0
section .bss
alignb 4
sl_cur:         resd 1
section .text
%endif
%ifdef NULL_MODEL                       ; (a test without a GPU)
%include "null_model.inc"
%endif

section .rodata
s_hello:        db "ops: ", 0
s_pack:         db " on the op runtime, kernel pack ", 0
s_ple_unread:   db "ops: --ple does nothing here: this model has no table of n-gram rows, so that file isn't read", 10, 0
s_ready:        db "ops: ready", 10, 0
s_nl:           db 10, 0
s_bad_gguf:     db "ops: the GGUF could not be read", 10, 0
s_bad_arch:     db "ops: no graph program for this model's architecture", 10, 0
s_bad_tok:      db "ops: the tokenizer could not be read", 10, 0
s_bad_meta:     db "ops: the GGUF lacks a key the program reads", 10, 0
s_bad_tensor:   db "ops: a tensor is missing or of a type the pack has no layout for: ", 0
s_oom:          db "ops: out of GPU memory", 0
s_oom_host:     db "ops: out of host memory", 0
s_oom_n:        db ": ", 0
s_oom_after:    db " asked for, with ", 0
s_oom_of:       db " taken of the ", 0
s_oom_free:     db " it counted on", 0
s_mib:          db " MiB", 0
s_ctx_top:      db "ops: context ", 0
s_ctx_top_of:   db ", the most this model runs with in this mode on this GPU", 10, 0
s_ctx_short:    db ", the most that fits into the GPU's free memory (", 0
s_ctx_short2:   db " asked for)", 10, 0
s_ctx_more:     db "; TIE_CTX_LEN can ask for up to ", 0
s_ctx_slow:     db ", at a lower speed", 10, 0
s_bad_graph:    db "ops: no kernel for an op (ops_err 0x", 0
s_full:         db "ops: more launches than the engine keeps descriptors for (encoders: MAX_SLOTS, DYN_SLOT0)", 10, 0
s_bad_end:      db ": OP_* << 8 | cause; 2: no pack row for the call)", 10, 0
s_unseen:       db "ops: the engine finds no place in this model's program where it could look whether a prompt's rows are finite, so it does not start", 10, 0
s_bad_shape:    db "ops: the file contradicts itself: ", 0
s_keys:         db "its keys", 0
s_no_shape:     db "a tensor does not have the shape the model's keys give, or they give a model no kernel runs (named above)", 10, 0
s_no_tensor:    db "a tensor is missing or of a type the GPU's kernels do not read (named above)", 10, 0
s_no_heads:     db "the GPU's kernels have none for its attention heads (how wide they are, or how many share a key and value head)", 10, 0
s_no_exact:     db "exact mode was asked for (--exact, or TIE_EXACT=1), and the GPU has none for this model", 10, 0
s_untested:     db "no card has run this model's GPU kernels yet, so they are switched off (the CPU engines run it)", 10, 0
s_fast_off:     db "fast mode is switched off for this model: no card has run its kernels right yet (the CPU engines run it)", 10, 0
%ifdef OPS_KEEP
s_kept:         db "ops: ", 0
s_kept_of:      db " MiB of the experts' rows for exact mode are kept beside the model", 10, 0
%endif
s_chunks:       db "ops: prompts go in chunks of up to ", 0
s_chunks_of:    db " tokens", 10, 0
align 4
xatt_sms:       dd 'sm86', 80,  'sm12', 82,  0          ; a pack, SMs (A10G, RTX PRO 4500), then 0: xatt_fit
ran_alpha:      RAN_ALPHA
                RAN_ALPHA120
ran_six_fast:   RAN_SIX_FAST
                RAN_SIX_FAST120
ran_six_exact:  RAN_SIX_EXACT
                RAN_SIX_EXACT120
s_q35_untried:  db "ops: a Qwen3.5 file of this kind (an MTP block, 6 query heads a KV head, or F32 ssm_alpha) has not run on this GPU yet, so it does not start "
                db "(the CPU engines run it)", 10, 0
s_q35_head:     db "ops: this file's output matrix (output.weight) is in Q4_K, and in exact mode the GPU's kernels would not give the CPU engines' answers with it, "
                db "so it does not start (fast mode runs it, and the CPU engines run it in exact mode)", 10, 0
s_gm_head:      db "ops: a Gemma 4 file with an LM head of its own (output.weight): the engine runs this family with the embedding as its head", 10, 0
s_output:       db "output.weight"
s_output_n:     equ $ - s_output
s_k_nextn:      db "@nextn_predict_layers", 0
s_k_nh:         db "@attention.head_count", 0
s_k_nkv:        db "@attention.head_count_kv", 0
s_k_hv:         db "@ssm.time_step_rank", 0
s_k_expert_count: db "@expert_count", 0
s_k_dim:        db "@embedding_length", 0
align 4
; the width of a Gemma model (26B-A4B, 31B, 12B), SMs (L4 58, A10G 80, L40S 142), what fast mode has there
gm_sms:         dd 2816, 58, PM_GMF | PM_GMQ,  2816, 80, PM_GMF | PM_GMQ,  2816, 142, PM_GMF | PM_GMQ,  5376, 142, PM_GMF
                dd 3840, 58, PM_GMF,  3840, 80, PM_GMF,  3840, 142, PM_GMF,  0
s_k_hk:         db "@ssm.group_count", 0
s_alpha:        db "blk.0.ssm_alpha.weight"
s_alpha_n:      equ $ - s_alpha
s_no_row:       db "the GPU has no kernel for one of its operations (above)", 10, 0
s_lost:         db "ops: the GPU did not say in time that its work is over: it gets nothing more from this engine", 10, 0
s_timeout:      db "ops: GPU timeout", 10, 0
s_noname:       db "model", 0
k_arch:         db "general.architecture", 0
k_name:         db "general.name", 0
s_ple:          db "per_layer_token_embd.weight"
s_ple_len       equ $ - s_ple
k_hswa:         db "@attention.key_length_swa", 0
k_heads:        db "@attention.head_count", 0
k_shared:       db "@attention.shared_kv_layers", 0
k_blocks:       db "@block_count", 0
k_ystype:       db "@rope.scaling.type", 0
k_ysfac:        db "@rope.scaling.factor", 0
k_ysctx:        db "@rope.scaling.original_context_length", 0
k_ownctx:       db "@context_length", 0
k_ysfast:       db "@rope.scaling.yarn_beta_fast", 0
k_ysslow:       db "@rope.scaling.yarn_beta_slow", 0
align 8
yg_one:         dq 1.0
yg_tenth:       dq 0.1
yg_min:         dq 0.001
yg_2pi:         dq 6.283185307179586
s_yarn:         db "ops: the file's RoPE scaling is not supported (YaRN with a factor above 1 and an original context is)", 10, 0
align 8
    YARN_CONST
k_im_start:     db "<|im_start|>", 0
k_im_end:       db "<|im_end|>", 0
k_think:        db "<think>", 0
k_think_end:    db "</think>", 0
gguf_widths:    GATE_WIDTHS
align 4

section .data
align 8
g_chunk_max:    dq 0                    ; a prompt chunk's tokens at most (rows_max)
g_chunk_run:    dq 0                    ; ... and as many as have their kernels (prompt_check.inc)
global ops_pick_n
ops_pick_n:     dd 0                    ; the host's word before anything is recorded: the ids its own pick chooses among, from 0 on (0: all)
%ifdef OPS_KEEP
global ops_keep_mb
ops_keep_mb:    dd 0                    ; the MiB that keep_rows may take, + 1 (0: what is free)
%endif
g_rows_fit:     dd 0                    ; 1: more of them if they fit (rows_fit)
global g_dn_big, g_dn_split, g_dn_wide
g_dn_big:       dd 0                    ; a dense file's chunks have so many tokens at most, 0: MAX_CHUNK (dense.inc)
g_dn_split:     dd 0                    ; 1: the last wave of a matrix's tiles is split between the SMs (dense.inc)
g_dn_wide:      dd 0                    ; 1: gemma_wide.inc's attention (dense.inc)
temperature:    dd 0                    ; engine.asm's sampling word (unused: logits stay whole)
global g_angles_va
global g_xstop
g_xstop:        dd 0                    ; tieops TIE_XSTOP (a debugging knob)
global g_xcount
g_xcount:       dd 0
global g_xn
g_xn:           dd 0                    ; TIE_XN=F: dump op N's output's first F floats
global g_chunk_max
global g_ltrunk                         ; (the packs': draft_args.inc)
global t_rec, g_nt                      ; (scripts/gpu/trace's)

section .bss
alignb 8
section .data                           ; what is called through lies in front of every buffer
align 8
g_fam_send:     dq 0                    ; gpu/bm/cc: cc_send, cc_back
g_fam_back:     dq 0
ops_while:      dq 0                    ; a pack's: called while the GPU runs a graph, before the wait for it; or 0
ops_look:       dq 0                    ; a pack's: called before a prompt -> eax 1: what its tokens need will come from a disk; or 0
g_env:          dq 0
section .bss
alignb 8
alignb 64
t_rec:          resb MAX_T * TR_SIZE
t_hash:         resd 1 << HASH_BITS
t_dofs:         resq MAX_T
kv_key:         resq MAX_KV
kv_val:         resq MAX_KV
kv_type:        resd MAX_KV
alignb 16
g_opa:          resb OPA_SIZE
g_opa2:         resb OPA_SIZE
g_dec:          resb 64
g_fwd:          resb 64
g_pf:           resb 64
g_prep:         resb 64
%ifdef OPS_KEEP
alignb 8
keep_off:       resq MAX_T              ; (keep_rows)
%endif
g_sc:           resq MAX_SC
g_act_va:       resq MAX_ACT            ; each activation's chunk buffer
g_act_one:      resq MAX_ACT            ; its one-row buffer
g_act_rh:       resd MAX_ACT            ; the handle on its chunk buffer
global g_st_va, g_st_bytes
g_st_va:        resq MAX_ST
g_st_bytes:     resq MAX_ST
g_st_len:       resq MAX_ST * MAX_LAYERS ; a layer's part of a state, bytes
g_kv_room:      resq 1                  ; the shortest state of the call at hand
g_st_off:       resq MAX_ST * MAX_LAYERS ; a layer's part of the state (-1: none)
g_ro_cos:       resq MAX_RO
g_ro_sin:       resq MAX_RO
g_stk:          resq 3
g_views:        resq MAX_VIEWS
g_view_h:       resd MAX_VIEWS
inv_freq:       resb MAX_ROPE * 4       ; binary64, dims / 2
rope_freq:      resd MAX_ROPE           ; (binary64, dims / 2, in exact mode)
rope_cache:     resd ROPE_CACHE_N * MAX_ROPE
%ifdef OPS_BIG
rope_host:      resd BIG_CHUNK * 256    ; (Qwen4's: at most 256 dims)
%else
rope_host:      resd MAX_CHUNK * MAX_ROPE
%endif
g_name_buf:     resb 256
g_key_buf:      resb 256
g_arch_buf:     resb 64
g_q35_mtp:      resd 1                  ; a Qwen3.5 file's MTP blocks (q35_untried)
alignb 8
g_mgname:       resb MG_NAME + 8        ; mark_groups' other names
alignb 8
ops_why:        resq 1                  ; no_row_why's: the pack's own reason, or 0
g_name:         resb 64
alignb 8
g_oom:          resq 1                  ; fam_alloc's: the bytes that could not be had, or 0
g_taken:        resq 1                  ; the GPU memory it has given
g_oom_flags:    resd 1
alignb 8
g_ctx_top:      resq 1                  ; size_context's: the pack's limit when it is below the model's
ops_ple_base:   resq 1                  ; a second GGUF (tieops TIE_PLE_PATH), or 0
ops_ple_size:   resq 1
g_load_rsp:     resq 1                  ; ops_entry's stack while it loads, or 0 (ops_lose)
ops_lost:       resd 1                  ; 1: the end of something that the GPU was given wasn't seen (ops_lose): stays
alignb 16
lost_page:      resb 16384              ; where the state block and the ids go then
ops_failed_once: resd 1                 ; 1: a graph could not be made or run since the start (linux/main.asm, leave)
ops_run_ids:    resq 1                  ; a chunk's ids (host), 0: a step's token
ops_next_ids:   resq 1                  ; the chunk after the running one: its ids,
ops_next_at:    resd 1                  ; its first position,
ops_next_n:     resd 1                  ; its tokens, 0: none
g_prog:         resq 1
g_arch:         resq 1
g_miss:         resq 1
g_tcache:       resq MAX_TDECL * MAX_LAYERS
g_pf_n:         resq 1                  ; lo_prefill's tokens this call
g_miss_buf:     resb 136
g_bad_type:     resb 1
g_nt:           resq 1
g_nkv:          resq 1
g_data:         resq 1
g_data_bytes:   resq 1
g_wts_bytes:    resq 1
g_wts_va:       resq 1
g_stage:        resq 1
g_max_seq:      resq 1
g_ctx_most:     resq 1                  ; the most a host can ask for
g_ctx_ask:      resq 1                  ; the host's user's number (QE_SEQ_FIT), 0: none
g_ctx_lim:      resq 1                  ; the most that ctx_best looked for
g_ctx_cap:      resq 1                  ; the program's cap
g_ctx_auto:     resq 1                  ; the positions that the engine takes by itself at most
g_ctx_fours:    resq 1                  ; pack_ctx_max's: a context past so many positions is a multiple of 4 (0: any)
g_big_va:       resq 1                  ; the largest activation buffer
g_big_bytes:    resq 1
g_inpl:         resq 1                  ; derive_weights: the largest in-place tensor
g_inpl_va:      resq 1                  ; and its scratch
g_maxk:         resq 1
g_cur_va:       resq 1
g_urow:         resq 1                  ; up_one: the device row being converted
g_dtmp:         resq 1
g_rope_dims:    resq 1
g_rope_rot:     resq 1                  ; rope_extras: the rotary dims
g_rope_div:     resq 1                  ; its frequency divisors (host), or 0
g_rope_af:      resd 1                  ; its factor (f32 bits), or 0
g_ro_idx:       resd 1                  ; the table rope_static makes
g_tmp_cos:      resq 1
g_tmp_sin:      resq 1
g_angles_va:    resq 1
logits_va:      resq 1
vocab:          resq 1
g_lay:          resd 1
alignb 8
g_ustr:         resq 1                  ; up_one: the file's bytes a row
g_pdecl:        resd 1                  ; plan_tensors: the decl being placed
g_L:            resd 1
g_V:            resd 1                  ; the visit (visit_set)
g_rows:         resd 1
g_head_b:       resd 1
g_head_mode:    resd 1
g_wsel_str:     resd 1
g_nlayers:      resd 1
g_ltrunk:       resd 1                  ; the first layer for drafts (lay_trunk)
%ifdef OPS_MTP
dr_refused:     resd 1                  ; 1: a type of it has no rows here
dr_may:         resd 1                  ; 1: drafts are asked for, and the file has the layer that this engine runs (dr_can)
%endif
g_regime:       resd 1
g_stk_n:        resd 1
g_ldy_auto:     resd 1
g_nviews:       resd 1
g_nacts_base:   resd 1                  ; the program's handles and their rh's
g_mode:         resd 1                  ; acts_mode's
g_chunk:        resd 1                  ; CHUNK
g_draft:        resd 1                  ; DRAFT
g_rope_theta:   resd 1
g_ftmp:         resd 1
g_stage_zero:   resb 1
alignb 4
tok_im_start:   resd 1
tok_im_end:     resd 1
tok_think:      resd 1
tok_think_end:  resd 1
