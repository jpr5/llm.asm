; ============================================================================
; qwen4.inc -- Qwen4 (GGUF qwen4exp: Qwen4-35B-A3B), text only, in the x86-64 engine's Qwen3.5 build (Linux); included by
; transformer.asm. aarch64/qwen4.inc operation for operation, so exact mode is
; the same bytes. llama.cpp's graph (src/models/qwen4exp.cpp):
;
;   res = hc copies of the embedding row (hc parallel residual streams)
;   per layer:
;     the PLE layer first: res += gated + silu(conv(rmsnorm(gated)))  (q4_ple_post)
;     x, w = mix(res, hc_attn_*); o = Gated DeltaNet (sigmoid output gate) or
;       gated attention over the cells the indexer keeps; res_s += w_s o
;     x, w = mix(res, hc_ffn_*);  o = the experts and the shared expert (moe.inc);
;       res_s += w_s o
;   logits = W_out mix(res, output_hc_*)
;
;   mix(res, norm, down_inject, up): xn_s = rmsnorm(res_s, norm_s) per stream;
;     [lo | inj] = (down_inject xn) / hc; gate = up silu(lo);
;     x = ((xn_0 sig(gate_0) + xn_1 sig(gate_1)) + ...) / hc; w_s = 2 sig(inj_s)
;     (no inject: the head's mixer)
;   PLE: per token 16 rows of a separate table (per_layer_token_embd, its own
;     GGUF file: --ple FILE), row = (t0 m0 ^ t1 m1 [^ t2 m2]) mod vocab_h +
;     offset_h over the token's n-gram (an EOS before it, or the sequence start,
;     ends the window: EOS from there on); key = ple_key e, value = ple_value e;
;     s_s = rmsnorm(key_s) . rmsnorm(res_s) / sqrt(dim); gate_s = sig(sgn(s)
;     sqrt(max(|s|, 1e-6))); gated_s = gate_s value; conv: depthwise, kernel
;     4, dilation ngram (one 3-row history per position mod ngram, conv4_step)
;   indexer (attention layers): k_raw = k_proj x per cell; a block of CR cells
;     complete: pooled = rope(rmsnorm(mean of its k_raw), its first position);
;     once more than top_k / CR blocks are complete, q = rope(rmsnorm(q_proj x))
;     per indexer head, score_j = sum_h relu(q_h . pooled_j), the top_k / CR
;     blocks (larger score, then the lower block) and the incomplete tail are
;     the cells attended (in position order); else every cell.
;
; Matrices go through tp_matmul_q8_0 by their weight type (Q8_0, Q4_K: gguf.asm
; gg_walk_q4); scalars as moe.inc's shared-expert gate: sig(v) = (float)(1 /
; (1 + exp_f64(-v))) (moe_sig). g_q4_on = 1 selects this file
; (transformer_forward -> qwen4_forward). One sequence. Prompt chunks: the
; Qwen3.5 build's (q35b_chunk): each token runs qwen4_forward as a coroutine
; on its own buffers, every matrix of this file parks there (q4_mm, kind
; Q4MM_KIND + weight type) and runs once over the chunk's tokens, and so do the
; mixers' steps between them (q4_pj), across the pool; the state a
; token keeps across those matrices is its slot's (Q4B_RES, XN, INJ, HG, PEMB
; rows: q35b_cur). Buffers (q4_setup, one mapping): Q4B_*.
; ============================================================================

global g_q4_on
global g_q4_ple_path
extern g_q4k
extern q4_lt
extern g_q4g
extern str_len
extern sys_exit_group

%define Q4B_RES         0               ; [PREFILL_BATCH_MAX][hc dim] the residual streams
%define Q4B_XN          1               ; [PREFILL_BATCH_MAX][hc dim] normed streams
%define Q4B_INJ         2               ; [PREFILL_BATCH_MAX][8] the mixer's w_s
%define Q4B_ONES        3               ; [max(hc dim, lr)] 1.0f
%define Q4B_PEMB        4               ; [PREFILL_BATCH_MAX][dim] a token's PLE rows (f32)
%define Q4B_PCW         5               ; [4][hc dim] PLE conv weights, tap-major
%define Q4B_PHIST       6               ; [ngram][3][hc dim] PLE conv histories
%define Q4B_PT1         7               ; [hc dim] scratch
%define Q4B_PT2         8               ; [hc dim] scratch
%define Q4B_IRING       9               ; [QSA layers][CR][ikl] raw indexer keys
%define Q4B_IPOOL       10              ; [QSA layers][blocks][ikl] pooled keys
%define Q4B_IQ          11              ; [ih][ikl] the indexer's query
%define Q4B_ISC         12              ; [blocks] f32 scores
%define Q4B_ISEL        13              ; [blocks] bytes: picked
%define Q4B_IHEAP       14              ; [top blocks] {f32 score, u32 block}
%define Q4B_GK          15              ; [QSA layers][kv heads][gcap][cache row] the cells' K
%define Q4B_GV          16              ;   and V
%define Q4B_RCS         17              ; [rot] cos | sin at another position
%define Q4B_HG          18              ; [PREFILL_BATCH_MAX][hc dim] a mixer's gate
%define Q4B_CELLS       19              ; [top_k + CR] u32 the cells attended
%define Q4B_GT          20              ; [QSA layers][gcap / KV_BLOCK_TOKENS + 2] block tables of Q4B_GK
%define Q4B_GC          21              ; [QSA layers] {u64 cells (0: none), u64 the last of them, u32 [top_k + CR]}:
                                        ; which cells a layer's Q4B_GK and GV rows are of
%define Q4B_N           22

; Q4S reg: the token's slot (a prompt chunk's: q35b_cur; else 0)
%macro Q4S 1
    xor     %1, %1
%if Q35B
    cmp     dword [rel q35b_on], 0
    je      %%z
    mov     %1, [rel q35b_cur]
%%z:
%endif
%endmacro
; Q4BUF reg, buffer: the address of a Q4B_* buffer
%macro Q4BUF 2
    mov     %1, [rel q4_buf + (%2) * 8]
%endmacro
; Q4K reg, key: a g_q4k value
%macro Q4K 2
    mov     %1, [rel g_q4k + (%2) * 8]
%endmacro

section .text

; q4_rows(rdi n, esi weight type) -> rax = bytes of a PLE table row of n values
; (IQ4_NL 20: n/32 * 18; Q8_0 8: n/32 * 34; F32 0: 4n; F16 1, BF16 30: 2n), or 0
; for another type. Leaf.
q4_rows:
    mov     rax, rdi
    shr     rax, 5
    cmp     esi, 20
    jne     .q8
    imul    rax, rax, 18
    ret
.q8:
    cmp     esi, 8
    jne     .f32
    imul    rax, rax, 34
    ret
.f32:
    test    esi, esi
    jnz     .half
    lea     rax, [rdi*4]
    ret
.half:
    cmp     esi, 1
    je      .two
    cmp     esi, 30
    je      .two
    xor     eax, eax
    ret
.two:
    lea     rax, [rdi*2]
    ret

; q4_gskip(rdi cursor, rsi end, edx value type) -> rax = the cursor past one GGUF
; value, or 0 when it would pass end. Leaf; clobbers rcx, rdx, r8-r11.
q4_gskip:
    mov     rax, rdi
    xor     r8d, r8d                    ; array elements left (0: one value)
    mov     r9d, edx
.v:
    cmp     r9d, 8
    jne     .nstr
    lea     rcx, [rax + 8]              ; a string: u64 length, bytes
    cmp     rcx, rsi
    ja      .bad
    mov     r10, [rax]
    mov     r11, rsi
    sub     r11, rcx
    cmp     r10, r11
    ja      .bad
    lea     rax, [rcx + r10]
    jmp     .one
.nstr:
    cmp     r9d, 9
    jne     .num
    test    r8, r8                      ; (no arrays of arrays)
    jnz     .bad
    lea     rcx, [rax + 12]
    cmp     rcx, rsi
    ja      .bad
    mov     r9d, [rax]
    mov     r8, [rax + 4]
    mov     rax, rcx
    test    r8, r8
    jz      .done
    cmp     r9d, 8                      ; strings one by one, numbers at once
    je      .v
    cmp     r9d, 12
    ja      .bad
    lea     r10, [rel q4_gsz]
    movzx   r10d, byte [r10 + r9]
    test    r10d, r10d
    jz      .bad
    mov     r11, rax
    mov     rax, r8
    mul     r10
    jc      .bad
    mov     rcx, rax
    mov     rax, r11
    mov     r11, rsi
    sub     r11, rax
    cmp     rcx, r11
    ja      .bad
    add     rax, rcx
    jmp     .done
.num:
    cmp     r9d, 12
    ja      .bad
    lea     r10, [rel q4_gsz]
    movzx   r10d, byte [r10 + r9]
    test    r10d, r10d
    jz      .bad
    add     rax, r10
    cmp     rax, rsi
    ja      .bad
.one:
    test    r8, r8
    jz      .done
    dec     r8
    jnz     .v
.done:
    ret
.bad:
    xor     eax, eax
    ret

; q4_ple_open -> rax = 0, or the error line: --ple FILE mapped read-only, its
; GGUF header read in place, per_layer_token_embd.weight found: [phd, rows] of
; IQ4_NL, Q8_0, F32, F16 or BF16, every head's rows inside it, all of it inside
; the file. -> q4_ple {data, row bytes, rows, type, alignment}.
; rbx = fd, then keys left; r12 = file size, then the table's dims; r13 = the
; mapping; r14 = its end; r15 = tensors left; rbp = cursor.
q4_ple_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8
    mov     rdi, [rel g_q4_ple_path]
    test    rdi, rdi
    jz      .nople
    call    sys_openat_ro
    test    rax, rax
    js      .open
    mov     ebx, eax
    mov     edi, ebx
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .open_c
    mov     r12, [rsp + STAT_ST_SIZE]
    cmp     r12, 64
    jb      .open_c
    mov     rdi, r12
    mov     esi, ebx
    call    sys_mmap_file
    mov     r13, rax
    mov     edi, ebx
    call    sys_close
    cmp     r13, -4096
    ja      .open
    lea     r14, [r13 + r12]            ; end of the file
    cmp     dword [r13], 0x46554747     ; "GGUF"
    jne     .hdr
    cmp     dword [r13 + 4], 3
    jne     .hdr
    mov     r15, [r13 + 8]              ; tensors
    mov     rbx, [r13 + 16]             ; keys
    lea     rbp, [r13 + 24]
    mov     qword [rel q4_ple + 32], 32 ; alignment (general.alignment, else 32)
.key:
    test    rbx, rbx
    jz      .tensors
    dec     rbx
    lea     rax, [rbp + 8]              ; the key
    cmp     rax, r14
    ja      .hdr
    mov     rcx, [rbp]
    mov     rdx, r14
    sub     rdx, rax
    cmp     rcx, rdx
    ja      .hdr
    lea     rdx, [rax + rcx]            ; its value type
    lea     rsi, [rdx + 4]
    cmp     rsi, r14
    ja      .hdr
    cmp     rcx, 17                     ; general.alignment (UINT32)
    jne     .skip
    lea     rdi, [rel q4_s_align]
    xor     r8d, r8d
.kcmp:
    movzx   r9d, byte [rax + r8]
    cmp     r9b, [rdi + r8]
    jne     .skip
    inc     r8
    cmp     r8, 17
    jb      .kcmp
    cmp     dword [rdx], 4
    jne     .hdr
    lea     r8, [rsi + 4]
    cmp     r8, r14
    ja      .hdr
    mov     r8d, [rsi]
    test    r8d, r8d                    ; a power of two
    jz      .hdr
    lea     r9d, [r8 - 1]
    test    r8d, r9d
    jnz     .hdr
    mov     [rel q4_ple + 32], r8
.skip:
    mov     edx, [rdx]
    mov     rdi, rsi
    mov     rsi, r14
    call    q4_gskip
    test    rax, rax
    jz      .hdr
    mov     rbp, rax
    jmp     .key
.tensors:
    ; tensors: name, dims, type, offset; ours is per_layer_token_embd.weight
    xor     r12d, r12d                  ; its dims, once found
.tn:
    test    r15, r15
    jz      .tn_done
    dec     r15
    lea     rax, [rbp + 8]
    cmp     rax, r14
    ja      .hdr
    mov     rcx, [rbp]
    mov     rdx, r14
    sub     rdx, rax
    cmp     rcx, rdx
    ja      .hdr
    lea     rdx, [rax + rcx]            ; n_dims
    lea     rsi, [rdx + 4]
    cmp     rsi, r14
    ja      .hdr
    mov     r8d, [rdx]
    cmp     r8d, 4
    ja      .hdr
    lea     r9, [rsi + r8*8]            ; type, offset after the dims
    lea     r10, [r9 + 12]
    cmp     r10, r14
    ja      .hdr
    cmp     rcx, 27
    jne     .tn_next
    lea     rdi, [rel q4_n_ple]
    xor     r11d, r11d
.ncmp:
    movzx   ebx, byte [rax + r11]
    cmp     bl, [rdi + r11]
    jne     .tn_next
    inc     r11
    cmp     r11, 27
    jb      .ncmp
    cmp     r8d, 2
    jne     .tab
    mov     r12, rsi                    ; dims
.tn_next:
    mov     rbp, r10
    jmp     .tn
.tn_done:
    test    r12, r12
    jz      .tab
    mov     rax, [r12]                  ; phd
    Q4K     rcx, Q4K_PHD
    cmp     rax, rcx
    jne     .tab
    mov     rdi, rax
    mov     esi, [r12 + 16]             ; type
    call    q4_rows
    test    rax, rax
    jz      .tab
    mov     [rel q4_ple + 8], rax       ; row bytes
    mov     eax, [r12 + 16]
    mov     [rel q4_ple + 24], rax      ; type
    mov     r10, [r12 + 8]              ; rows
    mov     [rel q4_ple + 16], r10
    lea     r11, [rel g_q4k]            ; every head's rows inside the table
    mov     rcx, [r11 + Q4K_NG*8]
    dec     rcx
    imul    rcx, [r11 + Q4K_PER*8]
    xor     edx, edx
.hd:
    mov     rax, [r11 + rdx*8 + Q4K_OFF*8]
    add     rax, [r11 + rdx*8 + Q4K_VOC*8]
    cmp     rax, r10
    ja      .tab
    inc     rdx
    cmp     rdx, rcx
    jb      .hd
    mov     rax, rbp                    ; data: the header's end, aligned
    sub     rax, r13
    mov     rcx, [rel q4_ple + 32]
    dec     rcx
    add     rax, rcx
    not     rcx
    and     rax, rcx
    add     rax, [r12 + 20]             ; its offset in the data
    jc      .tab
    mov     r8, rax
    mov     rax, [rel q4_ple + 8]
    mul     r10                         ; table bytes
    jc      .tab
    add     rax, r8
    jc      .tab
    mov     rcx, r14
    sub     rcx, r13
    cmp     rax, rcx
    ja      .tab
    add     r8, r13
    mov     [rel q4_ple], r8
    xor     eax, eax
    jmp     .ret
.nople:
    lea     rax, [rel q4_e_nople]
    jmp     .ret
.open_c:
    mov     edi, ebx
    call    sys_close
.open:
    lea     rax, [rel q4_e_pleopen]
    jmp     .ret
.hdr:
    lea     rax, [rel q4_e_plehdr]
    jmp     .ret
.tab:
    lea     rax, [rel q4_e_pletab]
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_setup: once per model (q4_need): the buffers (one mapping), the PLE conv
; weights as float32 tap-major, the gathered cells' block table, the PLE table
; (q4_ple_open). -> rax = 0, or the error line. rbx = g_ctx, r12 = g_q4k,
; r13 = q4_sz, r14 = dim, r15 = hc dim; [rsp] blocks of the cache, [rsp + 8]
; rows a gathered head has room for (gcap), [rsp + 16] a cache row's bytes.
q4_setup:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    lea     rbx, [rel g_ctx]
    lea     r12, [rel g_q4k]
    lea     r13, [rel q4_sz]
    mov     r14, [rbx + CTX_DIM]
    mov     r15, [r12 + Q4K_HC*8]
    imul    r15, r14
    lea     rax, [r15*4]
    mov     [rel q4_hcb], rax
    mov     rax, [rbx + CTX_MAX_SEQ]
    xor     edx, edx
    div     qword [r12 + Q4K_CR*8]
    inc     rax
    mov     [rsp], rax                  ; blocks per layer
    mov     rax, [r12 + Q4K_TOPK*8]
    add     rax, [r12 + Q4K_CR*8]
    add     rax, KV_BLOCK_TOKENS - 1
    and     rax, -KV_BLOCK_TOKENS
    mov     [rsp + 8], rax              ; gcap
    mov     rax, [rel g_kv_rb]
    mov     [rsp + 16], rax
    ; the shapes the shared buffers hold: [qkv | z] or [q | k | v | gate] (CTX_BUF_Q)
    ; holds a mixer's gate and its [lo | inj]; the attention output its query
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rcx, rax
    cmova   rax, rcx
    cmp     rax, r15
    jb      .shape
    mov     rcx, [r12 + Q4K_HC*8]
    add     rcx, [r12 + Q4K_LR*8]
    cmp     rax, rcx
    jb      .shape
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_VAL_DIM]
    cmp     rcx, rax
    cmova   rax, rcx
    mov     rcx, [r12 + Q4K_IH*8]
    imul    rcx, [r12 + Q4K_IKL*8]
    cmp     rax, rcx
    jb      .shape
    mov     rax, [rbx + CTX_ROT_DIM]    ; RoPE within an indexer head
    cmp     rax, [r12 + Q4K_IKL*8]
    ja      .shape
    ; sizes
    mov     rax, r15
    imul    rax, rax, PREFILL_BATCH_MAX * 4
    mov     [r13 + Q4B_RES*8], rax
    mov     [r13 + Q4B_XN*8], rax
    mov     [r13 + Q4B_HG*8], rax
    mov     qword [r13 + Q4B_INJ*8], PREFILL_BATCH_MAX * 32
    mov     rax, r15
    mov     rcx, [r12 + Q4K_LR*8]
    cmp     rcx, rax
    cmova   rax, rcx
    shl     rax, 2
    mov     [r13 + Q4B_ONES*8], rax
    mov     rax, r14
    imul    rax, rax, PREFILL_BATCH_MAX * 4
    mov     [r13 + Q4B_PEMB*8], rax
    mov     rax, r15
    shl     rax, 4
    mov     [r13 + Q4B_PCW*8], rax
    mov     rax, [r12 + Q4K_NG*8]
    imul    rax, rax, 12
    imul    rax, r15
    mov     [r13 + Q4B_PHIST*8], rax
    lea     rax, [r15*4]
    mov     [r13 + Q4B_PT1*8], rax
    mov     [r13 + Q4B_PT2*8], rax
    mov     rcx, [r12 + Q4K_IKL*8]
    shl     rcx, 2                      ; bytes of a key
    mov     rax, [rbx + CTX_N_FULL]
    imul    rax, [r12 + Q4K_CR*8]
    imul    rax, rcx
    mov     [r13 + Q4B_IRING*8], rax
    mov     rax, [rbx + CTX_N_FULL]
    imul    rax, [rsp]
    imul    rax, rcx
    mov     [r13 + Q4B_IPOOL*8], rax
    mov     rax, [r12 + Q4K_IH*8]
    imul    rax, rcx
    mov     [r13 + Q4B_IQ*8], rax
    mov     rax, [rsp]
    mov     [r13 + Q4B_ISEL*8], rax
    shl     rax, 2
    mov     [r13 + Q4B_ISC*8], rax
    mov     rax, [r12 + Q4K_TOPK*8]
    xor     edx, edx
    div     qword [r12 + Q4K_CR*8]
    shl     rax, 3
    mov     [r13 + Q4B_IHEAP*8], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rsp + 8]
    imul    rax, [rsp + 16]
    imul    rax, [rbx + CTX_N_FULL]
    mov     [r13 + Q4B_GK*8], rax
    mov     [r13 + Q4B_GV*8], rax
    mov     rax, [rbx + CTX_ROT_DIM]
    shl     rax, 2
    mov     [r13 + Q4B_RCS*8], rax
    mov     rax, [r12 + Q4K_TOPK*8]
    add     rax, [r12 + Q4K_CR*8]
    shl     rax, 2
    mov     [r13 + Q4B_CELLS*8], rax
    add     rax, 16
    mov     [rel q4_gcb], rax           ; bytes of a layer's Q4B_GC row
    imul    rax, [rbx + CTX_N_FULL]
    mov     [r13 + Q4B_GC*8], rax
    mov     rax, [rsp + 8]
    shr     rax, KV_BLOCK_SHIFT
    add     rax, 2
    shl     rax, 3
    mov     [rel q4_gtb], rax           ; bytes of a layer's block table
    imul    rax, [rbx + CTX_N_FULL]
    mov     [r13 + Q4B_GT*8], rax
    xor     edi, edi                    ; whole pages each, one mapping
    xor     ecx, ecx
.sz:
    mov     rax, [r13 + rcx*8]
    add     rax, 4095
    and     rax, -4096
    mov     [r13 + rcx*8], rax
    add     rdi, rax
    inc     ecx
    cmp     ecx, Q4B_N
    jb      .sz
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .mem
    test    rax, rax
    jz      .mem
    lea     rdx, [rel q4_buf]
    xor     ecx, ecx
.ptr:
    mov     [rdx + rcx*8], rax
    add     rax, [r13 + rcx*8]
    inc     ecx
    cmp     ecx, Q4B_N
    jb      .ptr
    Q4BUF   rdi, Q4B_ONES               ; 1.0f
    mov     rcx, [r13 + Q4B_ONES*8]
    shr     rcx, 2
    mov     eax, 0x3F800000
    rep     stosd
    Q4BUF   rdi, Q4B_GT                 ; the gathered cells' blocks: Q4B_GK as the cache
    Q4BUF   rax, Q4B_GK                 ; is laid out, one head's rows after another
    mov     rcx, [rsp + 16]
    shl     rcx, KV_BLOCK_SHIFT
    mov     r8, [rsp + 8]
    imul    r8, [rsp + 16]
    mov     [rel q4_ghb], r8            ; a gathered head's bytes
    imul    r8, [rbx + CTX_N_KV_HEADS]  ; and a layer's
    mov     r9, [rbx + CTX_N_FULL]
.gtl:
    mov     rdx, [rsp + 8]
    shr     rdx, KV_BLOCK_SHIFT
    add     rdx, 2
    mov     r10, rax
.gt:
    mov     [rdi], r10
    add     rdi, 8
    add     r10, rcx
    dec     rdx
    jnz     .gt
    add     rax, r8
    dec     r9
    jnz     .gtl
    ; the PLE layer's conv weights: f16 [channel][tap] in the file -> f32 [tap][channel]
    mov     rax, [r12 + Q4K_PLEL*8]
    imul    rax, rax, Q4L_STRIDE
    lea     rsi, [rel q4_lt]
    mov     rsi, [rsi + rax + Q4L_PCONV]
    Q4BUF   rdi, Q4B_PCW
    xor     ecx, ecx                    ; channel
.ch:
    xor     edx, edx                    ; tap
.tap:
    lea     rax, [rcx*4 + rdx]
    movzx   eax, word [rsi + rax*2]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    mov     rax, rdx
    imul    rax, r15
    add     rax, rcx
    vmovss  [rdi + rax*4], xmm0
    inc     edx
    cmp     edx, 4
    jb      .tap
    inc     rcx
    cmp     rcx, r15
    jb      .ch
    call    q4_ple_open
    test    rax, rax
    jnz     .ret
    mov     dword [rel q4_ready], 1
    xor     eax, eax
    jmp     .ret
.mem:
    lea     rax, [rel q4_e_mem]
    jmp     .ret
.shape:
    lea     rax, [rel q4_e_shape]
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%define Q4_WARM_BLOCK (1 << 22)          ; q4_ple_warm's: mapped at a time
; q4_ple_warm: model_init's last step for a Qwen4 file: the kernel reads the PLE
; table (--ple) into its page cache, as a prompt's tokens touch it all over and a
; page that isn't there costs each of them a disk read. Only with twice the file's
; size of memory left (mem_avail); a file that can't be opened is q4_ple_open's to
; report. In steps of 128 KB: one advice reads no more than the disk's read-ahead
; window. Takes as long as the disk does; nothing to do for pages already there.
; Pages only read are the first that the kernel drops when it needs room, and the
; model file's own pages, read just before, fill the rest of the memory: so each
; block is mapped as well (MADV_POPULATE_READ, Linux 5.14; refused before), once the
; one after it has been asked for, and the mapping stays.
; rbx = fd, r12 = size, r13 = offset, r14 = the mapping or 0.
q4_ple_warm:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE              ; 5 pushes + 144 + ret = 192
    cmp     qword [rel g_q4_on], 0
    je      .ret
    mov     rdi, [rel g_q4_ple_path]
    test    rdi, rdi
    jz      .ret
    call    sys_openat_ro
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     edi, ebx
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .close
    mov     r12, [rsp + STAT_ST_SIZE]
    call    mem_avail
    shr     rax, 1
    cmp     rax, r12
    jb      .close
    mov     rdi, r12
    mov     esi, ebx
    call    sys_mmap_file
    xor     r14d, r14d
    test    rax, rax
    cmovns  r14, rax
    xor     r13d, r13d
.step:
    cmp     r13, r12
    jae     .last
    mov     edi, ebx
    mov     rsi, r13
    mov     edx, 1 << 17
    mov     r10d, POSIX_FADV_WILLNEED
    mov     eax, SYS_fadvise64
    syscall
    add     r13, 1 << 17
    test    rax, rax                    ; (refused: no other step fares better)
    jnz     .close
    test    r13d, Q4_WARM_BLOCK - 1
    jnz     .step
    mov     r15, r13                    ; the block before the one just asked for
    sub     r15, 2 * Q4_WARM_BLOCK
    js      .step
    call    .map
    jmp     .step
.last:                                  ; the last two, the second perhaps a part
    lea     r15, [r12 - 1]
    and     r15, -Q4_WARM_BLOCK
    sub     r15, Q4_WARM_BLOCK
    js      .one
    call    .map
.one:
    add     r15, Q4_WARM_BLOCK
    call    .map
.close:
    mov     edi, ebx
    call    sys_close
.ret:
    add     rsp, STAT_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.map:                                   ; the block at r15, at most to the file's end
    test    r14, r14
    jz      .mapped
    lea     rdi, [r14 + r15]
    mov     rsi, r12
    sub     rsi, r15
    mov     eax, Q4_WARM_BLOCK
    cmp     rsi, rax
    cmova   rsi, rax
    mov     edx, 22                     ; MADV_POPULATE_READ
    mov     eax, SYS_madvise
    syscall
    test    rax, rax
    jz      .mapped
    xor     r14d, r14d                  ; (refused: not again)
.mapped:
    ret

; q4_need: q4_setup unless done; a failure ends the process with its line.
q4_need:
    cmp     dword [rel q4_ready], 0
    je      .setup
    ret
.setup:
    push    rbx
    call    q4_setup
    test    rax, rax
    jz      .ok
    mov     rbx, rax
    mov     rdi, rax
    call    str_len
    mov     rdx, rax
    mov     rsi, rbx
    mov     edi, 2
    call    sys_write_all
    mov     edi, 1
    call    sys_exit_group
.ok:
    pop     rbx
    ret

; q4_ple_row(rdi row, rsi float *out): row rdi of the PLE table, phd values as
; float32: d * code per block (IQ4_NL: d * kvalues[q]; Q8_0: d * q; d the
; block's f16 scale), F32 as it is, F16 / BF16 widened. Leaf; clobbers rax,
; rcx, rdx, rsi, r8-r11, xmm0, xmm1.
q4_ple_row:
    mov     rax, [rel q4_ple + 8]
    imul    rax, rdi
    add     rax, [rel q4_ple]           ; the row
    mov     ecx, [rel q4_ple + 24]      ; type
    Q4K     rdx, Q4K_PHD                ; values
    cmp     ecx, 20
    jne     .q8
    lea     r8, [rel q4_kv_iq4nl]
.iq:
    movzx   r9d, word [rax]
    vmovd   xmm0, r9d
    vcvtph2ps xmm0, xmm0
    xor     r10d, r10d
.iq16:
    movzx   r9d, byte [rax + 2 + r10]
    mov     r11d, r9d
    and     r11d, 15
    vmulss  xmm1, xmm0, [r8 + r11*4]
    vmovss  [rsi + r10*4], xmm1
    shr     r9d, 4
    vmulss  xmm1, xmm0, [r8 + r9*4]
    vmovss  [rsi + r10*4 + 64], xmm1
    inc     r10d
    cmp     r10d, 16
    jb      .iq16
    add     rax, 18
    add     rsi, 128
    sub     rdx, 32
    ja      .iq
    ret
.q8:
    cmp     ecx, 8
    jne     .wide
.q8b:
    movzx   r9d, word [rax]
    vmovd   xmm0, r9d
    vcvtph2ps xmm0, xmm0
    xor     r10d, r10d
.q8v:
    movsx   r9d, byte [rax + 2 + r10]
    vcvtsi2ss xmm1, xmm1, r9d
    vmulss  xmm1, xmm0, xmm1
    vmovss  [rsi + r10*4], xmm1
    inc     r10d
    cmp     r10d, 32
    jb      .q8v
    add     rax, 34
    add     rsi, 128
    sub     rdx, 32
    ja      .q8b
    ret
.wide:
    xor     r10d, r10d
.w:
    test    ecx, ecx
    jnz     .wh
    mov     r9d, [rax + r10*4]          ; F32
    jmp     .wput
.wh:
    movzx   r9d, word [rax + r10*2]
    cmp     ecx, 1
    jne     .wb
    vmovd   xmm1, r9d                   ; F16
    vcvtph2ps xmm1, xmm1
    vmovd   r9d, xmm1
    jmp     .wput
.wb:
    shl     r9d, 16                     ; BF16
.wput:
    mov     [rsi + r10*4], r9d
    inc     r10
    cmp     r10, rdx
    jb      .w
    ret

; q4_copy(rdi dst, rsi src, rdx n): n floats. Leaf; clobbers rcx, rsi, rdi.
q4_copy:
    mov     rcx, rdx
    cld
    rep     movsd
    ret

; q4_invhc -> xmm0 = (float)1 / (float)hc. Leaf; clobbers rax, xmm1.
q4_invhc:
    Q4K     rax, Q4K_HC
    vcvtsi2ss xmm1, xmm1, rax
    vmovss  xmm0, [rel q4_c1]
    vdivss  xmm0, xmm0, xmm1
    ret

; q4_norms(rdi xn, rsi res, rdx norm): xn_s = rmsnorm(res_s, norm_s) per stream.
q4_norms:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    lea     rax, [rel g_ctx]
    mov     r13, [rax + CTX_DIM]
    Q4K     r14, Q4K_HC
.s:
    mov     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r12
    mov     rcx, r13
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rax + CTX_RMS_EPS]
    call    rmsnorm_avx2
    lea     rbx, [rbx + r13*4]
    lea     rbp, [rbp + r13*4]
    lea     r12, [r12 + r13*4]
    dec     r14
    jnz     .s
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_mm(rdi W, rsi x, rdx out, rcx M, r8 K, r9d weight type): out = W x
; (tp_matmul_q8_0 of a matrix of this file's); in a prompt chunk it parks
; (q35b_park, kind Q4MM_KIND + type: q35b_mm_run runs it over the chunk).
q4_mm:
%if Q35B
    cmp     dword [rel q35b_on], 0
    je      .one
    add     r9d, Q4MM_KIND
    jmp     q35b_park
.one:
%endif
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    mov     edi, r9d
    call    matmul_set_wq4
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    mov     rcx, r14
    mov     r8, r15
    call    tp_matmul_q8_0
    xor     edi, edi
    call    matmul_set_wq4
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q4_pj(r10 fn, rdi, rsi, rdx, xmm0: its arguments): fn, a token's step between two
; matmuls that touches only what its arguments name (q4_norms, q4_lo_inj,
; q4_gate_mean, q4_comb). In a prompt chunk it parks (kind Q35B_JQ4) and one pool
; job runs it for every token (q4_pj_rows): the same operations, so the same bytes.
q4_pj:
%if Q35B
    cmp     dword [rel q35b_on], 0
    je      .one
    mov     rax, [rel q35b_cur]
    mov     rcx, rax
    shl     rcx, 5
    lea     r11, [rel q4_pj_arg]
    mov     [r11 + rcx], rdi
    mov     [r11 + rcx + 8], rsi
    mov     [r11 + rcx + 16], rdx
    vmovss  [r11 + rcx + 24], xmm0
    test    rax, rax
    jz      .first
    cmp     r10, [rel q4_pj_fn]         ; every token at the same step
    je      .park
    ud2
.first:
    mov     [rel q4_pj_fn], r10
.park:
    mov     edi, Q35B_JQ4
    jmp     q35b_jpark
.one:
%endif
    jmp     r10

%if Q35B
; q4_pj_rows(i0, i1) (tp_run): q4_pj's step for tokens [i0, i1) of the chunk.
q4_pj_rows:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     rcx, rbx
    shl     rcx, 5
    lea     r11, [rel q4_pj_arg]
    mov     rdi, [r11 + rcx]
    mov     rsi, [r11 + rcx + 8]
    mov     rdx, [r11 + rcx + 16]
    vmovss  xmm0, [r11 + rcx + 24]
    call    [rel q4_pj_fn]
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%endif

; q4_lo_inj(rdi [lo | inj] as W_di gave them, rsi w [hc] or 0, xmm0 1/hc): w_s =
; 2 sig(inj_s times 1/hc); lo times 1/hc, then silu(lo) in place (silu_mul by
; Q4B_ONES).
q4_lo_inj:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    vmovss  [rsp], xmm0
    mov     rbx, rdi
    mov     rbp, rsi
    Q4K     r12, Q4K_LR
    Q4K     r13, Q4K_HC
    test    rbp, rbp
    jz      .lo
    xor     r14d, r14d
.inj:
    lea     rax, [rbx + r12*4]
    vmovss  xmm0, [rax + r14*4]
    vmulss  xmm0, xmm0, [rsp]
    call    moe_sig
    vaddss  xmm0, xmm0, xmm0
    vmovss  [rbp + r14*4], xmm0
    inc     r14
    cmp     r14, r13
    jb      .inj
.lo:
    mov     rdi, rbx
    mov     rsi, r12
    vmovss  xmm0, [rsp]
    call    scale_f32_avx2
    mov     rdi, rbx
    Q4BUF   rsi, Q4B_ONES
    mov     rdx, r12
    call    silu_mul_avx2
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_gate_mean(rdi xn, rsi gate [hc dim], rdx out [dim], xmm0 1/hc): xn *= sig(gate);
; out = (((xn_0 + xn_1) + xn_2) + ...) times 1/hc.
q4_gate_mean:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 24
    vmovss  [rsp], xmm0
    mov     rbx, rdi
    mov     rbp, rdx
    lea     rax, [rel g_ctx]
    mov     r12, [rax + CTX_DIM]
    Q4K     r13, Q4K_HC
    mov     rdx, r12
    imul    rdx, r13
    call    sigmoid_mul_avx2
    mov     rdi, rbp
    mov     rsi, rbx
    mov     rdx, r12
    call    q4_copy
.s:
    dec     r13
    jz      .mean
    lea     rbx, [rbx + r12*4]
    mov     rdi, rbp
    mov     rsi, rbx
    mov     rdx, r12
    call    vec_add_avx2
    jmp     .s
.mean:
    mov     rdi, rbp
    mov     rsi, r12
    vmovss  xmm0, [rsp]
    call    scale_f32_avx2
    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_comb(rdi res, rsi o [dim], rdx w [hc]): res_s = res_s + (w_s o) per stream,
; each element's product rounded, then the sum. Leaf; clobbers rax, rcx, r8,
; ymm0-ymm2.
q4_comb:
    lea     rax, [rel g_ctx]
    mov     r8, [rax + CTX_DIM]
    shl     r8, 2
    Q4K     rcx, Q4K_HC
.s:
    vbroadcastss ymm2, [rdx]
    add     rdx, 4
    xor     eax, eax
.e:
    vmulps  ymm0, ymm2, [rsi + rax]
    vaddps  ymm1, ymm0, [rdi + rax]
    vmovups [rdi + rax], ymm1
    add     rax, 32
    cmp     rax, r8
    jb      .e
    add     rdi, r8
    dec     rcx
    jnz     .s
    vzeroupper
    ret

; q4_tile(rdi res, rsi x [dim]): every stream a copy of x. Leaf; clobbers rax,
; rcx, rdx, rsi, rdi, r8.
q4_tile:
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_DIM]
    Q4K     r8, Q4K_HC
    mov     rax, rsi
.s:
    mov     rsi, rax
    mov     rcx, rdx
    cld
    rep     movsd
    dec     r8
    jnz     .s
    ret

; q4_mix_one(rdi res, rsi norm, rdx down_inject, rcx up, r8d their weight types
; (bits 0-7, 8-15), r9 out [dim], r10 w [hc] or 0 (the head's mixer: no inject
; rows)): one token's hyper-connection mixer. xn_s = rmsnorm(res_s, norm_s)
; (the slot's Q4B_XN row); [lo | inj] = W_di xn (CTX_BUF_Q) times 1/hc; w_s =
; 2 sig(inj_s); gate = W_up silu(lo) (the slot's Q4B_HG row); out = (((xn_0
; sig(gate_0) + xn_1 sig(gate_1)) + ...) times 1/hc.
; rbx = res, rbp = norm, r12 = W_di, r13 = W_up, r14 = types, r15 = xn;
; [rsp] 1/hc, [rsp + 8] w, [rsp + 16] out.
q4_mix_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14d, r8d
    mov     [rsp + 8], r10
    mov     [rsp + 16], r9
    Q4S     rax
    imul    rax, [rel q4_hcb]
    Q4BUF   r15, Q4B_XN
    add     r15, rax
    call    q4_invhc
    vmovss  [rsp], xmm0
    mov     rdi, r15
    mov     rsi, rbx
    mov     rdx, rbp
    lea     r10, [rel q4_norms]
    call    q4_pj
    Q4K     rcx, Q4K_LR                 ; M = lr (+ hc)
    cmp     qword [rsp + 8], 0
    je      .m
    add     rcx, [rel g_q4k + Q4K_HC*8]
.m:
    mov     r8, [rel q4_hcb]
    shr     r8, 2                       ; K = hc dim
    mov     rdi, r12
    mov     rsi, r15
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_Q]
    movzx   r9d, r14b
    call    q4_mm
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_Q]
    mov     rsi, [rsp + 8]
    vmovss  xmm0, [rsp]
    lea     r10, [rel q4_lo_inj]
    call    q4_pj
    Q4S     rax
    imul    rax, [rel q4_hcb]
    Q4BUF   rdx, Q4B_HG
    add     rdx, rax
    mov     rdi, r13
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_BUF_Q]
    mov     rcx, [rel q4_hcb]
    shr     rcx, 2                      ; M = hc dim
    Q4K     r8, Q4K_LR                  ; K = lr
    movzx   r9d, r14w
    shr     r9d, 8
    call    q4_mm
    Q4S     rax
    imul    rax, [rel q4_hcb]
    Q4BUF   rsi, Q4B_HG
    add     rsi, rax
    mov     rdi, r15
    mov     rdx, [rsp + 16]
    vmovss  xmm0, [rsp]
    lea     r10, [rel q4_gate_mean]
    call    q4_pj
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_mix_lt(rdi res, rsi q4_lt entry, rdx 0: the token mixer's (hc_attn_*), 1: the
; FFN's (hc_ffn_*)): q4_mix_one into CTX_BUF_XB with w into the slot's Q4B_INJ row.
q4_mix_lt:
    sub     rsp, 8
    movzx   r8d, word [rsi + rdx*2 + Q4L_WT_HCAD] ; the two weight types
    imul    rax, rdx, 24
    add     rsi, rax
    mov     rdx, [rsi + 8]
    mov     rcx, [rsi + 16]
    mov     rsi, [rsi]
    lea     rax, [rel g_ctx]
    mov     r9, [rax + CTX_BUF_XB]
    Q4S     rax
    shl     rax, 5
    Q4BUF   r10, Q4B_INJ
    add     r10, rax
    call    q4_mix_one
    add     rsp, 8
    ret

; q4_ple_emb(rdi pos, rsi out [dim]): the token at pos's PLE rows (q4_tokh holds
; the tokens by position, mod 256). The window: c_0 = the token; c_s (s = 1 ..
; ngram - 1) = the token s back, EOS from the first that is EOS or before the
; start on. Per n-gram size n (2 .. ngram): m = (c_0 m_0) ^ ... ^ (c_{n-1} m_{n-1})
; (64-bit products); heads h = (n - 2) per + g take row m mod vocab_h + offset_h.
; rbx = g_q4k, r12 = out, r13 = pos, r14 = ngram, rbp = n, r15 = head;
; [rsp] c[8], [rsp + 64] m, [rsp + 72] heads of this size left.
q4_ple_emb:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88
    lea     rbx, [rel g_q4k]
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, [rbx + Q4K_NG*8]
    mov     r10, [rbx + Q4K_PEOS*8]
    lea     r11, [rel q4_tokh]
    mov     eax, r13d
    and     eax, 255
    mov     eax, [r11 + rax*4]
    mov     [rsp], rax
    mov     ecx, 1                      ; s
    xor     edx, edx                    ; cut
.w:
    cmp     rcx, r14
    jae     .sizes
    test    edx, edx
    jnz     .eos
    cmp     r13, rcx
    jb      .cut
    mov     rax, r13
    sub     rax, rcx
    and     eax, 255
    mov     eax, [r11 + rax*4]
    cmp     rax, r10
    jne     .put
.cut:
    mov     edx, 1
.eos:
    mov     rax, r10
.put:
    mov     [rsp + rcx*8], rax
    inc     rcx
    jmp     .w
.sizes:
    mov     ebp, 2                      ; n
    xor     r15d, r15d                  ; head
.n:
    cmp     rbp, r14
    ja      .done
    mov     rax, [rsp]
    imul    rax, [rbx + Q4K_MULT*8]
    mov     ecx, 1
.m:
    cmp     rcx, rbp
    jae     .heads
    mov     rdx, [rsp + rcx*8]
    imul    rdx, [rbx + rcx*8 + Q4K_MULT*8]
    xor     rax, rdx
    inc     rcx
    jmp     .m
.heads:
    mov     [rsp + 64], rax
    mov     rax, [rbx + Q4K_PER*8]
    mov     [rsp + 72], rax
.h:
    mov     rax, [rsp + 64]
    xor     edx, edx
    div     qword [rbx + r15*8 + Q4K_VOC*8]
    mov     rdi, rdx
    add     rdi, [rbx + r15*8 + Q4K_OFF*8]
    mov     rsi, [rbx + Q4K_PHD*8]
    imul    rsi, r15
    lea     rsi, [r12 + rsi*4]
    call    q4_ple_row
    inc     r15
    dec     qword [rsp + 72]
    jnz     .h
    inc     rbp
    jmp     .n
.done:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_ple_post(rdi res, rsi key [hc dim], rdx value [dim], rcx pos): the PLE layer's
; residual update for one token, after its key and value matmuls:
;   k_s = rmsnorm(key_s, norm_key_s) (in place); q_s = rmsnorm(res_s, norm_query_s);
;   s = (k_s . q_s) times 1/sqrt(dim); gate_s = sig(sgn(s) sqrt(max(|s|, 1e-6)));
;   g_s = value times gate_s (Q4B_PT1); n = rmsnorm(g, norm_conv) (Q4B_PT2);
;   c = silu(conv4(n)) on the history of positions = pos mod ngram;
;   res = res + (g + c).
; rbx = res, rbp = key, r12 = value, r13 = the PLE layer's q4_lt entry, r14 = PT1,
; r15 = PT2; [rsp] 1/sqrt(dim), [rsp + 4] the gate, [rsp + 8] pos, [rsp + 16] stream.
q4_ple_post:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     [rsp + 8], rcx
    Q4K     rax, Q4K_PLEL
    imul    rax, rax, Q4L_STRIDE
    lea     r13, [rel q4_lt]
    add     r13, rax
    Q4BUF   r14, Q4B_PT1
    Q4BUF   r15, Q4B_PT2
    lea     rax, [rel g_ctx]            ; 1 / sqrtf(dim)
    vcvtsi2ss xmm0, xmm0, qword [rax + CTX_DIM]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel q4_c1]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp], xmm1
    mov     rdi, rbp                    ; k_s, in place
    mov     rsi, rbp
    mov     rdx, [r13 + Q4L_PNK]
    call    q4_norms
    mov     rdi, r14                    ; q_s
    mov     rsi, rbx
    mov     rdx, [r13 + Q4L_PNQ]
    call    q4_norms
    mov     qword [rsp + 16], 0
.s:
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_DIM]
    mov     rcx, [rsp + 16]
    imul    rcx, rdx
    lea     rdi, [rbp + rcx*4]
    lea     rsi, [r14 + rcx*4]
    call    dot_f32_avx2
    vmulss  xmm0, xmm0, [rsp]
    vandps  xmm1, xmm0, [rel q4_absmask]
    vmaxss  xmm1, xmm1, [rel q4_c1e6]   ; max(|s|, 1e-6): the larger, else 1e-6
    vsqrtss xmm1, xmm1, xmm1
    vxorps  xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    jp      .pos                        ; sgn(s) sqrt(...): s < 0 negative,
    je      .zero                       ; s = 0 zero
    ja      .pos
    vxorps  xmm1, xmm1, [rel q4_signmask]
    jmp     .pos
.zero:
    vxorps  xmm1, xmm1, xmm1
.pos:
    vmovaps xmm0, xmm1
    call    moe_sig
    vmovss  [rsp + 4], xmm0             ; the gate
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_DIM]
    mov     rcx, [rsp + 16]
    imul    rcx, rdx
    lea     rdi, [r14 + rcx*4]          ; g_s = value times gate_s
    mov     rsi, r12
    call    q4_copy
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_DIM]
    mov     rcx, [rsp + 16]
    imul    rcx, rsi
    lea     rdi, [r14 + rcx*4]
    vmovss  xmm0, [rsp + 4]
    call    scale_f32_avx2
    inc     qword [rsp + 16]
    Q4K     rax, Q4K_HC
    cmp     [rsp + 16], rax
    jb      .s
    mov     rdi, r15                    ; n = rmsnorm(g, norm_conv)
    mov     rsi, r14
    mov     rdx, [r13 + Q4L_PNC]
    call    q4_norms
    mov     rax, [rsp + 8]              ; the history of pos mod ngram
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_NG*8]
    mov     rax, [rel q4_hcb]
    imul    rax, rax, 3
    imul    rax, rdx
    Q4BUF   rsi, Q4B_PHIST
    add     rsi, rax
    mov     rdi, r15
    Q4BUF   rdx, Q4B_PCW
    mov     rcx, [rel q4_hcb]
    shr     rcx, 2
    call    conv4_step_avx2
    mov     rdi, r15
    Q4BUF   rsi, Q4B_ONES
    mov     rdx, [rel q4_hcb]
    shr     rdx, 2
    call    silu_mul_avx2
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rel q4_hcb]
    shr     rdx, 2
    call    vec_add_avx2
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, [rel q4_hcb]
    shr     rdx, 2
    call    vec_add_avx2
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_idx_key(rdi x [dim], rsi q4_lt entry, rdx attention-layer ordinal, rcx pos): the
; indexer's key of the cell at pos: k_raw = W_k x (CTX_BUF_ATT_OUT), then q4_idx_put.
q4_idx_key:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     rbx, rsi
    mov     rbp, rdx
    mov     r12, rcx
    mov     rsi, rdi
    mov     rdi, [rbx + Q4L_IK]
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_ATT_OUT]
    Q4K     rcx, Q4K_IKL
    mov     r8, [rax + CTX_DIM]
    movzx   r9d, byte [rbx + Q4L_WT_IK]
    call    q4_mm
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_BUF_ATT_OUT]
    mov     rsi, rbx
    mov     rdx, rbp
    mov     rcx, r12
    call    q4_idx_put
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_idx_put(rdi k_raw [ikl], rsi q4_lt entry, rdx attention-layer ordinal, rcx pos):
; k_raw kept in the layer's ring (pos mod CR); a block complete (pos mod CR = CR -
; 1): pooled = rope(rmsnorm((((r_0 + r_1) + r_2) + ...) times 1/CR, k_norm), at
; the block's first position), into Q4B_IPOOL. rbx = k_raw, rbp = entry, r12 =
; ordinal, r13 = pos, r14 = ikl, r15 = the layer's ring, then the pooled key.
q4_idx_put:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     r13, rcx
    Q4K     r14, Q4K_IKL
    Q4BUF   r15, Q4B_IRING
    mov     rax, r12
    imul    rax, [rel g_q4k + Q4K_CR*8]
    imul    rax, r14
    lea     r15, [r15 + rax*4]          ; the layer's ring
    mov     rax, r13
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    mov     [rsp], rdx                  ; pos mod CR
    mov     rax, rdx
    imul    rax, r14
    lea     rdi, [r15 + rax*4]
    mov     rsi, rbx
    mov     rdx, r14
    call    q4_copy
    mov     rax, [rsp]
    inc     rax
    cmp     rax, [rel g_q4k + Q4K_CR*8]
    jne     .ret
    lea     rax, [rel g_ctx]            ; the block's pooled key
    mov     rax, [rax + CTX_MAX_SEQ]
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    inc     rax                         ; blocks per layer
    imul    rax, r12
    mov     rcx, rax
    mov     rax, r13
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    add     rax, rcx                    ; + the block
    imul    rax, r14
    Q4BUF   rbx, Q4B_IPOOL
    lea     rbx, [rbx + rax*4]          ; (rbx: the pooled key from here on)
    mov     rdi, rbx
    mov     rsi, r15
    mov     rdx, r14
    call    q4_copy
    mov     qword [rsp], 1
.add:
    mov     rax, [rsp]
    cmp     rax, [rel g_q4k + Q4K_CR*8]
    jae     .mean
    imul    rax, r14
    mov     rdi, rbx
    lea     rsi, [r15 + rax*4]
    mov     rdx, r14
    call    vec_add_avx2
    inc     qword [rsp]
    jmp     .add
.mean:
    Q4K     rax, Q4K_CR
    vcvtsi2ss xmm1, xmm1, rax
    vmovss  xmm0, [rel q4_c1]
    vdivss  xmm0, xmm0, xmm1
    mov     rdi, rbx
    mov     rsi, r14
    call    scale_f32_avx2
    mov     rdi, rbx
    mov     rsi, rbx
    mov     rdx, [rbp + Q4L_IKN]
    mov     rcx, r14
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rax + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r13
    sub     rdi, [rel g_q4k + Q4K_CR*8]
    inc     rdi                         ; the block's first position
    call    q4_rcs
    mov     rdi, rbx
    Q4BUF   rsi, Q4B_RCS
    lea     rax, [rel g_ctx]
    mov     r8, [rax + CTX_ROT_DIM]
    lea     rdx, [rsi + r8*2]
    mov     ecx, 1
    call    rope_apply_avx2
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_rcs(rdi pos): the RoPE cos | sin tables of position pos into Q4B_RCS (the
; attention's own, compute_rope_cs).
q4_rcs:
    sub     rsp, 8
    mov     r8, rdi
    lea     rax, [rel g_ctx]
    Q4BUF   rdi, Q4B_RCS
    mov     rcx, [rax + CTX_ROT_DIM]
    lea     rsi, [rdi + rcx*2]
    mov     rdx, [rax + CTX_BUF_INV_FREQ]
    shr     rcx, 1
    call    compute_rope_cs
    add     rsp, 8
    ret

; q4_score_rows(i0, i1) (tp_run): the scores of blocks [i0, i1) -> Q4B_ISC: sum_h
; relu(q_h . pooled_j), heads in order. rbx = block, r12 = i1, r13 = head, r14 =
; ikl, r15 = the layer's pooled keys; [rsp] score.
q4_score_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     rbx, rdi
    mov     r12, rsi
    Q4K     r14, Q4K_IKL
    mov     r15, [rel q4_sc_keys]
.blk:
    cmp     rbx, r12
    jae     .done
    vxorps  xmm0, xmm0, xmm0
    vmovss  [rsp], xmm0
    xor     r13d, r13d
.bh:
    cmp     r13, [rel g_q4k + Q4K_IH*8]
    jae     .bput
    mov     rax, r13
    imul    rax, r14
    Q4BUF   rdi, Q4B_IQ
    lea     rdi, [rdi + rax*4]
    mov     rax, rbx
    imul    rax, r14
    lea     rsi, [r15 + rax*4]
    mov     rdx, r14
    call    dot_f32_avx2
    vxorps  xmm1, xmm1, xmm1
    vmaxss  xmm0, xmm0, xmm1            ; relu: d > 0 ? d : 0
    vaddss  xmm0, xmm0, [rsp]
    vmovss  [rsp], xmm0
    inc     r13
    jmp     .bh
.bput:
    vmovss  xmm0, [rsp]
    Q4BUF   rax, Q4B_ISC
    vmovss  [rax + rbx*4], xmm0
    inc     rbx
    jmp     .blk
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q4_idx_sel(rdi x [dim], rsi q4_lt entry, rdx attention-layer ordinal, rcx pos) ->
; rax = cells attended (Q4B_CELLS, in position order), when more blocks than top_k
; / CR are complete: q_h = rope(rmsnorm(W_q x per head, q_norm)) at pos; score_j =
; sum_h relu(q_h . pooled_j), heads in order; the top_k / CR blocks by (score
; descending, block ascending), then the incomplete tail. rbx = entry, r12 =
; ordinal, r13 = pos, r14 = ikl, r15 = the layer's pooled keys; [rsp] complete
; blocks, [rsp + 8] top blocks, [rsp + 24] head. The scores: q4_score_rows.
q4_idx_sel:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     rbx, rsi
    mov     r12, rdx
    mov     r13, rcx
    Q4K     r14, Q4K_IKL
    mov     rbp, rdi
    lea     rax, [r13 + 1]
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    mov     [rsp], rax                  ; complete blocks
    Q4K     rax, Q4K_TOPK
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    mov     [rsp + 8], rax              ; top blocks
    mov     rdi, [rbx + Q4L_IQ]         ; the query
    mov     rsi, rbp
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_ATT_OUT]
    Q4K     rcx, Q4K_IH
    imul    rcx, r14
    mov     r8, [rax + CTX_DIM]
    movzx   r9d, byte [rbx + Q4L_WT_IQ]
    call    q4_mm
    mov     qword [rsp + 24], 0
.qh:
    mov     rax, [rsp + 24]
    cmp     rax, [rel g_q4k + Q4K_IH*8]
    jae     .scores
    imul    rax, r14
    shl     rax, 2
    mov     rbp, rax
    Q4BUF   rdi, Q4B_IQ
    add     rdi, rbp
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_BUF_ATT_OUT]
    add     rsi, rbp
    mov     rdx, [rbx + Q4L_IQN]
    mov     rcx, r14
    vmovss  xmm0, [rax + CTX_RMS_EPS]
    call    rmsnorm_avx2
    Q4BUF   rdi, Q4B_IQ
    add     rdi, rbp
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_BUF_COS]
    mov     rdx, [rax + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8, [rax + CTX_ROT_DIM]
    call    rope_apply_avx2
    inc     qword [rsp + 24]
    jmp     .qh
.scores:
    lea     rax, [rel g_ctx]            ; the layer's pooled keys
    mov     rax, [rax + CTX_MAX_SEQ]
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    inc     rax
    imul    rax, r12
    imul    rax, r14
    Q4BUF   r15, Q4B_IPOOL
    lea     r15, [r15 + rax*4]
    mov     [rel q4_sc_keys], r15
    mov     rsi, [rsp]
%if Q35B
    lea     rdi, [rel q4_score_rows]
    call    tp_run
%else
    xor     edi, edi
    call    q4_score_rows
%endif
.top:
    ; the top blocks: a heap of {score, block} whose root is the worst kept
    Q4BUF   r10, Q4B_IHEAP
    Q4BUF   r11, Q4B_ISC
    mov     r9, [rsp + 8]               ; entries
    xor     ecx, ecx
.first:
    cmp     rcx, r9                     ; the first top blocks
    jae     .heapify
    mov     eax, [r11 + rcx*4]
    mov     [r10 + rcx*8], eax
    mov     [r10 + rcx*8 + 4], ecx
    inc     rcx
    jmp     .first
.heapify:
    lea     rbp, [r9 - 1]               ; sift down from the last parent
    shr     rbp, 1
.hp:
    mov     rdi, rbp
    call    q4_sift
    test    rbp, rbp
    jz      .rest
    dec     rbp
    jmp     .hp
.rest:
    mov     rbp, r9
.rl:
    cmp     rbp, [rsp]
    jae     .mark
    vmovss  xmm0, [r11 + rbp*4]
    vucomiss xmm0, [r10]                ; the root: replaced by a better block (a
    jbe     .rn                         ; larger score; equal scores keep the lower
    mov     eax, [r11 + rbp*4]          ; block, which is the root's; unordered: no)
    mov     [r10], eax
    mov     [r10 + 4], ebp
    xor     edi, edi
    call    q4_sift
.rn:
    inc     rbp
    jmp     .rl
.mark:
    Q4BUF   rdi, Q4B_ISEL               ; picked blocks, then cells in order
    mov     rcx, [rsp]
    xor     eax, eax
    cld
    rep     stosb
    Q4BUF   rdi, Q4B_ISEL
    xor     ecx, ecx
.pick:
    mov     eax, [r10 + rcx*8 + 4]
    mov     byte [rdi + rax], 1
    inc     rcx
    cmp     rcx, r9
    jb      .pick
    Q4BUF   rsi, Q4B_CELLS
    Q4K     r8, Q4K_CR
    xor     eax, eax                    ; cells
    xor     ecx, ecx                    ; block
.cb:
    cmp     rcx, [rsp]
    jae     .tail
    cmp     byte [rdi + rcx], 0
    je      .cbn
    mov     rdx, rcx
    imul    rdx, r8
    mov     r9, r8
.cc:
    mov     [rsi + rax*4], edx
    inc     rax
    inc     rdx
    dec     r9
    jnz     .cc
.cbn:
    inc     rcx
    jmp     .cb
.tail:
    mov     rdx, [rsp]                  ; the tail: complete * CR .. pos
    imul    rdx, r8
.tl:
    cmp     rdx, r13
    ja      .ret
    mov     [rsi + rax*4], edx
    inc     rax
    inc     rdx
    jmp     .tl
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_sift(rdi i): sift entry i of the heap at r10 (r9 entries) down: a parent is
; never better than a child (better: a larger score, or an equal score and the
; lower block -- so equal scores keep the lower block). Leaf; clobbers rax, rcx,
; rdx, rdi, r8, xmm0, xmm1.
q4_sift:
.lp:
    lea     rax, [rdi*2 + 1]            ; left child
    cmp     rax, r9
    jae     .done
    mov     rcx, rax                    ; the worse child
    lea     rdx, [rax + 1]
    cmp     rdx, r9
    jae     .cmp
    vmovss  xmm0, [r10 + rax*8]         ; left
    vmovss  xmm1, [r10 + rdx*8]         ; right worse: smaller score, or equal
    vucomiss xmm1, xmm0                 ; and the higher block
    jp      .cmp
    jb      .right
    jne     .cmp
    mov     r8d, [r10 + rdx*8 + 4]
    cmp     r8d, [r10 + rax*8 + 4]
    jbe     .cmp
.right:
    mov     rcx, rdx
.cmp:
    vmovss  xmm0, [r10 + rdi*8]         ; parent
    vmovss  xmm1, [r10 + rcx*8]         ; child worse than the parent: swap
    vucomiss xmm1, xmm0
    jp      .done
    jb      .swap
    jne     .done
    mov     r8d, [r10 + rcx*8 + 4]
    cmp     r8d, [r10 + rdi*8 + 4]
    jbe     .done
.swap:
    mov     rax, [r10 + rdi*8]
    mov     rdx, [r10 + rcx*8]
    mov     [r10 + rdi*8], rdx
    mov     [r10 + rcx*8], rax
    mov     rdi, rcx
    jmp     .lp
.done:
    ret

; q4_gather_rows(i0, i1) (tp_run): items [i0, i1) of q4_gather_att's copy: item =
; (part * KV heads + KV head) * q4_g_units + u, part 0 K, 1 V, is the rows of cells
; [u Q4G_UNIT, (u + 1) Q4G_UNIT) of Q4B_CELLS that the layer's rows don't hold yet
; (Q4B_GC: q4_g_gc). rbx = g_ctx, r12 = a cache row's
; bytes, r13 = part, r14 = cells' end, r15 = cell, rbp = the gathered row;
; [rsp] item, [rsp + 8] i1, [rsp + 16] the head's offset in a KV block.
%define Q4G_UNIT 64
q4_gather_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    lea     rbx, [rel g_ctx]
    mov     r12, [rel g_kv_rb]
.item:
    mov     rax, [rsp]
    cmp     rax, [rsp + 8]
    jae     .done
    xor     edx, edx
    div     qword [rel q4_g_units]
    mov     r15, rdx
    shl     r15, 6                      ; the first cell (Q4G_UNIT)
    lea     r14, [r15 + Q4G_UNIT]
    cmp     r14, [rel q4_g_cells]
    jbe     .end_ok
    mov     r14, [rel q4_g_cells]
.end_ok:
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     r13, rax                    ; part; rdx = KV head
    mov     rcx, [rbx + CTX_KV_HEAD_BYTES]
    imul    rcx, rdx
    add     rcx, [rel q4_g_lo]
    Q4BUF   rbp, Q4B_GK                 ; the head's gathered rows
    test    r13, r13
    jz      .k
    add     rcx, [rbx + CTX_KV_V_OFF]
    Q4BUF   rbp, Q4B_GV
.k:
    mov     [rsp + 16], rcx
    imul    rdx, [rel q4_ghb]
    add     rbp, rdx
    add     rbp, [rel q4_g_dst]
    mov     rax, r15
    imul    rax, r12
    add     rbp, rax
.cell:
    cmp     r15, r14
    jae     .next
    Q4BUF   rax, Q4B_CELLS
    mov     eax, [rax + r15*4]
    mov     rdx, [rel q4_g_gc]
    cmp     r15, [rdx]
    jae     .copy
    cmp     eax, [rdx + 16 + r15*4]
    jne     .copy
    add     rbp, r12                    ; it's there
    jmp     .cn
.copy:
    mov     rdx, rax
    shr     rdx, KV_BLOCK_SHIFT
    mov     rcx, [rbx + CTX_KV_TABLE]
    mov     rsi, [rcx + rdx*8]          ; its block
    add     rsi, [rsp + 16]
    and     eax, KV_BLOCK_MASK
    imul    rax, r12
    add     rsi, rax
    mov     rcx, r12
.v:
    cmp     rcx, 32
    jb      .tail
    vmovups ymm0, [rsi]
    vmovups [rbp], ymm0
    add     rsi, 32
    add     rbp, 32
    sub     rcx, 32
    jmp     .v
.tail:
    test    rcx, rcx
    jz      .cn
    mov     rdi, rbp
    cld
    rep     movsb
    mov     rbp, rdi
.cn:
    inc     r15
    jmp     .cell
.next:
    inc     qword [rsp]
    jmp     .item
.done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_gc_row(rdx attention-layer ordinal) -> rax = its Q4B_GC row. Leaf.
q4_gc_row:
    mov     rax, [rel q4_gcb]
    imul    rax, rdx
    add     rax, [rel q4_buf + Q4B_GC*8]
    ret

; q4_gather_att(rdi the layer's offset in a KV block, rsi cells, rdx packed scale |
; gqa, rcx items, r8 attention-layer ordinal, r9 pos): attention over Q4B_CELLS
; only: their K and V rows in order in the layer's part of Q4B_GK / GV (as a cache
; whose block table is its Q4B_GT), then ga_attend over those as positions 0 ..
; cells - 1 (g_ctx's block table, head stride and V offset stand for them
; meanwhile). The rows stay from token to token: only cells that weren't at their
; place are copied, across the pool (q4_gather_rows); q4_attn_one, which writes
; every row of the cache, drops them when it writes one of theirs again. rbx =
; g_ctx, r12 = the Q4B_GC row, r13 = ordinal, r14 = pos; [rsp + 8] cells, [rsp +
; 16] packed, [rsp + 24] items, [rsp + 32..48] the saved fields.
q4_gather_att:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    lea     rbx, [rel g_ctx]
    mov     r13, r8
    mov     r14, r9
    mov     rdx, r8
    call    q4_gc_row
    mov     r12, rax
    mov     [rel q4_g_gc], rax
    mov     rax, [rel q4_ghb]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, r13
    mov     [rel q4_g_dst], rax
    mov     [rel q4_g_lo], rdi
    mov     [rel q4_g_cells], rsi
    add     rsi, Q4G_UNIT - 1
    shr     rsi, 6
    mov     [rel q4_g_units], rsi
    imul    rsi, [rbx + CTX_N_KV_HEADS]
    add     rsi, rsi                    ; K, V
%if Q35B
    lea     rdi, [rel q4_gather_rows]
    call    tp_run
%else
    xor     edi, edi
    call    q4_gather_rows
%endif
    mov     rcx, [rsp + 8]              ; what they are of now
    mov     [r12], rcx
    mov     [r12 + 8], r14
    lea     rdi, [r12 + 16]
    Q4BUF   rsi, Q4B_CELLS
    cld
    rep     movsd
    mov     rax, [rbx + CTX_KV_TABLE]   ; the gathered cells stand for the cache
    mov     [rsp + 32], rax
    mov     rax, [rbx + CTX_KV_HEAD_BYTES]
    mov     [rsp + 40], rax
    mov     rax, [rbx + CTX_KV_V_OFF]
    mov     [rsp + 48], rax
    mov     rax, [rel q4_gtb]
    imul    rax, r13
    add     rax, [rel q4_buf + Q4B_GT*8]
    mov     [rbx + CTX_KV_TABLE], rax
    mov     rax, [rel q4_ghb]
    mov     [rbx + CTX_KV_HEAD_BYTES], rax
    Q4BUF   rax, Q4B_GV
    Q4BUF   rcx, Q4B_GK
    sub     rax, rcx
    mov     [rbx + CTX_KV_V_OFF], rax
    xor     edi, edi
    mov     rsi, [rsp + 8]
    dec     rsi
    mov     rdx, [rsp + 16]
    mov     rcx, [rsp + 24]
    call    ga_attend
    mov     rax, [rsp + 32]
    mov     [rbx + CTX_KV_TABLE], rax
    mov     rax, [rsp + 40]
    mov     [rbx + CTX_KV_HEAD_BYTES], rax
    mov     rax, [rsp + 48]
    mov     [rbx + CTX_KV_V_OFF], rax
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_attn_one(rdi the layer's slot pointers (12), rsi q4_lt entry, rdx pos, rcx
; attention-layer ordinal, r8 packed gqa << 32 | scale): transformer_forward's
; gated attention for one token (CTX_BUF_XB in, out), over the cells the indexer
; keeps once more blocks than top_k / CR are complete (q4_idx_sel,
; q4_gather_att), else over 0 .. pos (in a prompt chunk: parked, q35b_att_run).
; rbx = g_ctx; [rsp] slots, [rsp + 8] entry, [rsp + 16] pos, [rsp + 24] ordinal,
; [rsp + 32] packed, [rsp + 40] the layer's offset in a KV block, [rsp + 48] items.
q4_attn_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8
    lea     rbx, [rel g_ctx]
    cmp     byte [rsi + Q4L_QSA], 0     ; the indexer's key of this cell
    je      .proj
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 16]
    call    q4_idx_key
.proj:
    mov     rax, [rsp]                  ; [q | k | v | gate]
    mov     rdi, [rax + 8*2]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_GATE_DIM]
    mov     r8, [rbx + CTX_DIM]
    mov     r9d, 2
    call    q35_mm
    mov     r12, [rbx + CTX_BUF_Q]      ; QK-norm per head
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2
.qn:
    mov     rdi, r12
    mov     rsi, r12
    mov     rax, [rsp]
    mov     rdx, [rax + 8*6]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qn
    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.kn:
    mov     rdi, r12
    mov     rsi, r12
    mov     rax, [rsp]
    mov     rdx, [rax + 8*7]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .kn
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_N_HEADS]
    call    rope_heads
    mov     rdi, [rbx + CTX_BUF_K]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    call    rope_heads
    mov     rax, [rsp + 8]              ; a cell written again (another text, a shorter
    cmp     byte [rax + Q4L_QSA], 0     ; one): the layer's gathered rows may hold the old
    je      .kvs                        ; one's (q4_gather_att)
    mov     rdx, [rsp + 24]
    call    q4_gc_row
    mov     rcx, [rsp + 16]
    cmp     rcx, [rax + 8]
    ja      .kvs
    mov     qword [rax], 0
.kvs:
    ; K, V into the paged cache, as transformer_forward (--kv f16 and q8 too)
    mov     rax, [rsp + 24]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 40], rax
    mov     r14, [rel g_kv_rb]
    mov     r15, [rbx + CTX_KV_HEAD_BYTES]
    mov     rcx, [rsp + 16]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]
    add     rdi, rax
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K dst for kv_h = 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V dst for kv_h = 0
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8, [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
    cmp     dword [rel g_kv_f16], 0
    je      .kv_lp
    cmp     dword [rel g_kv_f16], 2
    je      .kvq_lp
.kvh_lp:                                ; --kv f16
    xor     r9d, r9d
.kvh:
    vmovups ymm0, [rsi + r9*2]
    vmovups ymm1, [r8 + r9*2]
    vcvtps2ph [rdi + r9], ymm0, 0
    vcvtps2ph [rdx + r9], ymm1, 0
    add     r9, 16
    cmp     r9, r14
    jb      .kvh
    lea     rsi, [rsi + r14*2]
    lea     r8, [r8 + r14*2]
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvh_lp
    jmp     .kv_done
.kvq_lp:                                ; --kv q8 (kvq_row)
    mov     r10, rsi
    mov     r11, rdi
    call    kvq_row
    mov     r10, r8
    mov     r11, rdx
    call    kvq_row
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    add     rsi, rax
    add     r8, rax
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvq_lp
    jmp     .kv_done
.kv_lp:
    xor     r9d, r9d
.kv:
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    cmp     r9, r14
    jb      .kv
    add     rsi, r14
    add     r8, r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_lp
.kv_done:
    ; attention: every cell, or the indexer's
    mov     ecx, [rsp + 36]             ; an even GQA ratio: items are pairs of heads
    not     ecx
    and     ecx, 1
    mov     [rel ga_pair], rcx
    mov     rax, [rbx + CTX_N_HEADS]
    shr     rax, cl
    mov     [rsp + 48], rax
    mov     rax, [rsp + 8]
    cmp     byte [rax + Q4L_QSA], 0
    je      .all
    mov     rax, [rsp + 16]
    inc     rax
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    mov     rcx, rax                    ; complete blocks
    Q4K     rax, Q4K_TOPK
    xor     edx, edx
    div     qword [rel g_q4k + Q4K_CR*8]
    cmp     rcx, rax
    jbe     .all
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 16]
    call    q4_idx_sel
    mov     rsi, rax
    mov     rdi, [rsp + 40]
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 48]
    mov     r8, [rsp + 24]
    mov     r9, [rsp + 16]
    call    q4_gather_att
    jmp     .att_done
.all:
    mov     rdi, [rsp + 40]
    mov     rsi, [rsp + 16]
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 48]
%if Q35B
    cmp     dword [rel q35b_on], 0
    je      .one
    ; a prompt chunk: the tokens park here once their K and V are stored, then
    ; one job runs the items of every token (q35b_att_run), as transformer_forward
    mov     [rel q35b_alo], rdi
    mov     [rel q35b_apk], rdx
    mov     [rel q35b_aun], rcx
    mov     rax, [rel q35b_cur]
    lea     r8, [rel q35b_apos]
    mov     [r8 + rax*8], rsi
    mov     edi, Q35B_JATT
    call    q35b_jpark
    jmp     .att_done
.one:
%endif
    call    ga_attend
.att_done:
    mov     qword [rel ga_pair], 0
    mov     rdi, [rbx + CTX_BUF_ATT_OUT] ; the output gate: att *= sigmoid(gate)
    mov     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbx + CTX_BUF_V]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
    mov     rax, [rsp]                  ; o_proj
    mov     rdi, [rax + 8*3]
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_Q_DIM]
    mov     r9d, 3
    call    q35_mm
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_ple_one(rdi res, rsi pos): the PLE layer's update for one token: its rows
; (q4_ple_emb, the slot's Q4B_PEMB row), key = W_key e (CTX_BUF_Q), value =
; W_value e (CTX_BUF_XB), then q4_ple_post.
q4_ple_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    Q4K     rax, Q4K_PLEL
    imul    rax, rax, Q4L_STRIDE
    lea     r12, [rel q4_lt]
    add     r12, rax
    Q4S     rax
    lea     rcx, [rel g_ctx]
    imul    rax, [rcx + CTX_DIM]
    Q4BUF   r13, Q4B_PEMB
    lea     r13, [r13 + rax*4]
    mov     rdi, rbp
    mov     rsi, r13
    call    q4_ple_emb
    mov     rdi, [r12 + Q4L_PKEY]
    mov     rsi, r13
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_Q]
    mov     rcx, [rel q4_hcb]
    shr     rcx, 2
    mov     r8, [rax + CTX_DIM]
    movzx   r9d, byte [r12 + Q4L_WT_PKEY]
    call    q4_mm
    mov     rdi, [r12 + Q4L_PVAL]
    mov     rsi, r13
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_BUF_XB]
    mov     rcx, [rax + CTX_DIM]
    mov     r8, rcx
    movzx   r9d, byte [r12 + Q4L_WT_PVAL]
    call    q4_mm
    lea     rax, [rel g_ctx]
    mov     rdi, rbx
    mov     rsi, [rax + CTX_BUF_Q]
    mov     rdx, [rax + CTX_BUF_XB]
    mov     rcx, rbp
    call    q4_ple_post
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q4_seq_start: a sequence's first token: the DeltaNet state and conv history (as
; transformer_forward) and the PLE conv histories cleared. Leaf.
q4_seq_start:
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_DN_ZERO_BYTES]
    shr     rcx, 3
    mov     rdi, [rax + CTX_BUF_DN_STATE]
    xor     eax, eax
    cld
    rep     stosq
    Q4BUF   rdi, Q4B_PHIST
    mov     rcx, [rel q4_sz + Q4B_PHIST*8]
    shr     rcx, 3
    rep     stosq
    ret

; ----------------------------------------------------------------------------
; void qwen4_forward(edi token, rsi pos, rdx compute_logits): transformer_forward
; for a Qwen4 model (its arguments and results; logits 2: the head mixer's vector
; in CTX_BUF_X, no LM head). rbx = g_ctx, r12 = the slot's residual streams,
; r13 = its w (Q4B_INJ row), r14 = the q4_lt entry; [rsp] pos, [rsp + 8]
; compute_logits, [rsp + 16] layer, [rsp + 24] attention ordinal, [rsp + 32]
; DeltaNet ordinal, [rsp + 40] packed gqa << 32 | scale, [rsp + 48] layer type,
; [rsp + 56 ..] the layer's 12 slot pointers.
; ----------------------------------------------------------------------------
%define QF_SLOT 56
qwen4_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 152                    ; 6 pushes + 152 + ret = 208
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     ebp, edi                    ; token
    call    q4_need
    lea     rbx, [rel g_ctx]
    cmp     qword [rsp], 0
    jne     .tok
    call    q4_seq_start
.tok:
    mov     eax, [rsp]
    and     eax, 255
    lea     rcx, [rel q4_tokh]
    mov     [rcx + rax*4], ebp
    mov     rax, [rbx + CTX_HEAD_DIM]   ; (gqa << 32) | 1 / sqrt(head_dim)
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel q4_c1]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 40], xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 44], eax
    ; the embedding row (Q8_0 rows: dim + dim >> scale_shift bytes) -> CTX_BUF_X
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax
    mov     edi, ebp
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax
    call    dequant_row_q8_0
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_ROT_DIM]
    shr     rcx, 1
    mov     r8, [rsp]
    call    compute_rope_cs
    Q4S     rax
    mov     rcx, rax
    imul    rax, [rel q4_hcb]
    Q4BUF   r12, Q4B_RES
    add     r12, rax
    shl     rcx, 5
    Q4BUF   r13, Q4B_INJ
    add     r13, rcx
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_X]
    call    q4_tile
    xor     eax, eax
    mov     [rsp + 16], rax
    mov     [rsp + 24], rax
    mov     [rsp + 32], rax
    lea     r14, [rel q4_lt]
.layer:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    mov     [rel q35_l], rax            ; the layer's slots (absolute = file base + offset)
    imul    rax, rax, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdx, [rbx + CTX_MMAP_BASE]
    mov     ecx, [rax + DESC_TYPE]
    mov     [rsp + 48], rcx
%assign i 0
%rep N_DESC_SLOTS
    mov     rcx, [rax + DESC_OFFS + 8*i]
    add     rcx, rdx
    mov     [rsp + QF_SLOT + 8*i], rcx
%assign i i+1
%endrep
    cmp     byte [r14 + Q4L_PLE], 0
    je      .mix
    mov     rdi, r12
    mov     rsi, [rsp]
    call    q4_ple_one
.mix:
    mov     rdi, r12
    mov     rsi, r14
    xor     edx, edx
    call    q4_mix_lt
    cmp     qword [rsp + 48], LAYER_TYPE_LINEAR_ATTN
    jne     .attn
    lea     rdi, [rsp + QF_SLOT]
    mov     rsi, [rsp + 32]
    call    deltanet_layer
    inc     qword [rsp + 32]
    jmp     .comb
.attn:
    lea     rdi, [rsp + QF_SLOT]
    mov     rsi, r14
    mov     rdx, [rsp]
    mov     rcx, [rsp + 24]
    mov     r8, [rsp + 40]
    call    q4_attn_one
    inc     qword [rsp + 24]
.comb:
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, r13
    lea     r10, [rel q4_comb]
    call    q4_pj
    mov     rdi, r12
    mov     rsi, r14
    mov     edx, 1
    call    q4_mix_lt
    mov     rdi, [rsp + 16]
    call    moe_ffn
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, r13
    lea     r10, [rel q4_comb]
    call    q4_pj
    inc     qword [rsp + 16]
    add     r14, Q4L_STRIDE
    jmp     .layer
.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done
    lea     rax, [rel g_q4g]            ; the head's mixer -> CTX_BUF_X
    mov     rdi, r12
    mov     rsi, [rax]
    mov     rdx, [rax + 8]
    mov     rcx, [rax + 16]
    movzx   r8d, word [rax + 24]
    mov     r9, [rbx + CTX_BUF_X]
    xor     r10d, r10d
    call    q4_mix_one
    cmp     qword [rsp + 8], 2
    je      .done
    xor     edi, edi                    ; the LM head, Q8_0 rows (as transformer_forward)
    call    matmul_set_wq4
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
.done:
    add     rsp, 152
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 16
q4_absmask:     dd 0x7FFFFFFF, 0, 0, 0
q4_signmask:    dd 0x80000000, 0, 0, 0
q4_kv_iq4nl:                            ; ggml's kvalues_iq4nl
    dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0
    dd 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
q4_c1:          dd 1.0
q4_c1e6:        dd 1e-6
q4_gsz:         db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 ; GGUF value sizes by type
q4_s_align:     db "general.alignment"
q4_n_ple:       db "per_layer_token_embd.weight"
q4_e_mem:       db "error: not enough memory for the Qwen4 buffers", 10, 0
q4_e_nople:     db "error: this Qwen4 model needs its PLE table (n-gram per-layer embeddings): --ple FILE (the base model's per_layer_token_embd GGUF, e.g. Unsloth's Qwen4-35B-A3B shard 2)", 10, 0
q4_e_pleopen:   db "error: cannot open or map the PLE table (--ple)", 10, 0
q4_e_plehdr:    db "error: the PLE table (--ple) is not a GGUF file the engine reads", 10, 0
q4_e_pletab:    db "error: the PLE table (--ple) has no per_layer_token_embd.weight of this model's shape (IQ4_NL, Q8_0, F32, F16 or BF16 rows; every head's rows inside it)", 10, 0
q4_e_shape:     db "error: unsupported Qwen4 buffer shapes (the projection buffer must hold hc * dim and lr + hc values, the attention output the indexer query)", 10, 0

section .bss
alignb 16
g_q4_on:        resq 1                  ; 1: a Qwen4 model (gguf.asm)
g_q4_ple_path:  resq 1                  ; --ple FILE (main.asm)
q4_ready:       resq 1
q4_hcb:         resq 1                  ; bytes of the residual streams (hc dim * 4)
q4_ghb:         resq 1                  ; bytes of a gathered head (Q4B_GK, GV)
q4_g_lo:        resq 1                  ; q4_gather_rows: the layer's offset in a KV block,
q4_g_cells:     resq 1                  ; the cells, and the items of a head's K or V
q4_g_units:     resq 1
q4_g_gc:        resq 1                  ; the layer's Q4B_GC row, and its rows' offset in GK, GV
q4_g_dst:       resq 1
q4_gcb:         resq 1                  ; bytes of a layer's Q4B_GC row, and of its Q4B_GT
q4_gtb:         resq 1
q4_sc_keys:     resq 1                  ; q4_score_rows: the layer's pooled keys
%if Q35B
q4_pj_fn:       resq 1                  ; q4_pj: the parked step and each token's arguments
q4_pj_arg:      resq PREFILL_BATCH_MAX * 4 ; {rdi, rsi, rdx, xmm0's float}
%endif
q4_ple:         resq 6                  ; the table: data, row bytes, rows, type, alignment
q4_tokh:        resd 256                ; the sequence's tokens by position mod 256
q4_sz:          resq Q4B_N
q4_buf:         resq Q4B_N

section .text
