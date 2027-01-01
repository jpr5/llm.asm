; ============================================================================
; att_heads.inc -- the attention of a prompt chunk by whole key heads, for the models whose heads are wider than 128
; (Qwen3.5 and Qwen4: q35b_att_run; Gemma 4: gemma_chunk).  Included by transformer.asm.
;
;   gah_ok       () -> eax 1: this shape can go here (rbx = g_ctx)
;   gah_room     () -> eax 1: the scratch is there
;   gah_run      gah_job filled, the tokens' last cells in gah_last -> eax 1: done, 0: the scratch doesn't hold it, the
;                outputs are the caller's to compute
;
; An item is a chunk c of ATT_CHUNK cells of one key head, a unit u of its query heads (8, or what is left: 6, 4, 2, 1)
; and a token t of the prompt chunk: i = ((key head * chunks + c) * units + u) * tokens + t.  A thread's items follow
; each other by token, so the K and V rows of a chunk, up to 1 MB, are read from its own cache for every token after
; the first.  Each K row is widened once for the unit's scores, each V row for its outputs.
;
; The cells of a token are gah_last - window + 1 .. gah_last (a sliding window), 0 .. gah_last, or a list of its own (the
; ones Qwen4's indexer keeps).  A list costs one row pointer a cell, no copy of the rows.
;
; Per score, softmax and output element these are the operations of gqa_attn_ctx in its order, so the bytes are the
; same: dot_f32_avx2's four accumulators of 8 lanes and their sums, softmax_ml_avx2, saxpy_f32_avx2's fused
; multiply-adds over the cells from 0, ga_merge.  AVX-512 (g_q8vnni: not with --kernel avx2): a pair of zmm holds a
; head's accumulators as [0 | 2] and [1 | 3] (as gbz_sc2), eight heads' sums are done together.  AVX2: two heads at a
; time.
; ============================================================================

%define GAH_G           8                       ; query heads of a unit, at the most
%define GAH_HD          512                     ; head_dim, at the most (a multiple of 32)
%define GAH_AHEAD       6                       ; rows fetched ahead
%ifdef QWEN35
%define GAH_F16         0                       ; 1: kernels for 16-bit rows too (this build's cache is 32 bits wide)
%else
%define GAH_F16         1
%endif
%define GAH_SCS         (ATT_CHUNK * 4)         ; bytes from a head's scores to the next one's
%define GAH_SCR         0x4000000               ; bytes of chunk results: as many tokens at a time as fit

; the job (gah_job): GAHJ_* in constants.inc

; an item's frame
%define GAH_I           0                       ; item, end
%define GAH_E           8
%define GAH_V           16                      ; key head, chunk, token
%define GAH_C           24
%define GAH_T           32
%define GAH_N           40                      ; cells
%define GAH_H0          48                      ; the first query head, and how many
%define GAH_NH          56
%define GAH_LO          64                      ; the token's first cell
%define GAH_H           72
%define GAH_SCALE       80
%define GAH_OUT         96                      ; [GAH_G] outputs
%define GAH_ROW         (GAH_OUT + 8 * GAH_G)   ; [ATT_CHUNK + GAH_AHEAD] K rows
%define GAH_SC          ((GAH_ROW + 8 * (ATT_CHUNK + GAH_AHEAD) + 63) & -64)
%define GAH_Q           (GAH_SC + GAH_G * GAH_SCS)      ; the queries, [32 dims][head][0..7 16..23 | 8..15 24..31]
%define GAH_FRAME       (GAH_Q + GAH_G * GAH_HD * 4)

section .text

; gah_ok() -> eax: 1 where this shape fits (rbx = g_ctx): wide heads of a multiple of 32; on AVX2 an even number of
; queries for a key; no 8-bit rows, whose scores are another arithmetic.  Leaf; clobbers rcx, rdx.
gah_ok:
    cmp     dword [rel g_kv_f16], 2
    je      .no
    mov     rax, [rbx + CTX_HEAD_DIM]
    cmp     rax, GAH_HD
    ja      .no
    test    eax, 31
    jnz     .no
    cmp     dword [rel g_q8vnni], 0
    jne     .yes
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    test    eax, 1
    jnz     .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; gah_room() -> eax: 1 with the scratch there
gah_room:
    cmp     qword [rel gah_scr], 0
    jne     .yes
    sub     rsp, 8
    mov     edi, GAH_SCR
    call    sys_mmap_anon
    add     rsp, 8
    test    rax, rax
    jle     .no
    mov     [rel gah_scr], rax
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; gah_run() -> eax: 1 done.  The tokens go in rounds of as many as the scratch has room for the chunk results of.  Each
; gets a context (g_ctx with its q, output and chunk results, as ga_merge reads them): only the chunks it attends
; have a place there.  rbx = g_ctx, r12 = the token, r13 = its context, r14 = the scratch left, rbp = bytes of a
; chunk's result of one head, r15 = the first cell.
gah_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    call    gah_room
    test    eax, eax
    jz      .ret
    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    lea     rbp, [rbp*4 + 64]
    mov     eax, [rel gah_job + GAHJ_SC + 4]    ; units: eights, then 6, 4 or 2, then 1
    mov     ecx, eax
    shr     eax, 3
    test    ecx, 6
    setnz   dl
    movzx   edx, dl
    add     eax, edx
    and     ecx, 1
    add     eax, ecx
    mov     [rel gah_job + GAHJ_UN], rax
    xor     r12d, r12d
.round:
    mov     [rel gah_job + GAHJ_T0], r12
    mov     qword [rel gah_job + GAHJ_C0], -1
    mov     qword [rel gah_job + GAHJ_CN], 0
    lea     r13, [rel gah_ctx]
    mov     r14d, GAH_SCR
.tok:
    lea     rax, [rel gah_last]
    mov     r8, [rax + r12*8]                   ; its last cell
    xor     r15d, r15d
    mov     rax, [rel gah_job + GAHJ_WIN]
    test    rax, rax
    jz      .lo
    lea     rcx, [r8 + 1]
    sub     rcx, rax
    cmova   r15, rcx
.lo:
    mov     r9, r15
    shr     r9, ATT_CHUNK_SHIFT                 ; its first chunk, last chunk, chunks
    shr     r8, ATT_CHUNK_SHIFT
    mov     r10, r8
    sub     r10, r9
    inc     r10
    ; its room: a line a head of chunks left, then the results
    mov     r11, r10
    imul    r11, rbp
    add     r11, 64
    imul    r11, [rbx + CTX_N_HEADS]
    sub     r14, r11
    jae     .fits
    cmp     r12, [rel gah_job + GAHJ_T0]
    ja      .go
    xor     eax, eax                            ; not even one token's (a million cells and more)
    jmp     .ret
.fits:
    cmp     r9, [rel gah_job + GAHJ_C0]
    jae     .c0
    mov     [rel gah_job + GAHJ_C0], r9
.c0:
    cmp     r8, [rel gah_job + GAHJ_CN]         ; (the last one for now)
    jbe     .c1
    mov     [rel gah_job + GAHJ_CN], r8
.c1:
    mov     rdi, r13
    mov     rsi, rbx
    mov     ecx, CTX_SIZE / 8
    cld
    rep     movsq
    mov     [r13 + CTX_GA_NCHUNK], r10
    mov     rax, r12
    imul    rax, [rel gah_job + GAHJ_QS]
    add     rax, [rel gah_job + GAHJ_Q]
    mov     [r13 + CTX_BUF_Q], rax
    mov     rax, r12
    imul    rax, [rel gah_job + GAHJ_OS]
    add     rax, [rel gah_job + GAHJ_OUT]
    mov     [r13 + CTX_BUF_ATT_OUT], rax
    mov     rdx, [rel gah_scr]
    add     rdx, r14
    mov     [r13 + CTX_GA_LEFT], rdx
    mov     rcx, [rbx + CTX_N_HEADS]
    cmp     r10, 1
    je      .noleft
.left:
    mov     [rdx], r10d
    add     rdx, 64
    dec     rcx
    jnz     .left
.noleft:
    mov     rcx, [rbx + CTX_N_HEADS]            ; the results: ga_merge looks for them behind
    shl     rcx, 6                              ; N_HEADS * MAX_SEQ scores, MAX_SEQ / ATT_CHUNK
    mov     rdx, [rel gah_scr]                  ; + 1 of them a head
    add     rdx, r14
    add     rdx, rcx
    mov     rax, r10
    dec     rax
    shl     rax, ATT_CHUNK_SHIFT
    mov     [r13 + CTX_MAX_SEQ], rax
    imul    rax, [rbx + CTX_N_HEADS]
    shl     rax, 2
    sub     rdx, rax
    mov     [r13 + CTX_BUF_ATT_SCR], rdx
    lea     rax, [rel gah_lo]
    mov     [rax + r12*8], r15
    add     r13, CTX_GA_SIZE
    inc     r12
    cmp     r12, [rel gah_job + GAHJ_N]
    jb      .tok
.go:
    mov     rax, r12
    sub     rax, [rel gah_job + GAHJ_T0]
    mov     [rel gah_job + GAHJ_NT], rax
    mov     rsi, [rel gah_job + GAHJ_CN]
    sub     rsi, [rel gah_job + GAHJ_C0]
    inc     rsi
    mov     [rel gah_job + GAHJ_CN], rsi
    imul    rsi, rax
    imul    rsi, [rel gah_job + GAHJ_UN]
    imul    rsi, [rbx + CTX_N_KV_HEADS]
    lea     rdi, [rel gah_rows]
    call    tp_run
    cmp     r12, [rel gah_job + GAHJ_N]
    jb      .round
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gah_rows(i0, i1) (tp_run).  rbx = the token's context, rbp = bytes of a head's floats.
gah_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rsp
    sub     rsp, GAH_FRAME + 8
    and     rsp, -64
    mov     [rsp + GAH_FRAME], r15
    mov     [rsp + GAH_I], rdi
    mov     [rsp + GAH_E], rsi
    jmp     .first
.next:
    inc     qword [rsp + GAH_I]
.first:
    mov     rax, [rsp + GAH_I]
    cmp     rax, [rsp + GAH_E]
    jae     .done
    xor     edx, edx
    div     qword [rel gah_job + GAHJ_NT]
    imul    rbx, rdx, CTX_GA_SIZE
    lea     rcx, [rel gah_ctx]
    add     rbx, rcx
    add     rdx, [rel gah_job + GAHJ_T0]
    mov     [rsp + GAH_T], rdx
    xor     edx, edx
    div     qword [rel gah_job + GAHJ_UN]
    mov     r12, rdx                            ; unit
    xor     edx, edx
    div     qword [rel gah_job + GAHJ_CN]
    mov     [rsp + GAH_V], rax
    add     rdx, [rel gah_job + GAHJ_C0]
    mov     [rsp + GAH_C], rdx
    ; the token's cells in it: r14 the first, r13 how many
    mov     rcx, [rsp + GAH_T]
    lea     rax, [rel gah_lo]
    mov     r8, [rax + rcx*8]
    mov     [rsp + GAH_LO], r8
    mov     r14, rdx
    shl     r14, ATT_CHUNK_SHIFT
    lea     r13, [r14 + ATT_CHUNK]
    cmp     r14, r8
    cmovb   r14, r8
    lea     rax, [rel gah_last]
    mov     rax, [rax + rcx*8]
    inc     rax
    cmp     r13, rax
    cmova   r13, rax
    sub     r13, r14
    jbe     .next                               ; (it doesn't reach the chunk, or its window has left it)
    mov     [rsp + GAH_N], r13
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2
    mov     eax, [rel gah_job + GAHJ_SC]
    mov     [rsp + GAH_SCALE], eax
    mov     ecx, [rel gah_job + GAHJ_SC + 4]    ; the unit's query heads: from r12 * 8, or the
    mov     rdx, rcx                            ; odd one at the end
    shl     r12, 3
    sub     rcx, r12                            ; heads from there on
    ja      .some
    lea     r12, [rdx - 1]
    mov     ecx, 1
.some:
    mov     eax, GAH_G
    cmp     rcx, rax
    cmova   rcx, rax
    cmp     rcx, 1
    je      .heads
    and     ecx, -2
.heads:
    mov     [rsp + GAH_NH], rcx
    imul    rdx, [rsp + GAH_V]
    add     rdx, r12
    mov     [rsp + GAH_H0], rdx
    ; the cells' K rows
    mov     r8, [rbx + CTX_KV_HEAD_BYTES]
    imul    r8, [rsp + GAH_V]
    add     r8, [rel gah_job + GAHJ_STRIP]      ; the strip in a KV block
    mov     r9, [rbx + CTX_KV_TABLE]
    mov     r10, [rel g_kv_rb]
    lea     rdi, [rsp + GAH_ROW]
    mov     rsi, [rel gah_job + GAHJ_CELLS]
    test    rsi, rsi
    jz      .rows
    mov     rcx, [rsp + GAH_T]
    mov     rsi, [rsi + rcx*8]
    lea     rsi, [rsi + r14*4]
.rows:
    xor     ecx, ecx
.row:
    lea     rax, [r14 + rcx]
    test    rsi, rsi
    jz      .cell
    mov     eax, [rsi + rcx*4]
.cell:
    mov     edx, eax
    and     edx, KV_BLOCK_MASK
    imul    rdx, r10
    shr     rax, KV_BLOCK_SHIFT
    add     rdx, [r9 + rax*8]
    add     rdx, r8
    mov     [rdi + rcx*8], rdx
    inc     rcx
    cmp     rcx, r13
    jb      .row
    mov     ecx, GAH_AHEAD - 1                  ; (what is fetched ahead ends at the last)
.ahead:
    lea     rax, [rdi + r13*8]
    mov     [rax + rcx*8], rdx
    dec     ecx
    jns     .ahead
    ; the outputs: CTX_BUF_ATT_OUT's, or the chunk's results
    mov     rcx, [rsp + GAH_NH]
    lea     rdi, [rsp + GAH_OUT]
    mov     rsi, [rsp + GAH_H0]
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    jne     .part
    imul    rsi, rbp
    add     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, rbp
    jmp     .out
.part:
    lea     rax, [rbp + 64]
    mov     rdx, [rbx + CTX_GA_NCHUNK]
    imul    rdx, rax                            ; from a head's results to the next one's
    imul    rsi, rdx
    mov     r8, [rsp + GAH_LO]
    shr     r8, ATT_CHUNK_SHIFT
    sub     r8, [rsp + GAH_C]
    neg     r8                                  ; the chunk among the token's
    imul    r8, rax
    add     rsi, r8
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_N_HEADS]
    lea     rsi, [rsi + rax*4]
    add     rsi, [rbx + CTX_BUF_ATT_SCR]
.out:
    mov     [rdi], rsi
    add     rsi, rdx
    add     rdi, 8
    dec     rcx
    jnz     .out
    ; the kernels: by width, then by heads and the cache's floats
    mov     r12, [rsp + GAH_H0]
    imul    r12, rbp
    add     r12, [rbx + CTX_BUF_Q]              ; the first query
    xor     r14d, r14d
%if GAH_F16
    cmp     dword [rel g_kv_f16], 0
    setne   r14b
%endif
    cmp     dword [rel g_q8vnni], 0
    je      .y
    mov     rcx, [rsp + GAH_NH]
    mov     rax, rcx
    and     eax, -2
    add     r14, rax                            ; heads / 2 (one head: 0), 16-bit
    lea     rdi, [rsp + GAH_Q]
    mov     rsi, r12
    mov     r8, rbp
    call    gah_qstage
    lea     rdi, [rsp + GAH_Q]
    lea     rsi, [rsp + GAH_ROW]
    lea     rdx, [rsp + GAH_SC]
    mov     rcx, r13
    mov     r8, rbp
    vbroadcastss zmm31, [rsp + GAH_SCALE]
    lea     rax, [rel gah_scz]
    call    [rax + r14*8]
    jmp     .soft
.y:
    mov     qword [rsp + GAH_H], 0
.ys:
    lea     rsi, [rsp + GAH_ROW]
    mov     rdx, [rsp + GAH_H]
    mov     rdi, rdx
    imul    rdi, rbp
    add     rdi, r12
    shl     rdx, ATT_CHUNK_SHIFT + 2
    lea     rdx, [rsp + GAH_SC + rdx]
    mov     rcx, r13
    mov     r8, rbp
    lea     r9, [rsp + GAH_SCALE]
    lea     rax, [rel gah_scy]
    call    [rax + r14*8]
    add     qword [rsp + GAH_H], 2
    mov     rax, [rsp + GAH_H]
    cmp     rax, [rsp + GAH_NH]
    jb      .ys
.soft:
    xor     r12d, r12d
.sm:
    mov     rdi, r12
    shl     rdi, ATT_CHUNK_SHIFT + 2
    lea     rdi, [rsp + GAH_SC + rdi]
    mov     rsi, r13
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .sm1
    mov     rdx, [rsp + GAH_OUT + r12*8]        ; max, sum after the output
    add     rdx, rbp
.sm1:
    call    softmax_ml_avx2
    inc     r12
    cmp     r12, [rsp + GAH_NH]
    jb      .sm
    ; the outputs
    cmp     dword [rel g_q8vnni], 0
    je      .yv
    lea     rdi, [rsp + GAH_OUT]
    lea     rsi, [rsp + GAH_ROW]
    lea     rdx, [rsp + GAH_SC]
    mov     rcx, r13
    mov     r8, rbp
    mov     r9, [rbx + CTX_KV_V_OFF]
    lea     rax, [rel gah_vz]
    call    [rax + r14*8]
    jmp     .fin
.yv:
    mov     qword [rsp + GAH_H], 0
.yv1:
    mov     rdx, [rsp + GAH_H]
    lea     rdi, [rsp + GAH_OUT + rdx*8]
    shl     rdx, ATT_CHUNK_SHIFT + 2
    lea     rdx, [rsp + GAH_SC + rdx]
    lea     rsi, [rsp + GAH_ROW]
    mov     rcx, r13
    mov     r8, rbp
    mov     r9, [rbx + CTX_KV_V_OFF]
    lea     rax, [rel gah_vy]
    call    [rax + r14*8]
    add     qword [rsp + GAH_H], 2
    mov     rax, [rsp + GAH_H]
    cmp     rax, [rsp + GAH_NH]
    jb      .yv1
.fin:
    xor     r12d, r12d
.dn:
    mov     r13, [rsp + GAH_H0]
    add     r13, r12
    GA_DONE r13
    inc     r12
    cmp     r12, [rsp + GAH_NH]
    jb      .dn
    jmp     .next
.done:
    mov     rsp, [rsp + GAH_FRAME]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gah_qstage(rdi stage, rsi q, rcx heads, r8 bytes of a head): GAH_Q's order.  Leaf; clobbers rax, rdx, r9-r11.
gah_qstage:
    mov     r11, rcx
    shl     r11, 7                              ; bytes of 32 dims of every head
.h:
    mov     r9, rdi
    xor     eax, eax
.d:
    vmovups zmm16, [rsi + rax]
    vmovups zmm17, [rsi + rax + 64]
    vshuff64x2 zmm18, zmm16, zmm17, 0x44
    vshuff64x2 zmm19, zmm16, zmm17, 0xEE
    vmovaps [r9], zmm18
    vmovaps [r9 + 64], zmm19
    add     r9, r11
    add     rax, 128
    cmp     rax, r8
    jb      .d
    add     rsi, r8
    add     rdi, 128
    dec     rcx
    jnz     .h
    ret

; gah_scz_G_F(rdi stage, rsi rows, rdx scores, rcx cells, r8 bytes of a head's floats, zmm31 scale): G heads' scores of
; each cell; F 1: 16-bit rows.  Leaf; clobbers rax, r9-r11.
%macro GAH_SCZ 2
gah_scz_%1_%2:
    push    rbx
%assign gz_h 2 * %1
%rep 2 * (GAH_G - %1)
    vpxord  zmm%[gz_h], zmm%[gz_h], zmm%[gz_h]
%assign gz_h gz_h + 1
%endrep
    xor     eax, eax
.row:
    mov     r9, [rsi + rax*8]
    mov     rbx, [rsi + rax*8 + 8 * GAH_AHEAD]
    mov     r10, rdi
    mov     r11, r8
%assign gz_h 0
%rep 2 * %1
    vpxord  zmm%[gz_h], zmm%[gz_h], zmm%[gz_h]
%assign gz_h gz_h + 1
%endrep
.d:
%if %2
    vcvtph2ps zmm24, [r9]
    vcvtph2ps zmm25, [r9 + 32]
    prefetcht0 [rbx]
    add     r9, 64
    add     rbx, 64
%else
    vmovups zmm24, [r9]
    vmovups zmm25, [r9 + 64]
    prefetcht0 [rbx]
    prefetcht0 [rbx + 64]
    add     r9, 128
    add     rbx, 128
%endif
    vshuff64x2 zmm26, zmm24, zmm25, 0x44
    vshuff64x2 zmm27, zmm24, zmm25, 0xEE
%assign gz_h 0
%rep %1
%assign gz_a 2 * gz_h
%assign gz_b gz_a + 1
    vfmadd231ps zmm%[gz_a], zmm26, [r10 + gz_h * 128]
    vfmadd231ps zmm%[gz_b], zmm27, [r10 + gz_h * 128 + 64]
%assign gz_h gz_h + 1
%endrep
    add     r10, 128 * %1
    sub     r11, 128
    jnz     .d
    GAH_SUM8
    vmulps  ymm17, ymm17, ymm31
    vextractf32x4 xmm18, ymm17, 1
    vmovss  [rdx + rax*4], xmm17
%if %1 > 1
    vextractps [rdx + rax*4 + GAH_SCS], xmm17, 1
%endif
%if %1 > 2
    vextractps [rdx + rax*4 + GAH_SCS * 2], xmm17, 2
    vextractps [rdx + rax*4 + GAH_SCS * 3], xmm17, 3
%endif
%if %1 > 4
    vmovss  [rdx + rax*4 + GAH_SCS * 4], xmm18
    vextractps [rdx + rax*4 + GAH_SCS * 5], xmm18, 1
%endif
%if %1 > 6
    vextractps [rdx + rax*4 + GAH_SCS * 6], xmm18, 2
    vextractps [rdx + rax*4 + GAH_SCS * 7], xmm18, 3
%endif
    inc     rax
    cmp     rax, rcx
    jb      .row
    pop     rbx
    vzeroupper
    ret
%endmacro

; gah_vz_G_F(rdi outputs, rsi rows, rdx weights, rcx cells, r8 bytes of a head's floats, r9 from a K row to its V row):
; out_h = sum over the cells of w_h V, from 0.  Leaf; clobbers rax, r10, r11.
%macro GAH_VZ 2
gah_vz_%1_%2:
    push    rbx
    push    r12
    xor     ebx, ebx                            ; the column's offset in an output
.col:
%assign gz_h 0
%rep 2 * %1
    vpxord  zmm%[gz_h], zmm%[gz_h], zmm%[gz_h]
%assign gz_h gz_h + 1
%endrep
    xor     eax, eax
.row:
    mov     r10, [rsi + rax*8]
    mov     r12, [rsi + rax*8 + 8 * GAH_AHEAD]
    prefetcht0 [r12 + r9]
%if %2
    vcvtph2ps zmm24, [r10 + r9]
    vcvtph2ps zmm25, [r10 + r9 + 32]
%else
    prefetcht0 [r12 + r9 + 64]
    vmovups zmm24, [r10 + r9]
    vmovups zmm25, [r10 + r9 + 64]
%endif
%assign gz_h 0
%rep %1
%assign gz_a 2 * gz_h
%assign gz_b gz_a + 1
    vfmadd231ps zmm%[gz_a], zmm24, [rdx + rax*4 + gz_h * GAH_SCS]{1to16}
    vfmadd231ps zmm%[gz_b], zmm25, [rdx + rax*4 + gz_h * GAH_SCS]{1to16}
%assign gz_h gz_h + 1
%endrep
    inc     rax
    cmp     rax, rcx
    jb      .row
%assign gz_h 0
%rep %1
%assign gz_a 2 * gz_h
%assign gz_b gz_a + 1
    mov     r10, [rdi + gz_h * 8]
    vmovups [r10 + rbx], zmm%[gz_a]
    vmovups [r10 + rbx + 64], zmm%[gz_b]
%assign gz_h gz_h + 1
%endrep
    add     r9, 128 >> %2
    add     rbx, 128
    cmp     rbx, r8
    jb      .col
    pop     r12
    pop     rbx
    vzeroupper
    ret
%endmacro

; GAH_SUM8: ymm17 = the eight heads' dot products from zmm0 .. zmm15 ([0 | 2], [1 | 3] a head): ((acc0 + acc1) + (acc2 +
; acc3)), its halves, two horizontal adds (gbz_sc2's).  Clobbers zmm0 .. zmm23.
%macro GAH_SUM8 0
%assign gz_a 0
%rep 8
%assign gz_b gz_a + 1
    vaddps  zmm%[gz_a], zmm%[gz_a], zmm%[gz_b]
%assign gz_a gz_a + 2
%endrep
    vshuff64x2 zmm16, zmm0, zmm2, 0x44
    vshuff64x2 zmm17, zmm0, zmm2, 0xEE
    vaddps  zmm18, zmm16, zmm17
    vshuff64x2 zmm16, zmm4, zmm6, 0x44
    vshuff64x2 zmm17, zmm4, zmm6, 0xEE
    vaddps  zmm19, zmm16, zmm17
    vshuff64x2 zmm16, zmm8, zmm10, 0x44
    vshuff64x2 zmm17, zmm8, zmm10, 0xEE
    vaddps  zmm20, zmm16, zmm17
    vshuff64x2 zmm16, zmm12, zmm14, 0x44
    vshuff64x2 zmm17, zmm12, zmm14, 0xEE
    vaddps  zmm21, zmm16, zmm17
    vshuff64x2 zmm16, zmm18, zmm19, 0x88
    vshuff64x2 zmm17, zmm18, zmm19, 0xDD
    vaddps  zmm22, zmm16, zmm17
    vshuff64x2 zmm16, zmm20, zmm21, 0x88
    vshuff64x2 zmm17, zmm20, zmm21, 0xDD
    vaddps  zmm23, zmm16, zmm17
    vshufps zmm16, zmm22, zmm23, 0x88
    vshufps zmm17, zmm22, zmm23, 0xDD
    vaddps  zmm16, zmm16, zmm17
    vshufps zmm17, zmm16, zmm16, 0x88
    vshufps zmm18, zmm16, zmm16, 0xDD
    vaddps  zmm17, zmm17, zmm18
    vmovdqu32 zmm18, [rel gah_perm]
    vpermps zmm17, zmm18, zmm17
%endmacro

; gah_scy_F(rdi q of two heads, r8 bytes apart, rsi rows, rdx scores, rcx cells, r9 the scale's address), AVX2.  Leaf;
; clobbers rax, r10, r11.
%macro GAH_SCY 1
gah_scy_%1:
    push    rbx
    push    r12
    lea     r12, [rdi + r8]
    xor     eax, eax
.row:
    mov     r10, [rsi + rax*8]
    mov     rbx, [rsi + rax*8 + 8 * GAH_AHEAD]
%assign gz_h 0
%rep 8
    vxorps  ymm%[gz_h], ymm%[gz_h], ymm%[gz_h]
%assign gz_h gz_h + 1
%endrep
    xor     r11d, r11d
.d:
    prefetcht0 [rbx]
%assign gz_h 0
%rep 4
%assign gz_a gz_h + 12
%assign gz_b gz_h + 4
%if %1
    vcvtph2ps ymm%[gz_a], [r10 + gz_h * 16]
%else
    vmovups ymm%[gz_a], [r10 + gz_h * 32]
%endif
    vfmadd231ps ymm%[gz_h], ymm%[gz_a], [rdi + r11 + gz_h * 32]
    vfmadd231ps ymm%[gz_b], ymm%[gz_a], [r12 + r11 + gz_h * 32]
%assign gz_h gz_h + 1
%endrep
    add     r10, 128 >> %1
    add     rbx, 128 >> %1
    add     r11, 128
    cmp     r11, r8
    jb      .d
    GAH_SUM1 0
    vmulss  xmm0, xmm0, [r9]
    vmovss  [rdx + rax*4], xmm0
    GAH_SUM1 4
    vmulss  xmm4, xmm4, [r9]
    vmovss  [rdx + rax*4 + GAH_SCS], xmm4
    inc     rax
    cmp     rax, rcx
    jb      .row
    pop     r12
    pop     rbx
    vzeroupper
    ret
%endmacro
; GAH_SUM1 r: the dot product from ymm r .. r + 3, into xmm r
%macro GAH_SUM1 1
%assign gz_a %1 + 1
%assign gz_b %1 + 2
%assign gz_h %1 + 3
    vaddps  ymm%1, ymm%1, ymm%[gz_a]
    vaddps  ymm%[gz_b], ymm%[gz_b], ymm%[gz_h]
    vaddps  ymm%1, ymm%1, ymm%[gz_b]
    vextractf128 xmm%[gz_a], ymm%1, 1
    vaddps  xmm%1, xmm%1, xmm%[gz_a]
    vhaddps xmm%1, xmm%1, xmm%1
    vhaddps xmm%1, xmm%1, xmm%1
%endmacro

; gah_vy_F(rdi outputs of two heads, rsi rows, rdx weights, rcx cells, r8 bytes of a head's floats, r9 from a K row to
; its V row), AVX2.  Leaf; clobbers rax, r10, r11.
%macro GAH_VY 1
gah_vy_%1:
    push    rbx
    push    r12
    mov     r12, [rdi + 8]
    mov     rdi, [rdi]
    xor     r11d, r11d
.col:
%assign gz_h 0
%rep 8
    vxorps  ymm%[gz_h], ymm%[gz_h], ymm%[gz_h]
%assign gz_h gz_h + 1
%endrep
    xor     eax, eax
.row:
    mov     r10, [rsi + rax*8]
    mov     rbx, [rsi + rax*8 + 8 * GAH_AHEAD]
    prefetcht0 [rbx + r9]
    vbroadcastss ymm8, [rdx + rax*4]
    vbroadcastss ymm9, [rdx + rax*4 + GAH_SCS]
    add     r10, r9
%assign gz_h 0
%rep 4
%assign gz_a gz_h + 12
%assign gz_b gz_h + 4
%if %1
    vcvtph2ps ymm%[gz_a], [r10 + gz_h * 16]
%else
    vmovups ymm%[gz_a], [r10 + gz_h * 32]
%endif
    vfmadd231ps ymm%[gz_h], ymm8, ymm%[gz_a]
    vfmadd231ps ymm%[gz_b], ymm9, ymm%[gz_a]
%assign gz_h gz_h + 1
%endrep
    inc     rax
    cmp     rax, rcx
    jb      .row
%assign gz_h 0
%rep 4
%assign gz_b gz_h + 4
    vmovups [rdi + r11 + gz_h * 32], ymm%[gz_h]
    vmovups [r12 + r11 + gz_h * 32], ymm%[gz_b]
%assign gz_h gz_h + 1
%endrep
    add     r9, 128 >> %1
    add     r11, 128
    cmp     r11, r8
    jb      .col
    pop     r12
    pop     rbx
    vzeroupper
    ret
%endmacro

%macro GAH_ALL 1
    GAH_SCZ %1, 0
    GAH_VZ  %1, 0
%if GAH_F16
    GAH_SCZ %1, 1
    GAH_VZ  %1, 1
%endif
%endmacro
    GAH_ALL 1
    GAH_ALL 2
    GAH_ALL 4
    GAH_ALL 6
    GAH_ALL 8
    GAH_SCY 0
    GAH_VY  0
%if GAH_F16
    GAH_SCY 1
    GAH_VY  1
%endif

section .rodata
align 64
gah_perm:   dd 0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0
%macro GAH_TAB 1                                ; the kernels by heads / 2 (0: one head) and the rows' width
%if GAH_F16
    dq %1_1_0, %1_1_1, %1_2_0, %1_2_1, %1_4_0, %1_4_1, %1_6_0, %1_6_1, %1_8_0, %1_8_1
%else
    dq %1_1_0, 0, %1_2_0, 0, %1_4_0, 0, %1_6_0, 0, %1_8_0, 0
%endif
%endmacro
gah_scz:    GAH_TAB gah_scz
gah_vz:     GAH_TAB gah_vz
%if GAH_F16
gah_scy:    dq gah_scy_0, gah_scy_1
gah_vy:     dq gah_vy_0, gah_vy_1
%else
gah_scy:    dq gah_scy_0
gah_vy:     dq gah_vy_0
%endif

section .bss
alignb 8
gah_job:    resb GAHJ_SIZE
gah_last:   resq PREFILL_BATCH_MAX              ; the tokens' last cells
gah_lo:     resq PREFILL_BATCH_MAX              ; and their first
gah_scr:    resq 1                              ; GAH_SCR bytes, once needed
gah_ctx:    resb PREFILL_BATCH_MAX * CTX_GA_SIZE ; the contexts of a round's tokens
section .text
