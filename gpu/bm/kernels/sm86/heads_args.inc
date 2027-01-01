; ============================================================================
; kernels/sm86/heads_args.inc - argument writers and predicates of
; heads_rows.inc (heads of 64; Q8_0 rows of 128 k values, k odd)
; ============================================================================
%define HD_W    64

; p_h_width(rdi = OPA) -> ZF set, eax 0: heads of 64, every rotary dim, one to
; eight query heads a KV head (ecx: how many); ZF clear, eax 0: not
p_h_width:
    cmp dword [rdi+ATA_HDIM],HD_W
    jne .no
    mov ecx,[rdi+ATA_ROT]
    test ecx,ecx
    jz .rot
    cmp ecx,HD_W
    jne .no
.rot:
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .no
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,eax
    test edx,edx
    pop rdx
    jnz .no
    lea eax,[rcx-1]
    cmp eax,8
    jae .no
    xor eax,eax
    ret
.no:
    xor eax,eax
    cmp esp,0                           ; (ZF clear)
    ret

%ifdef SASS_SM120
; P_DENSE p[, name]: name_d (p_d), the predicate p for a dense family on a Blackwell card that has run it (heads120_rows.inc)
%macro P_DENSE 1-2
%if %0 == 2
%2:
%else
%1_d:
%endif
    call x_dense_h64
    test eax,eax
    jnz %1
    ret
%endmacro
P_DENSE p_hl_pair_64
P_DENSE p_hl_pair_64b
P_DENSE p_h_pair
P_DENSE p_h_pair_b
P_DENSE p_h_rope
P_DENSE p_h_rope_b
P_DENSE p_h_rope_p
P_DENSE p_h_att_k128
P_DENSE p_h_att_2
P_DENSE p_h_att_4
P_DENSE p_h_att, p_h_att_d64            ; (p_h_att_d is a predicate of its own)
P_DENSE p_h_att_b
P_DENSE p_h_att_t
P_DENSE p_h_att_c
P_DENSE p_h_k128
P_DENSE p_k256
P_DENSE p_h_mm
%endif

; the RoPE rows: halves (fast: llama's rows are permuted to them at upload),
; halves after the q, k, v biases, adjacent pairs; no q / k norm
p_h_rope:
    xor r8d,r8d
    jmp p_h_rope_f
p_h_rope_b:
    mov r8d,ATF_BIAS
    jmp p_h_rope_f
p_h_rope_p:
    mov r8d,ATF_PAIRS
p_h_rope_f:
    call p_h_width
    jne .r
    mov ecx,[rdi+ATA_FLAGS]
    and ecx,ATF_NOT_PLAIN | ATF_QKNORM
    cmp ecx,r8d
    sete al
.r: ret

; one token's RoPE and attention: the attention reads the q|k|v this RoPE wrote
p_h_pair:
    xor r8d,r8d
    jmp p_h_pair_f
p_h_pair_b:
    mov r8d,ATF_BIAS
p_h_pair_f:
    call p_h_rope_f
    test eax,eax
    jz .r
    xor eax,eax
    test rdx,rdx
    jz .r
    mov ecx,[rdi+OPA_OUT]
    cmp ecx,[rdx+OPA_IN]
    sete al
.r: ret

; attention: _2, _4: at most so many query heads a KV head
p_h_att_2:
    mov r8d,2
    jmp p_h_att_n
p_h_att_4:
    mov r8d,4
    jmp p_h_att_n
p_h_att:
    mov r8d,8
p_h_att_n:
    call p_h_width
    jne .r
    cmp ecx,r8d
    ja .r
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    setz al
.r: ret

p_h_att_k128:                           ; an output row of 128 k values, k odd
    call p_h_att
    test eax,eax
    jnz p_h_k128
    ret

; exact, a prompt chunk's rows: four query heads a KV head and at most 96
; chunks of 512 positions (64 records in shared memory, 32 in an output row)
p_h_att_b:
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,4
    sete al
    cmp dword [rdi+ATA_KVSTRIDE],96 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_o:                              ; any number of heads, at most 72 chunks (k_x_attn_o_h64)
    call p_h_att
    cmp dword [rdi+ATA_KVSTRIDE],72 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_d:                             ; one token, any number of heads (k_x_attn_d_h64)
    call p_h_att
    jmp x_d_fits

p_h_att_bw:                             ; the same with a window or sinks: groups of 8 too
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,8
    je .c
    cmp ecx,4
    sete al
.c: cmp dword [rdi+ATA_KVSTRIDE],96 * 512 * HD_W * 4
    jbe .r
    xor eax,eax
.r: ret

p_h_att_t:                              ; four or more: K through a shared tile
    call p_h_att
    test eax,eax
    jz .r
    cmp ecx,4
    setae al
.r: ret

; exact, one token: four query heads a KV head, a cache of whole tiles of 32
; positions, at most 128 chunks, whose outputs fit FMT_Q8E's rows (p_x_att_c)
p_h_att_cw:                             ; the same with a window or sinks: groups of 8 too
    call p_h_att
    test eax,eax
    jz p_h_att_c.r
    cmp ecx,8
    je p_h_att_c.g
    jmp p_h_att_c.f
p_h_att_c:
    call p_h_att
    test eax,eax
    jz .r
.f: cmp ecx,4
    jne .no
.g: mov eax,[rdi+ATA_KVSTRIDE]
    test eax,32 * HD_W * 4 - 1
    jnz .no
    add eax,512 * HD_W * 4 - 1
    shr eax,17                          ; / (512 x 256)
    cmp eax,128
    ja .no
    imul eax,[rdi+ATA_NH]
    imul eax,eax,(4 * HD_W * 4 + 32) / 4
    cmp eax,[rel x_q8e_n]
    ja .no
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret

; Q8_0 rows of 128 k values, k odd; p_h_mm: and 64 k output rows
p_h_mm:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz p_h_k128.r
p_h_k128:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    and ecx,255
    cmp ecx,128
    sete al
.r: ret

; p_short's rows (shape_args.inc) that tiles take: of 128 or of 192 values, and 64 k output rows
p_short128:
    cmp dword [rdi+OPA_K],256
    jb p_h_mm
    xor eax,eax
    ret
p_short192:
    cmp dword [rdi+OPA_K],256
    jb p_h_mm64
    xor eax,eax
    ret

; Q8_0 rows of 128 k + 64 values; p_h_mm64: and 64 k output rows
p_h_mm64:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jnz p_h_k64.r
p_h_k64:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    mov ecx,[rdi+OPA_K]
    cmp ecx,128
    jb .r
    and ecx,127
    cmp ecx,64
    sete al
.r: ret

; ... of any 64 k values, 64 k output rows: k_x_gs_q80
p_h_gs:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_M],63
    jnz .r
    cmp dword [rdi+OPA_K],128
    jb .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret

; ... of up to 7 tokens: the eight-lane GEMV (a prompt's GEMMs work 32 tokens at a time)
; (p_h_gv: of 64 k values, any k from 2 on)
; exact_gemvr.inc's Q8_0 rows: whole 32-blocks; p_gr_few: fewer than eight tokens
p_gr_few:
    cmp dword [rdi+OPA_ROWS],1
    ja p_h_gv
p_gr:
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret
p_h_gv64:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],8
    jb p_h_k64
    ret
p_h_gv:
    xor eax,eax
    cmp dword [rdi+OPA_ROWS],8
    jae .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_K],128
    jb .r
    test dword [rdi+OPA_K],63
    setz al
.r: ret

; k_h_embed_q80: a_x_embed's bank, a CTA more for the values past the last 256
a_h_embed:
    call a_x_embed
    inc dword [rcx+12*4]
    ret

; k_h_attn: k_x_attn's bank and block, B; 32 tokens a CTA
a_h_attn:
    call a_x_attn
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    add eax,31
    shr eax,5
    mov [rcx+13*4],ax
    ret

; k_h_attn_q (heads_wide.inc): a chunk of more than 32 rows, heads of 128, groups of 1 to 8
p_hw_att:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    cmp dword [rdi+OPA_ROWS],33
    jb .r
    test dword [rdi+ATA_FLAGS],ATF_NOT_PLAIN
    jnz .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    test ecx,ecx                        ; (no whole groups)
    jnz .no
    cmp eax,8
    ja .no
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret
p_hw_q8:                                ; ... whose output rows are whole blocks of 256
    test dword [rdi+OPA_K],255
    jnz .no
    call hw_early
    jz p_hw_att
.no:
    xor eax,eax
    ret
; hw_early() -> ZF 0: a prompt's first 512 tokens on Ada, where k_atk_q8 (it writes the int8 rows itself) and
; k_flash256_half_4w are as fast or faster. A chunk of more than 512 (runtime/ops/dense.inc) has the new ones from its first
; position on. rdi = OPA; keeps rdi, rdx
extern g_dn_big
hw_early:
    xor eax,eax
    cmp dword [rel ops_ctx+OC_START],512
    jae .r
    test dword [rel ops_mode],PM_FTEST
    jnz .n
    cmp dword [rdi+OPA_ROWS],512
    ja .n
    call kh_sm89
.r: test eax,eax
    ret
.n: xor eax,eax
    ret
p_hw_q8_16:
    call p_hw_q8
    jmp p_hw_16
p_hw_q3:                                ; Qwen3-30B-A3B
    call p_q3_plain
    test eax,eax
    jnz p_hw_att
    ret
; k_h_attn_q16: where the GPU has as many SMs as k_h_attn_q has CTAs, or more (an L40S: 142 for 128), so that
; an SM has two to run at once
p_hw_q3_16:
    call p_hw_q3
    jmp p_hw_16
p_hw_att_16:
    call p_hw_att
p_hw_16:
    test eax,eax
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div dword [rdi+ATA_NKV]
    pop rdx
    mov ecx,7                           ; log2 of a CTA's rows: 128 / Q
    cmp eax,2
    jb .q
    mov ecx,6
    je .q
    mov ecx,5
.q: mov r8d,[rdi+ATA_NKV]
    cmp eax,5
    jb .g
    add r8d,r8d
    cmp eax,9
    jb .g
    add r8d,r8d
.g: mov eax,1
    shl eax,cl
    add eax,[rdi+OPA_ROWS]
    dec eax
    shr eax,cl
    imul r8d,eax
    xor eax,eax
    cmp [rel ops_ctx+OC_SMS],r8d
    setae al
.r: ret
p_hw_256:                               ; k_h_attn_q256: more than 16 rows, the gated heads of 256
    call p_gated                        ; (whole groups)
    test eax,eax
    jz .r
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    cmp dword [rdi+OPA_ROWS],17
    jb .r
    cmp dword [rel g_dn_big],0          ; (dense.inc's: from the start, where Qwen3.5-4B's took two thirds of the time on an L4)
    jne .new
    call hw_early
    mov eax,0                           ; (the flags stay)
    jnz .r
.new:
    mov ecx,[rdi+ATA_NKV]
    shl ecx,3
    cmp ecx,[rdi+ATA_NH]
    setae al
.r: ret
a_hw_256:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x180],rax
    mov eax,[rsi+ATA_NH]
    shl eax,8
    mov [rdi+0x188],eax
    mov eax,[rsi+ATA_NKV]
    shl eax,9
    mov [rdi+0x190],eax
    mov dword [rdi+0x194],__float32__(0.0625)
    mov eax,[rdx+OC_START]
    mov [rdi+0x1ac],eax
    push rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    pop rdx
    mov [rdi+0x198],eax
    mov word [rcx+14*4],1
    mov r9d,16
    jmp hw_share
a_hw_attn16:
    mov r9d,16
    jmp a_hw_attn.a
a_hw_attn:
    mov r9d,32
.a: push r9
    call a_x_attn
    pop r9
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
hw_share:                               ; r9d rows a warp: the CTAs' heads and rows, the grid
    mov r8d,[rdi+0x198]
    xor eax,eax
    cmp r8d,5
    cmc
    adc eax,0                           ; a group of 5 to 8: two CTAs' heads, of 9 to 16: four
    cmp r8d,9
    cmc
    adc eax,0
    mov [rdi+0x1a8],eax
    cmp r8d,3
    jb .q
    mov r8d,4                           ; heads a CTA: 1, 2, 4
.q: mov [rdi+0x1a0],r8d
    push rcx
    mov ecx,eax
    mov eax,[rsi+ATA_NKV]
    shl eax,cl
    pop rcx
    mov [rcx+12*4],eax                  ; (GRID's words)
    push rdx
    push rax
    mov eax,4
    xor edx,edx
    div r8d
    mov [rdi+0x1a4],eax                 ; blocks of 32 or 16 rows a CTA
    imul eax,r9d
    mov r8d,eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    lea eax,[rax+r8-1]
    xor edx,edx
    div r8d
    mov [rcx+13*4],ax
    pop rax
    pop rdx
    ret

; the same, then its rows in the prompt GEMMs' int8 form (whole blocks of 256: p_hw_q8)
a_hw_attn16_q:
    call a_hw_attn16
    jmp hw_quant
a_hw_attn_q:
    call a_hw_attn
hw_quant:
    push rbx
    push r12
    mov rbx,rsi
    mov r12,rdx
    QNEW k_quant_q8_batch, 32, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    lea r8,[rax+256+0x160]
    mov rcx,[r12+OC_Q8B]
    mov [r8],rcx
    mov rcx,[r12+OC_Q8B_SC]
    mov [r8+8],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [r8+0x10],rcx
    mov rcx,[r12+OC_STATE]
    mov [r8+0x18],rcx
    mov ecx,[rbx+OPA_K]
    mov [r8+0x20],ecx
    mov rcx,rax
    push rcx
    mov edi,[rbx+OPA_ROWS]
    call pack_bpad
    pop rcx
    QG rcx, eax, 1, 1
.r: pop r12
    pop rbx
    ret

; the windowed kernels: a_x_attn's bank, the window and the sinks
a_x_attn_w:
    mov eax,[rsi+ATA_WINDOW]
    mov [rdi+0x1a0],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1a8],rax
    jmp a_x_attn

a_x_attn_bwk:                           ; ... its chunks' outputs kept
    call a_x_attn_bw
    jmp x_keep
a_x_attn_bw:                            ; the same, 8 tokens a CTA
    call a_x_attn_w
    jmp a_x_attn_b.b

; k_h_attn, then k_h_quant_q8 on its rows
a_h_attn_q:
    call a_h_attn
    push rbx
    push r12
    mov rbx,rsi
    mov r12,rdx
    QNEW k_h_quant_q8, 48, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    lea r8,[rax+256+0x160]
    mov rcx,[r12+OC_Q8B]
    mov [r8],rcx
    mov rcx,[r12+OC_Q8B_SC]
    mov [r8+8],rcx
    mov rcx,[rbx+OPA_OUT_VA]
    mov [r8+0x10],rcx
    mov qword [r8+0x18],0               ; no norm
    mov rcx,[r12+OC_STATE]
    mov [r8+0x20],rcx
    mov ecx,[rbx+OPA_K]
    mov [r8+0x28],ecx
    mov rcx,rax
    push rcx
    mov edi,[rbx+OPA_ROWS]
    call pack_bpad
    pop rcx
    QG rcx, eax, 1, 1
.r: pop r12
    pop rbx
    ret

; k_x_attn_c_h64, then k_x_attn_m_h64: a_x_attn_c's launches (exact_args.inc)
; with rows of 64 floats
a_h_attn_cw:                            ; with a window, sinks and groups of 8
    mov eax,[rsi+ATA_WINDOW]
    mov [rdi+0x1b8],eax
    mov rax,[rsi+ATA_SINK]
    mov [rdi+0x1c0],rax
    stc
    jmp a_h_attn_c.w
a_h_attn_c:
    clc
.w: push rbx
    push r12
    push r13
    sbb r13d,r13d                       ; -1: a window's kernels
    call a_x_attn
    mov eax,[rsi+ATA_KVSTRIDE]
    add eax,512 * HD_W * 4 - 1
    shr eax,17
    mov [rdi+0x1b0],eax                 ; chunks of the cache
    mov r8d,eax
    call x_att_groups
    mov ebx,eax
    mov eax,r8d
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    GRID ebx,ax,1
    imul eax,ebx
    shl rax,10                          ; a chunk's four outputs
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1a0],r8
    add r8,rax
    mov [rdi+0x1a8],r8
    mov r12,rdi
    test r13d,r13d
    jnz .mw
    QNEW k_x_attn_m_h64, 72, 0x1000, 128, 0, 0
    jmp .m
.mw:
    QNEW k_x_attn_mw_h64, 72, 0x1000, 128, 0, 0
.m: test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x68
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r13
    pop r12
    pop rbx
    ret

; one token's attention after a long prompt (heads_long.inc's k_h_attn_l*): from HL_ONE / (hd (group - 1))
; positions on, where a group's reads after the first cost as much as the join of the CTAs. For groups of 4
; that was at about 500 with heads of 128 (A10G, L4, L40S) and between 1,000 and 2,000 with heads of 64.
; A head alone in its group (SmolLM2, heads of 64) has nothing to share, only more SMs: from HL_LONE on
; with two CTAs a head (A10G), HL_LONE3 with three or more (L40S: as fast at 6,000 to 8,000). Under test (TIE_FAST=t): any group,
; from HL_TEST on
%ifndef HL_BYTES                        ; (heads_long.inc)
%define HL_CTAS     32
%define HL_HEADS    128
%define HL_BYTES    (HL_HEADS * (HL_CTAS * (128 * 4 + 8) + 4))
%endif
%ifdef OPS_DRAFT
%define HL_SIDE
%elifdef OPS_SLOTS
%define HL_SIDE
%endif
%ifdef HL_SIDE
HL_LANE     equ (HL_BYTES + 255) & ~255 ; the second of two tokens' that run side by side (draft_args.inc pack_lane), or a request's
%else
HL_LANE     equ 0
%endif
%define HL_ONE64    (4608 * 64)         ; HL_ONE, heads of 64
%define HL_ONE      (1536 * 128)
%define HL_TWO      512                 ; 16 heads a KV head, in two parts of 8 (Nemotron 3.5 Lightning on an L40S: 0.6% longer a token at 256, as fast at 512, 4% less at 2,048 and 17% at 8,192)
%define HL_LONE     3072
%define HL_LONE3    8192
%define HL_TEST     256
%define HL_GROUP    8                   ; heads a CTA takes
extern zero_dev
section .data
align 8
hl_join:        dq 0                    ; the join's memory (HL_BYTES); hl_asked: asked for before
hl_asked:       dd 0
global hl_lanes, hl_lane, hl_lane_bytes, hl_among
hl_lane_bytes:  dd HL_LANE
hl_lanes:       dd 1                    ; as many may run side by side (two tokens of one request, or runtime/ops/slots.inc's
hl_lane:        dd 0                    ; requests), and which one's the launch at hand is, times HL_LANE
hl_among:       dd 1                    ; the requests that share the GPU's SMs (runtime/ops/slots.inc: theirs run side by side)
hl_from:        dd -1                   ; the position from which the model recorded last takes them
section .text
; hl_regime(edi = position) -> eax 1: from here on (pack_regime)
hl_regime:
    xor eax,eax
    cmp edi,[rel hl_from]
    setae al
    ret

; hl_card() -> ZF clear: this card shares a token's positions out: every one of the older packs' (each kernel's own rule), Blackwell's by
; cards120.inc, or under test.  Keeps the registers
hl_card:
%ifdef SASS_SM120
    test dword [rel ops_mode],PM_FTEST
    jnz .r
    CARD CARD_SHARE
.r: ret
%else
    test esp,esp                        ; (never 0)
    ret
%endif

; p_hl(rdi = the RoPE's OPA, rsi = OC) -> eax 1: this position, shape and GPU, and the memory
p_hl:
    mov dword [rel hl_from],-1
    xor eax,eax
    call hl_card
    jz .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    cmp dword [rdi+ATA_NH],HL_HEADS
    ja .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    lea r8d,[rax-1]                     ; the group's heads after the first
    mov r9d,HL_TEST
    test dword [rel ops_mode],PM_FTEST
    jnz .from
    test r8d,r8d
    jnz .group
    mov r9d,-1                          ; (a head alone in its group)
    cmp dword [rdi+ATA_HDIM],64
    jne .from
    mov r9d,HL_LONE
    lea eax,[rcx+rcx*2]
    cmp [rel ops_ctx+OC_SMS],eax
    jb .from
    mov r9d,HL_LONE3
    jmp .from
.group:
    mov r9d,HL_TWO
    cmp r8d,2 * HL_GROUP - 1
    je .from
    mov eax,HL_ONE
    mov r9d,HL_ONE64
    cmp dword [rdi+ATA_HDIM],64
    cmove eax,r9d
    push rdx
    xor edx,edx
    div dword [rdi+ATA_HDIM]
    xor edx,edx
    div r8d
    pop rdx
    mov r9d,eax
.from:
    mov eax,edx
    pop rdx
    test eax,eax                        ; (no whole group)
    jnz .no
%ifndef SASS_SM120
    cmp r8d,2 * HL_GROUP - 1            ; (Nemotron's 16: two parts of 8)
    je .shape
%endif
    cmp r8d,HL_GROUP
    jae .no
    test r8d,r8d
    jnz .shape
    lea eax,[rcx+rcx]                   ; a head alone in its group: two CTAs a head, or as before
    cmp [rel ops_ctx+OC_SMS],eax
    jb .no
.shape:
    mov [rel hl_from],r9d
    cmp [rsi+OC_START],r9d
    jb .no
.mem:
    cmp qword [rel hl_join],0
    jne .yes
    cmp dword [rel hl_asked],0
    jne .no
    mov dword [rel hl_asked],1
    push rdi
    push rsi
    push rdx
    push rcx
    sub rsp,8
    call hl_size
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .a
    mov [rel hl_join],rax
    mov rcx,rax
    call hl_size
    mov edx,edi
    mov rdi,rcx
    call zero_dev                       ; the arrivals: 0 between launches
.a: add rsp,8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    cmp qword [rel hl_join],0
    je .no                              ; (no memory: today's row, recorded again once)
.yes:
    mov eax,1
.r: ret
.no:
    xor eax,eax
    ret

; hl_size() -> edi: the join's memory for hl_lanes tokens
hl_size:
    imul edi,[rel hl_lanes],HL_LANE
    add edi,HL_BYTES
    ret

%macro P_HL 2                           ; %1: %2 (one token's fused rows before these) and p_hl
%1: call %2
    test eax,eax
    jnz p_hl
    ret
%endmacro
P_HL p_hl_pair, p_attn_pair
P_HL p_hl_pair_b, p_attn_pair_bias
P_HL p_hl_pair_64, p_h_pair
P_HL p_hl_pair_64b, p_h_pair_b
P_HL p_hl_q3, p_q3_pair                 ; (Qwen3-30B-A3B)

; the gated heads of 256 of Qwen3.5, 3.6 and 3.8 (heads_long256.inc): groups of 2 to 8 on 2 or 4 KV heads, from
; HL_GATE positions on (under test: HL_TEST). hl_from is the matching row's alone
%define HL_GATE     256
p_hl_256_2:
    mov ecx,2
    jmp p_hl_256
p_hl_256_4:
    mov ecx,4
p_hl_256:
    push rcx
    call p_gated                        ; (whole groups)
    pop rcx
    test eax,eax
    jz .r
    xor eax,eax
    cmp [rdi+ATA_NKV],ecx
    jne .r
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    mov r8d,[rdi+ATA_NH]
    shl ecx,3
    cmp r8d,ecx
    ja .r
    shr ecx,2
    cmp r8d,ecx
    jb .r
    lea r9d,[ecx-1]                     ; more than four a KV head: halves
    add ecx,ecx
    cmp r8d,ecx
    jbe .g
    test r8d,r9d
    jnz .r
.g:
    call hl_card
    jz .r
    mov r9d,HL_GATE
    test dword [rel ops_mode],PM_FTEST
    jz .from
    mov r9d,HL_TEST
.from:
    mov [rel hl_from],r9d
    cmp [rsi+OC_START],r9d
    jae p_hl.mem
.r: ret
a_hl_256:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x178],rax
    mov rax,[rdx+OC_STATE]
    mov [rdi+0x180],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x188],rax
    mov dword [rdi+0x194],__float32__(0.0625)
    push rdx
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div dword [rsi+ATA_NKV]
    pop rdx
    mov r8d,[rsi+ATA_NKV]
    mov dword [rdi+0x190],0
    cmp eax,4
    jbe .h
    mov dword [rdi+0x190],1             ; more than four heads: two CTAs' halves (6 and 8)
    shr eax,1
    add r8d,r8d
.h: mov [rdi+0x198],eax
    mov eax,[rel hl_lane]
    add rax,[rel hl_join]
    mov [rdi+0x1a0],rax
    jmp hl_share

; k_h_attn_l's bank: a_x_attn's from the attention's OPA (r8), the rest from the RoPE's (rsi)
a_hl:
    push rbx
    push r12
    push r8
    mov rbx,rsi
    mov rsi,r8
    call a_x_attn
    pop rsi
    mov dword [rcx+18*4],(256 << 16) | X_QMD_VERSION
    mov rax,[rbx+OPA_IN_VA]             ; q|k|v before the RoPE
    mov [rdi+0x168],rax
    mov r12d,[rbx+ATA_NH]
    imul r12d,[rbx+ATA_HDIM]
    lea rax,[rax+r12*4]
    mov [rdi+0x1f0],rax
    mov r12d,[rbx+ATA_NKV]
    imul r12d,[rbx+ATA_HDIM]
    lea rax,[rax+r12*4]
    mov [rdi+0x1f8],rax
    mov rax,[rbx+ATA_QNORM]
    mov [rdi+0x1b0],rax
    mov rax,[rbx+ATA_KNORM]
    mov [rdi+0x1b8],rax
    mov rax,[rbx+ATA_COS]
    mov [rdi+0x1d8],rax
    mov rax,[rbx+ATA_SIN]
    mov [rdi+0x1e0],rax
    mov eax,[rbx+ATA_EPS]
    mov [rdi+0x1e8],eax
    xor eax,eax
    test dword [rbx+ATA_FLAGS],ATF_QKNORM
    setnz al
    test dword [rbx+ATA_FLAGS],ATF_BIAS
    jz .f
    or eax,2
    mov r12,[rbx+ATA_BIAS]
    mov [rdi+0x1c0],r12
    mov r12,[rbx+ATA_BIAS+8]
    mov [rdi+0x1c8],r12
    mov r12,[rbx+ATA_BIAS+16]
    mov [rdi+0x1d0],r12
.f: mov [rdi+0x1ec],eax
    pop r12
    pop rbx
    mov eax,[rel hl_lane]
    add rax,[rel hl_join]
    mov [rdi+0x1a0],rax
    mov r8d,[rsi+ATA_NKV]
    mov dword [rdi+0x19c],0
    cmp dword [rdi+0x198],HL_GROUP
    jbe hl_share
    mov dword [rdi+0x198],HL_GROUP      ; a KV head's 16 heads: two parts of 8
    mov dword [rdi+0x19c],1
    add r8d,r8d
hl_share:                               ; r8d parts, each S CTAs: a CTA an SM, HL_CTAS at most
    push rdx
    push r8
    mov eax,[rel ops_ctx+OC_SMS]
    xor edx,edx
    div dword [rel hl_among]
    xor edx,edx
    div r8d
    cmp eax,HL_CTAS
    jbe .s
    mov eax,HL_CTAS
.s: cmp eax,1
    adc eax,0
    mov [rdi+0x1a8],eax
    mov r8d,eax
    add eax,65535
    xor edx,edx
    div r8d
    mov [rdi+0x1ac],eax
    pop rax
    pop rdx
    imul r8d,eax
    GRID r8d,1,1
    ret
