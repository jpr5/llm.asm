; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
;
; A Llama 3 / Qwen2 GGUF file (arch.asm, default Linux build): llama-bpe's
; ignore_merges (tok_whole) and the file's chat template (tok_tpl_chat,
; tok_tpl_close: g_tpl_seq) in place of the built-in Qwen3 one. A Mistral
; v0.3 file (tokenizer.ggml.model llama): SentencePiece (tok_spm, g_spm), as
; aarch64/tokenizer.s.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe, tok_room_at, req_room
global tok_build_chat_prompt
global tok_build_chat_prompt_sys
%ifndef BARE_METAL
global g_tok_pretok
global g_bpe_bos
extern pretok_next
%endif
global tok_write_stdout
%if ARCH_GG
global tok_tpl_close
%if ARCH_GG
global tpl_date
global g_tie_date
extern sys_clock_real_s
%endif
extern g_tok_whole
extern g_tok_tpl
extern g_tpl_seq
extern g_tpl_force
extern g_tpl_think
extern g_chat_pos
extern g_spm
%endif
%ifdef QWEN35
%ifndef BARE_METAL
extern g_q4_tpl                         ; transformer.asm (qwen4.inc): a Qwen4 model with its own chat template
extern g_chat_pos
%endif
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; The text cut into the pieces of the reference tokenizer's pre-tokenizer
; (pretok.asm), each encoded by itself: merges do not cross a piece. With
; --no-pretok (g_tok_pretok = 0), and in the bare-metal kernel, the text is
; one piece. All of the text or nothing: rax = TOK_TOO_LONG (-1) when its
; tokens do not fit in max_toks. SentencePiece: the text as one piece, no
; space in front.
; ----------------------------------------------------------------------------
tok_encode_bpe:
%if ARCH_GG
    cmp     qword [rel g_spm + SPM_ON], 0
    je      .not_spm
    xor     r8d, r8d
    jmp     tok_spm_frag
.not_spm:
%endif
%ifndef BARE_METAL
    cmp     qword [rel g_tok_pretok], 0
    je      tok_bpe_piece
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     rbp, rsi                    ; bytes left
    mov     r12, rdx                    ; out_toks
    mov     r13, rcx                    ; max_toks
    xor     r14d, r14d                  ; tokens so far
.pt_lp:
    test    rbp, rbp
    jz      .pt_done
    mov     rdi, rbx
    mov     rsi, rbp
    call    pretok_next
    mov     r15, rax                    ; bytes of the piece
%if ARCH_GG
    cmp     qword [rel g_tok_whole], 0  ; llama-bpe: a piece that is a token
    je      .pt_bpe
    mov     rdi, rbx
    mov     rsi, r15
    call    tok_whole
    test    rax, rax
    js      .pt_bpe
    cmp     r14, r13                    ; room for it?
    jae     .pt_full
    mov     [r12 + r14*4], eax
    inc     r14
    jmp     .pt_next
.pt_bpe:
%endif
    mov     rdi, rbx
    mov     rsi, r15
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14                    ; room left (0 when full: any piece is too long)
    call    tok_bpe_piece
    test    rax, rax
    js      .pt_long
    add     r14, rax
.pt_next:
    add     rbx, r15
    sub     rbp, r15
    jmp     .pt_lp
.pt_full:
    mov     rax, TOK_TOO_LONG
.pt_long:
    mov     r14, rax                    ; TOK_TOO_LONG
.pt_done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; The byte-level BPE of one piece: same arguments and result.
; The merges start from one token per byte, in out_toks when the piece has no
; more bytes than max_toks. A longer piece is merged in tok_work (tok_room_at)
; by the same loop, and its tokens are copied to out_toks if they fit: the same
; ids as with room for every byte, since the merges never look at the room.
; TOK_TOO_LONG when they do not fit, or the piece is longer than there is room for.
; A piece of BPE_TREE_MIN bytes or more takes its merges from a tree
; (.tree): looking through all of it for each merge is the square of its length,
; and a client chooses that.  Same merges in the same order, same tokens.
%ifndef BPE_TREE_MIN
%define BPE_TREE_MIN    64
%endif
tok_bpe_piece:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     qword [rsp], 0              ; 0: merged in out_toks
    mov     [rsp + 8], rdx              ; out_toks
    mov     [rsp + 16], rcx             ; max_toks

    test    rsi, rsi
    jz      .ret_zero
    mov     r15, rdx                    ; tokens: out_toks
    cmp     rsi, rcx
    jbe     .len_ok
%ifdef BARE_METAL
    mov     rsi, rcx                    ; the kernel's lines (1 KiB) never get here
    test    rsi, rsi
    jz      .ret_zero
%else
    cmp     rsi, [rel tok_room]
    ja      .too_long
    mov     r15, [rel tok_work]         ; tokens: tok_work
    mov     qword [rsp], 1
%endif
.len_ok:
    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
%ifndef BARE_METAL
    cmp     rbx, BPE_TREE_MIN
    jb      .scan_loop
    cmp     rbx, [rel tok_room]
    ja      .too_long
    jmp     .tree
.scan_loop:
%endif
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
%ifndef BARE_METAL
    cmp     rbx, 2
    jae     .scan_loop
    jmp     .done
%else
    jmp     .bpe_loop
%endif

%ifndef BARE_METAL
    ; Step 2 for a long piece.  A token stays at its first byte's place in toks,
    ; and tok_links joins the ones that are left {u32 before, u32 after, -1:
    ; none}.  tok_tree: for each place the rank of its token's merge with the
    ; next one (HT_EMPTY_RANK: none), over it the lowest of each 16, and so on
    ; up to one: the lowest rank of all, and the first of 16 that has it leads
    ; to the leftmost pair.  A merge changes three places.
.tree:
    lea     r11, [rel tok_tree_at]      ; where each level starts: the first has the places, and
    xor     eax, eax                    ; each has a 16th of the one under it, up to one
    mov     ecx, ebx
.t_at:
    mov     [r11], eax
    cmp     ecx, 1
    je      .t_top
    add     ecx, 15
    and     ecx, -16
    add     eax, ecx
    shr     ecx, 4
    add     r11, 4
    jmp     .t_at
.t_top:
    mov     [rel tok_tree_top], r11
    mov     rbp, [rel tok_tree]
    mov     r12, [rel tok_links]
    xor     ecx, ecx
.t_link:
    lea     eax, [rcx - 1]
    mov     [r12 + rcx*8], eax
    lea     eax, [rcx + 1]
    mov     [r12 + rcx*8 + 4], eax
    inc     ecx
    cmp     ecx, ebx
    jb      .t_link
    mov     dword [r12 + rcx*8 - 4], -1
    xor     edi, edi
.t_leaf:
    call    tok_bpe_rank
    mov     [rbp + rdi*4], eax
    inc     edi
    cmp     edi, ebx
    jb      .t_leaf
    lea     r11, [rel tok_tree_at]
.t_level:                               ; ebx = values on this level
    mov     esi, [r11]
    lea     rsi, [rbp + rsi*4]          ; this level
    mov     edi, [r11 + 4]
    lea     rdi, [rbp + rdi*4]          ; the one over it
.t_pad:
    test    ebx, 15
    jz      .t_full
    mov     dword [rsi + rbx*4], HT_EMPTY_RANK
    inc     ebx
    jmp     .t_pad
.t_full:
    shr     ebx, 4
    xor     r10d, r10d
.t_group:
    call    tok_bpe_min16
    mov     [rdi + r10*4], eax
    add     rsi, 64
    inc     r10d
    cmp     r10d, ebx
    jb      .t_group
    add     r11, 4
    mov     rax, [rel tok_tree_top]
    cmp     r11, rax
    jb      .t_level
.t_loop:
    mov     r11, [rel tok_tree_top]
    mov     eax, [r11]
    mov     eax, [rbp + rax*4]
    cmp     eax, HT_EMPTY_RANK
    je      .t_done
    xor     edi, edi
.t_down:                                ; the first of the 16 under it
    sub     r11, 4
    shl     edi, 4
    mov     esi, [r11]
    lea     rsi, [rbp + rsi*4]
.t_find:
    cmp     [rsi + rdi*4], eax
    je      .t_found
    inc     edi
    jmp     .t_find
.t_found:
    lea     rcx, [rel tok_tree_at]
    cmp     r11, rcx
    ja      .t_down
    mov     [rsp + 24], rdi             ; the place
    call    tok_bpe_rank
    mov     [r15 + rdi*4], edx          ; merged
    mov     ecx, [r12 + rdi*8 + 4]      ; the right one goes
    mov     eax, [r12 + rcx*8 + 4]
    mov     [r12 + rdi*8 + 4], eax
    cmp     eax, -1
    je      .t_last
    mov     [r12 + rax*8], edi
.t_last:
    mov     edi, ecx
    mov     eax, HT_EMPTY_RANK
    call    tok_bpe_set
    mov     rdi, [rsp + 24]             ; it and the next one
    call    tok_bpe_rank
    call    tok_bpe_set
    mov     rdi, [rsp + 24]             ; the one before and it
    mov     edi, [r12 + rdi*8]
    cmp     edi, -1
    je      .t_loop
    call    tok_bpe_rank
    call    tok_bpe_set
    jmp     .t_loop
.t_done:
    xor     ecx, ecx                    ; the tokens left, moved together (as .drop)
    xor     edx, edx
.t_out:
    mov     eax, [r15 + rcx*4]
    cmp     eax, -1
    je      .t_next
    mov     [r15 + rdx*4], eax
    inc     edx
.t_next:
    mov     ecx, [r12 + rcx*8 + 4]
    cmp     ecx, -1
    jne     .t_out
    jmp     .drop_done
%endif

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    ; a byte without a token (-1 in the byte table: some GGUF vocabularies,
    ; gg_tokenizer) merges with nothing and is dropped, as llama.cpp and the
    ; reference tokenizer drop it
    xor     ecx, ecx                    ; read
    xor     edx, edx                    ; written
.drop:
    cmp     rcx, rbx
    jae     .drop_done
    mov     eax, [r15 + rcx*4]
    inc     rcx
    cmp     eax, -1
    je      .drop
    mov     [r15 + rdx*4], eax
    inc     rdx
    jmp     .drop
.drop_done:
    mov     rax, rdx
%ifndef BARE_METAL
    cmp     qword [rsp], 0
    je      .exit
    cmp     rax, [rsp + 16]
    ja      .too_long
    mov     rdi, [rsp + 8]              ; tok_work -> out_toks
    mov     rsi, r15
    mov     rcx, rax
    rep     movsd
    jmp     .exit
.too_long:
    mov     rax, TOK_TOO_LONG
%endif
.exit:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifndef BARE_METAL
; tok_bpe_piece's helpers for .tree, with its registers.
; tok_bpe_rank(rdi = place) -> eax = the rank of the merge of the token there
; with the next one, or HT_EMPTY_RANK; edx = its result.  Keeps rdi; clobbers
; rcx, r8, r9.
tok_bpe_rank:
    mov     edx, [r12 + rdi*8 + 4]
    cmp     edx, -1
    je      .none
    mov     ecx, [r15 + rdi*4]
    shl     rcx, 32
    mov     edx, [r15 + rdx*4]
    or      rcx, rdx                    ; key
    mov     rdx, FIB_MULT_64
    imul    rdx, rcx
    shr     rdx, HT_SHIFT
.probe:
    mov     r8, rdx
    shl     r8, 4
    mov     eax, [r13 + r8 + HT_RANK]
    cmp     eax, HT_EMPTY_RANK
    je      .none
    cmp     [r13 + r8 + HT_KEY], rcx
    je      .found
    inc     rdx
    and     rdx, r14
    jmp     .probe
.found:
    mov     edx, [r13 + r8 + HT_MERGED]
    ret
.none:
    mov     eax, HT_EMPTY_RANK
    ret

; tok_bpe_set(rdi = place, eax = its rank from now on): the tree over it.
; Clobbers rax, rcx, rsi, rdi, r8, r10, r11.
tok_bpe_set:
    mov     [rbp + rdi*4], eax
    lea     r11, [rel tok_tree_at]
.up:
    mov     esi, [r11]
    shr     edi, 4
    mov     r10d, edi
    shl     r10, 6
    lea     rsi, [rbp + rsi*4]
    add     rsi, r10
    call    tok_bpe_min16
    add     r11, 4
    mov     esi, [r11]
    lea     rsi, [rbp + rsi*4]
    cmp     [rsi + rdi*4], eax
    je      .ret                        ; as before: so is all over it
    mov     [rsi + rdi*4], eax
    mov     rcx, [rel tok_tree_top]
    cmp     r11, rcx
    jb      .up
.ret:
    ret

; tok_bpe_min16(rsi) -> eax: the lowest of 16 u32. Clobbers rcx, r8.
tok_bpe_min16:
    mov     eax, [rsi]
    mov     ecx, 1
.l:
    mov     r8d, [rsi + rcx*4]
    cmp     r8d, eax
    cmovb   eax, r8d
    inc     ecx
    cmp     ecx, 16
    jb      .l
    ret

; ----------------------------------------------------------------------------
; req_room(rdi = context, rsi = --max-request, 0: not given) -> rax = the bytes
; of the largest request (limits.inc)
; ----------------------------------------------------------------------------
req_room:
    mov     eax, REQ_MOST
    mov     ecx, REQ_MOST / REQ_PER_TOKEN
    cmp     rdi, rcx
    jae     .r
    imul    rdi, rdi, REQ_PER_TOKEN
    cmp     rsi, rax
    jae     .r
    mov     eax, REQ_LEAST
    cmp     rdi, rax
    cmova   rax, rdi
    cmp     rsi, rax
    cmova   rax, rsi
.r: ret

; ----------------------------------------------------------------------------
; tok_room_at(rdi = memory, or 0, rsi = bytes) -> rax = past its end: room for a
; text of so many bytes, used only as far as a text needs it: tok_spm's buffers
; with a SentencePiece vocabulary (g_spm, once the file is loaded), else
; tok_bpe_piece's. With 0, rax is the bytes to get for it. Until it was called
; with memory, no piece of BPE_TREE_MIN bytes or more is taken. Clobbers rcx.
; ----------------------------------------------------------------------------
tok_room_at:
    mov     [rel tok_room], rsi
    lea     rax, [rdi + 63]
    and     rax, -64
%if ARCH_GG
    cmp     qword [rel g_spm + SPM_ON], 0
    je      .bpe
    lea     rcx, [rsi + 8]
    shl     rcx, 4
    mov     [rel g_spm + SPM_SYM], rax
    add     rax, rcx
    mov     [rel g_spm + SPM_HEAP], rax
    lea     rcx, [rcx + rcx*2]
    add     rax, rcx
    mov     [rel g_spm + SPM_BUF], rax
    lea     rcx, [rsi + rsi*2 + 24 + 64]
    add     rax, rcx
    jmp     .end
.bpe:
%endif
    mov     [rel tok_work], rax         ; u32 a byte
    lea     rax, [rax + rsi*4 + 63]
    and     rax, -64
    mov     [rel tok_links], rax        ; u64 a byte
    lea     rax, [rax + rsi*8 + 63]
    and     rax, -64
    mov     [rel tok_tree], rax         ; u32 a byte, and a 15th of that and 16 a level over it
    mov     rcx, rsi
    shr     rcx, 3
    lea     rcx, [rcx + rsi + 256]
    lea     rax, [rax + rcx*4]
.end:
    test    rdi, rdi
    jnz     .got
    mov     [rel tok_room], rdi
.got:
    ret
%endif

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; (0 off, 4 as the file's template has it: on for Granite 4.2 and Nemotron, off
; for the others; any other value on)
; Returns total number of tokens written to out_toks, or TOK_TOO_LONG (-1)
; when the prompt does not fit.
;
; tok_build_chat_prompt_sys: same, plus r9 = system prompt (0 or "" = none) for
; a leading <|im_start|>system turn. Ignored in QWEN35 builds. TOK_TOO_LONG
; also when the system prompt does not fit.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    xor     r9d, r9d                    ; no system prompt; fall through
tok_build_chat_prompt_sys:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned
    sub     rsp, 32                     ; [rsp]=system [rsp+8]=think [rsp+16]=prompt len

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     [rsp + 8], r8               ; think_mode
    mov     [rsp], r9                   ; system

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
%if ARCH_GG
    mov     qword [rel g_spm + SPM_STRIP], 0 ; SentencePiece: BOS, a space in front,
    cmp     qword [rel g_spm + SPM_ON], 0   ; the reply keeps its first space
    je      .raw_bpe
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_spm_raw
    jmp     .done
.raw_bpe:
%endif
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    mov     r8, [rel g_bpe_bos]         ; tekken (Nemotron 3): the BOS first
    test    r8, r8
    jz      .raw_enc
    test    rcx, rcx
    jz      .raw_enc
    dec     r8d
    mov     [rdx], r8d
    add     rdx, 4
    dec     rcx
    call    tok_encode_bpe
    test    rax, rax
    js      .done
    inc     rax
    jmp     .done
.raw_enc:
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    xor     ebx, ebx                    ; rbx = tokens written so far
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], 0    ; a llama / qwen2 GGUF file: its template
    je      .qwen_tpl
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    mov     r8, [rsp + 8]               ; think_mode
    call    tok_tpl_chat
    mov     rcx, [rel g_spm + SPM_ON]   ; SentencePiece: the reply's first piece
    xor     edx, edx                    ; loses its leading space (llama.cpp's detokenizer);
    cmp     qword [rel g_spm + SPM_RANK], 0 ; not gemma4's, which has no space prefix
    cmovne  rcx, rdx
    mov     [rel g_spm + SPM_STRIP], rcx
    jmp     .done
.qwen_tpl:
%endif
    cmp     qword [rsp + 8], 4          ; the built-in template: off by default
    jne     .think_asked
    mov     qword [rsp + 8], 0
.think_asked:
%ifdef QWEN35
    ; Template ids come from g_ctx (header-driven; Qwen3 legacy ids when the header fields are 0)
    lea     r15, [rel g_ctx]            ; raw_mode no longer needed
    mov     qword [rsp + 24], 0         ; tokens before the user turn
%ifndef BARE_METAL
    ; Qwen4 (shared/qwen4.inc): its system turn with the reasoning effort off,
    ; <|im_start|> "system\nReasoning effort is set to off." <|im_end|> "\n"
    cmp     qword [rel g_q4_tpl], 0
    je      .q4_sys_done
    cmp     r14, 24                     ; what the rest of the template takes
    jb      .no_room
    mov     [rsp + 16], rax             ; the user prompt's byte length
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13], edx
    lea     rdi, [rel tok_q4_sys]
    mov     esi, tok_q4_sys_e - tok_q4_sys
    lea     rdx, [r13 + 4]
    lea     rcx, [r14 - 24]             ; room for the rest of the template
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rax*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rax*4 + 8], edx
    add     rax, 3
    mov     [rsp + 24], rax
    lea     r13, [r13 + rax*4]          ; the user turn after it
    sub     r14, rax
    mov     rax, [rsp + 16]
.q4_sys_done:
    ; Qwen3.8 with --think, at the start of a conversation: <|im_start|> "system\n", the
    ; reasoning effort (its template's default), <|im_end|> "\n"
    cmp     qword [r15 + CTX_TPL_THINK_NL], 4
    jne     .eff_done
    cmp     qword [rsp + 8], 0          ; think_mode
    je      .eff_done
    cmp     qword [rel g_chat_pos], 0
    je      .eff
    cmp     dword [rel g_tpl_new], 0    ; (a request that starts a new one)
    je      .eff_done
.eff:
    cmp     r14, 24                     ; what the rest of the template takes
    jb      .no_room
    mov     [rsp + 16], rax             ; the user prompt's byte length
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13], edx
    lea     rdi, [rel tok_eff_sys]
    mov     esi, tok_eff_sys_e - tok_eff_sys
    lea     rdx, [r13 + 4]
    lea     rcx, [r14 - 24]             ; room for the rest of the template
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rax*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rax*4 + 8], edx
    add     rax, 3
    mov     [rsp + 24], rax
    lea     r13, [r13 + rax*4]          ; the user turn after it
    sub     r14, rax
    mov     rax, [rsp + 16]
.eff_done:
%endif
%else
    ; Optional system turn: <|im_start|> system \n {system} <|im_end|> \n
    mov     r9, [rsp]
    test    r9, r9
    jz      .user_turn
    cmp     byte [r9], 0
    je      .user_turn
    cmp     r14, 24                     ; what the rest of the template takes
    jb      .no_room
    mov     [rsp + 16], rax             ; save user prompt byte length
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_SYSTEM
    mov     dword [r13 + 8], TOK_NL
    mov     rdi, r9
    call    str_len
    mov     rdi, [rsp]
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 24]             ; room for the 5 system tags + user tags
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rbx, [rax + 3]
    mov     dword [r13 + rbx*4 + 0], TOK_IM_END
    mov     dword [r13 + rbx*4 + 4], TOK_NL
    add     rbx, 2
    mov     rax, [rsp + 16]             ; restore user prompt length
.user_turn:
%endif
    ; Prefix: <|im_start|> user \n  (3 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + 0], edx
    mov     edx, [r15 + CTX_TOK_USER]
    mov     [r13 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + 8], edx
%else
    mov     dword [r13 + rbx*4 + 0], TOK_IM_START
    mov     dword [r13 + rbx*4 + 4], TOK_USER
    mov     dword [r13 + rbx*4 + 8], TOK_NL
%endif

    ; Encode user message after the 3-token prefix
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + rbx*4 + 12]
    mov     rcx, r14
    sub     rcx, rbx
    sub     rcx, 16
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rcx, [rax + rbx + 3]        ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_ASSISTANT]
    mov     [r13 + rcx*4 + 12], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 16], edx
%else
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
%endif
    add     rcx, 5

%ifdef QWEN35
%ifndef BARE_METAL
    ; Qwen4: the reply opened by an empty <think></think> (2 tokens), thinking or not
    ; (its template with enable_thinking false; thinking on is not offered yet)
    cmp     qword [rel g_q4_tpl], 0
    je      .q4_think_done
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
    jmp     .ret_cnt
.q4_think_done:
%endif
    ; think_mode == 0: empty think block <think>\n\n</think>\n\n (4 tokens), both families.
    ; think_mode == 1: Qwen3.5 appends "<think>\n" (2 tokens); Qwen3 appends nothing.
    ; A template that opens no think block (CTX_TPL_THINK_NL 2): nothing either way.
    cmp     qword [r15 + CTX_TPL_THINK_NL], 2
    je      .ret_cnt
%else
    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
%endif
    cmp     qword [rsp + 8], 0          ; think_mode
%ifdef QWEN35
    jnz     .think_on
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 12], edx
%else
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
%endif
    add     rcx, 4
%ifdef QWEN35
    jmp     .ret_cnt
.think_on:
    cmp     qword [r15 + CTX_TPL_THINK_NL], 0
    je      .ret_cnt
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
%endif

    jmp     .ret_cnt
.no_room:
    mov     rax, TOK_TOO_LONG
    jmp     .done
.ret_cnt:
    mov     rax, rcx
%ifdef QWEN35
    add     rax, [rsp + 24]             ; (Qwen4: its system turn's tokens before)
%endif
.done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if ARCH_GG
; ----------------------------------------------------------------------------
; int64 tok_whole(rdi bytes, rsi length) -> rax = the NORMAL token with
; exactly these bytes, or -1 (g_tok_whole, built by gguf.asm gg_whole: FNV-1a,
; linear probing, 1 + id per slot). Leaf; clobbers rcx, rdx, r8-r11.
; ----------------------------------------------------------------------------
tok_whole:
    mov     r8, [rel g_tok_whole]
    test    rsi, rsi
    jz      .none
    mov     rax, 0xcbf29ce484222325
    mov     r9, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r9
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    lea     r9, [rel g_ctx]
    mov     r10, [r9 + CTX_TOK_OFFS_PTR]
    mov     r11, [r9 + CTX_TOK_BYTES_PTR]
.probe:
    mov     ecx, [r8 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx                         ; candidate id
    mov     edx, [r10 + rcx*4]
    mov     r9d, [r10 + rcx*4 + 4]
    sub     r9, rdx
    cmp     r9, rsi
    jne     .next
    add     rdx, r11
    xor     r9d, r9d
.cmp:
    movzx   ecx, byte [rdx + r9]
    cmp     cl, [rdi + r9]
    jne     .next
    inc     r9
    cmp     r9, rsi
    jb      .cmp
    mov     eax, [r8 + rax*4]
    dec     eax
    ret
.next:
    inc     eax
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    jmp     .probe
.none:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; The template of a llama / qwen2 GGUF file (arch.asm, compiled into
; g_tpl_seq by gguf.asm gg_tpl_compile).
;   tok_tpl_seq(rdi sequence 0..3, rsi out, rdx room) -> rax n: its token
;     ids as they are, its texts through tok_encode_bpe (SentencePiece: each
;     a piece with the space prefix); TOK_TOO_LONG when a text does not fit.
;     tok_tpl_items(rdi item, rsi out, rdx room, rcx items at most) -> rax n:
;     the same from any item on
;   tok_tpl_chat(rdi text, rsi length, rdx out, rcx max_toks) -> rax n: the
;     start of the conversation (when it starts at position 0, or
;     g_tpl_force says so), the user prefix, the text, the generation
;     prompt. The text gets the room left after 32 tokens for the
;     generation prompt. TOK_TOO_LONG when the text, or a sequence, does
;     not fit. SentencePiece: a text item that ends the user prefix and one
;     that starts the generation prompt are one piece with the text, as
;     llama.cpp tokenizes the rendered template (Mistral: "[INST]",
;     " text ", "[/INST]").
;   tok_tpl_close(rdi out, rsi room) -> rax n: the end of an assistant turn
; ----------------------------------------------------------------------------
tok_tpl_seq:
    imul    rdi, rdi, TPL_ITEMS * 16
    lea     rax, [rel g_tpl_seq]
    add     rdi, rax
    mov     ecx, TPL_ITEMS              ; (on into tok_tpl_items)
tok_tpl_items:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; item
    mov     r12, rsi                    ; out
    mov     r13, rdx                    ; room
    mov     rbp, rcx                    ; items left
    xor     r14d, r14d                  ; n
.item:
    test    rbp, rbp
    jz      .done
    dec     rbp
    mov     rax, [rbx]
    mov     r15, [rbx + 8]
    add     rbx, 16
    test    rax, rax
    jz      .done
%if ARCH_GG
    cmp     rax, 4                      ; an item that is there with thinking on alone
    jb      .there
    cmp     qword [rel g_tpl_think], 0
    je      .item
    sub     rax, 3
.there:
%endif
    cmp     rax, 1
    jne     .text
    cmp     r14, r13                    ; no room: too long, and not the sequence without its end
    jae     .full
    mov     [r12 + r14*4], r15d
    inc     r14
    jmp     .item
.text:
%if ARCH_GG
    cmp     rax, 3                      ; today's date (gpt-oss's system message)
    jne     .text_t
    call    tpl_date
    mov     rdi, rax
    mov     esi, 10
    jmp     .text_go
.text_t:
%endif
    movzx   esi, byte [r15]
    lea     rdi, [r15 + 1]
.text_go:
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14
    cmp     qword [rel g_spm + SPM_ON], 0
    je      .bpe
    mov     r8, [rel g_spm + SPM_PFX]   ; SentencePiece: a piece with the space prefix
    call    tok_spm_frag
    jmp     .text_done
.bpe:
    call    tok_encode_bpe
.text_done:
    test    rax, rax
    js      .long
    add     r14, rax
    jmp     .item
.full:
    mov     rax, TOK_TOO_LONG
.long:
    mov     r14, rax
.done:
    mov     rax, r14
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

tok_tpl_chat:
    push    r8                          ; (keeps the stack 16B aligned)
    push    r8                          ; think_mode
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     r12, rsi                    ; length
    mov     r13, rdx                    ; out
    mov     r14, rcx                    ; max_toks
    xor     r15d, r15d                  ; n
%if ARCH_GG
    xor     eax, eax
    cmp     r8, 1                       ; (4: the switch wasn't given)
    sete    al
    mov     [rel g_tpl_think], rax
%endif
    mov     rax, [rel g_tpl_force]
    test    rax, rax
    jns     .forced
    xor     eax, eax
    cmp     qword [rel g_chat_pos], 0
    sete    al
.forced:
    test    rax, rax
    jz      .prefix
    xor     edi, edi                    ; start
    mov     rsi, r13
    mov     rdx, r14
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    add     r15, rax
    cmp     qword [rel g_tok_tpl], TPL_DS ; DeepSeek V4.1, thinking on: <｜System｜> and the
    jne     .prefix                     ; reasoning effort
    cmp     qword [rsp + 40], 0
    je      .prefix
    lea     rdi, [rel g_tpl_seq + 4 * TPL_ITEMS * 16]
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    mov     ecx, 2
    call    tok_tpl_items
    test    rax, rax
    js      .chat_ret
    add     r15, rax
.prefix:
    cmp     qword [rel g_spm + SPM_ON], 0
    jne     .spm
    mov     edi, 1                      ; user prefix
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    add     r15, rax
    mov     rcx, r14                    ; the text: room - 32, or nothing
    sub     rcx, r15
    sub     rcx, 32
    ja      .text_room
    xor     ecx, ecx                    ; (any text is then too long)
.text_room:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [r13 + r15*4]
    call    tok_user_text
    test    rax, rax
    js      .chat_ret
    add     r15, rax
    mov     edi, 2                      ; generation prompt
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_seq
    test    rax, rax
    js      .chat_ret
    cmp     qword [rsp + 40], 0         ; thinking on, Granite 4.2 and Nemotron: the
    je      .off                        ; suffix <|im_end|> \n ... <think> </think> ends
    mov     rcx, [rel g_tok_tpl]        ; in <think> \n
    sub     rcx, 16
    cmp     rcx, 1
    ja      .chat_n
    lea     rcx, [r13 + r15*4]
    mov     edx, [rcx + 4]              ; (its own second token)
    mov     [rcx + rax*4 - 4], edx
    jmp     .chat_n
.off:
    cmp     qword [rel g_tok_tpl], TPL_DS ; off, DeepSeek V4.1: it ends in </think>, the id after <think>
    jne     .chat_n
    lea     rcx, [r13 + r15*4]
    inc     dword [rcx + rax*4 - 4]
.chat_n:
    add     rax, r15
.chat_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    add     rsp, 16
    ret
.spm:                                   ; parts: prefix text, the text, suffix text
    sub     rsp, 64
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     [rsp + 16], rbx
    mov     [rsp + 24], r12
    mov     [rsp + 32], rax
    mov     [rsp + 40], rax
    lea     r10, [rel g_tpl_seq + TPL_ITEMS * 16] ; the user prefix
    xor     ecx, ecx
.spm_cnt:
    mov     rax, rcx
    shl     rax, 4
    cmp     qword [r10 + rax], 0
    je      .spm_cnted
    inc     rcx
    jmp     .spm_cnt
.spm_cnted:
    test    rcx, rcx
    jz      .spm_pre
    lea     rax, [rcx - 1]
    shl     rax, 4
    cmp     qword [r10 + rax], 2
    jne     .spm_pre
    mov     rdx, [r10 + rax + 8]        ; its last item is text: into the piece
    movzx   esi, byte [rdx]
    inc     rdx
    mov     [rsp], rdx
    mov     [rsp + 8], rsi
    dec     rcx
.spm_pre:
    mov     rdi, r10
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    call    tok_tpl_items
    test    rax, rax
    js      .spm_ret
    add     r15, rax
    lea     r10, [rel g_tpl_seq + 2 * TPL_ITEMS * 16] ; the generation prompt
    cmp     qword [r10], 2
    jne     .spm_gen
    mov     rdx, [r10 + 8]              ; its first item is text: into the piece
    movzx   esi, byte [rdx]
    inc     rdx
    mov     [rsp + 32], rdx
    mov     [rsp + 40], rsi
    add     r10, 16
.spm_gen:
    mov     [rsp + 48], r10
    mov     rdi, rsp
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14                    ; room - 32, or nothing
    sub     rdx, r15
    sub     rdx, 32
    ja      .spm_room
    xor     edx, edx
.spm_room:
    mov     rcx, [rel g_spm + SPM_PFX]
    call    tok_spm
    test    rax, rax
    js      .spm_ret
    add     r15, rax
    mov     rdi, [rsp + 48]
    lea     rsi, [r13 + r15*4]
    mov     rdx, r14
    sub     rdx, r15
    mov     ecx, TPL_ITEMS
    call    tok_tpl_items
    test    rax, rax
    js      .spm_ret
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], TPL_GEMMA4 ; Gemma 4 with thinking on opens its thoughts itself: without <|channel> and
    jne     .spm_n                      ; what follows it
    cmp     qword [rel g_tpl_think], 0
    je      .spm_n
    mov     rdx, [rel g_tpl_seq + (2 * TPL_ITEMS + 4) * 16 + 8]
    lea     rcx, [r13 + r15*4]
.spm_cut:
    test    rax, rax
    jz      .spm_n
    dec     rax
    cmp     [rcx + rax*4], edx
    jne     .spm_cut
.spm_n:
%endif
    add     rax, r15
.spm_ret:
    add     rsp, 64
    jmp     .chat_ret

; tok_user_text(rdi text, rsi length, rdx out, rcx room) -> rax n: a user's text for the
; template: tok_encode_bpe, but Muse Glimmer's (19) writes a space into each
; "<|", "<image>" and "<video>" of a caller's text, after the "<" (server/archtmpl.go
; museEsc). The word split ends at that "<", so the text goes in pieces: up to it,
; then from it on with a space in its place, put back after.
tok_user_text:
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], TPL_MUSE
    jne     tok_encode_bpe
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; the piece
    lea     r12, [rdi + rsi]            ; the end
    mov     r13, rdx                    ; out
    mov     r14, rcx                    ; room
    xor     r15d, r15d                  ; n
    mov     qword [rsp], 0              ; 1: the piece begins with a "<" to put back
    mov     rbp, rdi                    ; where the next one is looked for
.scan:
    lea     rax, [rbp + 2]
    cmp     rax, r12
    ja      .last
    cmp     word [rbp], '<|'
    je      .cut
    lea     rax, [rbp + 7]
    cmp     rax, r12
    ja      .next
    cmp     word [rbp + 5], 'e>'
    jne     .video
    cmp     dword [rbp], '<ima'
    jne     .next
    cmp     byte [rbp + 4], 'g'
    je      .cut
    jmp     .next
.video:
    cmp     word [rbp + 5], 'o>'
    jne     .next
    cmp     dword [rbp], '<vid'
    jne     .next
    cmp     byte [rbp + 4], 'e'
    je      .cut
.next:
    inc     rbp
    jmp     .scan
.cut:
    lea     rsi, [rbp + 1]
    call    .piece
    js      .ret
    mov     rbx, rbp
    mov     byte [rbx], ' '
    mov     qword [rsp], 1
    inc     rbp
    jmp     .scan
.last:
    mov     rsi, r12
    call    .piece
    js      .ret
    mov     rax, r15
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.piece:                                 ; rbx .. rsi; flags: tok_encode_bpe's rax. Frame 8 deeper
    sub     rsi, rbx
    mov     rdi, rbx
    lea     rdx, [r13 + r15*4]
    mov     rcx, r14
    sub     rcx, r15
    sub     rsp, 8
    call    tok_encode_bpe
    add     rsp, 8
    cmp     qword [rsp + 8], 0
    je      .kept
    mov     byte [rbx], '<'
.kept:
    test    rax, rax
    js      .long
    add     r15, rax
    test    rax, rax
.long:
    ret
%else
    jmp     tok_encode_bpe
%endif

tok_tpl_close:
    mov     rdx, rsi
    mov     rsi, rdi
    mov     edi, 3
    jmp     tok_tpl_seq

; ----------------------------------------------------------------------------
; SentencePiece (a GGUF file whose tokenizer.ggml.model is llama; tables:
; gguf.asm gg_spm_post, state: g_spm), as llama.cpp's llm_tokenizer_spm and
; aarch64/tokenizer.s tok_spm.
;
; tok_spm(rdi parts, rsi out, rdx max_toks, rcx prefix) -> rax n. parts:
; three {u64 bytes, u64 length} (length 0: none), taken one after the other
; as one piece of text: U+2581 in front of it when rcx != 0
; (add_space_prefix: a piece that follows a special token or starts the
; text) and in place of every space, as many bytes of the parts as there is room for.
; The piece is cut into UTF-8 characters (the length its lead byte gives);
; then, as long as two neighbours make a token, the pair whose token has the
; highest score is joined (equal scores: the leftmost pair). The pairs wait
; in a binary heap keyed score << 32 | ~left; a pair whose sides have changed
; since it was pushed is dropped when it comes up. A piece that is no token
; goes out as the byte tokens of its bytes (CTX_B2T_PTR). All of it or
; nothing: TOK_TOO_LONG when there is no room for all of the parts or
; the tokens do not fit in max_toks.
; rbx = text, rbp = symbols, r12 = heap, r13 = pairs in it (then n),
; r14 = out, r15 = max_toks; [rsp] counter, [rsp + 8] symbols / the symbol
; being written, [rsp + 16] the joined symbol
; ----------------------------------------------------------------------------
tok_spm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     r8, [rel g_spm]
    mov     rbx, [r8 + SPM_BUF]
    mov     rbp, [r8 + SPM_SYM]
    mov     r12, [r8 + SPM_HEAP]
    mov     r14, rsi
    mov     r15, rdx
    ; ---- the text: U+2581 (E2 96 81) for the prefix and each space ----
    mov     r9, [rdi + 8]               ; no text: nothing, not even the prefix
    or      r9, [rdi + 24]
    or      r9, [rdi + 40]
    jz      .zero
    xor     r9d, r9d                    ; bytes of it
    test    rcx, rcx
    jz      .text
    mov     word [rbx], 0x96E2
    mov     byte [rbx + 2], 0x81
    mov     r9d, 3
.text:
    mov     r10, [rel tok_room]         ; bytes of the parts left to read
    mov     r11d, 3
    mov     r8, rdi
.part:
    mov     rsi, [r8]
    mov     rcx, [r8 + 8]
    add     r8, 16
.byte:
    test    rcx, rcx
    jz      .part_end
    test    r10, r10
    jz      .long                       ; more than there is room for
    movzx   eax, byte [rsi]
    inc     rsi
    dec     rcx
    dec     r10
    cmp     al, ' '
    jne     .lit
    mov     word [rbx + r9], 0x96E2
    mov     byte [rbx + r9 + 2], 0x81
    add     r9, 3
    jmp     .byte
.lit:
    mov     [rbx + r9], al
    inc     r9
    jmp     .byte
.part_end:
    dec     r11d
    jnz     .part
    test    r9, r9
    jz      .zero
    ; ---- symbols {off, n, prev, next}: one per character ----
    xor     r10d, r10d                  ; offset
    xor     r11d, r11d                  ; symbols
    lea     rdx, [rel tok_u8len]
.sym:
    movzx   eax, byte [rbx + r10]
    cmp     qword [rel g_spm + SPM_RANK], 0 ; gemma4: a run of newlines that is a
    je      .sym_c                      ; token is one symbol (llama.cpp splits the
    cmp     al, 10                      ; text into newline runs and the rest)
    jne     .sym_c
    test    r10, r10
    jz      .nl_run
    cmp     byte [rbx + r10 - 1], 10    ; (only where the run starts)
    je      .sym_c
.nl_run:
    mov     rcx, r10
.nl:
    inc     rcx
    cmp     rcx, r9
    jae     .nl_end
    cmp     byte [rbx + rcx], 10
    je      .nl
.nl_end:
    sub     rcx, r10
    push    r9
    push    r10
    push    r11
    push    rdx
    push    rcx
    lea     rdi, [rbx + r10]
    mov     rsi, rcx
    call    tok_spm_find
    pop     rcx
    pop     rdx
    pop     r11
    pop     r10
    pop     r9
    test    rax, rax
    mov     eax, 1
    cmovns  eax, ecx
    jmp     .sym_n
.sym_c:
    shr     eax, 4
    movzx   eax, byte [rdx + rax]
.sym_n:
    mov     rcx, r9
    sub     rcx, r10
    cmp     rax, rcx
    cmova   rax, rcx
    mov     rsi, [rel tok_room]         ; a text that isn't UTF-8 can have more of them than bytes: no
    add     rsi, 8                      ; more than there is room for (tok_room_at)
    cmp     r11, rsi
    jae     .long
    mov     rsi, r11
    shl     rsi, 4
    mov     [rbp + rsi], r10d
    mov     [rbp + rsi + 4], eax
    lea     ecx, [r11 - 1]
    mov     [rbp + rsi + 8], ecx
    add     r10, rax
    lea     ecx, [r11 + 1]
    cmp     r10, r9
    jb      .sym_next
    mov     ecx, -1                     ; the last one: -1
.sym_next:
    mov     [rbp + rsi + 12], ecx
    inc     r11
    cmp     r10, r9
    jb      .sym
    mov     [rsp + 8], r11
    ; ---- every neighbour pair that is a token ----
    xor     r13d, r13d
    mov     qword [rsp], 1
.pairs:
    mov     rsi, [rsp]
    cmp     rsi, [rsp + 8]
    jae     .loop
    lea     rdi, [rsi - 1]
    call    tok_spm_pair
    inc     qword [rsp]
    jmp     .pairs
    ; ---- join the best pair until none is left ----
.loop:
    test    r13, r13
    jz      .out
    mov     rax, [r12]                  ; the top: key, right | size << 32
    mov     rdx, [r12 + 8]
    dec     r13
    mov     rsi, r13
    shl     rsi, 4
    mov     r8, [r12 + rsi]             ; the last pair sinks from the top
    mov     r9, [r12 + rsi + 8]
    xor     ecx, ecx
.sift:
    lea     r10, [rcx*2 + 1]
    cmp     r10, r13
    jae     .sift_end
    mov     rsi, r10
    shl     rsi, 4
    mov     r11, [r12 + rsi]
    lea     rdi, [r10 + 1]
    cmp     rdi, r13
    jae     .sift_c
    cmp     [r12 + rsi + 16], r11
    jbe     .sift_c
    mov     r10, rdi
    add     rsi, 16
    mov     r11, [r12 + rsi]
.sift_c:
    cmp     r11, r8
    jbe     .sift_end
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r11
    mov     r11, [r12 + rsi + 8]
    mov     [r12 + rdi + 8], r11
    mov     rcx, r10
    jmp     .sift
.sift_end:
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r8
    mov     [r12 + rdi + 8], r9
    mov     edi, eax                    ; left
    not     edi
    mov     esi, edx                    ; right
    shr     rdx, 32                     ; size when it was pushed
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     r10d, [rbp + r8 + 4]
    mov     r11d, [rbp + r9 + 4]
    test    r10d, r10d
    jz      .loop
    test    r11d, r11d
    jz      .loop
    lea     ecx, [r10 + r11]
    cmp     ecx, edx
    jne     .loop
    mov     [rbp + r8 + 4], ecx         ; right into left
    mov     dword [rbp + r9 + 4], 0
    mov     ecx, [rbp + r9 + 12]
    mov     [rbp + r8 + 12], ecx
    test    ecx, ecx
    js      .joined
    shl     rcx, 4
    mov     [rbp + rcx + 8], edi
.joined:
    mov     [rsp + 16], rdi
    movsxd  rax, dword [rbp + r8 + 8]   ; (prev, left), (left, next)
    mov     rsi, rdi
    mov     rdi, rax
    call    tok_spm_pair
    mov     rdi, [rsp + 16]
    mov     r8, rdi
    shl     r8, 4
    movsxd  rsi, dword [rbp + r8 + 12]
    call    tok_spm_pair
    jmp     .loop
    ; ---- each symbol: its token, or its bytes' tokens ----
.out:
    xor     r13d, r13d
    mov     qword [rsp + 8], 0
.o:
    cmp     r13, r15
    jae     .long
    mov     rax, [rsp + 8]
    shl     rax, 4
    mov     edi, [rbp + rax]
    mov     esi, [rbp + rax + 4]
    add     rdi, rbx
    call    tok_spm_find
    test    rax, rax
    js      .o_bytes
    mov     [r14 + r13*4], eax
    inc     r13
    jmp     .o_next
.o_bytes:
    mov     rax, [rsp + 8]
    shl     rax, 4
    mov     ecx, [rbp + rax]
    mov     edx, [rbp + rax + 4]
    lea     r8, [rel g_ctx]
    mov     r8, [r8 + CTX_B2T_PTR]
.ob:
    test    edx, edx
    jz      .o_next
    cmp     r13, r15
    jae     .long
    movzx   eax, byte [rbx + rcx]
    mov     eax, [r8 + rax*4]
    mov     [r14 + r13*4], eax
    inc     r13
    inc     ecx
    dec     edx
    jmp     .ob
.o_next:
    mov     rax, [rsp + 8]
    shl     rax, 4
    movsxd  rax, dword [rbp + rax + 12]
    mov     [rsp + 8], rax
    test    rax, rax
    jns     .o
    mov     rax, r13
    jmp     .ret
.zero:
    xor     eax, eax
    jmp     .ret
.long:
    mov     rax, TOK_TOO_LONG           ; all of it or nothing
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; tok_spm_pair(rdi left, rsi right): push the pair when the two symbols'
; text is a token (either index -1: nothing). tok_spm's rbx, rbp, r12, r13;
; clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
tok_spm_pair:
    test    rdi, rdi
    js      .ret
    test    rsi, rsi
    js      .ret
    cmp     qword [rel g_spm + SPM_RANK], 0
    jne     .rank
    push    rdi
    push    rsi
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     eax, [rbp + r8]
    mov     ecx, [rbp + r8 + 4]
    add     ecx, [rbp + r9 + 4]
    lea     rdi, [rbx + rax]
    mov     esi, ecx
    call    tok_spm_find
    pop     rsi
    pop     rdi
    test    rax, rax
    js      .ret
    mov     rcx, [rel g_spm + SPM_KEY]
    mov     ecx, [rcx + rax*4]          ; score key
.key:
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     edx, [rbp + r8 + 4]
    add     edx, [rbp + r9 + 4]         ; size
    mov     eax, edi
    not     eax
    shl     rcx, 32
    or      rax, rcx                    ; key
    shl     rdx, 32
    mov     esi, esi
    or      rdx, rsi                    ; right | size << 32
    mov     rcx, r13                    ; a new leaf rises
    inc     r13
.up:
    test    rcx, rcx
    jz      .put
    lea     r8, [rcx - 1]
    shr     r8, 1
    mov     r9, r8
    shl     r9, 4
    cmp     rax, [r12 + r9]
    jbe     .put
    mov     r10, [r12 + r9]
    mov     r11, [r12 + r9 + 8]
    mov     rdi, rcx
    shl     rdi, 4
    mov     [r12 + rdi], r10
    mov     [r12 + rdi + 8], r11
    mov     rcx, r8
    jmp     .up
.put:
    shl     rcx, 4
    mov     [r12 + rcx], rax
    mov     [r12 + rcx + 8], rdx
.ret:
    ret
    ; gemma4: the pair's merge rank, by the two symbols' token ids (SPM_RANK,
    ; gguf.asm gg_gm_ranks); key ~rank: the lowest rank first, then the
    ; leftmost pair, as llama.cpp's BPE queue. No pair across a newline run's
    ; edge, and none where a side is no token or the two are no merge.
.rank:
    mov     r8, rdi
    shl     r8, 4
    mov     r9, rsi
    shl     r9, 4
    mov     eax, [rbp + r8]
    mov     ecx, [rbp + r9]
    movzx   eax, byte [rbx + rax]
    movzx   ecx, byte [rbx + rcx]
    cmp     eax, 10
    sete    al
    cmp     ecx, 10
    sete    cl
    cmp     al, cl
    jne     .ret
    push    rdi
    push    rsi
    mov     eax, [rbp + r8]
    mov     esi, [rbp + r8 + 4]
    lea     rdi, [rbx + rax]
    call    tok_spm_find
    test    rax, rax
    js      .r_none
    push    rax
    mov     rsi, [rsp + 8]
    shl     rsi, 4
    mov     eax, [rbp + rsi]
    mov     esi, [rbp + rsi + 4]
    lea     rdi, [rbx + rax]
    call    tok_spm_find
    pop     rdx                         ; left id
    test    rax, rax
    js      .r_none
    shl     rdx, 32                     ; hash of left << 32 | right
    or      rdx, rax
    mov     rcx, FIB_MULT_64
    imul    rcx, rdx
    shr     rcx, 64 - SPM_RBITS
    rol     rdx, 32                     ; as stored: {u32 left, u32 right}
    mov     r9, [rel g_spm + SPM_RANK]
.r_probe:
    mov     r10, rcx
    shl     r10, 4
    add     r10, r9
    mov     eax, [r10 + 8]
    test    eax, eax
    jz      .r_none
    cmp     [r10], rdx
    je      .r_found
    inc     ecx
    and     ecx, SPM_RSLOTS - 1
    jmp     .r_probe
.r_found:
    pop     rsi
    pop     rdi
    dec     eax                         ; rank
    not     eax
    mov     ecx, eax
    jmp     .key
.r_none:
    pop     rsi
    pop     rdi
    ret

; tok_spm_find(rdi bytes, rsi length) -> rax = the token with this text, or
; -1. Clobbers rcx, rdx, r8-r11.
tok_spm_find:
    test    rsi, rsi
    jz      .none
    mov     r9, [rel g_spm + SPM_HASH]
    mov     r10, [rel g_spm + SPM_TOFF]
    mov     r11, [rel g_spm + SPM_TXT]
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [rel g_spm + SPM_HMASK]
.probe:
    mov     ecx, [r9 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx
    mov     edx, [r10 + rcx*4]
    mov     r8d, [r10 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .next
    add     rdx, r11
    push    rbx
    xor     r8d, r8d
.cmp:
    movzx   ebx, byte [rdx + r8]
    cmp     bl, [rdi + r8]
    jne     .ne
    inc     r8
    cmp     r8, rsi
    jb      .cmp
    pop     rbx
    mov     eax, ecx
    ret
.ne:
    pop     rbx
.next:
    inc     eax
    and     rax, [rel g_spm + SPM_HMASK]
    jmp     .probe
.none:
    mov     rax, -1
    ret

; tok_spm_frag(rdi text, rsi length, rdx out, rcx max_toks, r8 prefix) ->
; rax n: one piece of text (tok_spm). tok_spm_raw(rdi text, rsi length, rdx
; out, rcx max_toks) -> rax n: --raw, BOS (add_bos_token) and the text as a
; piece that starts the text.
tok_spm_frag:
    sub     rsp, 56
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    xor     eax, eax
    mov     [rsp + 16], rax
    mov     [rsp + 24], rax
    mov     [rsp + 32], rax
    mov     [rsp + 40], rax
    mov     rdi, rsp
    mov     rsi, rdx
    mov     rdx, rcx
    mov     rcx, r8
    call    tok_spm
    add     rsp, 56
    ret

tok_spm_raw:
    mov     r8, [rel g_spm + SPM_PFX]
    mov     rax, [rel g_spm + SPM_BOS]
    test    rax, rax
    jz      tok_spm_frag
    test    rcx, rcx
    jz      tok_spm_frag
    dec     eax
    mov     [rdx], eax
    add     rdx, 4
    dec     rcx
    sub     rsp, 8
    call    tok_spm_frag
    add     rsp, 8
    test    rax, rax
    js      .ret
    inc     rax
.ret:
    ret
%endif

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
%if ARCH_GG
    cmp     qword [rel g_spm + SPM_STRIP], 0 ; SentencePiece: the first piece of a
    je      .write                      ; reply loses its leading space
    mov     qword [rel g_spm + SPM_STRIP], 0
    cmp     byte [rsi], ' '
    jne     .write
    inc     rsi
    dec     r8
    jz      .ret
.write:
%endif
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

%ifndef BARE_METAL
%if ARCH_GG
; ----------------------------------------------------------------------------
; tpl_date() -> rax = "YYYY-MM-DD" (10 bytes): the TIE_DATE environment value
; when main found one of 10 bytes (g_tie_date), else today's date in UTC
; (CLOCK_REALTIME; 1970-01-01 if the clock gives none), as the gpt-oss
; template's strftime_now("%Y-%m-%d"); aarch64/tokenizer.s tpl_date.
; civil_from_days (H. Hinnant). Clobbers rcx, rdx, rsi, rdi, r8-r11.
; ----------------------------------------------------------------------------
tpl_date:
    mov     rax, [rel g_tie_date]
    test    rax, rax
    jnz     .ret
    sub     rsp, 8
    call    sys_clock_real_s            ; seconds since 1970 (0 on failure)
    add     rsp, 8
    xor     edx, edx
    mov     ecx, 86400
    div     rcx                         ; days since 1970-01-01
    add     rax, 719468                 ; z
    xor     edx, edx
    mov     ecx, 146097
    div     rcx
    mov     r8, rax                     ; era
    mov     r9, rdx                     ; doe
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 1460
    div     rcx
    mov     r10, r9
    sub     r10, rax                    ; doe - doe / 1460
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 36524
    div     rcx
    add     r10, rax
    mov     rax, r9
    xor     edx, edx
    mov     ecx, 146096
    div     rcx
    sub     r10, rax
    mov     rax, r10
    xor     edx, edx
    mov     ecx, 365
    div     rcx
    mov     r10, rax                    ; yoe
    imul    r11, r8, 400
    add     r11, r10                    ; y
    imul    rax, r10, 365
    mov     rcx, r10
    shr     rcx, 2
    add     rax, rcx
    push    rax
    mov     rax, r10
    xor     edx, edx
    mov     ecx, 100
    div     rcx
    mov     rcx, rax
    pop     rax
    sub     rax, rcx
    sub     r9, rax                     ; doy
    lea     rax, [r9 + r9*4 + 2]
    xor     edx, edx
    mov     ecx, 153
    div     rcx
    mov     r10, rax                    ; mp
    imul    rax, r10, 153
    add     rax, 2
    xor     edx, edx
    mov     ecx, 5
    div     rcx
    sub     r9, rax
    inc     r9                          ; d
    lea     rsi, [r10 + 3]
    lea     rdi, [r10 - 9]
    cmp     r10, 10
    cmovae  rsi, rdi                    ; m
    cmp     rsi, 2
    ja      .ny
    inc     r11
.ny:
    lea     r8, [rel tpl_datebuf]
    mov     ecx, 10
    mov     rax, r11
    mov     edi, 3
.y:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [r8 + rdi], dl
    dec     edi
    jns     .y
    mov     byte [r8 + 4], '-'
    mov     byte [r8 + 7], '-'
    mov     rax, rsi
    xor     edx, edx
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [r8 + 5], al
    mov     [r8 + 6], dl
    mov     rax, r9
    xor     edx, edx
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [r8 + 8], al
    mov     [r8 + 9], dl
    mov     rax, r8
.ret:
    ret
%endif

section .data
align 8
; 1 = pre-tokenize as the reference does (the default; --no-pretok / --pretok)
g_tok_pretok:   dq 1

%if ARCH_GG
section .rodata
tok_u8len:                              ; UTF-8 length by the lead byte's top 4 bits
    db      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4
%endif
%ifdef QWEN35
section .rodata
tok_q4_sys:     db "system", 10, "Reasoning effort is set to off." ; Qwen4's system turn
tok_q4_sys_e:
tok_eff_sys:    db "system", 10, "Reasoning effort is set to xhigh. Please think carefully through the task, " ; Qwen3.8's
                db "validate key assumptions, consider plausible alternatives, and prioritize correctness, "
                db "consistency, and clarity in the final answer."
tok_eff_sys_e:
section .bss
global g_tpl_new
g_tpl_new:      resd 1                  ; 1: the request that tok_build_chat_prompt is for starts a conversation
%endif

section .bss
%if ARCH_GG
alignb 8
g_tie_date:     resq 1                  ; TIE_DATE (main.asm), or 0
tpl_datebuf:    resb 16                 ; tpl_date
%endif
alignb 64
tok_room:       resq 1                  ; bytes of the longest text (tok_room_at)
tok_work:       resq 1                  ; -> tok_bpe_piece: a piece longer than its room
tok_tree:       resq 1                  ; -> tok_bpe_piece.tree
tok_links:      resq 1
tok_tree_top:   resq 1                  ; -> the last of
tok_tree_at:    resd 8                  ; where each level of tok_tree starts, in u32
%endif

section .data
align 8
; 1 + the BOS id a --raw BPE prompt starts with, 0: none (gguf.asm gg_publish:
; tekken; arch_reset clears it)
g_bpe_bos:      dq 0
