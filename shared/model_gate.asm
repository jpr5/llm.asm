; ============================================================================
; model_gate.asm - the one look at a model file before an engine reads it: every key and every tensor of it, whoever uses them.
; x86-64: the CPU engine, its images, the GPU engines.  aarch64/model_gate.s is the same for ARM64, looks in the same order and
; gives the same reasons; both take limits, types and reasons from model_rules.inc.
;
; model_gate(rdi = need, rsi = ctx, rdx = the file's bytes, rcx = the least alignment of its data or 0, r8 = records, r9 = room for
; how many) -> eax 0, or the reason (GATE_*); edx: its tensors.  g_gate then has the data's place and alignment, and the name
; that is wrong: its place, its length, and whose it is.
;   need(rdi = ctx, rsi = place, edx = n) -> rax = the address of those n bytes, or 0: they can't be read.  n is at most GATE_PIECE,
;   the bytes lie inside the file, and they have to stay until the next call alone (a window will do)
; model_gate_line(edi = the reason) -> rax = the line that says it, with its end and a 0
; The order: the magic, the version, the counts.  Each key: name, not there twice, type, value, what a key
; of that name may have.  Each tensor: name, dimensions,
; type, blocks, size, not there twice.  The data's place.  Each tensor again: a multiple of 16, inside the file, over no other.
; A name counts as there twice if hash and length are the same: a second name made to have the same hash is refused, too.
; ============================================================================
%define GATE_PIECE      4096
%define GATE_NONE       0xcbf29ce484222325 ; FNV-1a of nothing
%define GATE_FNV        0x100000001b3   ; FNV-1a's prime
%define GATE_SHOWN      64              ; letters of a name in a line
%include "model_gate.inc"

%define MR_NUM          0
%define MR_SIZES        1
%define MR_TEXTS        2
%define MR_FITS         3
%assign gt_rows         0
%macro MR_CONV 0+
%endmacro
%macro MR_F16M 0+
%endmacro
%macro MR_F32M 0+
%endmacro
%macro MR_FAMILY 0+
%endmacro
%macro MR_FMAT 0+
%endmacro
%macro MR_FUSED 0+
%endmacro
%macro MR_FVEC 0+
%endmacro
%macro MR_JOIN 0+
%endmacro
%macro MR_KEY 0+
%endmacro
%macro MR_KEYS9 0+
%endmacro
%macro MR_KIND 0+
%endmacro
%macro MR_MAT 0+
%endmacro
%macro MR_NINE 0+
%endmacro
%macro MR_NOTE 0+
%endmacro
%macro MR_PARTS 0+
%endmacro
%macro MR_PROG 0+
%endmacro
%macro MR_ROWS 0+
%endmacro
%macro MR_RUN 0+
%endmacro
%macro MR_SET 0+
%endmacro
%macro MR_TAB 0+
%endmacro
%macro MR_TPL 0+
%endmacro
%macro MR_TRN 0+
%endmacro
%macro MR_VEC 0+
%endmacro
%macro MR_SIZE 4
%if MR_PASS == MR_SIZES
    dd %2, %3, %4
%endif
%endmacro
%macro MR_KT 3
%if MR_PASS == MR_NUM
%assign KT_%1 %2
%assign KTS_%1 %3
%endif
%endmacro
%macro MR_RANGE 4
%if MR_PASS == MR_NUM
%assign gt_rows gt_rows + 1
%elif MR_PASS == MR_FITS
%strlen gt_n %1
%ifidn %1, "block_count"
gt_row_blocks:
%elifidn %1, "nextn_predict_layers"
gt_row_drafts:
%endif
    dw KT_%2, KTS_%2
    dd %3, %4, gt_n
    db %1
%endif
%endmacro
%macro MR_LIMIT 2
%if MR_PASS == MR_NUM
%assign LIM_%1 %2
%endif
%endmacro
%macro MR_GATE 3
%if MR_PASS == MR_NUM
%assign GATE_%1 %2
%elif MR_PASS == MR_TEXTS
%%t: db %%u - %%t - 1, %3
%%u:
%endif
%endmacro
%macro MR_TYPE 5
%if MR_PASS == MR_SIZES
%if %4 / %3 * %3 == %4                  ; (single weights: F32, F16, BF16)
    dd %2, 1, %4 / %3
%else
    dd %2, %3, %4
%endif
%endif
%endmacro
%define MR_PASS         MR_NUM
%include "model_rules.inc"

section .note.GNU-stack noalloc noexec nowrite progbits

section .rodata
align 4
gt_types:                               ; number, weights of a block, its bytes
%define MR_PASS         MR_SIZES
%include "model_rules.inc"
gt_types_end:
%define MR_PASS         MR_TEXTS
gt_texts:                               ; by reason, from 1: the length, the text
%include "model_rules.inc"
gt_width:
    GATE_WIDTHS
gt_align:   db "general.alignment"
gt_align_end:
gt_arch:    db "general.architecture"
gt_arch_end:
%define MR_PASS         MR_FITS
gt_fits:                                ; what a key's value may be: the types of one, of a list's entries; the lowest, the highest; the name behind the first dot
%include "model_rules.inc"
gt_l_file:  db "error: model file", 0
gt_l_key:   db ", key ", 0
gt_l_tens:  db ", tensor ", 0

section .data                           ; (not behind a buffer: they say where the program goes on)
align 8
gt_need:        dq 0
gt_ctx:         dq 0
gt_sp:          dq 0                    ; where gt_out finds the stack
gt_hashed:      dq 0                    ; 1: gt_fit_h is there

section .bss
alignb 8
global g_gate
g_gate:         resq 6                  ; the data's place, its alignment; the name at hand: its place, its length, 0 none, 1 a key's, 2 a tensor's;
                                        ; where general.architecture's entry is, 0: there is none
gt_nt:          resq 1                  ; tensors
global g_gate_aside
g_gate_aside:   resq 1                  ; 1: the file at hand stands beside a model (--mtp), and all of its layers may be for drafts
gt_nk:          resq 1                  ; keys
gt_fit_h:       resq gt_rows            ; the hash of each row's name
gt_suf:         resq 1                  ; the hash of what stands behind the first dot of the key at hand, and how long that is, -1: no dot
gt_suf_n:       resq 1
gt_val:         resq 1                  ; where its value is
gt_each:        resq 1                  ; and a list's entries' type
gt_blocks:      resq 1                  ; the fewest layers that a key says, -1: none does
gt_drafts:      resq 1                  ; the most of them for drafts
gt_keys:        resq 2 * LIM_GATE_MAX_KEYS  ; hash, length

section .text
global model_gate, model_gate_line, gate_memory, gate_find
; rbx the cursor (a place in the file), r12 the file's bytes, r13 the records, r14 which key or tensor, r15 its record,
; rbp free.  Whatever fails leaves by gt_out with the reason in eax
model_gate:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp] the least alignment, [rsp + 8] room
    mov     [rsp], rcx
    mov     [rsp + 8], r9
    mov     [rel gt_need], rdi
    mov     [rel gt_ctx], rsi
    mov     r12, rdx
    mov     r13, r8
    xor     eax, eax
    mov     [rel g_gate], rax
    mov     [rel g_gate + 16], rax
    mov     [rel g_gate + 24], rax
    mov     [rel g_gate + 32], rax
    mov     [rel g_gate + 40], rax
    mov     [rel gt_nt], rax
    mov     [rel gt_drafts], rax
    dec     rax
    mov     [rel gt_blocks], rax
    mov     eax, 32                     ; (what it is without the key)
    cmp     rcx, rax
    cmovb   rcx, rax
    mov     [rel g_gate + 8], rcx
    xor     ebx, ebx
    mov     [rel gt_sp], rsp

    cmp     qword [rel gt_hashed], 0    ; the rows' names, once
    jne     .rows_done
    lea     rsi, [rel gt_fits]
    lea     rdi, [rel gt_fit_h]
    mov     r8, GATE_FNV
    mov     r9d, gt_rows
.row:
    mov     ecx, [rsi + 12]
    add     rsi, 16
    mov     rax, GATE_NONE
.row_byte:
    movzx   edx, byte [rsi]
    xor     rax, rdx
    imul    rax, r8
    inc     rsi
    dec     ecx
    jnz     .row_byte
    stosq
    dec     r9d
    jnz     .row
    mov     qword [rel gt_hashed], 1
.rows_done:
    mov     eax, GATE_MAGIC
    cmp     r12, 4
    jb      gt_out
    call    gt_u32
    cmp     eax, 'GGUF'
    mov     eax, GATE_MAGIC
    jne     gt_out
    call    gt_u32
    cmp     eax, 3
    mov     eax, GATE_VERSION
    jne     gt_out
    call    gt_u64
    mov     rbp, rax
    call    gt_u64
    mov     [rel gt_nk], rax
    cmp     rax, LIM_GATE_MAX_KEYS
    ja      .many
    cmp     rbp, LIM_GATE_MAX_TENSORS
    ja      .many
    cmp     rbp, [rsp + 8]
    ja      .many
    mov     [rel gt_nt], rbp

    ; ---- the keys ----
    xor     r14d, r14d
.key:
    cmp     r14, [rel gt_nk]
    jae     .tensors
    mov     edi, 1
    call    gt_name                     ; -> rax = its hash
    lea     rcx, [rel gt_keys]
    mov     rdx, r14
    shl     rdx, 4
    add     rdx, rcx                    ; its own entry
    mov     rsi, [rel g_gate + 24]
    mov     [rdx], rax
    mov     [rdx + 8], rsi
.other:
    cmp     rcx, rdx
    jae     .once
    cmp     [rcx], rax
    jne     .other_next
    cmp     [rcx + 8], rsi
    je      .key2
.other_next:
    add     rcx, 16
    jmp     .other
.once:
    call    gt_u32
    mov     ebp, eax                    ; the value's type
    cmp     qword [rel g_gate + 24], gt_arch_end - gt_arch
    jne     .no_arch
    mov     rsi, [rel g_gate + 16]
    mov     edx, gt_arch_end - gt_arch
    call    gt_ask
    mov     rsi, rax
    lea     rdi, [rel gt_arch]
    mov     ecx, gt_arch_end - gt_arch
    repe    cmpsb
    jne     .value
    mov     rax, [rel g_gate + 16]
    sub     rax, 8                      ; (its length stands before it)
    mov     [rel g_gate + 40], rax
    jmp     .value
.no_arch:
    cmp     qword [rel g_gate + 24], gt_align_end - gt_align
    jne     .value
    mov     rsi, [rel g_gate + 16]
    mov     edx, gt_align_end - gt_align
    call    gt_ask
    mov     rsi, rax
    lea     rdi, [rel gt_align]
    mov     ecx, gt_align_end - gt_align
    repe    cmpsb
    jne     .value
    mov     eax, GATE_ALIGN
    cmp     ebp, 4                      ; UINT32
    jne     gt_out
    call    gt_u32
    mov     ecx, eax
    lea     edx, [rax - 1]
    test    eax, eax
    mov     eax, GATE_ALIGN
    jz      gt_out
    test    edx, ecx
    jnz     gt_out
    cmp     rcx, [rsp]                  ; (the least that whoever asks wants)
    cmovb   rcx, [rsp]
    mov     [rel g_gate + 8], rcx
    jmp     .key_next
.value:
    cmp     ebp, 9
    je      .array
    mov     [rel gt_val], rbx
    call    gt_skip
    xor     ecx, ecx
    call    gt_fit
    jmp     .key_next
.array:
    call    gt_u32
    mov     ebp, eax
    mov     [rel gt_each], rax
    cmp     eax, 9                      ; (of arrays)
    mov     eax, GATE_VALUE
    je      gt_out
    call    gt_u64
    cmp     ebp, 8
    je      .texts
    call    gt_wide                     ; -> ecx = bytes of one; keeps rax
    mul     rcx
    mov     rcx, rax
    mov     eax, GATE_SHORT
    jc      gt_out
    call    gt_past
.listed:
    mov     ebp, [rel gt_each]
    mov     ecx, 1
    call    gt_fit
    jmp     .key_next
.texts:
    mov     [rel gt_left], rax
    mov     rbp, rbx                    ; (all of them together under 2^32 bytes: tables keep where a text begins as a u32)
.text:
    cmp     qword [rel gt_left], 0
    je      .listed
    call    gt_text
    mov     rcx, rbx
    sub     rcx, rbp
    shr     rcx, 32
    mov     eax, GATE_LONG
    jnz     gt_out
    dec     qword [rel gt_left]
    jmp     .text
.key2:
    mov     eax, GATE_KEY2
    jmp     gt_out
.key_next:
    inc     r14
    jmp     .key
.many:
    mov     eax, GATE_MANY
    jmp     gt_out

    ; ---- the tensors, as the table says it ----
.tensors:
    mov     rax, [rel gt_drafts]        ; a layer is left that isn't for drafts.  The fewest and the most, whatever family's name stands before
    cmp     rax, [rel gt_blocks]        ; them: an engine takes its own family's
    jb      .layers
    cmp     dword [rel g_gate_aside], 0
    jne     .layers
    call    gt_noname
    mov     eax, GATE_LAYERS
    jmp     gt_out
.layers:
    xor     r14d, r14d
    mov     r15, r13
.tensor:
    cmp     r14, [rel gt_nt]
    jae     .data
    mov     edi, 2
    call    gt_name
    mov     [r15 + GR_HASH], rax
    mov     rax, [rel g_gate + 16]
    mov     [r15 + GR_NAME], rax
    mov     rax, [rel g_gate + 24]
    mov     [r15 + GR_NLEN], eax
    call    gt_u32
    mov     [r15 + GR_DIMS], eax
    lea     ecx, [rax - 1]
    cmp     ecx, 3
    mov     eax, GATE_DIMS
    ja      gt_out
    mov     dword [r15 + GR_DIMS + 4], 0
    mov     eax, 1
    mov     [r15 + GR_NE + 8], rax
    mov     [r15 + GR_NE + 16], rax
    mov     [r15 + GR_NE + 24], rax
    xor     ebp, ebp
.dim:
    call    gt_u64
    mov     [r15 + GR_NE + rbp*8], rax
    test    rax, rax
    mov     eax, GATE_EMPTY
    jz      gt_out
    inc     ebp
    cmp     ebp, [r15 + GR_DIMS]
    jb      .dim
    call    gt_u32
    mov     [r15 + GR_TYPE], eax
    mov     ebp, eax
    call    gt_u64
    mov     [r15 + GR_AT], rax          ; (from the data's place on, until that is known)
    lea     rcx, [rel gt_types]
    lea     rdx, [rel gt_types_end]
.type:
    cmp     [rcx], ebp
    je      .sized
    add     rcx, 12
    cmp     rcx, rdx
    jb      .type
    mov     eax, GATE_TYPE
    jmp     gt_out
.sized:
    mov     rax, [r15 + GR_NE]          ; whole blocks in a row
    xor     edx, edx
    mov     esi, [rcx + 4]
    div     rsi
    mov     rdi, rax
    test    rdx, rdx
    mov     eax, GATE_BLOCKS
    jnz     gt_out
    mov     rax, [r15 + GR_NE]          ; its numbers, then its bytes
    mul     qword [r15 + GR_NE + 8]
    jc      .size
    mul     qword [r15 + GR_NE + 16]
    jc      .size
    mul     qword [r15 + GR_NE + 24]
    jc      .size
    mov     eax, [rcx + 8]
    mul     rdi
    jc      .size
    mul     qword [r15 + GR_NE + 8]
    jc      .size
    mul     qword [r15 + GR_NE + 16]
    jc      .size
    mul     qword [r15 + GR_NE + 24]
    jc      .size
    mov     [r15 + GR_BYTES], rax
    mov     rax, [r15 + GR_HASH]
    mov     esi, [r15 + GR_NLEN]
    mov     rcx, r13
.name2:
    cmp     rcx, r15
    jae     .tensor_next
    cmp     [rcx + GR_HASH], rax
    jne     .name2_next
    cmp     [rcx + GR_NLEN], esi
    je      .tensor2
.name2_next:
    add     rcx, GR_SIZE
    jmp     .name2
.tensor2:
    mov     eax, GATE_TWICE
    jmp     gt_out
.size:
    mov     eax, GATE_WRAP
    jmp     gt_out
.tensor_next:
    add     r15, GR_SIZE
    inc     r14
    jmp     .tensor

    ; ---- where they lie ----
.data:
    call    gt_noname
    mov     rcx, [rel g_gate + 8]       ; the next multiple of the alignment (rbx is at most the file's bytes)
    dec     rcx
    add     rbx, rcx                    ; (no carry: the file ends far below 2^63, the alignment is a u32)
    not     rcx
    and     rbx, rcx
    mov     [rel g_gate], rbx
    xor     r14d, r14d
    cmp     rbx, r12
    jbe     .places
    cmp     [rel gt_nt], r14            ; (a file of keys alone may end before that)
    mov     eax, GATE_OUTSIDE
    jne     gt_out
.places:
    xor     ebp, ebp                    ; the end of what lies furthest behind so far
    mov     r15, r13
.place:
    cmp     r14, [rel gt_nt]
    jae     .good
    mov     rax, [r15 + GR_NAME]
    mov     [rel g_gate + 16], rax
    mov     eax, [r15 + GR_NLEN]
    mov     [rel g_gate + 24], rax
    mov     qword [rel g_gate + 32], 2
    mov     rdi, [r15 + GR_AT]
    lea     ecx, [rdi + rbx]
    test    ecx, 15                     ; (kernels read so many bytes at once, from a multiple of them)
    mov     eax, GATE_PLACE
    jnz     gt_out
    add     rdi, rbx
    mov     eax, GATE_OUTSIDE
    jc      gt_out
    mov     rcx, r12
    sub     rcx, rdi
    jc      gt_out
    mov     rsi, [r15 + GR_BYTES]
    cmp     rsi, rcx
    ja      gt_out
    mov     [r15 + GR_AT], rdi
    add     rsi, rdi                    ; its end
    cmp     rdi, rbp
    jae     .place_next                 ; behind all others
    mov     rcx, r13
.over:
    cmp     rcx, r15
    jae     .place_next
    mov     rax, [rcx + GR_AT]
    cmp     rax, rsi
    jae     .over_next
    add     rax, [rcx + GR_BYTES]
    cmp     rdi, rax
    jae     .over_next
    mov     eax, GATE_OVER
    jmp     gt_out
.over_next:
    add     rcx, GR_SIZE
    jmp     .over
.place_next:
    cmp     rsi, rbp
    cmova   rbp, rsi
    add     r15, GR_SIZE
    inc     r14
    jmp     .place
.good:
    call    gt_noname

; the end, from any depth: eax = the reason
gt_out:
    mov     rsp, [rel gt_sp]
    mov     rdx, [rel gt_nt]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gt_ask(rsi = place, edx = n: inside the file) -> rax = their address
gt_ask:
    call    gt_call
    test    rax, rax
    jz      .no
    ret
.no:
    mov     eax, GATE_READ
    jmp     gt_out

gt_call:                                ; (need may be C: the stack at a multiple of 16)
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    mov     rdi, [rel gt_ctx]
    call    [rel gt_need]
    mov     rsp, rbp
    pop     rbp
    ret

; gt_past(rcx = n): the cursor goes on by n bytes, all of them inside the file.  Keeps rcx
gt_past:
    mov     rax, r12
    sub     rax, rbx
    cmp     rcx, rax
    mov     eax, GATE_SHORT
    ja      gt_out
    add     rbx, rcx
    ret

gt_u32:                                 ; -> eax, the next number
    mov     ecx, 4
    call    gt_past
    lea     rsi, [rbx - 4]
    mov     edx, 4
    call    gt_ask
    mov     eax, [rax]
    ret
gt_u64:                                 ; -> rax
    mov     ecx, 8
    call    gt_past
    lea     rsi, [rbx - 8]
    mov     edx, 8
    call    gt_ask
    mov     rax, [rax]
    ret

; gt_wide(ebp = a value's type, no text and no array) -> ecx = its bytes.  Keeps rax
gt_wide:
    cmp     ebp, 12
    ja      .bad
    lea     rcx, [rel gt_width]
    movzx   ecx, byte [rcx + rbp]
    test    ecx, ecx
    jz      .bad
    ret
.bad:
    mov     eax, GATE_VALUE
    jmp     gt_out

gt_skip:                                ; a value of type ebp, no array
    cmp     ebp, 8
    je      gt_text
    call    gt_wide
    jmp     gt_past

gt_text:                                ; a text: its length, its bytes
    call    gt_u64
    mov     rcx, rax
    cmp     rcx, LIM_GG_MAX_STR
    mov     eax, GATE_LONG
    ja      gt_out
    jmp     gt_past

; gt_fit(ebp = the type of the key's value, ecx = 0; or of its list's entries, 1): what a key with this name may have.  A name without a row
; may have anything: nobody reads it
gt_fit:
    mov     rax, [rel gt_suf]
    mov     rdx, [rel gt_suf_n]
    lea     rsi, [rel gt_fits]
    lea     rdi, [rel gt_fit_h]
    mov     r8d, gt_rows
.row:
    mov     r9d, [rsi + 12]
    cmp     [rdi], rax
    jne     .next
    cmp     r9, rdx
    je      .this
.next:
    lea     rsi, [rsi + r9 + 16]
    add     rdi, 8
    dec     r8d
    jnz     .row
    ret
.this:
    movzx   eax, word [rsi + rcx*2]
    bt      eax, ebp
    mov     eax, GATE_KEYTYPE
    jnc     gt_out
    test    ecx, ecx
    jnz     .r
    cmp     ebp, 8
    je      .r
    push    rsi
    push    rsi
    call    gt_wide                     ; its number, 64 bits at the most
    mov     edx, ecx
    mov     rsi, [rel gt_val]
    push    rcx
    push    rcx
    call    gt_ask
    pop     rcx
    pop     rcx
    pop     rsi
    pop     rsi
    cmp     ecx, 4                      ; (a row's kinds have values of 1, 4 and 8 bytes)
    ja      .eight
    je      .four
    movzx   edx, byte [rax]
    jmp     .number
.four:
    mov     edx, [rax]
    jmp     .number
.eight:
    mov     rdx, [rax]
.number:
    cmp     ebp, 6                      ; a FLOAT32: finite
    jne     .ends
    mov     eax, edx
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    mov     eax, GATE_RANGE
    je      gt_out
.ends:
    mov     eax, GATE_RANGE
    mov     ecx, [rsi + 4]
    cmp     rdx, rcx
    jb      gt_out
    mov     ecx, [rsi + 8]
    cmp     rdx, rcx
    ja      gt_out
    lea     rax, [rel gt_row_blocks]
    cmp     rsi, rax
    jne     .drafts
    cmp     rdx, [rel gt_blocks]
    jae     .r
    mov     [rel gt_blocks], rdx
    ret
.drafts:
    lea     rax, [rel gt_row_drafts]
    cmp     rsi, rax
    jne     .r
    cmp     rdx, [rel gt_drafts]
    jbe     .r
    mov     [rel gt_drafts], rdx
.r: ret

gt_noname:                              ; -> eax = 0
    xor     eax, eax
    mov     [rel g_gate + 16], rax
    mov     [rel g_gate + 24], rax
    mov     [rel g_gate + 32], rax
    ret

; gt_name(edi = 1 a key's, 2 a tensor's) -> rax = the hash of the name at the cursor (gg_fnv's); g_gate has its place and length
gt_name:
    push    rbp
    push    r14
    push    r15
    mov     r14d, edi
    xor     eax, eax
    call    gt_noname
    call    gt_u64
    mov     rcx, rax
    cmp     rcx, LIM_GG_MAX_STR
    mov     eax, GATE_LONG
    ja      gt_out
    mov     rbp, rbx
    call    gt_past
    mov     [rel g_gate + 16], rbp
    mov     [rel g_gate + 24], rcx
    mov     [rel g_gate + 32], r14
    mov     r14, rcx                    ; bytes left
    mov     r15, GATE_NONE
    mov     [rel gt_suf], r15
    mov     qword [rel gt_suf_n], -1
    test    r14, r14
    jz      .hashed
.piece:
    mov     edx, GATE_PIECE
    cmp     r14, rdx
    cmovb   edx, r14d
    mov     rsi, rbp
    add     rbp, rdx
    sub     r14, rdx
    push    rdx
    push    rdx
    call    gt_ask
    pop     rdx
    pop     rdx
    mov     rcx, GATE_FNV
    mov     r8, [rel gt_suf]
    mov     r9, [rel gt_suf_n]
.byte:
    movzx   esi, byte [rax]
    xor     r15, rsi
    imul    r15, rcx
    test    r9, r9                      ; behind the first dot: that part by itself, too
    js      .dot
    xor     r8, rsi
    imul    r8, rcx
    inc     r9
    jmp     .byte_next
.dot:
    xor     edi, edi
    cmp     esi, '.'
    cmove   r9, rdi
.byte_next:
    inc     rax
    dec     edx
    jnz     .byte
    mov     [rel gt_suf], r8
    mov     [rel gt_suf_n], r9
    test    r14, r14
    jnz     .piece
.hashed:
    mov     rax, r15
    pop     r15
    pop     r14
    pop     rbp
    ret

; gate_memory(rdi = a file in memory, rsi = its bytes, edx = the least alignment of its data or 0, rcx = GATE_ROOM bytes for its
; records, or 0: g_gate_rec, until the next look) -> rax 0, rdx its tensors and rcx the data's place; or rax the line that says what
; is wrong with it
gate_memory:
    lea     r8, [rel g_gate_rec]
    test    rcx, rcx
    cmovnz  r8, rcx
    mov     ecx, edx
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [rel gt_at]
    mov     r9d, LIM_GATE_MAX_TENSORS
    call    model_gate
    test    eax, eax
    jz      .ok
    mov     edi, eax
    jmp     model_gate_line
.ok:
    mov     rcx, [rel g_gate]
    ret
gt_at:                                  ; (need: the bytes are there)
    lea     rax, [rdi + rsi]
    ret

%define GF_COUNT gt_nt
%include "gate_find.inc"

; the line for a reason: what is wrong, with the first 64 letters of the name; a byte that is none is a "?"
model_gate_line:
    push    rbx
    push    rbp
    push    r12
    mov     r12d, edi
    lea     rbp, [rel gt_line]
    lea     rsi, [rel gt_l_file]
    call    .put
    mov     eax, [rel g_gate + 32]
    test    eax, eax
    jz      .text
    mov     rbx, [rel g_gate + 24]
    mov     edx, GATE_SHOWN
    cmp     rbx, rdx
    cmova   rbx, rdx
    test    ebx, ebx                    ; (a name of nothing isn't asked for)
    jz      .kind
    mov     rsi, [rel g_gate + 16]
    mov     edx, ebx
    call    gt_call
    test    rax, rax
    jz      .text
.kind:
    lea     rsi, [rel gt_l_key]
    lea     rcx, [rel gt_l_tens]
    cmp     dword [rel g_gate + 32], 2
    cmove   rsi, rcx
    mov     rdx, rax
    call    .put
.letter:
    test    ebx, ebx
    jz      .text
    mov     al, [rdx]
    inc     rdx
    lea     ecx, [rax - 0x21]
    cmp     cl, 0x7E - 0x21
    jbe     .shown
    mov     al, '?'
.shown:
    mov     [rbp], al
    inc     rbp
    dec     ebx
    jmp     .letter
.text:
    mov     word [rbp], ': '
    add     rbp, 2
    lea     rsi, [rel gt_texts]
.which:
    movzx   ecx, byte [rsi]
    inc     rsi
    dec     r12d
    jz      .this
    add     rsi, rcx
    jmp     .which
.this:
    mov     rdi, rbp
    rep     movsb
    mov     word [rdi], 10              ; and a 0
    lea     rax, [rel gt_line]
    pop     r12
    pop     rbp
    pop     rbx
    ret
.put:                                   ; rsi = a text with a 0 behind it.  Keeps rdx, rbx
    lodsb
    test    al, al
    jz      .put_end
    mov     [rbp], al
    inc     rbp
    jmp     .put
.put_end:
    ret

section .bss
alignb 16
global g_gate_rec
g_gate_rec:     resb GATE_ROOM
%if GATE_ROOM != LIM_GATE_MAX_TENSORS * GR_SIZE
%error "GATE_ROOM (model_gate.inc) isn't GATE_MAX_TENSORS records (model_rules.inc)"
%endif
gt_line:        resb 256
gt_left:        resq 1                  ; texts of an array

section .text
; (included ahead of a loader's own reading of the rules: gguf.asm)
%unmacro MR_CONV 0+
%unmacro MR_F16M 0+
%unmacro MR_F32M 0+
%unmacro MR_FAMILY 0+
%unmacro MR_FMAT 0+
%unmacro MR_FUSED 0+
%unmacro MR_FVEC 0+
%unmacro MR_JOIN 0+
%unmacro MR_KEY 0+
%unmacro MR_KEYS9 0+
%unmacro MR_KIND 0+
%unmacro MR_MAT 0+
%unmacro MR_NINE 0+
%unmacro MR_NOTE 0+
%unmacro MR_PARTS 0+
%unmacro MR_PROG 0+
%unmacro MR_ROWS 0+
%unmacro MR_RUN 0+
%unmacro MR_SET 0+
%unmacro MR_TAB 0+
%unmacro MR_TPL 0+
%unmacro MR_TRN 0+
%unmacro MR_VEC 0+
%unmacro MR_SIZE 4
%unmacro MR_LIMIT 2
%unmacro MR_GATE 3
%unmacro MR_TYPE 5
%undef MR_PASS
%undef MR_NUM
%undef MR_SIZES
%undef MR_TEXTS
