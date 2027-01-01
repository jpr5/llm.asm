; steercheck.inc -- is this a steering plan that this model can take? Every engine asks this
; one routine, whatever it computes on (steerload.inc for the CPU). The plan is what
; server/internal/steer has read out of a steering file (File.Plan), and nothing in it is
; believed. tests/steer/kernel_test.py gives it broken ones. aarch64/steercheck.inc is the same.
;
;   0  "TIESTEER"   8 u32 version 1   12 u32 width   16 u32 records, at most 4095
;  20  u32 flags: 1 STEER_RELU, 2 reads of their own, 4 STEER_ADD (alone); bits 8 and 9:
;      the place: 0 the stream after the layer, 1 what the FFN adds to it, 2 the attention
;  24  zeros to 64
;  64  the records, by layer, 32 bytes each:
;        0 u32 layer   4 u32 records of this layer from here on, 32 or fewer
;        8 f32 alpha  12 f32 bias, with the clamp's threshold in it
;       16 u64 0, 24 u64 0: the addresses of its read and its write, filled in here
;      zeros to a multiple of 64; then each record's write, width f32, and with flag 2
;      each one's read. Nothing after that
;
; ----------------------------------------------------------------------------
; steer_list(rdi = what came through the pipe, rsi = its bytes, rdx = STEER_FILES times 16 bytes)
;   -> eax: the plans in it (steer_rules.inc has the layout), [rdx]: for each its address and its bytes, which
;      steer_check has yet to see; 0: no list, or not a whole one
; A leaf; clobbers rcx, rdx, rsi, rdi, r8-r11.
; ----------------------------------------------------------------------------
steer_list:
    cmp     rsi, 64
    jb      .no
    mov     rax, 0x5445535453454954     ; "TIESTSET"
    cmp     [rdi], rax
    jne     .no
    cmp     dword [rdi + 8], 1
    jne     .no
    mov     ecx, [rdi + 12]
    lea     eax, [rcx - 1]
    cmp     eax, STEER_FILES
    jae     .no
    lea     r8, [rcx * 8 + 16 + 63]
    and     r8, -64                     ; where the next plan begins
    cmp     r8, rsi
    ja      .no
    xor     eax, eax
.plan:
    mov     r9, [rdi + rax * 8 + 16]
    test    r9, r9
    jz      .no
    test    r9d, 63
    jnz     .no
    mov     r10, rsi
    sub     r10, r8                     ; what is left
    cmp     r9, r10
    ja      .no
    lea     r10, [rdi + r8]
    mov     [rdx], r10
    mov     [rdx + 8], r9
    add     rdx, 16
    add     r8, r9
    inc     eax
    cmp     eax, ecx
    jb      .plan
    cmp     r8, rsi
    jne     .no
    lea     r9, [rcx * 8 + 16]          ; zeros after the lengths
    lea     r8, [rcx * 8 + 16 + 63]
    and     r8, -64
.zero:
    cmp     r9, r8
    jae     .ret
    cmp     qword [rdi + r9], 0
    jne     .no
    add     r9, 8
    jmp     .zero
.no:
    xor     eax, eax
.ret:
    ret

; ----------------------------------------------------------------------------
; steer_check(rdi = plan, rsi = its bytes, rdx = the model's width, rcx = its layers (256 or
;             fewer), r8 = 3 * 256 pointers, 4 * 256 with STEER_FOLDS, zeros, or 0)
;   -> eax: 0 fine, 1 no plan, 2 for another width, 3 a layer that the model doesn't have
;      edx: layers that it steers
;   With r8 the records get their addresses, and the table, by place and layer, each layer's
;   first record. Without it nothing is written. After an error both may be half filled.
; A leaf; keeps rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
steer_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13, rdi                    ; the plan
    mov     r14, rsi                    ; its bytes
    mov     r15, r8                     ; the table
    mov     rbp, rcx                    ; the model's layers
    mov     r8, rdx                     ; its width
    cmp     r14, 64
    jb      .no_plan
    mov     rax, 0x5245455453454954     ; "TIESTEER"
    cmp     [r13], rax
    jne     .no_plan
    cmp     dword [r13 + 8], 1
    jne     .no_plan
    mov     r12d, [r13 + 20]            ; flags: known ones, a place, and with
    mov     eax, r12d                   ; STEER_ADD no other
    and     eax, ~0xF07
    or      rax, [r13 + 24]
    or      rax, [r13 + 32]
    or      rax, [r13 + 40]
    or      rax, [r13 + 48]
    or      rax, [r13 + 56]
    jnz     .no_plan
    mov     eax, r12d
    and     eax, 0x300
%ifndef STEER_FOLDS                     ; the place in a model with several copies of its stream: for an engine that has one
    cmp     eax, 0x300
    je      .no_plan
%endif
    test    eax, eax                    ; how several copies are taken: for the stream after a layer alone
    jz      .copies_ok
    test    r12d, 0xC00
    jnz     .no_plan
.copies_ok:
    mov     eax, r12d
    and     eax, 7
    cmp     eax, 4                      ; STEER_ADD
    ja      .no_plan
    mov     eax, [r13 + 12]
    cmp     rax, r8
    jne     .width
    mov     r9d, [r13 + 16]             ; records; none: alpha 0
    cmp     r9d, 4095
    ja      .no_plan
    shl     r8, 2                       ; bytes of a vector: under 2^34, so no product
    mov     rcx, r9                     ; here is too large
    shl     rcx, 5
    add     rcx, 64 + 63
    and     rcx, -64                    ; where the writes begin
    mov     rax, r9
    imul    rax, r8
    lea     rdx, [rcx + rax]            ; where the reads begin: there, or the writes
    add     rax, rdx
    test    r12d, 2
    cmovz   rax, rdx
    cmovz   rdx, rcx
    cmp     rax, r14
    jne     .no_plan
    mov     rax, r9                     ; zeros after an odd number of records
    test    al, 1
    jz      .no_gap
    shl     rax, 5
    lea     rsi, [r13 + rax + 64]
    mov     rax, [rsi]
    or      rax, [rsi + 8]
    or      rax, [rsi + 16]
    or      rax, [rsi + 24]
    jnz     .no_plan
.no_gap:

    ; every value is a finite number
    lea     rsi, [r13 + rcx]
    lea     rdi, [r13 + r14]
.value:
    cmp     rsi, rdi
    jae     .values_ok
    mov     eax, [rsi]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    je      .no_plan
    add     rsi, 4
    jmp     .value
.values_ok:
    add     rcx, r13                    ; the next write
    add     rdx, r13                    ; the next read
    lea     rsi, [r13 + 64]             ; the next record
    test    r15, r15
    jz      .no_table
    mov     eax, r12d
    and     eax, 0x300                  ; the place's table
    lea     r15, [r15 + rax * 8]
.no_table:
    mov     r10, -1                     ; the layer before,
    mov     r11d, 1                     ; and the records it had from there on
    xor     ebx, ebx                    ; layers
.record:
    test    r9d, r9d
    jz      .records_done
    mov     rax, [rsi + 16]
    or      rax, [rsi + 24]
    jnz     .no_plan
    mov     eax, [rsi + 8]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    je      .no_plan
    mov     eax, [rsi + 12]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    je      .no_plan
    mov     eax, [rsi]
    mov     edi, [rsi + 4]
    cmp     r11d, 1
    je      .new_layer
    dec     r11d                        ; one more of the same layer
    cmp     rax, r10
    jne     .no_plan
    cmp     edi, r11d
    jne     .no_plan
    jmp     .take
.new_layer:
    cmp     rax, r10                    ; a new one, further on
    jle     .no_plan
    cmp     rax, rbp
    jae     .layer
    cmp     eax, 256
    jae     .layer
    lea     r10d, [rdi - 1]
    cmp     r10d, 32
    jae     .no_plan
    mov     r10, rax
    mov     r11d, edi
    inc     ebx
    test    r15, r15
    jz      .take
    mov     [r15 + rax * 8], rsi
.take:
    test    r15, r15
    jz      .taken
    mov     [rsi + 16], rdx
    mov     [rsi + 24], rcx
.taken:
    add     rcx, r8
    add     rdx, r8
    add     rsi, 32
    dec     r9d
    jmp     .record
.records_done:
    cmp     r11d, 1
    jne     .no_plan
    xor     eax, eax
    jmp     .out
.no_plan:
    mov     eax, 1
    jmp     .out
.width:
    mov     eax, 2
    jmp     .out
.layer:
    mov     eax, 3
.out:
    mov     edx, ebx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
