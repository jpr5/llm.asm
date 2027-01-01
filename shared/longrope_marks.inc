; longrope_marks.inc -- which rotary factors a request's cache is read with (longrope.inc): the cache of a slot, or of what is kept of a prompt
; (keep.inc), and how long the texts of a SCORE or POINT are.  Included by main.asm

; rax = the block table of the cache whose record is number r12d.  Leaf; clobbers rcx, rdi
kp_cache:
    KEPT_TAB                        ; (one of several that are kept)
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .alone
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rax, [rax + SL_KVTAB]
    ret
.alone:
%endif
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_KV_TABLE]
    ret

; void kp_long(r12d record, r13 tokens): the texts of the SCORE or POINT in w_marks begin with one prefix, read once:
; the longest of them says which rotary factors they have (longrope.inc)
kp_long:
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]
    mov     esi, [r8 + 4]               ; the longest so far: the prefix
    xor     r10d, r10d
.m: cmp     r10, r9
    jae     .go
    mov     eax, [r8 + r10*8 + 4]
    mov     rdx, r13                    ; where its tokens end
    lea     rcx, [r10 + 1]
    cmp     rcx, r9
    jae     .end
    mov     edx, [r8 + r10*8 + 12]
.end:
    mov     r10, rcx
    cmp     dword [r8 + rcx*8 - 8], SEG_GROUP
    jne     .own
    mov     edi, eax                    ; the group's first token, and
    sub     edi, [r8 + 4]               ; its distance from where it stands in the text
    mov     r11, rdx                    ; its own tokens' end
    jmp     .to
.own:
    cmp     dword [r8 + rcx*8 - 8], SEG_CAND
    mov     rcx, rdx
    mov     edx, eax                    ; MARK: the tokens before it
    jne     .to
    sub     rcx, rax                    ; CAND: each follows the group's own
    lea     rdx, [r11 + rcx]
.to:
    sub     rdx, rdi
    cmp     rdx, rsi
    cmova   rsi, rdx
    jmp     .m
.go:
    push    rsi
    call    kp_cache
    mov     rdi, rax
    pop     rsi
    jmp     lr_start
