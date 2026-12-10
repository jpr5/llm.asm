; ============================================================================
; hv_ic.asm -- the Hyper-V shutdown channel: how a stop or restart request
; reaches a Hyper-V (Azure) guest. A generation 2 VM has no ACPI power
; button; the host sends a message on a small VMBus channel and the guest
; answers it.
;
; A port of aarch64/baremetal/platform/hv_ic.s, which carries the references
; ([linux] drivers/hv/hv_util.c, channel_mgmt.c) and the message layouts:
; NEGOTIATE answered with framework 3.0 (else 1.0) and message 3.2, 3.1, 3.0
; or 1.0; SHUTDOWN flags 0 and 1 ask for power-off, 2 and 3 for a restart.
;
; The confidential VM image (BM_CVM) differs in three ways, for an Azure
; confidential VM, where the shutdown channel opened at start was seen to
; negotiate and then never carry the stop request:
;   - every offered channel of the shutdown type is opened (up to IC_MAX),
;     not only the first, and each is polled;
;   - channel messages that arrive after start are read on every poll: a
;     channel of the shutdown type offered then is opened, and when the host
;     rescinds one of ours it is dropped and its relid released ([linux]
;     vmbus_onoffer_rescind, vmbus_release_relid), so a channel the host (or
;     the paravisor) takes back and offers again is followed;
;   - each channel opened says so on the console, and with trace=1 every
;     message on the shutdown channels is shown (type, and the flags of a
;     shutdown request).
; ============================================================================

%include "bm.inc"
%include "hv.inc"

%define IC_RING_PAGES   4
%define IC_BUF          4096
%define IC_HDR          28
%define HV_E_FAIL       0x80004005

%define IC_MAX          4               ; BM_CVM: shutdown channels followed
%define MSG_OFFER       1
%define MSG_RESCIND     2
%define MSG_BYTES       240

extern vmbus_init, vmbus_find, vmbus_open, vmbus_write, vmbus_peek, vmbus_next
%ifdef BM_CVM
extern vmbus_late, vmbus_offer_at, vmbus_release, k_memeq, kputs, kputu, cfg_num, g_cfg
%endif

section .text
global hv_ic_init, hv_ic_poll

%ifdef BM_CVM
; hv_ic_init() -> rax = 0 when at least one shutdown channel is open
hv_ic_init:
    ENTER   0
    call    vmbus_init
    test    rax, rax
    jnz     .no
    lea     rax, [rel g_cfg]
    mov     rdi, [rax + CFG_TRACE]
    call    cfg_num
    mov     [rel g_ic_trace], rax
    xor     r12d, r12d                  ; offer index
.l: mov     edi, r12d
    call    vmbus_offer_at
    test    rax, rax
    jz      .done
    mov     rdi, rax
    call    ic_try
    inc     r12d
    jmp     .l
.done:
    cmp     qword [rel g_ic_n], 0
    je      .no
    xor     eax, eax
    LEAVE   0
.no:
    mov     eax, 1
    LEAVE   0

; ic_try(rdi = offer) -> rax = 1 when it is a primary channel of the shutdown
; type, not open yet, and is now open in a free slot
ic_try:
    ENTER   0
    mov     r12, rdi
    cmp     dword [r12 + OF_SUB], 0
    jne     .no
    lea     rsi, [rel ic_guid]
    mov     edx, 16
    call    k_memeq
    test    rax, rax
    jz      .no
    mov     r13, -1                     ; first free slot
    xor     ebx, ebx
.s: cmp     ebx, IC_MAX
    jae     .pick
    imul    rax, rbx, CH_SIZE
    lea     rcx, [rel g_ics]
    add     rax, rcx
    lea     rdx, [rel g_ic_on]
    cmp     qword [rdx + rbx * 8], 0
    jne     .used
    test    r13, r13
    jns     .n
    mov     r13, rax
    mov     r14, rbx
    jmp     .n
.used:
    mov     ecx, [r12 + OF_RELID]
    cmp     [rax + CH_RELID], rcx       ; this channel is open already
    je      .no
.n: inc     ebx
    jmp     .s
.pick:
    test    r13, r13
    js      .no
    mov     rdi, r13
    mov     rsi, r12
    mov     edx, IC_RING_PAGES
    mov     ecx, IC_RING_PAGES
    call    vmbus_open
    test    rax, rax
    jnz     .fail
    lea     rdx, [rel g_ic_on]
    mov     qword [rdx + r14 * 8], 1
    inc     qword [rel g_ic_n]
    KPUTS   "hv_ic: shutdown channel open, relid "
    mov     edi, [r12 + OF_RELID]
    call    kputu
    KPUTS   `\n`
    mov     eax, 1
    LEAVE   0
.fail:
    KPUTS   "hv_ic: shutdown channel relid "
    mov     edi, [r12 + OF_RELID]
    call    kputu
    KPUTS   ` did not open\n`
.no:
    xor     eax, eax
    LEAVE   0

; ic_rescind(edi = child relid): the host took that channel back. One of ours
; is dropped and the relid released; any other is only reported.
ic_rescind:
    ENTER   0
    mov     r12d, edi
    xor     ebx, ebx
    xor     r13d, r13d                  ; ours?
.s: cmp     ebx, IC_MAX
    jae     .d
    lea     rdx, [rel g_ic_on]
    cmp     qword [rdx + rbx * 8], 0
    je      .n
    imul    rax, rbx, CH_SIZE
    lea     rcx, [rel g_ics]
    cmp     [rcx + rax + CH_RELID], r12
    jne     .n
    lea     rdx, [rel g_ic_on]
    mov     qword [rdx + rbx * 8], 0
    dec     qword [rel g_ic_n]
    mov     r13d, 1
.n: inc     ebx
    jmp     .s
.d: test    r13d, r13d
    jz      .other
    KPUTS   "hv_ic: shutdown channel relid "
    mov     edi, r12d
    call    kputu
    KPUTS   ` rescinded, released\n`
    mov     edi, r12d
    call    vmbus_release
    LEAVE   0
.other:
    KPUTS   "vmbus: channel "
    mov     edi, r12d
    call    kputu
    KPUTS   ` rescinded by the host\n`
    LEAVE   0
%else
; hv_ic_init() -> rax = 0 when the shutdown channel is open
hv_ic_init:
    sub     rsp, 8
    call    vmbus_init
    test    rax, rax
    jnz     .no
    lea     rdi, [rel ic_guid]
    call    vmbus_find
    test    rax, rax
    jz      .no
    mov     rsi, rax
    lea     rdi, [rel g_ic]
    mov     edx, IC_RING_PAGES
    mov     ecx, IC_RING_PAGES
    call    vmbus_open
    test    rax, rax
    jnz     .no
    mov     qword [rel g_ic_open], 1
    xor     eax, eax
    add     rsp, 8
    ret
.no:
    mov     eax, 1
    add     rsp, 8
    ret
%endif

; ic_pick(rdi = versions offered, rsi = how many, rdx = versions wanted, best
; first, ending in 0; each a u32 {u16 major, u16 minor}) -> eax = the first
; wanted one that is offered, or 0
ic_pick:
.w: mov     eax, [rdx]
    add     rdx, 4
    test    eax, eax
    jz      .r
    xor     ecx, ecx
.o: cmp     rcx, rsi
    jae     .w
    cmp     [rdi + rcx * 4], eax
    je      .r
    inc     rcx
    jmp     .o
.r: ret

; hv_ic_poll() -> rax = 0 nothing asked, 1 power off, 2 restart. Answers
; whatever the host has sent.
%ifdef BM_CVM
hv_ic_poll:
    ENTER   0
    xor     ebp, ebp                    ; result: the first request counts
    mov     r14d, 4                     ; channel messages per call
.m: lea     rdi, [rel g_ic_msg]
    call    vmbus_late
    test    eax, eax
    jz      .chans
    cmp     eax, MSG_RESCIND
    je      .resc
    cmp     eax, MSG_OFFER
    jne     .mn
    test    rdx, rdx
    jz      .mn
    mov     rdi, rdx
    call    ic_try
    jmp     .mn
.resc:
    mov     edi, [rel g_ic_msg + 8]     ; child_relid
    call    ic_rescind
.mn:
    dec     r14d
    jnz     .m
.chans:
    xor     ebx, ebx
.c: cmp     ebx, IC_MAX
    jae     .r
    lea     rdx, [rel g_ic_on]
    cmp     qword [rdx + rbx * 8], 0
    je      .cn
    imul    rdi, rbx, CH_SIZE
    lea     rax, [rel g_ics]
    add     rdi, rax
    call    ic_chan_poll
    test    rbp, rbp
    jnz     .cn
    mov     rbp, rax
.cn:
    inc     ebx
    jmp     .c
.r: mov     rax, rbp
    LEAVE   0

; ic_trace(rdi = channel, esi = message type, edx = flags or -1), trace=1 only
ic_trace:
    cmp     qword [rel g_ic_trace], 0
    je      .r
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    KPUTS   "hv_ic: relid "
    mov     rdi, [rbx + CH_RELID]
    call    kputu
    KPUTS   " message "
    mov     edi, r12d
    call    kputu
    cmp     r13d, -1
    je      .e
    KPUTS   " flags "
    mov     edi, r13d
    call    kputu
.e: KPUTS   `\n`
    pop     r13
    pop     r12
    pop     rbx
.r: ret

; ic_chan_poll(rdi = channel) -> rax as hv_ic_poll, for that channel
ic_chan_poll:
%else
hv_ic_poll:
%endif
    ENTER   32
    xor     ebp, ebp                    ; result
%ifdef BM_CVM
    mov     r12, rdi
%else
    cmp     qword [rel g_ic_open], 0
    je      .ret
    lea     r12, [rel g_ic]
%endif
    lea     r13, [rel g_ic_buf]
    mov     r15d, 4                     ; packets per call
.next:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, IC_BUF
    call    vmbus_peek
    test    rax, rax
    jz      .ret
    mov     r14, rax
    cmp     word [r13], PKT_INBAND
    jne     .drop
    cmp     r14, IC_BUF
    ja      .drop
    movzx   ebx, word [r13 + 2]
    shl     rbx, 3                      ; where the message starts
    cmp     rbx, 16
    jb      .drop
    mov     rax, [r13 + 8]              ; the request's transaction id
    mov     [rsp + 24], rax
    lea     rax, [rbx + IC_HDR]
    cmp     rax, r14
    ja      .drop
    sub     r14, rbx                    ; its length
    add     rbx, r13                    ; the message
%ifdef BM_CVM
    mov     rdi, r12
    movzx   esi, word [rbx + 12]
    mov     edx, -1
    cmp     esi, 3
    jne     .t
    cmp     r14, IC_HDR + 12
    jb      .t
    mov     edx, [rbx + IC_HDR + 8]
.t: call    ic_trace
%endif
    movzx   eax, word [rbx + 12]        ; icmsgtype
    test    eax, eax
    jz      .nego
    cmp     eax, 3
    jne     .bad
    cmp     r14, IC_HDR + 12
    jb      .bad
    mov     eax, [rbx + IC_HDR + 8]     ; flags
    cmp     eax, 3
    ja      .bad
    mov     dword [rbx + 20], 0         ; status: accepted
    mov     ecx, 1
    cmp     eax, 2
    jb      .f
    mov     ecx, 2
.f: test    rbp, rbp                    ; the first request counts
    jnz     .send
    mov     rbp, rcx
    jmp     .send
.nego:
    cmp     r14, IC_HDR + 16
    jb      .bad
    movzx   eax, word [rbx + IC_HDR]    ; framework versions
    movzx   ecx, word [rbx + IC_HDR + 2] ; message versions
    lea     rdx, [rax + rcx]
    shl     rdx, 2
    add     rdx, IC_HDR + 8
    cmp     rdx, r14
    ja      .bad
    mov     [rsp], rax
    mov     [rsp + 8], rcx
    lea     rdi, [rbx + IC_HDR + 8]
    mov     rsi, rax
    lea     rdx, [rel ic_fw]
    call    ic_pick
    mov     [rsp + 16], eax
    mov     rax, [rsp]
    lea     rdi, [rbx + IC_HDR + 8 + rax * 4]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel ic_sd]
    call    ic_pick
    mov     ecx, [rsp + 16]
    mov     word [rbx + 18], 0x10       ; icmsgsize
    xor     edx, edx                    ; 1: both found
    test    ecx, ecx
    jz      .nb
    test    eax, eax
    setnz   dl
.nb:
    mov     [rbx + IC_HDR], dx
    mov     [rbx + IC_HDR + 2], dx
    mov     [rbx + IC_HDR + 8], ecx
    mov     [rbx + IC_HDR + 12], eax
    jmp     .send
.bad:
    mov     dword [rbx + 20], HV_E_FAIL
.send:
    mov     byte [rbx + 25], 5          ; transaction | response
    lea     rsi, [rbx - 16]             ; the descriptor of the answer in front
    mov     word [rsi], PKT_INBAND
    mov     word [rsi + 2], 2
    lea     rax, [r14 + 16 + 7]
    shr     rax, 3
    mov     [rsi + 4], ax
    mov     word [rsi + 6], 0
    mov     rax, [rsp + 24]
    mov     [rsi + 8], rax
    mov     rdi, r12
    mov     edx, 16
    mov     rcx, rbx
    mov     r8, r14
    call    vmbus_write
.drop:
    mov     rdi, r12
    call    vmbus_next
    dec     r15d
    jnz     .next
.ret:
    mov     rax, rbp
    LEAVE   32

section .rodata
align 4
; interface type 0e0b6031-5213-4934-818b-38d90ced39db ([linux] HV_SHUTDOWN_GUID)
ic_guid:        db 0x31, 0x60, 0x0b, 0x0e, 0x13, 0x52, 0x34, 0x49
                db 0x81, 0x8b, 0x38, 0xd9, 0x0c, 0xed, 0x39, 0xdb
ic_fw:          dd 0x00000003, 0x00000001, 0         ; 3.0, 1.0 (major in the low half)
ic_sd:          dd 0x00020003, 0x00010003, 0x00000003, 0x00000001, 0

section .bss
alignb 8
%ifdef BM_CVM
g_ics:          resb CH_SIZE * IC_MAX   ; the shutdown channels
g_ic_on:        resq IC_MAX             ; 1: that slot's channel is open
g_ic_n:         resq 1
g_ic_trace:     resq 1
g_ic_msg:       resb MSG_BYTES          ; a channel message after start
%else
g_ic_open:      resq 1
g_ic:           resb CH_SIZE
%endif
g_ic_buf:       resb IC_BUF
