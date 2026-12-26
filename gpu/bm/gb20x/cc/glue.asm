; ============================================================================
; gpu/bm/gb20x/cc/glue.asm -- between the Blackwell driver (a program of its
; own, gb20x_cc.inc) and the session with the card (gpu/cc/session): the calls
; of ST_TIE_CC, and what the session wants of the image: random numbers from the
; CPU, an end, and four functions of a C library.
; CC_NOW is the time that the certificates are held against. The clock would be
; the host's word, so it is a constant of the build.
; ============================================================================
bits 64
default rel
%ifndef CC_NOW
%define CC_NOW 1798000000               ; December 23, 2026
%endif
%define CC_ROOM 16384                   ; the session's state
%define CHANNEL_ROOM 4096
%define BUNDLE 124
%ifndef CC_FW
%error "CC_FW is 595 or 610: whose queue pages (gpu/firmware-cc-*.pins)"
%endif
%define DRIVER CC_FW

global cc_table, gpu_said, gpu_certificates, cc_random, cc_abort, memcpy, memmove, memset, memcmp, bcmp
extern cc_size, cc_queue_seal, cc_queue_pages, cc_queue_open, cc_memory_keys
extern cc_channel_size, cc_channel, cc_channel_seal, cc_channel_open, cc_channel_sign, cc_security_keys, cc_copy_keys, cc_report, cc_said, cc_certificates, kputs, plat_fatal, plat_alloc_low
%ifdef BMB_SIM
extern cc_open_test
%else
extern cc_open
%endif

section .text
; (rdi = how to carry a frame) -> 0, or an error
c_open:
    push rbx
    lea rax,[way]
    mov qword [rax],0
    mov [rax+8],rdi
    call cc_size
    cmp rax,CC_ROOM
    ja .room
    call cc_channel_size
    cmp rax,CHANNEL_ROOM
    ja .room
    lea rdi,[session]
    lea rsi,[way]
    mov edx,CC_NOW
%ifdef BMB_SIM                          ; the test's certificate in NVIDIA's place
    lea rcx,[anchor]
    mov r8d,anchor_end-anchor
    call cc_open_test
%else
    call cc_open
%endif
    test rax,rax
    js .r
    lea rdi,[session]
    lea rsi,[bundle]
    call cc_memory_keys
    lea rdi,[memory]
    lea rsi,[bundle]
    call cc_channel                     ; (wipes the bundle)
    xor eax,eax
.r: pop rbx
    ret
.room:
    lea rdi,[k_room]
    call kputs
    mov rax,-12
    pop rbx
    ret
; (message at +CC_HEAD, room, bytes) -> pages
c_seal:
    mov r8,rdx
    mov rcx,rsi
    mov rdx,rdi
    mov esi,DRIVER
    lea rdi,[session]
    jmp cc_queue_seal
c_pages:
    mov rsi,rdi
    mov edi,DRIVER
    jmp cc_queue_pages
; (pages, their bytes) -> bytes of the message at +CC_HEAD
c_unseal:
    mov rcx,rsi
    mov rdx,rdi
    mov esi,DRIVER
    lea rdi,[session]
    jmp cc_queue_open
; (bytes, count, tag)
c_mem_seal:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[memory]
    jmp cc_channel_seal
c_mem_open:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[memory]
    jmp cc_channel_open

; (IV mask, 56 bytes: IV in, IV out, nonce, as the channel's parameters have them) -> 0, or an error.
; The keys are those of a program's channel, as in the Go program that ran on a card.
c_sec_open:
    push rbx
    mov rbx,rsi
    mov rdx,rdi
    lea rdi,[session]
    xor esi,esi
    lea rcx,[bundle]
    call cc_security_keys
    test rax,rax
    js .r
    lea rsi,[bundle]
    mov rdi,rbx
    mov ecx,3
    rep movsd
    xor eax,eax                         ; it encrypts nothing for the CPU
    mov ecx,3
    rep stosd
    lea rsi,[bundle+56]
    mov ecx,8
    rep movsd
    lea rdi,[security]
    lea rsi,[bundle]
    call cc_channel
    xor eax,eax
.r: pop rbx
    ret
; (bytes, count, tag)
c_sec_seal:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[security]
    jmp cc_channel_seal
; (methods, bytes, 32 bytes for the signature)
c_sec_sign:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[security]
    jmp cc_channel_sign

; the next copy channel's keys: once for each that the firmware has given, in that order
c_copy_open:
    push rbx
    lea rdi,[session]
    lea rsi,[bundle]
    call cc_copy_keys
    lea rdi,[copier]
    lea rsi,[bundle]
    call cc_channel
    xor eax,eax
    pop rbx
    ret
; (bytes, count, tag)
c_copy_seal:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[copier]
    jmp cc_channel_seal
c_copy_unseal:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[copier]
    jmp cc_channel_open

; (nonce, room, its bytes) -> bytes of the card's signed report, or an error
c_report:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[session]
    jmp cc_report
; for the evidence (x86/baremetal/platform/google.asm): (room, its bytes) -> bytes, or an error. What the
; card signed when the session was opened; its two certificates
gpu_said:
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[session]
    jmp cc_said
gpu_certificates:
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[session]
    jmp cc_certificates

; cc_random(rdi = 32 bytes) -> rax = 0, or -1 without RDRAND or when it gives nothing
cc_random:
    push rbx
    mov r8,rdi
    mov eax,1
    cpuid
    bt ecx,30
    jnc .no
    xor edx,edx
.q: mov ecx,100
.t: rdrand rax
    jc .ok
    pause
    dec ecx
    jnz .t
.no:
    mov rax,-1
    pop rbx
    ret
.ok:
    mov [r8+rdx*8],rax
    inc edx
    cmp edx,4
    jb .q
    xor eax,eax
    pop rbx
    ret

cc_abort:
    and rsp,-16
    lea rdi,[k_abort]
    call kputs
    call plat_fatal
    ud2

memmove:
    mov rax,rdi
    mov rcx,rdx
    mov r8,rdi
    sub r8,rsi
    cmp r8,rdx                          ; the start of one within the other
    jb .back
    rep movsb
    ret
.back:
    lea rdi,[rdi+rdx-1]
    lea rsi,[rsi+rdx-1]
    std
    rep movsb
    cld
    ret
memcpy:
    mov rax,rdi
    mov rcx,rdx
    rep movsb
    ret
memset:
    mov r8,rdi
    mov eax,esi
    mov rcx,rdx
    rep stosb
    mov rax,r8
    ret
bcmp:
memcmp:
    xor eax,eax
    mov rcx,rdx
    test rcx,rcx
    jz .r
    repe cmpsb
    je .r
    movzx eax,byte [rdi-1]
    movzx ecx,byte [rsi-1]
    sub eax,ecx
.r: ret

section .rodata
k_room:     db "gpu: the session with the card needs more room than it has", 10, 0
k_abort:    db "gpu: the session with the card stopped at a mistake of its own", 10, 0
%ifdef BMB_SIM
anchor:     incbin CC_ANCHOR
anchor_end:
%endif

section .data
align 8
cc_table:   dq c_open, c_seal, c_pages, c_unseal, c_mem_seal, c_mem_open
            dq c_sec_open, c_sec_seal, c_sec_sign, c_copy_open, c_copy_seal, c_copy_unseal
            dq plat_alloc_low, c_report

section .bss
alignb 64
session:    resb CC_ROOM
memory:     resb CHANNEL_ROOM
alignb 64
security:   resb CHANNEL_ROOM
alignb 64
copier:     resb CHANNEL_ROOM
way:        resq 2
bundle:     resb BUNDLE
