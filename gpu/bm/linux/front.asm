; ============================================================================
; gpu/bm/linux/front.asm -- the GPU engine's front end (gpu/bm/front.asm) as a
; Linux program, for its test (gpu/vfio/front_test.py): the no-OS image's
; conversations as token ids, without a GPU or an image to boot.
;   front MODEL.gguf   writes a u32, FI_THINK, then what READY says of the chat template (fe_ready), its bytes
;       (u32) in front of it; then on stdin, any number of
;       {u32 messages, u32 think, messages x {u32 role (0 system, 1 user,
;       2 assistant), u32 bytes, text}}
;   and on stdout for each: {i32 ids, or -1 (too long), -2 (refused)}, ids
; ============================================================================
bits 64
default rel
%include "front.inc"
%define ROOM            65536
%define MAX_MSGS        256
%define TEXT_MAX        (4 << 20)

extern fe_base, fe_q35
global _start, plat_alloc, plat_unix_time

section .text
_start:
    mov rbx,[rsp+16]                    ; the file
    and rsp,-16
    mov rdi,rbx
    xor esi,esi
    mov eax,2                           ; open
    syscall
    test rax,rax
    js .bad
    mov r12,rax
    mov rdi,rax
    lea rsi,[rel stat]
    mov eax,5                           ; fstat
    syscall
    mov r13,[rel stat+48]
    xor edi,edi
    mov rsi,r13
    mov edx,1
    mov r10d,2                          ; private
    mov r8,r12
    xor r9d,r9d
    mov eax,9                           ; mmap
    syscall
    mov r12,rax
    lea rbx,[rel fe_base]
    mov rdi,r12
    mov rsi,r13
    xor edx,edx
    xor ecx,ecx
    call [rbx+FE_INIT]
    test rax,rax
    jz .ready
    lea rbx,[rel fe_q35]
    mov rdi,r12
    mov rsi,r13
    xor edx,edx
    xor ecx,ecx
    call [rbx+FE_INIT]
    test rax,rax
    jz .ready
    mov rsi,rax
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .say
    inc edx
    jmp .len
.say:
    mov edi,2
    mov eax,1
    syscall
.bad:
    mov edi,1
    mov eax,231
    syscall
.ready:
    mov edi,ROOM                        ; its buffers, for a context of so many ids, as the engine asks for them
    xor esi,esi
    call [rbx+FE_ROOM]
    test rax,rax
    jz .bad
    mov rsi,[rbx+FE_DATA]
    add rsi,FI_THINK
    mov edx,4
    mov edi,1
    mov eax,1
    syscall
    lea rdi,[rel told+4]
    call [rbx+FE_READY]
    mov [rel told],eax
    lea edx,[rax+4]
    lea rsi,[rel told]
    mov edi,1
    mov eax,1
    syscall
.conv:
    lea rdi,[rel head]
    mov esi,8
    call get
    jc .end
    cmp dword [rel head],MAX_MSGS       ; (what there is room for)
    ja .bad
    xor r12d,r12d
    lea r13,[rel text]
.m: cmp r12d,[rel head]
    jae .run
    lea rdi,[rel mhead]
    mov esi,8
    call get
    jc .bad
    imul r14d,r12d,24
    lea rax,[rel msgs]
    add r14,rax
    mov eax,[rel mhead]
    mov [r14],rax
    mov [r14+8],r13
    mov esi,[rel mhead+4]
    mov [r14+16],rsi
    mov rdi,r13
    add r13,rsi
    lea rax,[rel text+TEXT_MAX]
    cmp r13,rax
    ja .bad
    call get
    jc .bad
    inc r12d
    jmp .m
.run:
    lea rdi,[rel msgs]
    mov esi,[rel head]
    lea rdx,[rel ids]
    mov ecx,ROOM
    mov r8d,[rel head+4]
    xor r9d,r9d
    call [rbx+FE_CHAT]
    mov [rel count],eax
    xor edx,edx
    test eax,eax
    cmovns edx,eax
    lea rdx,[rdx*4+4]
    lea rsi,[rel count]
    mov edi,1
    mov eax,1
    syscall
    jmp .conv
.end:
    xor edi,edi
    mov eax,231
    syscall

; get(rdi, rsi): that many bytes of stdin; CF: it ended
get:
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
.l: test r12,r12
    jz .ok
    xor edi,edi
    mov rsi,rbx
    mov rdx,r12
    xor eax,eax
    syscall
    test rax,rax
    jle .no
    add rbx,rax
    sub r12,rax
    jmp .l
.ok:
    clc
    jmp .r
.no:
    stc
.r: pop r12
    pop rbx
    ret

plat_unix_time:                         ; -> rax = seconds since 1970
    push rdi
    push rsi
    sub rsp,16
    xor edi,edi                         ; CLOCK_REALTIME
    mov rsi,rsp
    mov eax,228                         ; clock_gettime
    syscall
    mov rax,[rsp]
    add rsp,16
    pop rsi
    pop rdi
    ret

plat_alloc:                             ; (rdi = bytes) -> zeroed memory
    mov rsi,rdi
    xor edi,edi
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    ret

section .bss
told:           resb 64                 ; the bytes, and at most ten numbers
stat:   resb 144
head:   resd 2
mhead:  resd 2
msgs:   resb MAX_MSGS * 24
count:  resd 1
ids:    resd ROOM
text:   resb TEXT_MAX
