; host_ahead.inc -- what an engine on Linux asks its host for when it needs pages of a mapped file that aren't in memory (ple_rows.inc): for gpu/vfio/plat.asm
; (plat_ahead), gpu/bm/linux/main.asm (host_ahead) and the x86-64 CPU engine.  Without an operating system there is no such file.
; HOST_AHEAD name: name(rdi = addresses, rsi = how many, edx = the bytes behind each) -> the kernel reads their pages from the disk, many side by
; side, and this waits for none.  Advice: no answer depends on it.  Keeps every register but rax, rcx and r11
%macro HOST_AHEAD 1
%1:
    push rbx
    push rbp
    push r12
    push r13
    push rdi
    push rsi
    push rdx
    mov rbx,rdi
    lea rbp,[rdi+rsi*8]
    mov r12d,edx
    mov r13,-1                          ; the page before
.l: cmp rbx,rbp
    jae .r
    mov rax,[rbx]
    add rbx,8
    mov rdi,rax
    and rdi,-4096
    lea rsi,[rax+r12]
    sub rsi,rdi
    cmp rdi,r13
    jne .ask
    cmp rsi,4096
    jbe .l
.ask:
    mov r13,rdi
    mov edx,3                           ; MADV_WILLNEED
    mov eax,28                          ; madvise
    syscall
    jmp .l
.r: pop rdx
    pop rsi
    pop rdi
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro
