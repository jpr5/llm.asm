; ============================================================================
; gpu/vfio/amd/sys.inc -- the Linux side of tie-amdvf: system calls, the log,
; time, files. No libc. Every log routine keeps every register but rflags, so
; the LOG macros can sit anywhere in the driver without disturbing it.
; ============================================================================
%define SYS_READ        0
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_MMAP        9
%define SYS_MUNMAP      11
%define SYS_IOCTL       16
%define SYS_PREAD64     17
%define SYS_PWRITE64    18
%define SYS_NANOSLEEP   35
%define SYS_CLOCK_GET   228
%define SYS_EXIT_GROUP  231
%define O_RDWR          2
%define PROT_RW         3
%define MAP_SHARED      1
%define MAP_PRIVATE     2
%define MAP_ANONYMOUS   0x20
%define CLOCK_MONOTONIC 1
%ifndef LOG_FD
%define LOG_FD          1               ; the log: stdout; 2 where that carries the worker's frames
%endif

; LOG "text"      -- the text, no newline
; LOGX value      -- the value in hex (any operand mov can take into rdi)
; LOGD value      -- the value in decimal
; LOGNL           -- newline
%macro LOG 1
    [section .rodata]
    %%s: db %1, 0
    __?SECT?__
    push rdi
    lea rdi,[%%s]
    call puts
    pop rdi
%endmacro
%macro LOGX 1
    push rdi
    mov rdi,%1
    call putx
    pop rdi
%endmacro
%macro LOGD 1
    push rdi
    mov rdi,%1
    call putd
    pop rdi
%endmacro
%macro LOGNL 0
    push rdi
    mov edi,10
    call putc
    pop rdi
%endmacro

section .text

; puts(rdi = NUL-terminated string) -> LOG_FD. Keeps all registers.
puts:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    mov rsi,rdi
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .w
    inc rdx
    jmp .len
.w:
    mov edi,LOG_FD
    mov eax,SYS_WRITE
    syscall
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; putc(dil). Keeps all registers.
putc:
    push rdi
    push rax
    push rcx
    push rdx
    push rsi
    push r11
    lea rsi,[rsp+40]            ; the saved rdi: its low byte is the character
    mov edx,1
    mov edi,LOG_FD
    mov eax,SYS_WRITE
    syscall
    pop r11
    pop rsi
    pop rdx
    pop rcx
    pop rax
    pop rdi
    ret

; putx(rdi): "0x" and 8 hex digits (16 when the value needs them). Keeps all registers.
putx:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,32
    mov rax,rdi
    mov ecx,8
    mov rdx,rax
    shr rdx,32
    jz .n
    mov ecx,16
.n:
    mov byte [rsp],'0'
    mov byte [rsp+1],'x'
    lea rsi,[rsp+rcx+1]         ; the last digit
    mov rdx,rcx
.d:
    mov r11,rax
    and r11d,15
    movzx r11d,byte [hexdig+r11]
    mov [rsi],r11b
    dec rsi
    shr rax,4
    dec rdx
    jnz .d
    lea rdx,[rcx+2]
    mov rsi,rsp
    mov edi,LOG_FD
    mov eax,SYS_WRITE
    syscall
    add rsp,32
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; putd(rdi): unsigned decimal. Keeps all registers.
putd:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,32
    mov rax,rdi
    lea rsi,[rsp+31]
    mov ecx,10
.d:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .d
    lea rdx,[rsp+31]
    sub rdx,rsi
    mov edi,LOG_FD
    mov eax,SYS_WRITE
    syscall
    add rsp,32
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

; now_us() -> rax: monotonic microseconds. Keeps all other registers.
now_us:
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,16
    mov edi,CLOCK_MONOTONIC
    mov rsi,rsp
    mov eax,SYS_CLOCK_GET
    syscall
    mov rax,[rsp+8]             ; ns
    xor edx,edx
    mov ecx,1000
    div rcx
    imul rcx,[rsp],1000000
    add rax,rcx
%ifdef CLOCK_FAST
    imul rax,rax,CLOCK_FAST     ; a test's clock, so many times as fast
%endif
    add rsp,16
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

; sleep_us(rdi): nanosleep. Keeps all registers but rax.
sleep_us:
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    sub rsp,16
    mov rax,rdi
    xor edx,edx
%ifdef CLOCK_FAST
    mov ecx,CLOCK_FAST
    div rcx
    xor edx,edx
%endif
    mov ecx,1000000
    div rcx
    mov [rsp],rax
    imul rdx,rdx,1000
    mov [rsp+8],rdx
    mov rdi,rsp
    xor esi,esi
    mov eax,SYS_NANOSLEEP
    syscall
    add rsp,16
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

; udelay(rdi): busy-wait rdi microseconds (short waits between register polls). Keeps all but rax.
udelay:
    push rbx
    push r12
    mov r12,rdi
    call now_us
    mov rbx,rax
.w:
    pause
    call now_us
    sub rax,rbx
    cmp rax,r12
    jb .w
    pop r12
    pop rbx
    ret

; file_read(rdi = path, rsi = dst, rdx = max bytes) -> rax = bytes read, or negative errno.
file_read:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13,rdx
    xor esi,esi                 ; O_RDONLY
    xor edx,edx
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .out
    mov rbx,rax
    xor r14d,r14d
.rd:
    mov rdi,rbx
    lea rsi,[r12+r14]
    mov rdx,r13
    sub rdx,r14
    jz .full
    mov eax,SYS_READ
    syscall
    test rax,rax
    js .err
    jz .done
    add r14,rax
    jmp .rd
.full:                          ; exactly max bytes: a longer file is an error
    mov rdi,rbx
    sub rsp,16
    mov rsi,rsp
    mov edx,1
    mov eax,SYS_READ
    syscall
    add rsp,16
    test rax,rax
    jz .done
    mov rax,-27                 ; EFBIG
    jmp .err
.done:
    mov rax,r14
.err:
    push rax
    mov rdi,rbx
    mov eax,SYS_CLOSE
    syscall
    pop rax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; file_write(rdi = path, rsi = src, rdx = bytes) -> rax = 0 or negative errno (create/truncate, 0644).
file_write:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    mov esi,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov edx,0o644
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .out
    mov rbx,rax
.wr:
    test r13,r13
    jz .ok
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r13
    mov eax,SYS_WRITE
    syscall
    test rax,rax
    js .cl
    add r12,rax
    sub r13,rax
    jmp .wr
.ok:
    xor eax,eax
.cl:
    push rax
    mov rdi,rbx
    mov eax,SYS_CLOSE
    syscall
    pop rax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; streq(rdi, rsi) -> eax 1 if the NUL-terminated strings are equal
streq:
    xor eax,eax
.c:
    mov cl,[rdi]
    cmp cl,[rsi]
    jne .no
    test cl,cl
    jz .yes
    inc rdi
    inc rsi
    jmp .c
.yes:
    mov eax,1
.no:
    ret

; strcpy2(rdi = dst, rsi = a, rdx = b, ecx = dst's bytes, 1 at least): dst = a then b, NUL-terminated.
; Longer than dst: dst is empty (no file has that name), and a line says so. Keeps rcx
strcpy2:
    push rdi
    push rcx
.a:
    mov al,[rsi]
    test al,al
    jz .b
    call .put
    inc rsi
    jmp .a
.b:
    mov al,[rdx]
    call .put
    inc rdx
    test al,al
    jnz .b
    pop rcx
    pop rdi
    ret
.put:
    dec ecx
    js .long
    mov [rdi],al
    inc rdi
    ret
.long:
    add rsp,8
    pop rcx
    pop rdi
    mov byte [rdi],0
    LOG "a path is too long"
    LOGNL
    ret

; getenv(rdi = "NAME=") -> rax = the value or 0 (g_envp from main)
getenv:
    push rbx
    push r12
    mov r12,rdi
    mov rbx,[g_envp]
.n:
    mov rsi,[rbx]
    test rsi,rsi
    jz .none
    mov rdi,r12
.cmp:
    mov al,[rdi]
    test al,al
    jz .hit
    cmp al,[rsi]
    jne .next
    inc rdi
    inc rsi
    jmp .cmp
.hit:
    mov rax,rsi
    jmp .out
.next:
    add rbx,8
    jmp .n
.none:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

section .rodata
hexdig: db "0123456789abcdef"
section .text
