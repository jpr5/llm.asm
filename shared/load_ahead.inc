; load_ahead.inc -- a model's file that comes from a disk while it is loaded (transformer.asm ld_linux_read, ld_linux_view): read as the engine asks for it, it
; comes 128 KiB at a time, each waited for, and the disk rests while weights are converted.  So once three large pieces in a row were slow, what is
; read next is asked for LD_FAR ahead, LD_STEP at a time (of more in one call the kernel reads no more than the disk's read-ahead), and nothing twice: the
; engine reads a layer's tensors in another order than the file has them.  aarch64/load_ahead.inc is the same for ARM64.  Needs ple_rows.inc
%define LD_STEP     (1 << 17)
%define LD_PIECE    (1 << 22)               ; the most that one pread takes
%define LD_LARGE    (1 << 20)               ; a piece whose time says something
%define LD_FAR      (1 << 24)
%define LD_UNIT     20                      ; asked for in pieces of 1 MiB, a bit for each; past LD_UNITS of them the bits are used again
%define LD_UNITS    (1 << 19)
%define LD_SLOWS    3

; ld_ahead(rdi = file, rsi = offset in it, rdx = bytes that are about to be read, rcx = the offset in the model, whose files may be several).
; Keeps rdi; clobbers rax, rcx, rdx, rsi, r8 .. r11
ld_ahead:
    cmp     dword [rel ld_cold], LD_SLOWS
    jb      .r
    push    rbx
    push    rbp
    mov     r8, rsi
    sub     r8, rcx                     ; from a place in the model to one in the file
    lea     rbx, [rcx + rdx + LD_FAR]
    shr     rbx, LD_UNIT                ; the last piece
    mov     rbp, rcx
    shr     rbp, LD_UNIT
.unit:
    mov     eax, ebp
    and     eax, LD_UNITS - 1
    lea     rcx, [rel ld_asked]
    bts     [rcx], eax
    jc      .next
    mov     rsi, rbp
    shl     rsi, LD_UNIT
    add     rsi, r8
    jns     .from
    xor     esi, esi                    ; (a file that begins in the middle of it)
.from:
    mov     r9d, (1 << LD_UNIT) / LD_STEP
.step:
    mov     edx, LD_STEP
    mov     r10d, POSIX_FADV_WILLNEED   ; (advice: its answer does not matter)
    mov     eax, SYS_fadvise64
    syscall
    add     rsi, LD_STEP
    dec     r9d
    jnz     .step
.next:
    inc     rbp
    cmp     rbp, rbx
    jbe     .unit
    pop     rbp
    pop     rbx
.r:
    ret

; ld_took(rax = the TSC's steps for a large piece, rdx = so many are slow).  Clobbers rcx
ld_took:
    mov     ecx, [rel ld_cold]
    cmp     ecx, LD_SLOWS
    jae     .r
    inc     ecx
    cmp     rax, rdx
    jae     .put
    xor     ecx, ecx
.put:
    mov     [rel ld_cold], ecx
.r:
    ret

section .bss
alignb 8
ld_asked:   resb LD_UNITS / 8           ; a bit for each piece that has been asked for
ld_cold:    resd 1                      ; so many large pieces in a row came from the disk; LD_SLOWS: all that is read is asked for ahead
section .text
