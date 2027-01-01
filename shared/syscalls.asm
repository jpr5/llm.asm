; ============================================================================
; syscalls.asm — Raw Linux x86-64 syscall wrappers & tiny formatting helpers
; Zero libc, zero external libraries.
; ============================================================================

bits 64
default rel

%include "constants.inc"

section .text

global sys_openat_ro
global sys_openat_wr
global wr_note
global sys_close
global sys_fstat
global sys_mmap_file
global sys_mmap_anon
%if SPLIT
global g_map_must
%endif
global sys_munmap
global sys_write_all
global sys_clock_ns
global sys_clock_real_s
global sys_exit_group
%ifndef BARE_METAL
global sys_detect_cpus
%endif
global str_len
global str_eq
global parse_u64
global parse_f32
global write_cstr
global write_u64
global write_f64_2dp

; ----------------------------------------------------------------------------
; int64 sys_openat_ro(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------
sys_openat_ro:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    xor     edx, edx            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_openat_wr(const char *path)
; rdi = path -> rax = fd (or negative errno)
; ----------------------------------------------------------------------------
sys_openat_wr:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     edx, O_WRONLY_CREAT_TR
    mov     r10d, MODE_0644
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      wr_note
    ret

; wr_note: output that was asked for isn't there (rax = -errno, kept). The first time is written down, and
; sys_exit_group says so instead of ending with 0: no caller has to look, and none can forget to.
wr_note:
    cmp     qword [rel wr_err], 0
    jne     .ret
    mov     [rel wr_err], rax
.ret:
    ret

; ----------------------------------------------------------------------------
; int64 sys_close(int fd)
; ----------------------------------------------------------------------------
sys_close:
    mov     eax, SYS_close
    syscall
    cmp     rax, -5             ; EIO, ENOSPC, EDQUOT: some file systems say only here that a write failed
    je      wr_note
    cmp     rax, -28
    je      wr_note
    cmp     rax, -122
    je      wr_note
    ret

; ----------------------------------------------------------------------------
; int64 sys_fstat(int fd, void *statbuf)
; ----------------------------------------------------------------------------
sys_fstat:
    mov     eax, SYS_fstat
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_file(uint64 size, int fd)
; rdi = size, rsi = fd -> rax = mapped addr (or negative errno)
; ----------------------------------------------------------------------------
sys_mmap_file:
    mov     r8, rsi             ; fd
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
    ret

; ----------------------------------------------------------------------------
; void *sys_mmap_anon(uint64 size)
; rdi = size -> rax = mapped addr (zeroed, page-aligned)
; ----------------------------------------------------------------------------
sys_mmap_anon:
%ifdef BUF_FENCE                ; (make test-fence: what is written or read past the end ends the engine)
    push    rdi
    add     rdi, 8191           ; whole pages, and one more that nothing may touch
    and     rdi, -4096
    push    rdi
    call    .map
    pop     rsi
    pop     rdi
    test    rax, rax
    js      .fence_ret
    push    rax
    push    rdi
    lea     rdi, [rax + rsi - 4096]
    mov     esi, 4096
    xor     edx, edx            ; PROT_NONE
    mov     eax, 10             ; mprotect
    syscall
    pop     rdi
    pop     rax
    neg     rdi                 ; the end as near to that page as 64 bytes allow
    and     edi, 4095 & -64
    add     rax, rdi
.fence_ret:
    ret
.map:
%endif
    mov     rsi, rdi            ; length
    xor     edi, edi            ; addr = NULL
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1              ; fd = -1
    xor     r9d, r9d            ; offset = 0
    mov     eax, SYS_mmap
    syscall
%if SPLIT
    cmp     rax, -4096
    jbe     .there
    cmp     qword [rel g_map_must], 0
    jne     .must
.there:
%endif
    ret
%if SPLIT
; One machine of a split model that goes another way for want of memory leaves the others waiting for it: once they compute, it ends, and
; they with it.  g_map_must isn't 0 from then on
.must:
    mov     edi, 2
    lea     rsi, [rel map_msg]
    call    write_cstr
    mov     edi, 1
    jmp     sys_exit_group
%endif

; ----------------------------------------------------------------------------
; int64 sys_munmap(void *addr, uint64 size)
; ----------------------------------------------------------------------------
sys_munmap:
%ifdef BUF_FENCE                ; (the block's own pages; the one behind them stays, for a file's block has none, and there it is another's)
    lea     rsi, [rdi + rsi + 4095]
    and     rsi, -4096
    and     rdi, -4096
    sub     rsi, rdi
%endif
    mov     eax, SYS_munmap
    syscall
    ret

; ----------------------------------------------------------------------------
; int64 sys_write_all(int fd, const void *buf, uint64 len)
; Handles partial writes reliably. Returns 0 on success, <0 on error (and the run ends with an error then, whoever
; doesn't look: wr_note; stderr's own aside).
; ----------------------------------------------------------------------------
sys_write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi            ; fd
    mov     r12, rsi            ; buf
    mov     r13, rdx            ; remaining
.loop:
    test    r13, r13
    jz      .done
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_write
    syscall
    cmp     rax, -4             ; EINTR
    je      .loop
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .loop
.done:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    test    rax, rax
    jnz     .errno
    mov     rax, -5             ; (nothing written and no reason: EIO)
.errno:
    cmp     ebx, 2
    je      .err_ret
    call    wr_note
.err_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_ns(void)
; Returns CLOCK_MONOTONIC time in nanoseconds.
; ----------------------------------------------------------------------------
sys_clock_ns:
    sub     rsp, 24             ; struct timespec { int64 tv_sec; int64 tv_nsec; }
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [rsp]          ; tv_sec
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]      ; + tv_nsec
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; uint64 sys_clock_real_s(void)
; Returns CLOCK_REALTIME seconds since 1970, 0 if the call fails.
; ----------------------------------------------------------------------------
sys_clock_real_s:
    sub     rsp, 24
    xor     edi, edi            ; CLOCK_REALTIME
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    test    rax, rax
    mov     rax, [rsp]
    jz      .ok
    xor     eax, eax
.ok:
    test    rax, rax
    jns     .ret
    xor     eax, eax
.ret:
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; void sys_exit_group(int code)
; 0 only if all that was to be written was written (wr_note)
; ----------------------------------------------------------------------------
sys_exit_group:
    test    edi, edi
    jnz     .end
    cmp     qword [rel wr_err], 0
    je      .end
    mov     edi, 2
    lea     rsi, [rel wr_msg]
    mov     edx, wr_msg_e - wr_msg
    call    sys_write_all
    mov     edi, 2
    mov     rsi, [rel wr_err]
    neg     rsi
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel wr_msg2]
    mov     edx, 2
    call    sys_write_all
    mov     edi, 1
.end:
    mov     eax, SYS_exit_group
    syscall
    hlt

%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; uint64 sys_detect_cpus(void)
; Queries Linux sched_getaffinity and counts allowed CPUs.
; Returns >= 1 in rax (falls back to 1 on error).
; ----------------------------------------------------------------------------
sys_detect_cpus:
    sub     rsp, CPUMASK_BYTES + 8      ; (16B aligned)
    xor     edi, edi                    ; pid = 0 (calling thread)
    mov     esi, CPUMASK_BYTES
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .fallback
    xor     ecx, ecx                    ; cpu count
    xor     r8d, r8d                    ; byte index
.byte_lp:
    cmp     r8, rax
    jae     .cnt_done
    movzx   edx, byte [rsp + r8]
.bit_lp:
    test    edx, edx
    jz      .bit_next
    lea     r9d, [edx - 1]
    and     edx, r9d
    inc     ecx
    jmp     .bit_lp
.bit_next:
    inc     r8
    jmp     .byte_lp

.cnt_done:
    test    ecx, ecx
    jz      .fallback
    mov     eax, ecx
    add     rsp, CPUMASK_BYTES + 8
    ret

.fallback:
    mov     eax, 1
    add     rsp, CPUMASK_BYTES + 8
    ret
%endif

; ----------------------------------------------------------------------------
; uint64 str_len(const char *s)
; ----------------------------------------------------------------------------
str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .ret
    inc     rax
    jmp     .lp
.ret:
    ret

; ----------------------------------------------------------------------------
; int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
; ----------------------------------------------------------------------------
str_eq:
.lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     al, dl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rdi
    inc     rsi
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 parse_u64(const char *s)
; Parses unsigned decimal integer until non-digit.
; ----------------------------------------------------------------------------
parse_u64:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rdx
    inc     rdi
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; float parse_f32(const char *s) -> xmm0
; Parses simple decimal float like "0.0", "0.6", "0.95", "1.25".
; ----------------------------------------------------------------------------
parse_f32:
    vxorps  xmm0, xmm0, xmm0    ; integer + frac accumulator (in double)
    vmovsd  xmm1, [rel d_ten]
    xor     ecx, ecx            ; sign flag
    cmp     byte [rdi], '-'
    jne     .int_lp
    mov     ecx, 1
    inc     rdi
.int_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .check_dot
    vmulsd  xmm0, xmm0, xmm1
    vcvtsi2sd xmm2, xmm2, eax
    vaddsd  xmm0, xmm0, xmm2
    inc     rdi
    jmp     .int_lp
.check_dot:
    cmp     byte [rdi], '.'
    jne     .finish
    inc     rdi
    vmovsd  xmm3, [rel d_tenth] ; weight = 0.1
.frac_lp:
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .finish
    vcvtsi2sd xmm2, xmm2, eax
    vmulsd  xmm2, xmm2, xmm3
    vaddsd  xmm0, xmm0, xmm2
    vmulsd  xmm3, xmm3, [rel d_tenth]
    inc     rdi
    jmp     .frac_lp
.finish:
    test    ecx, ecx
    jz      .to_f32
    vxorpd  xmm0, xmm0, [rel d_signbit]
.to_f32:
    vcvtsd2ss xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void write_cstr(int fd, const char *s)
; ----------------------------------------------------------------------------
write_cstr:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, rsi
    call    str_len
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, rax
    call    sys_write_all
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_u64(int fd, uint64 val)
; ----------------------------------------------------------------------------
write_u64:
    push    rbx
    sub     rsp, 32
    mov     ebx, edi            ; fd
    mov     rax, rsi            ; val
    lea     rcx, [rsp + 31]     ; write backwards
    mov     r8, rcx             ; end ptr
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     edi, ebx
    mov     rsi, rcx
    mov     rdx, r8
    sub     rdx, rcx
    call    sys_write_all
    add     rsp, 32
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void write_f64_2dp(int fd, double val)
; Formats non-negative double with 2 decimal places (e.g., "123.45").
; ----------------------------------------------------------------------------
write_f64_2dp:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0        ; scaled integer (val * 100)
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx                 ; rax = int part, rdx = frac (0..99)
    mov     r12, rdx            ; save frac
    mov     edi, ebx
    mov     rsi, rax
    call    write_u64
    ; Write ".XX"
    mov     byte [rsp], '.'
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx                 ; rax = tens, rdx = ones
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, 3
    call    sys_write_all
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

section .data
align 8
wr_err:     dq 0                ; the first write that failed: -errno
%if SPLIT
g_map_must: dq 0                ; sys_mmap_anon: no memory is the end
%endif

section .rodata
wr_msg:     db "error: what this run was to write is cut short or missing: writing failed (errno "
wr_msg_e:
wr_msg2:    db ")", 10
%if SPLIT
map_msg:    db "error: --split: no memory for what a request needs, so this machine ends, and the others with it; the answer cannot be finished", 10, 0
%endif
align 16
d_ten:      dq 10.0
d_tenth:    dq 0.1
d_100:      dq 100.0
d_half:     dq 0.5
d_signbit:  dq 0x8000000000000000, 0
