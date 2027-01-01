; ============================================================================
; gpu/vfio/cpuparts.asm -- a model whose guessing layer lies in a file of its own (--mtp), as one file, for worker.asm: the CPU
; engine's own reader of a model in several files (shared/parts.inc, parts_mtp.inc: what the files say, whether they belong together,
; and one front with all of their tensors' entries), and then the pages of each file in one range of addresses behind that
; front, so that nothing is copied and the engine sees one mapped file.  gpu/metal/cpuparts.s is the same for the Mac.
;
;   parts_open(rdi = path, esi = its descriptor, rdx = its size) -> rax 0, rdx the one file's size; or rax an error line
;   parts_map(rdi = the one file's size, esi = MAP_POPULATE or 0: for the model's own files) -> rax where it is mapped, to be read; or 0:
;       no memory.  Closes the files but the first
; ============================================================================
bits 64
default rel
%define QWEN35 1                        ; (the families that have such a file)
%define PART_STEP       4096            ; a page
%define GMM_ON          0               ; Gemma 4's small model that guesses: the GPU engines don't have it, and say so
%define GMM_UNREAD      1
%include "constants.inc"
%include "model_gate.inc"
%ifndef PROT_WRITE
%define PROT_WRITE      2
%endif
%define FIXED           0x10
%define ANON            0x22            ; MAP_PRIVATE | MAP_ANONYMOUS
%define NORESERVE       0x4000
extern engine_gate                      ; the front end's gate (gpu/bm/engine.asm)
global parts_open, parts_map

section .text
%include "gskip.inc"
%include "parts.inc"

parts_open:
    call    files_open
    ret

parts_map:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rdi
    mov     r15d, esi
    xor     edi, edi                    ; the range: nothing is there that no file has
    mov     rsi, r14
    xor     edx, edx
    mov     r10d, ANON | NORESERVE
    mov     r8, -1
    xor     r9d, r9d
    call    .mmap
    ja      .no
    mov     r12, rax
    mov     rdi, rax                    ; the front, whole pages
    mov     rsi, [rel pt_flen]
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, ANON | FIXED
    mov     r8, -1
    xor     r9d, r9d
    call    .mmap
    ja      .no
    mov     rdi, r12
    mov     rsi, [rel pt_front]
    mov     rcx, [rel pt_flen]
    mov     rax, [rel pt_fcap]
    cmp     rcx, rax
    cmova   rcx, rax
    rep     movsb
    lea     rbx, [rel pt_tab]
    xor     r13d, r13d
.file:
    mov     rsi, [rbx + PT_LEN]
    test    rsi, rsi
    jz      .next                       ; (keys alone)
    mov     r9, [rbx + PT_OWN]
    mov     eax, r9d
    and     eax, PART_STEP - 1          ; where its data starts in a page: here as there
    mov     rdi, [rbx + PT_AT]
    add     rdi, r12
    sub     rdi, rax
    add     rsi, rax
    sub     r9, rax
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE | FIXED | NORESERVE
    lea     eax, [r13 + 1]
    cmp     eax, [rel mf_n]             ; (most of the guessing layer's file is an embedding that nobody reads)
    je      .place
    or      r10d, r15d
.place:
    mov     r8, [rbx + PT_FD]
    dec     r8
    call    .mmap
    ja      .no
.next:
    add     rbx, PT_N
    inc     r13d
    cmp     r13d, [rel pt_n]
    jb      .file
    call    files_close
    mov     rax, r12
    jmp     .ret
.no:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.mmap:                                  ; -> above: refused
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ret

; the gate, with records of our own: the front end keeps its to itself
gate_memory:
    lea     r8, [rel g_gate_rec]
    test    rcx, rcx
    cmovz   rcx, r8
    sub     rsp, 8
    call    engine_gate
    add     rsp, 8
    mov     [rel gate_n], rdx
    ret
%define GF_COUNT gate_n
%include "gate_find.inc"

; a row of a matrix as numbers, as shared/gguf.asm gives it to parts_mtp.inc
gg_frowb:
    xchg    rdi, rsi
    jmp     gg_row_bytes
gg_frow:
    xchg    rdi, rcx
    mov     edx, edx
    jmp     gg_row_f32
%include "gguf_rows.inc"

; what parts.inc calls of the CPU engine's system calls
sys_openat_ro:
    mov     rsi, rdi
    mov     edi, AT_FDCWD
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret
sys_close:
    mov     eax, SYS_close
    syscall
    ret
sys_fstat:
    mov     eax, SYS_fstat
    syscall
    ret
sys_mmap_file:
    mov     r8, rsi
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ret
sys_mmap_anon:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ret
sys_munmap:
    mov     eax, SYS_munmap
    syscall
    ret

section .rodata
mf_e_GEMMA:     db "error: --mtp: this GPU's engine doesn't read the small model that guesses for Gemma 4 (the CPU engines do): leave --mtp out", 10, 0

section .bss
alignb 16
g_gate_rec:     resb GATE_ROOM
gate_n:         resq 1
gg_files:       resq 1                  ; (what a CPU engine's refusal says: nobody asks here)
g_ple_path:     resq 1                  ; (no model has a table and such a layer)
