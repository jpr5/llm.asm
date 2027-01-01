; table_ahead.inc -- a table of n-gram rows (--ple FILE) comes into memory before the engine says that it is ready: for the GPU containers' engine
; (gpu/vfio/worker.asm).  Linux alone.
;
; A prompt's token takes 16 rows from anywhere in the file.  Read as prompts ask for them they come from the disk one page at a time, and a
; cloud machine's disk that has just given a model of 20 GB may give few of those.  So the file is read once from its start to its end, behind
; the model, whose pages the host gives up for it, and never beside a prompt.  In memory already, it is only mapped.  A host that has no room for
; the table is left alone, and a line says so: what is read there would push out the rows that prompts have brought in (ple_rows.inc asks for theirs).
;
; The file that includes this has said, as operands: TA_AT (the file's first byte) and TA_BYTES; and TA_DONE and TA_DONE_BYTES, if a
; model's file is mapped that nobody reads any more.
%ifndef PLE_NUM
%macro PLE_NOTE 0-1+
%endmacro
%macro PLE_NUM 2
%define %1 %2
%endmacro
%endif
%include "ple_nums.inc"
%define TA_BUF          512
%define TA_WILLNEED     3               ; madvise's
%define TA_RANDOM       1
%define TA_COLD         20              ; MADV_COLD, Linux 5.4
%define TA_POPULATE     22              ; MADV_POPULATE_READ, Linux 5.14; without it a row costs a page fault once

section .text
; table_ahead(): once the model is loaded.  Nothing if there is no table
table_ahead:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx,TA_AT
    test rbx,rbx
    jz .r
%ifdef TA_DONE
    mov rdi,TA_DONE                     ; a file whose weights are on the GPU: its pages go first when memory runs short, and not the table's
    mov rsi,TA_DONE_BYTES
    mov edx,TA_COLD
    mov eax,28
    syscall
%endif
    call ta_room
    test eax,eax
    jz .none
    KPUTS "tie-gpu: its table of n-gram rows is read into memory: "
    mov rdi,TA_BYTES
    shr rdi,20
    call kputu
    KPUTS ` MiB\n`
    mov rbp,rbx
    add rbp,TA_BYTES                    ; the file's end
    mov rdi,rbx
    call .ask
.l: cmp rbx,rbp                         ; (the piece behind this one is asked for first: the disk always has work)
    jae .r
    lea rdi,[rbx+PLE_PIECE]
    call .ask
    mov rdi,rbx
    mov esi,PLE_PIECE
    mov edx,TA_POPULATE
    call .say
    add rbx,PLE_PIECE
    jmp .l
.none:
    KPUTS "tie-gpu: this host has no memory for the table of n-gram rows, "
    mov rdi,TA_BYTES
    shr rdi,20
    call kputu
    KPUTS ` MiB, beside the engine: prompts read its rows from the file, which is slower\n`
    mov rdi,rbx                         ; a row that has to be waited for brings its own page, not the 31 around it, for which others would go
    mov rbp,rbx
    add rbp,TA_BYTES
    mov rsi,TA_BYTES
    mov edx,TA_RANDOM
    call .say
.r: pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.ask:                                   ; the piece at rdi, from the disk
    mov r12,rdi
    lea r13,[rdi+PLE_PIECE]
.a: mov rdi,r12
    mov esi,PLE_ASK
    mov edx,TA_WILLNEED
    call .say
    add r12,PLE_ASK
    cmp r12,r13
    jb .a
    ret
.say:                                   ; madvise(rdi, rsi, edx), no further than the file
    mov rax,rbp
    sub rax,rdi
    jbe .n
    cmp rsi,rax
    cmova rsi,rax
    mov eax,28
    syscall
.n: ret

; ta_room() -> eax 1: the host has the memory for the table and PLE_SPARE beside it: what the kernel could free (MemAvailable), and in a container
; with a limit no more than that
ta_room:
    push rbx
    mov rbx,TA_BYTES
    add rbx,PLE_SPARE
    lea rdi,[rel ta_meminfo]
    call ta_read
    mov rdx,'MemAvail'
    call ta_said
    cmp rax,rbx
    jb .no                              ; (or not said)
    lea rdi,[rel ta_cgroup]
    call ta_read
    lea rsi,[rel ta_buf]
    cmp byte [rsi],'0'
    jb .yes                             ; no such file: no limit
    cmp byte [rsi],'9'
    ja .yes                             ; "max"
    call ta_number
    cmp rax,rbx
    jb .no
.yes:
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; ta_said(rdx = a line's first 8 characters) -> rax: its bytes, of /proc/meminfo in ta_buf; 0: it isn't there
ta_said:
    lea rsi,[rel ta_buf]
.f: xor eax,eax
    cmp byte [rsi],0
    je .r
    cmp [rsi],rdx
    je .got
    inc rsi
    jmp .f
.got:
    call ta_number
    shl rax,10                          ; (it's in kB)
.r: ret

; ta_number(rsi) -> rax: the first number from there on (0: none)
ta_number:
    xor eax,eax
.s: movzx ecx,byte [rsi]
    test ecx,ecx
    jz .r
    sub ecx,'0'
    cmp ecx,9
    jbe .d
    inc rsi
    jmp .s
.d: imul rax,rax,10
    add rax,rcx
    inc rsi
    movzx ecx,byte [rsi]
    sub ecx,'0'
    cmp ecx,9
    jbe .d
.r: ret

; ta_read(rdi = path): the file's start in ta_buf, a 0 behind it (nothing: no such file)
ta_read:
    push rbx
    mov byte [rel ta_buf],0
    xor esi,esi
    mov eax,2                           ; open
    syscall
    test rax,rax
    js .r
    mov rbx,rax
    mov rdi,rax
    lea rsi,[rel ta_buf]
    mov edx,TA_BUF - 1
    xor eax,eax                         ; read
    syscall
    test rax,rax
    js .c
    lea rcx,[rel ta_buf]
    mov byte [rcx+rax],0
.c: mov rdi,rbx
    mov eax,3                           ; close
    syscall
.r: pop rbx
    ret

section .rodata
align 8
ta_meminfo:     db "/proc/meminfo", 0
ta_cgroup:      db "/sys/fs/cgroup/memory.max", 0

section .bss
alignb 16
ta_buf:         resb TA_BUF
section .text
