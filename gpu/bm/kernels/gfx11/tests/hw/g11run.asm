; ============================================================================
; kernels/gfx11/tests/hw/g11run.asm - the gfx11 kernels' cases on a GPU.
;
;   g11run DIR [GPU [dump]]
;
; DIR holds what tests/test_kernels.py --write DIR writes: image.bin (the
; kernels as tests/kcase.py assembled them), cases.txt and the .case files
; (kcase.py: launches, buffers, expected bytes). The runner checks that
; image.bin is the code image it was linked with (the pack's: ops_pack.o),
; then runs each case through the op runtime's own submission path: the PM4
; encoder (encoders/pm4.asm) records the case's launches as a graph (slots,
; ops_qmd, the kernel arguments with the buffers' addresses patched in,
; the grid), submits it and waits for its fence; then every buffer with
; expected bytes is compared. Buffers are coherent system memory, so the
; host reads the results directly. Prints [PASS] / [FAIL] per case; the
; exit status is the number of failures (127: could not run). With "dump"
; every buffer with expected bytes or the dump flag (kcase.py) is written
; to DIR/<case file>.b<buffer> as the GPU left it, pass or fail.
;
; Links with a driver's gpu_* calls (gpu/bm/amd/gpu_if.inc):
;   ld -static -nostdlib -o g11run g11run.o pm4.o ops_pack.o DRIVER.o
; (scripts/gpu/g11run.sh builds it.)
; ============================================================================
bits 64
default rel

%include "ops.inc"

%define GPU_ALLOC_SYSMEM 1
%define GPU_ALLOC_CPU   2
%define MAX_FILE        (256 << 20)
%define MAX_BUFS        32
%define MAX_KARG        768             ; of a slot's (behind its first 256 bytes)
%define MAX_BUF         (1 << 40)
%define PATH_BYTES      4096

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
extern enc_init, enc_upload_code, enc_begin, enc_slot, enc_end, enc_run, ops_qmd
extern gfx11_code_start, gfx11_code_end

global _start, fam_alloc, fam_dma, fam_submit, fam_wait
global ops_ctx, ops_mode, ops_why, ops_many, ops_lost, ops_short, beside_q6, t_find, gpu_fill_qmd_base_g11

section .text
_start:
    mov rbp,rsp
    and rsp,-16
    mov rax,[rbp]
    cmp rax,2
    jb usage
    mov rcx,[rbp+16]
    mov [rel dir],rcx
    xor edi,edi
    cmp rax,3
    jb .gpu
    mov rsi,[rbp+24]
    call atoi
    push rax
    cmp qword [rbp],4
    jb .nodump
    mov byte [rel dump],1
.nodump:
    pop rdi
.gpu:
    call gpu_init
    test rax,rax
    js no_gpu
    ; staging and file buffers
    mov edi,16 << 20
    call mmap_anon
    mov [rel stage],rax
    mov rdi,MAX_FILE
    call mmap_anon
    mov [rel fbuf],rax
    mov rsi,[rel stage]
    call enc_init
    test rax,rax
    jnz no_gpu
    call enc_upload_code
    test rax,rax
    jnz no_gpu
    ; image.bin must be the linked image
    lea rsi,[rel s_image]
    call read_file
    test rax,rax
    js no_image
    lea rcx,[rel gfx11_code_end]
    lea rdx,[rel gfx11_code_start]
    sub rcx,rdx
    cmp rax,rcx
    ja bad_image                        ; (the image ends in its own padding)
    mov rsi,[rel fbuf]
    mov rdi,rdx
    mov rcx,rax
    repe cmpsb
    jne bad_image
    ; cases.txt: one name a line
    lea rsi,[rel s_cases]
    call read_file
    test rax,rax
    js no_cases
    mov rdi,rax
    call mmap_anon_copy                 ; keep the list: fbuf is reused
    mov r12,rax                         ; list
    mov r13,rdx                         ; end
.next:
    cmp r12,r13
    jae .done
    ; name: [r12, newline)
    mov rdi,r12
.nl:
    cmp rdi,r13
    jae .nle
    cmp byte [rdi],10
    je .nle
    inc rdi
    jmp .nl
.nle:
    mov byte [rdi],0
    lea r14,[rdi+1]
    cmp rdi,r12
    je .skip
    mov rsi,r12
    call read_file
    test rax,rax
    js .unreadable
    mov rdi,r12
    mov rsi,[rel fbuf]
    mov rdx,rax
    call run_case
    jmp .skip
.unreadable:
    lea rdi,[rel s_unread]
    call puts
    mov rdi,r12
    call puts
    call newline
    inc dword [rel fails]
.skip:
    mov r12,r14
    jmp .next
.done:
    lea rdi,[rel s_total]
    call puts
    mov eax,[rel passes]
    call putu
    lea rdi,[rel s_passed]
    call puts
    mov eax,[rel fails]
    call putu
    lea rdi,[rel s_failed]
    call puts
    mov edi,[rel fails]
    jmp exit

; run_case(rdi = file name, rsi = bytes, rdx = length)
run_case:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov [rel cname],rdi
    mov rbx,rsi
    call case_ok
    test eax,eax
    jz .bad
    mov eax,[rbx+8]
    mov [rel nlaunch],eax
    mov eax,[rbx+12]
    mov [rel nbuf],eax
    mov ecx,[rbx+16]                    ; name bytes
    lea rax,[rbx+24+rcx+7]
    and rax,-8
    mov r12,rax                         ; the launches
    ; skip the launches to reach the buffers
    mov r13,r12
    mov r14d,[rel nlaunch]
.sl:
    test r14d,r14d
    jz .bufs
    mov eax,[r13+24]                    ; kernarg bytes
    mov ecx,[r13+28]                    ; relocations
    lea r13,[r13+32+rax+7]
    and r13,-8
    lea r13,[r13+rcx*8+7]
    and r13,-8
    dec r14d
    jmp .sl
.bufs:
    ; each buffer: allocate, fill, input
    xor r14d,r14d
.bl:
    cmp r14d,[rel nbuf]
    jae .launch
    lea r15,[rel bufs]
    imul eax,r14d,32
    add r15,rax                         ; {address, bytes, expected pointer, flags}
    mov rdi,[r13+8]                     ; bytes
    mov [r15+8],rdi
    mov eax,[r13]
    mov [r15+24],eax
    add rdi,4095
    and rdi,-4096
    mov esi,GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU
    call gpu_alloc
    test rax,rax
    jz .bad
    mov [r15],rax
    mov rdi,rax
    mov eax,[r13+4]                     ; fill
    mov rcx,[r15+8]
    rep stosb
    lea rsi,[r13+16]
    test dword [r13],1
    jz .noin
    mov rdi,[r15]
    mov rcx,[r15+8]
    push rsi
    rep movsb
    pop rsi
    mov rax,[r15+8]
    add rax,7
    and rax,-8
    add rsi,rax
.noin:
    mov qword [r15+16],0
    test dword [r13],2
    jz .noexp
    mov [r15+16],rsi
    mov rax,[r15+8]
    add rax,7
    and rax,-8
    add rsi,rax
.noexp:
    mov r13,rsi
    inc r14d
    jmp .bl
.launch:
    ; the graph: one slot per launch
    lea rdi,[rel grec]
    mov esi,GK_BATCH
    mov edx,1
    call enc_begin
    mov edi,[rel nlaunch]
    call enc_slot
    test rax,rax
    jz .bad
    mov rbp,rax                         ; slot
    mov r13,r12
    xor r14d,r14d
.ll:
    cmp r14d,[rel nlaunch]
    jae .go
    ; kernel arguments zeroed
    lea rdi,[rbp+256]
    xor eax,eax
    mov ecx,768 / 8
    rep stosq
    mov rdi,rbp
    lea rsi,[rel gfx11_code_start]
    mov eax,[r13]
    add rsi,rax                         ; the descriptor
    xor edx,edx
    mov ecx,[r13+20]                    ; LDS
    mov r8d,[r13+16]                    ; block
    call ops_qmd
    test rax,rax
    jnz .bad
    mov eax,[r13+4]
    mov [rbp+16],eax                    ; grid (pm4.asm LR_GX ..)
    mov eax,[r13+8]
    mov [rbp+20],eax
    mov eax,[r13+12]
    mov [rbp+24],eax
    ; the kernel arguments, then the buffers' addresses added in
    mov ecx,[r13+24]
    lea rsi,[r13+32]
    lea rdi,[rbp+256]
    rep movsb
    mov eax,[r13+24]
    lea rsi,[r13+32+rax+7]
    and rsi,-8                          ; relocations
    mov ecx,[r13+28]
.rl:
    test ecx,ecx
    jz .rd
    mov eax,[rsi]                       ; offset
    mov edx,[rsi+4]                     ; buffer
    shl edx,5
    lea r8,[rel bufs]
    mov r9,[r8+rdx]
    add [rbp+256+rax],r9
    add rsi,8
    dec ecx
    jmp .rl
.rd:
    mov eax,[r13+28]
    lea rsi,[rsi+7]
    and rsi,-8
    mov r13,rsi
    add rbp,1024
    inc r14d
    jmp .ll
.go:
    call enc_end
    test rax,rax
    jnz .bad
    lea rdi,[rel grec]
    call enc_run
    test eax,eax
    jz .timeout
    cmp byte [rel dump],0
    je .nodump
    call dump_bufs
.nodump:
    ; the expected bytes
    xor r14d,r14d
.cl:
    cmp r14d,[rel nbuf]
    jae .pass
    lea r15,[rel bufs]
    imul eax,r14d,32
    add r15,rax
    mov rsi,[r15+16]
    test rsi,rsi
    jz .cn
    mov rdi,[r15]
    mov rcx,[r15+8]
    xor eax,eax
.cmp:
    cmp rax,rcx
    jae .cn
    mov dl,[rdi+rax]
    cmp dl,[rsi+rax]
    jne .diff
    inc rax
    jmp .cmp
.cn:
    inc r14d
    jmp .cl
.diff:
    mov [rel dpos],rax
    lea rdi,[rel s_fail]
    call puts
    mov rdi,[rel cname]
    call puts
    lea rdi,[rel s_buf]
    call puts
    mov eax,r14d
    call putu
    lea rdi,[rel s_byte]
    call puts
    mov rax,[rel dpos]
    call putu
    call newline
    inc dword [rel fails]
    jmp .ret
.pass:
    lea rdi,[rel s_pass]
    call puts
    mov rdi,[rel cname]
    call puts
    call newline
    inc dword [rel passes]
    jmp .ret
.timeout:
    lea rdi,[rel s_timeout]
    call puts
    mov rdi,[rel cname]
    call puts
    call newline
    inc dword [rel fails]
    jmp .ret
.bad:
    lea rdi,[rel s_badcase]
    call puts
    mov rdi,[rel cname]
    call puts
    call newline
    inc dword [rel fails]
.ret:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; case_ok(rsi = a case file, rdx = its bytes) -> eax 1: it is one, its parts lie inside it, each
; launch's descriptor at a place for one (enc_kernel_va: in the image), its arguments in a slot, and each relocation in the arguments
; and at a buffer that there is; 0: it isn't. Everything below reads the file as it stands
case_ok:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rsi
    lea r12,[rsi+rdx]                   ; its end
    cmp rdx,24
    jb .no
    mov rax,'G11CASE2'
    cmp [rbx],rax
    jne .no
    mov r14d,[rbx+8]                    ; launches
    mov r15d,[rbx+12]                   ; buffers
    cmp r15d,MAX_BUFS
    ja .no
    mov ecx,[rbx+16]                    ; name bytes
    lea r13,[rbx+24+rcx+7]
    and r13,-8
.l: test r14d,r14d
    jz .bufs
    dec r14d
    lea rax,[r13+32]
    cmp rax,r12
    ja .no
    mov eax,[r13]
    test al,63
    jnz .no
    mov eax,[r13+24]                    ; kernarg bytes
    cmp eax,MAX_KARG
    ja .no
    mov ecx,[r13+28]                    ; relocations
    lea rdi,[r13+32+rax+7]
    and rdi,-8
    lea r13,[rdi+rcx*8]
    cmp r13,r12
    ja .no
.r: test ecx,ecx
    jz .l
    dec ecx
    mov edx,[rdi]
    add rdx,8
    cmp rdx,rax
    ja .no
    cmp [rdi+4],r15d
    jae .no
    add rdi,8
    jmp .r
.bufs:
    test r15d,r15d
    jz .yes
    dec r15d
    lea rax,[r13+16]
    cmp rax,r12
    ja .no
    mov edx,[r13]                       ; flags
    mov rcx,[r13+8]                     ; bytes
    mov r13,rax
    mov rax,MAX_BUF
    cmp rcx,rax
    ja .no
    add rcx,7
    and rcx,-8
    test dl,1
    jz .noin
    add r13,rcx
    cmp r13,r12
    ja .no
.noin:
    test dl,2
    jz .bufs
    add r13,rcx
    cmp r13,r12
    jbe .bufs
.no:
    xor eax,eax
    jmp .out
.yes:
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; mkpath(rsi = a name in DIR) -> path = DIR/name, rdi = its end (the NUL); CF: too long (8 bytes are left for a suffix)
mkpath:
    push rbx
    mov rbx,rsi
    lea rdi,[rel path]
    lea rdx,[rdi+PATH_BYTES-9]
    mov rsi,[rel dir]
.d: lodsb
    test al,al
    jz .s
    call .put
    jmp .d
.s: mov al,'/'
    call .put
    mov rsi,rbx
.n: lodsb
    test al,al
    jz .e
    call .put
    jmp .n
.e: mov [rdi],al
    clc
    pop rbx
    ret
.put:
    cmp rdi,rdx
    jae .long
    stosb
    ret
.long:
    add rsp,8
    stc
    pop rbx
    ret

; dump_bufs: each buffer with expected bytes or the dump flag to
; DIR/<case file>.b<n>
dump_bufs:
    push rbx
    push r12
    push r13
    xor ebx,ebx
.l: cmp ebx,[rel nbuf]
    jae .r
    lea r12,[rel bufs]
    imul eax,ebx,32
    add r12,rax
    test dword [r12+24],6
    jz .n
    mov rsi,[rel cname]
    call mkpath
    jc .n
    mov ax,'.b'
    stosw
    mov eax,ebx
    cmp eax,10
    jb .d1
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.d1: add al,'0'
    stosb
    xor eax,eax
    stosb
    mov eax,257                         ; openat(AT_FDCWD, path, O_WRONLY | O_CREAT | O_TRUNC, 0644)
    mov edi,-100
    lea rsi,[rel path]
    mov edx,0x241
    mov r10d,0o644
    syscall
    test eax,eax
    js .n
    mov r13d,eax
    mov rsi,[r12]
    mov rdx,[r12+8]
.w: test rdx,rdx
    jz .cl
    push rsi
    push rdx
    mov eax,1
    mov edi,r13d
    syscall
    pop rdx
    pop rsi
    test rax,rax
    jle .cl
    add rsi,rax
    sub rdx,rax
    jmp .w
.cl: mov eax,3
    mov edi,r13d
    syscall
.n: inc ebx
    jmp .l
.r: pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; the encoder's driver calls and the runtime symbols it reads
; ---------------------------------------------------------------------------
fam_alloc:
    jmp gpu_alloc
fam_dma:
    jmp gpu_dma_copy
fam_submit:
    jmp gpu_submit_compute
fam_wait:
    jmp gpu_wait_u64
beside_q6:
t_find:
    xor eax,eax
    ret
gpu_fill_qmd_base_g11:
    ret

; ---------------------------------------------------------------------------
; Linux calls
; ---------------------------------------------------------------------------
; read_file(rsi = name in DIR) -> rax = bytes in fbuf | negative
read_file:
    push rbx
    call mkpath
    mov rax,-36                         ; ENAMETOOLONG
    jc .r
    mov eax,257                         ; openat
    mov edi,-100
    lea rsi,[rel path]
    xor edx,edx
    xor r10d,r10d
    syscall
    test eax,eax
    js .r
    mov ebx,eax
    xor r8d,r8d                         ; read all
.rd:
    mov eax,0
    mov edi,ebx
    mov rsi,[rel fbuf]
    add rsi,r8
    mov rdx,MAX_FILE
    sub rdx,r8
    syscall
    test rax,rax
    js .cl
    jz .eof
    add r8,rax
    jmp .rd
.eof:
    mov rax,r8
.cl:
    push rax
    mov eax,3
    mov edi,ebx
    syscall
    pop rax
.r: pop rbx
    ret

; mmap_anon(rdi = bytes) -> rax
mmap_anon:
    mov rsi,rdi
    xor edi,edi
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4095
    jae no_gpu
    ret

; mmap_anon_copy(rdi = bytes of fbuf) -> rax = copy, rdx = its end
mmap_anon_copy:
    push rbx
    mov rbx,rdi
    lea rdi,[rbx+4096]
    call mmap_anon
    push rax
    mov rdi,rax
    mov rsi,[rel fbuf]
    mov rcx,rbx
    rep movsb
    pop rax
    lea rdx,[rax+rbx]
    pop rbx
    ret

; puts(rdi = NUL string) to stdout
puts:
    push rdi
    xor ecx,ecx
.c: cmp byte [rdi+rcx],0
    je .w
    inc ecx
    jmp .c
.w: mov edx,ecx
    pop rsi
    mov eax,1
    mov edi,1
    syscall
    ret
newline:
    lea rdi,[rel s_nl]
    jmp puts
; putu(rax)
putu:
    lea rdi,[rel numbuf+23]
    mov byte [rdi],0
    mov ecx,10
.d: xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .d
    jmp puts
; atoi(rsi) -> eax
atoi:
    xor eax,eax
.l: movzx ecx,byte [rsi]
    sub ecx,'0'
    cmp ecx,9
    ja .r
    imul eax,eax,10
    add eax,ecx
    inc rsi
    jmp .l
.r: ret

usage:
    lea rdi,[rel s_usage]
    call puts
    mov edi,127
    jmp exit
no_gpu:
    lea rdi,[rel s_nogpu]
    call puts
    mov edi,127
    jmp exit
no_image:
    lea rdi,[rel s_noimage]
    call puts
    mov edi,127
    jmp exit
bad_image:
    lea rdi,[rel s_badimage]
    call puts
    mov edi,127
    jmp exit
no_cases:
    lea rdi,[rel s_nocases]
    call puts
    mov edi,127
exit:
    mov eax,231
    syscall

section .data
s_usage:    db "usage: g11run DIR [GPU [dump]]  (DIR: tests/test_kernels.py --write DIR)", 10, 0
s_nogpu:    db "g11run: the GPU did not start", 10, 0
s_noimage:  db "g11run: no image.bin in DIR", 10, 0
s_badimage: db "g11run: image.bin is not the code image this runner was linked with (rebuild both from one tree)", 10, 0
s_nocases:  db "g11run: no cases.txt in DIR", 10, 0
s_image:    db "image.bin", 0
s_cases:    db "cases.txt", 0
s_pass:     db "[PASS] ", 0
s_fail:     db "[FAIL] ", 0
s_timeout:  db "[FAIL] timeout (the fence never came): ", 0
s_badcase:  db "[FAIL] a case file this runner cannot read: ", 0
s_unread:   db "[FAIL] cannot read ", 0
s_buf:      db ": buffer ", 0
s_byte:     db " differs from byte ", 0
s_total:    db "g11run: ", 0
s_passed:   db " passed, ", 0
s_failed:   db " failed", 10, 0
s_nl:       db 10, 0
align 4
ops_mode:   dd PM_FAST
ops_lost:       dd 0                    ; (prog.asm's: 0, the GPU has ended all its work)
ops_why:    dq 0                        ; (the pack's reason for a refusal)
ops_many:   dd 0
ops_short:  dd 0                        ; (graph.asm's)

section .bss
alignb 8
ops_ctx:    resb OC_SIZE
grec:       resb 64
bufs:       resb 32 * MAX_BUFS
dir:        resq 1
stage:      resq 1
fbuf:       resq 1
cname:      resq 1
dpos:       resq 1
nlaunch:    resd 1
nbuf:       resd 1
passes:     resd 1
dump:       resb 1
fails:      resd 1
path:       resb PATH_BYTES
numbuf:     resb 32
