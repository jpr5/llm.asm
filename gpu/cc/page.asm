; ============================================================================
; gpu/cc/page.asm -- the launch of server/cmd/gpucc-probe as bytes: the
; proof-of-life kernel (kernels/sm86/dense/hello_kernel.inc, SM120: 256
; threads, out[t] = t * 3 + 0x1000), its launch descriptor and its constants,
; as they must lie in the GPU's memory at PAGE. No GPU: the probe encrypts the
; page and the card decrypts it there. Writes 8 KiB to stdout.
;   +0x000 QMD v03, +0x100 constant bank 0, +0x500 QMD v05 (the one launched),
;   +0x1000 code; written by the GPU: +0x2000 semaphore (1), +0x3000 out
; ============================================================================
bits 64
default rel
%include "nvrm_consts.inc"
%include "sass_sm86.inc"

%define PAGE            0x1020000000

extern g_gpu, gpu_fill_qmd_base, gpu_qmd_to_v5
global _start

section .rodata
%include "hello_kernel.inc"
%ifdef SASS_SM90
%include "qmd_v4_table.inc"
%endif

section .text
_start:
    mov rdi,PAGE
    mov esi,0x10000
    mov edx,PROT_RW
    mov r10d,MAP_PRIV_ANON | MAP_FIXED
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    mov r12,PAGE
    cmp rax,r12
    jne .bad
    lea rax,[rel g_gpu]
%ifdef SASS_SM90
    mov dword [rax+GPU_SASS_VERSION],0x90
%else
    mov dword [rax+GPU_SASS_VERSION],QMD_SASS_SM120
%endif
    lea rdi,[r12+0x1000]
    lea rsi,[rel sass_hello_kernel]
    mov ecx,SASS_HELLO_SIZE
    rep movsb
    mov rdi,r12
    lea rsi,[r12+0x1000]
    mov edx,SASS_HELLO_SIZE
    lea rcx,[r12+0x100]
    mov r8d,16
    mov r9d,0x400
    call gpu_fill_qmd_base
    mov dword [r12+12*4],1              ; one group of 256 threads
    mov dword [r12+18*4],(256 << 16) | 0x30
    lea rax,[r12+0x3000]
    mov [r12+0x100+0x160],rax
    mov dword [r12+0x100+0x168],0x1000
    lea rax,[r12+0x2000]
    mov [r12+24*4],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [r12+25*4],eax
    mov qword [r12+26*4],1
    mov rdi,r12
    lea rsi,[r12+0x500]
    xor edx,edx
%ifdef SASS_SM90
    call qmd_to_v4
%else
    call gpu_qmd_to_v5
%endif
    mov edi,1
    mov rsi,r12
    mov edx,0x2000
    mov eax,SYS_write
    syscall
    cmp rax,0x2000
    jne .bad
    xor edi,edi
    mov eax,SYS_exit_group
    syscall
.bad:
    mov edi,1
    mov eax,SYS_exit_group
    syscall

%ifdef SASS_SM90
; qmd_to_v4(rdi = v03, rsi = 384 zero bytes): Hopper's descriptor, by the encoder's table
; (encoders/qmd3.asm, qmd_to_v5, does the same in the engine)
qmd_to_v4:
    push rbx
    lea r9,[rel qmd5_rows]
    mov r10d,QMD5_ROWS
.row:
    movzx eax,word [r9]
    movzx edx,word [r9+2]
    mov ecx,eax
    shr ecx,3
    mov r11,[rdi+rcx]
    mov ecx,eax
    and ecx,7
    shr r11,cl
    movzx ecx,byte [r9+4]
    mov eax,1
    shl rax,cl
    dec rax
    and r11,rax
    movzx ecx,byte [r9+5]
    shr r11,cl
    mov ecx,edx
    and ecx,7
    shl r11,cl
    shr edx,3
    or [rsi+rdx],r11
    add r9,6
    dec r10d
    jnz .row
    or qword [rsi+(QMD5_MAJOR_BIT >> 3)],(QMD5_MAJOR << (QMD5_MAJOR_BIT & 7))
    or qword [rsi+(QMD5_TYPE_BIT >> 3)],(2 << (QMD5_TYPE_BIT & 7))
    add word [rsi+(QMD5_REGS_BIT >> 3)],2       ; the card's own two registers a thread
    pop rbx
    ret
%endif
