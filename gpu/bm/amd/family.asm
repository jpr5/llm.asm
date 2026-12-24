; ============================================================================
; gpu/bm/amd/family.asm -- the GPU family of the Radeon PRO V710
; (gpu/bm/family.inc) for the GPU container (scripts/gpu/vfio.sh amd-v710):
; TIE's own driver for the card's SR-IOV virtual function
; (gpu/vfio/amd/gpu_amdvf.asm: VFIO, no amdgpu; docs/GPU-AMD.md) under the GPU
; engine and the worker, with the op runtime's gfx11 pack.
;
;   check      (engine.asm, FAMILY_CHECK) before the card is touched: the model
;              files that have run on one
;   boot       gpu_init: AMD's firmware from $TIE_FIRMWARE through the VF's PSP,
;              one compute queue. A host that refuses the firmware refuses it at
;              every start: exit 78, and the Go server stops
;   alloc      VRAM, whatever the flags: the GPU is given no host memory
;   dma_copy   into VRAM, or out of it into host memory (the logits)
;   wait       the driver's own, 20 s at most; then the process ends, exit 5, the
;              card is reset, and the Go server starts the engine again
;   idle       (worker.asm, AMDVF) between requests, about once a second
;
; Test builds: ANY_MODEL takes every file the gfx11 pack computes, and gpu_* may
; be the emulator's (kernels/gfx11/tests/hw/fakeamd.asm, emuamd.o).
; ============================================================================
bits 64
default rel
%include "family.inc"

%define EXIT_LOST       5
%define EXIT_REFUSED    78              ; server/engine.go engineRefused

extern gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
extern gpu_fill_qmd_base, gpu_sm_count, gpu_vram_free, gpu_idle, gpu_fw_refused
extern kputs, kputu, kputx, plat_exit
global gpu_family_amd, family_check, family_idle

section .text
amd_preload:                            ; the firmware is read in gpu_init
amd_pack:                               ; GF_PACK: one pack here, blob 0
    xor eax,eax
    ret

amd_boot:
    push rbx
    xor edi,edi
    call gpu_init
    test rax,rax
    js .bad
    lea rdi,[k_ready]
    call kputs
    mov edi,[rel gpu_sm_count]
    call kputu
    lea rdi,[k_cus]
    call kputs
    call gpu_vram_free
    mov rdi,rax
    shr rdi,20
    call kputu
    lea rdi,[k_mib]
    call kputs
    xor eax,eax
    pop rbx
    ret
.bad:
    call gpu_fw_refused
    test eax,eax
    jnz .refused
    lea rdi,[k_bad]
    call kputs
    mov rax,-1
    pop rbx
    ret
.refused:
    mov ebx,eax
    lea rdi,[k_refused]
    call kputs
    mov edi,ebx
    call kputx
    lea rdi,[k_refused2]
    call kputs
    mov edi,EXIT_REFUSED
    call plat_exit

amd_dma_copy:
    sub rsp,8
    call gpu_dma_copy
    test eax,eax
    jz amd_silent
    add rsp,8
    ret

amd_wait:
    sub rsp,8
    call gpu_wait_u64
    test eax,eax
    jz amd_silent
    add rsp,8
    ret
amd_silent:
    lea rdi,[k_silent]
    call kputs
    mov edi,EXIT_LOST
    call plat_exit                      ; (does not return)

amd_sm_count:
    mov eax,[rel gpu_sm_count]
    ret

family_idle:
    sub rsp,8
    call gpu_idle
    test eax,eax
    jnz .reset
    add rsp,8
    ret
.reset:
    lea rdi,[k_reset]
    call kputs
    mov edi,EXIT_LOST
    call plat_exit

; ---------------------------------------------------------------------------
; family_check(rdi = the model, a GGUF that gguf_whole found whole; esi = 1:
; exact mode) -> rax 0, or why this engine does not take it (a line)
; What has run on a card, in fast and exact mode: Qwen3-4B as Q4_K_M and Q8_0,
; Qwen3-8B as Q4_K_M. A
; file with their shapes and tensor types (a fine-tune of them) runs the same
; launches; any other is refused.
; ---------------------------------------------------------------------------
family_check:
%ifdef ANY_MODEL
    xor eax,eax
    ret
%else
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea r13,[rdi+24]                    ; the cursor
    mov rbx,[rdi+16]                    ; keys
    mov r12,[rdi+8]                     ; tensors
    xor r14d,r14d                       ; the embedding's width
    xor r15d,r15d                       ; bits: 1 qwen3, 2 36 layers, 4 the vocabulary, 8 K types, 16 Q8_0
.kv:
    test rbx,rbx
    jz .tensors
    dec rbx
    call .str                           ; rsi, rcx: the key
    mov ebp,[r13]                       ; its value's type
    add r13,4
    cmp ebp,8
    je .kv_str
    cmp ebp,9
    je .kv_arr
    lea rdi,[k_layers]
    call .is
    jne .not_layers
    cmp dword [r13],36
    jne .not_layers
    or r15d,2
.not_layers:
    lea rdi,[k_width]
    call .is
    jne .not_width
    mov r14d,[r13]
.not_width:
    lea rdi,[k_scaling]                 ; a context stretched by RoPE scaling: not run
    call .starts
    je .no
    lea rax,[k_widths]
    movzx eax,byte [rax+rbp]
    add r13,rax
    jmp .kv
.kv_str:
    lea rdi,[k_scaling]
    call .starts
    je .no
    lea rdi,[k_arch]
    call .is
    sete dl
    call .str
    test dl,dl
    jz .kv
    lea rdi,[k_qwen3]
    call .is
    jne .no
    or r15d,1
    jmp .kv
.kv_arr:
    mov ebp,[r13]
    mov rdx,[r13+4]                     ; elements
    add r13,12
    cmp ebp,8
    je .strs
    lea rax,[k_widths]
    movzx eax,byte [rax+rbp]
    imul rax,rdx
    add r13,rax
    jmp .kv
.strs:
    test rdx,rdx
    jz .kv
    dec rdx
    call .str
    jmp .strs

.tensors:
    test r12,r12
    jz .judge
    dec r12
    call .str
    mov ebp,[r13]                       ; dimensions
    lea rdi,[k_embd]
    call .is
    jne .type
    cmp ebp,2
    jne .no
    cmp qword [r13+12],151936
    jne .no
    or r15d,4
.type:
    mov eax,[r13+4+rbp*8]
    cmp ebp,2
    lea r13,[r13+4+rbp*8+12]
    jb .tensors                         ; the norms: f32
    mov ecx,8
    cmp eax,12                          ; Q4_K
    je .have
    cmp eax,14                          ; Q6_K
    je .have
    mov ecx,16
    cmp eax,8                           ; Q8_0
    jne .no
.have:
    or r15d,ecx
    jmp .tensors
.judge:
    cmp r15d,1 | 2 | 4 | 8              ; Q4_K_M: the 4B and the 8B
    jne .q8
    cmp r14d,4096
    je .yes
    cmp r14d,2560
    je .yes
    jmp .no
.q8:
    cmp r15d,1 | 2 | 4 | 16             ; Q8_0: the 4B
    jne .no
    cmp r14d,2560
    jne .no
.yes:
    xor eax,eax
    jmp .out
.no:
    lea rax,[k_no_model]
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.str:                                   ; the string at the cursor -> rsi, rcx (keeps the rest)
    mov rcx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rcx]
    ret
.is:                                    ; ZF: rsi, rcx is the NUL-terminated rdi (keeps rsi, rcx, rdx)
    call .starts
    jne .is_r
    cmp r8,rcx
.is_r:
    ret
.starts:                                ; ZF: rsi, rcx starts with rdi; r8 = rdi's length then
    xor r8d,r8d
.c: mov al,[rdi+r8]
    test al,al
    jz .c_r                             ; (ZF set)
    cmp r8,rcx
    jae .c_no
    cmp al,[rsi+r8]
    jne .c_r
    inc r8
    jmp .c
.c_no:
    or al,1                             ; ZF clear
.c_r:
    ret
%endif

section .data
align 8
gpu_family_amd:
    dq k_family, k_isa, amd_preload, amd_boot
    dq gpu_alloc, amd_dma_copy, gpu_submit_compute, amd_wait, gpu_fill_qmd_base, gpu_vram_free
    dq amd_sm_count, amd_pack

section .rodata
k_family:   db "amd-v710", 0
k_isa:      db "gfx11", 0
k_ready:    db "gpu: Radeon PRO V710 through VFIO, ", 0
k_cus:      db " compute units, ", 0
k_mib:      db " MiB free for the model", 10, 0
k_bad:      db "gpu: the Radeon PRO V710 did not start; the lines above say why (docs/GPU-AMD.md, ", '"The container"', ")", 10, 0
k_refused:  db "gpu: this host does not let the card load AMD's firmware (status ", 0
k_refused2: db "), so no driver can start it here: use another machine (docs/GPU-AMD.md, ", '"When the host refuses the firmware"', ")", 10, 0
k_silent:   db "gpu: no answer from the GPU in time: the engine stops", 10, 0
k_reset:    db "gpu: the host has reset the GPU: the engine stops", 10, 0
%ifndef ANY_MODEL
k_no_model: db "on the Radeon PRO V710 TIE runs Qwen3-4B (Q4_K_M or Q8_0) and Qwen3-8B (Q4_K_M), or a fine-tune of them in the same format: this file is another", 10, 0
k_arch:     db "general.architecture", 0
k_qwen3:    db "qwen3", 0
k_layers:   db "qwen3.block_count", 0
k_width:    db "qwen3.embedding_length", 0
k_scaling:  db "qwen3.rope.scaling", 0
k_embd:     db "token_embd.weight", 0
k_widths:   db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8    ; GGUF value types: u8 .. f64
%endif
