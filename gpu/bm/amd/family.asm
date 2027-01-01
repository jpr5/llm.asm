; ============================================================================
; gpu/bm/amd/family.asm -- the GPU family of the Radeon PRO V710
; (gpu/bm/family.inc) for the GPU container (scripts/gpu/vfio.sh amd-v710):
; TIE's own driver for the card's SR-IOV virtual function
; (gpu/vfio/amd/gpu_amdvf.asm: VFIO, no amdgpu; docs/GPU-AMD.md) under the GPU
; engine and the worker, with the op runtime's gfx11 pack.
;
;   check      (engine.asm, FAMILY_CHECK) before the card is touched: the model
;              files that may start on it (cards.tsv)
;   boot       gpu_init: AMD's firmware from $TIE_FIRMWARE through the VF's PSP,
;              one compute queue. A host that refuses the firmware refuses it at
;              every start: exit 78, and the Go server stops
;   alloc      VRAM, whatever the flags: the GPU is given no host memory
;   dma_copy   into VRAM, or out of it into host memory (the logits)
;   wait       the driver's own, 20 s at most; then the process ends, exit 5, the
;              card is reset, and the Go server starts the engine again
;   idle       (worker.asm, AMDVF) between requests, about once a second
;
; Test builds: ANY_MODEL takes every file the gfx11 pack computes, ANY_SHAPE every one that cards.tsv lets start, and gpu_* may
; be the emulator's (kernels/gfx11/tests/hw/fakeamd.asm, emuamd.o).
; ============================================================================
bits 64
default rel
%include "family.inc"

%define EXIT_LOST       5
; a row of ran_v710.inc: general.architecture, then
%define RV_WIDTH        16              ; u32 embedding_length, 0: any
%define RV_VOCAB        20              ; u32 the embedding's rows, 0: any
%define RV_HEADS        24              ; u32 query heads a KV head, a bit for each that it may have; 0: any
%define RV_MTP          28              ; u32 layers for drafts, and 1; 0: any
%define RV_SCALE        32              ; u32 1 no scaling of the positions, 2 some; 0: either
%define RV_ALPHA        36              ; u32 ssm_alpha's type, and 1; 0: any
%define RV_MODES        40              ; u32 1 fast, 2 exact mode
%define RV_MAY          48              ; u64 the matrices' types, a bit each: what it may have
%define RV_MUST         56              ; u64 .. and has to have
%define RV_SIZE         64
; what family_check knows of a file
%define FC_MODEL        0
%define FC_ARCH         8
%define FC_ARCH_N       16
%define FC_TYPES        24
%define FC_MODE         32
%define FC_WIDTH        36
%define FC_VOCAB        40
%define FC_HEADS        44
%define FC_MTP          48
%define FC_SCALE        52
%define FC_ALPHA        56
%define FC_NUMBERS      60              ; u32 [32]: shape_keys'
%define FC_LISTED       188
%define FC_SIZE         192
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

amd_card:                               ; GF_CARD: this engine drives one card, CARD_V710 of runtime/ops/cards.inc
    mov rax,(1 << 32) | 0x7461
    ret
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
; family_check(rdi = the model, a GGUF that the gate let through (shared/model_gate.asm); esi = 1:
; exact mode) -> rax 0, or why this engine does not take it (a line)
; Which files start on this card says server/internal/cards/cards.tsv, as for every card: ran_v710.inc is its V710 column.  The first of its
; rows that fits the file's header decides.  How large the model is doesn't, but for a mixture of experts (.shape, shapes.tsv):
; scripts/gpu/test_amd_left.py runs sizes by chance and looks at every launch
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
    sub rsp,FC_SIZE
    mov rbp,rsp
    mov [rbp+FC_MODEL],rdi
    lea ecx,[rsi+1]                     ; 1 fast, 2 exact mode
    mov [rbp+FC_MODE],ecx
    lea rdi,[k_arch]
    xor esi,esi
    call .key                           ; whose keys are asked for from here on
    cmp eax,8
    jne .no
    mov rcx,[rdx]
    add rdx,8
    mov [rbp+FC_ARCH],rdx
    mov [rbp+FC_ARCH_N],rcx
    lea rdi,[k_width]
    call .number
    mov [rbp+FC_WIDTH],eax
    lea rdi,[k_nextn]
    call .number
    mov [rbp+FC_MTP],eax
    lea rdi,[k_kv]
    call .number
    mov ebx,eax
    lea rdi,[k_heads]
    call .number
    test ebx,ebx
    jz .heads
    xor edx,edx
    div ebx                             ; query heads a KV head
.heads:
    mov [rbp+FC_HEADS],eax
    mov dword [rbp+FC_SCALE],1          ; no scaling of the positions, or the word for none
    lea rdi,[k_scaling]
    mov esi,1
    call .key
    cmp eax,-1
    je .tensors
    mov dword [rbp+FC_SCALE],2
    cmp eax,8
    jne .tensors
    cmp qword [rdx],4
    jne .tensors
    cmp dword [rdx+8],'none'
    jne .tensors
    mov dword [rbp+FC_SCALE],1
.tensors:                               ; r13: behind the keys, where a search for none ends
    mov esi,2
    call .key
    mov rax,[rbp+FC_MODEL]
    mov r12,[rax+8]
    mov dword [rbp+FC_VOCAB],0
    mov dword [rbp+FC_ALPHA],-1
    mov qword [rbp+FC_TYPES],0
.t: test r12,r12
    jz .rows
    dec r12
    call .str
    mov ebx,[r13]                       ; dimensions
    mov eax,[r13+4+rbx*8]
    mov r14d,eax                        ; its type
    cmp eax,63
    ja .no
    test eax,eax
    jz .f32                             ; (F32 is in every file)
    bts [rbp+FC_TYPES],rax
.f32:
    lea rdi,[k_embd]
    call .is
    jne .t1
    cmp ebx,2
    jne .no
    mov rax,[r13+12]
    mov [rbp+FC_VOCAB],eax
    shr rax,32
    jnz .no
.t1:
    cmp dword [rbp+FC_ALPHA],-1
    jne .t2
    cmp rcx,ALPHA_N
    jb .t2
    push rsi
    push rcx
    lea rsi,[rsi+rcx-ALPHA_N]
    mov ecx,ALPHA_N
    lea rdi,[k_alpha]
    call .is
    pop rcx
    pop rsi
    jne .t2
    mov [rbp+FC_ALPHA],r14d
.t2:
    lea r13,[r13+4+rbx*8+12]
    jmp .t
.rows:
    lea rbx,[ran_v710]
.row:
    cmp byte [rbx],0
    je .no
    mov rdi,rbx
    mov rsi,[rbp+FC_ARCH]
    mov rcx,[rbp+FC_ARCH_N]
    call .is
    jne .next
    mov eax,[rbx+RV_WIDTH]              ; 0: whatever it is, here and below
    test eax,eax
    jz .r1
    cmp eax,[rbp+FC_WIDTH]
    jne .next
.r1:
    mov eax,[rbx+RV_VOCAB]
    test eax,eax
    jz .r2
    cmp eax,[rbp+FC_VOCAB]
    jne .next
.r2:
    mov eax,[rbx+RV_HEADS]              ; a bit for each number
    test eax,eax
    jz .r3
    mov ecx,[rbp+FC_HEADS]
    cmp ecx,31
    ja .next
    bt eax,ecx
    jnc .next
.r3:
    mov eax,[rbx+RV_MTP]                ; and 1
    test eax,eax
    jz .r4
    dec eax
    cmp eax,[rbp+FC_MTP]
    jne .next
.r4:
    mov eax,[rbx+RV_SCALE]
    test eax,eax
    jz .r5
    cmp eax,[rbp+FC_SCALE]
    jne .next
.r5:
    mov eax,[rbx+RV_ALPHA]              ; and 1
    test eax,eax
    jz .r6
    dec eax
    cmp eax,[rbp+FC_ALPHA]
    jne .next
.r6:
    mov rax,[rbp+FC_TYPES]
    mov rcx,[rbx+RV_MUST]
    and rcx,rax
    cmp rcx,[rbx+RV_MUST]
    jne .next
    mov rcx,[rbx+RV_MAY]
    not rcx
    test rcx,rax
    jnz .next
    mov eax,[rbp+FC_MODE]
    test [rbx+RV_MODES],eax
    jz .no
%ifndef ANY_SHAPE
    call .shape
    jne .no_size
%endif
    xor eax,eax
    jmp .out
.next:
    add rbx,RV_SIZE
    jmp .row
%ifndef ANY_SHAPE
.no_size:
    lea rax,[k_no_size]
    jmp .out
%endif
.no:
    lea rax,[k_no_model]
.out:
    add rsp,FC_SIZE
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%ifndef ANY_SHAPE
.shape:                                 ; -> ZF: the file is one of shapes_v710, or of a family that has no line there
    xor ebx,ebx
    mov [rbp+FC_LISTED],ebx
    lea r12,[shape_keys]
.s_key:
    mov rdi,r12
    call .number
    mov [rbp+FC_NUMBERS+rbx*4],eax
.s_end:
    inc r12
    cmp byte [r12-1],0
    jne .s_end
    inc ebx
    cmp ebx,SHAPE_KEYS
    jb .s_key
    lea rbx,[shapes_v710]
.s_row:
    cmp byte [rbx],0
    je .s_none
    mov rdi,rbx
    mov rsi,[rbp+FC_ARCH]
    mov rcx,[rbp+FC_ARCH_N]
    call .is
    jne .s_next
    mov dword [rbp+FC_LISTED],1
    cmp dword [rbp+FC_SCALE],1          ; (what ran was without)
    jne .s_next
    mov rax,[rbx+16]
    not rax
    test rax,[rbp+FC_TYPES]
    jnz .s_next
    mov eax,[rbx+24]
    cmp eax,[rbp+FC_VOCAB]
    jne .s_next
    xor ecx,ecx
.s_number:
    mov eax,[rbx+28+rcx*4]
    cmp eax,-1                          ; (the family has no such number)
    je .s_same
    cmp eax,[rbp+FC_NUMBERS+rcx*4]
    jne .s_next
.s_same:
    inc ecx
    cmp ecx,SHAPE_KEYS
    jb .s_number
    xor eax,eax                         ; ZF
    ret
.s_next:
    add rbx,SHAPE_SIZE
    jmp .s_row
.s_none:
    cmp dword [rbp+FC_LISTED],0
    ret
%endif
.number:                                ; (rdi = a key behind the architecture's name) -> eax: its u32, 0 if there is none
    mov esi,1
    call .key
    cmp eax,4
    mov eax,0
    jne .n_r
    mov eax,[rdx]
.n_r:
    ret
; .key(rdi = a key; esi = 1: it stands behind the architecture's name, 2: none is asked for) -> eax its value's type, rdx the value; eax -1: there is none, r13 behind the keys
.key:
    push rbx
    push r12
    mov r12,rdi
    mov r14d,esi
    mov rax,[rbp+FC_MODEL]
    lea r13,[rax+24]                    ; the cursor
    mov rbx,[rax+16]
.k: test rbx,rbx
    jz .k_none
    dec rbx
    call .str
    cmp r14d,1
    jb .k_is
    ja .k_not
    mov rdx,[rbp+FC_ARCH_N]
    cmp rcx,rdx
    jbe .k_not
    push rsi
    push rcx
    mov rdi,[rbp+FC_ARCH]
    mov rcx,rdx
    repe cmpsb
    pop rcx
    pop rsi
    jne .k_not
    add rsi,rdx
    sub rcx,rdx
.k_is:
    mov rdi,r12
    call .is
    jne .k_not
    mov eax,[r13]
    lea rdx,[r13+4]
    jmp .k_r
.k_not:
    mov eax,[r13]
    add r13,4
    cmp eax,8
    je .k_str
    cmp eax,9
    je .k_arr
    lea rcx,[k_widths]
    movzx eax,byte [rcx+rax]
    add r13,rax
    jmp .k
.k_str:
    call .str
    jmp .k
.k_arr:
    mov eax,[r13]
    mov r15,[r13+4]                     ; elements
    add r13,12
    cmp eax,8
    je .k_strs
    lea rcx,[k_widths]
    movzx eax,byte [rcx+rax]
    imul rax,r15
    add r13,rax
    jmp .k
.k_strs:
    test r15,r15
    jz .k
    dec r15
    call .str
    jmp .k_strs
.k_none:
    mov eax,-1
.k_r:
    pop r12
    pop rbx
    ret
.str:                                   ; the string at the cursor -> rsi, rcx (keeps the rest)
    mov rcx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rcx]
    ret
.is:                                    ; ZF: rsi, rcx is the NUL-terminated rdi (keeps rsi, rcx, rdx)
    xor r8d,r8d
.c: mov al,[rdi+r8]
    test al,al
    jz .c_end
    cmp r8,rcx
    jae .c_no
    cmp al,[rsi+r8]
    jne .c_r
    inc r8
    jmp .c
.c_no:
    or al,1                             ; ZF clear
    ret
.c_end:
    cmp r8,rcx
.c_r:
    ret
%endif

section .data
align 8
gpu_family_amd:
    dq k_family, k_isa, amd_preload, amd_boot
    dq gpu_alloc, amd_dma_copy, gpu_submit_compute, amd_wait, gpu_fill_qmd_base, gpu_vram_free
    dq amd_sm_count, amd_pack, amd_card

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
k_no_model: db "on the Radeon PRO V710 TIE runs Qwen3 as Q4_K_M or Q8_0, and Qwen3.5, 3.6 and 3.8 as Q4_K_M: this file is another", 10, 0
k_no_size:  db "on the Radeon PRO V710 TIE runs mixtures of experts of Qwen3.6-35B-A3B's size alone, the one that has run there: this file is another", 10, 0
k_arch:     db "general.architecture", 0
k_width:    db ".embedding_length", 0   ; (behind the architecture's name, to k_scaling)
k_heads:    db ".attention.head_count", 0
k_kv:       db ".attention.head_count_kv", 0
k_nextn:    db ".nextn_predict_layers", 0
k_scaling:  db ".rope.scaling.type", 0
k_embd:     db "token_embd.weight", 0
k_alpha:    db ".ssm_alpha.weight", 0
ALPHA_N     equ $ - k_alpha - 1
k_widths:   db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8    ; GGUF value types: u8 .. f64
align 8
ran_v710:
%include "amd/ran_v710.inc"
            times 16 db 0
%include "amd/shapes_v710.inc"
            times 16 db 0
            times -(SHAPE_KEYS > 32) db 0           ; (FC_NUMBERS has room for them: else this line is an error)
%endif
