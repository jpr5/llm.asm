; gpu/bm/gguf_whole.inc -- (engine.asm) is a GGUF file all there? The front end
; reads its metadata and the op runtime its tensors' addresses; neither looks
; past the header for the file's end, so a file cut short (a download or a
; copy that stopped) was read past it: a crash. Asked before the GPU is
; touched, of the model and of a Qwen4 model's PLE table.
;
; gguf_whole(rdi = the file, rsi = its bytes) -> rax 0: every tensor lies
; inside; -1: one does not, or the header itself ends early. A tensor of a type
; no kernel reads counts from its offset alone (the runtime refuses it later).
gguf_whole:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                          ; [rsp] alignment, [rsp+8] the infos, [rsp+16] pass
    mov r12,rdi
    lea r15,[rdi+rsi]                   ; the file's end
    cmp rsi,24
    jb .bad
    cmp dword [r12],'GGUF'
    jne .bad
    lea r13,[r12+24]                    ; the cursor
    mov qword [rsp],32
    mov rbx,[r12+16]                    ; keys
.kv:
    test rbx,rbx
    jz .kv_done
    call .str
    jc .bad
    call .u32
    jc .bad
    mov ebp,eax
    cmp ebp,4
    jne .val
    cmp rcx,17
    jne .val
    mov rax,'general.'
    cmp [rdx],rax
    jne .val
    mov rax,'alignmen'
    cmp [rdx+8],rax
    jne .val
    mov rax,r15
    sub rax,r13
    cmp rax,4
    jb .bad
    mov eax,[r13]
    mov [rsp],rax
.val:
    cmp ebp,9
    je .array
    call .value
    jc .bad
    jmp .kv_next
.array:
    call .u32
    jc .bad
    mov ebp,eax
    call .u64
    jc .bad
    mov r14,rax                         ; elements
    cmp ebp,8
    je .strings
    call .width
    jz .bad                             ; (arrays of arrays: the front end takes none)
    mul r14
    jc .bad
    call .skip
    jc .bad
    jmp .kv_next
.strings:
    test r14,r14
    jz .kv_next
    call .str
    jc .bad
    dec r14
    jmp .strings
.kv_next:
    dec rbx
    jmp .kv

    ; the tensor infos, twice: to their end, where the data begins after the
    ; alignment, then each against the file's end
.kv_done:
    mov rax,[rsp]
    lea rcx,[rax-1]
    test rax,rax
    jz .bad
    test rax,rcx
    jnz .bad                            ; a power of two
    mov [rsp+8],r13
    mov qword [rsp+16],0
    xor r14d,r14d                       ; the data section's bytes (pass 2)
.pass:
    mov r13,[rsp+8]
    mov rbx,[r12+8]
.t: test rbx,rbx
    jz .t_done
    call .str
    jc .bad
    call .u32
    jc .bad
    lea ecx,[rax-1]
    cmp ecx,3
    ja .bad                             ; 1 to 4
    mov ebp,eax                         ; dimensions
    mov r8d,1                           ; the first
    mov r9d,1                           ; the others' product
    xor r10d,r10d
.dim:
    cmp r10d,ebp
    jae .dims
    call .u64
    jc .bad
    test r10d,r10d
    jnz .more
    mov r8,rax
    jmp .dim_next
.more:
    mul r9
    jc .bad
    mov r9,rax
.dim_next:
    inc r10d
    jmp .dim
.dims:
    call .u32
    jc .bad
    mov ebp,eax                         ; type
    call .u64
    jc .bad
    cmp qword [rsp+16],0
    je .t_next
    mov rcx,r14                         ; what is left of the data after its offset
    sub rcx,rax
    jc .bad
    lea r11,[rel gw_types]
.type:
    mov eax,[r11]
    cmp eax,-1
    je .t_next                          ; a type no kernel reads
    cmp eax,ebp
    je .size
    add r11,12
    jmp .type
.size:
    mov ebp,[r11+4]
    mov rax,r8
    xor edx,edx
    div rbp
    test rdx,rdx
    jnz .t_next                         ; (not whole blocks: refused by its shape)
    mov ebp,[r11+8]
    mul rbp
    jc .bad
    mul r9
    jc .bad
    cmp rax,rcx
    ja .bad
.t_next:
    dec rbx
    jmp .t
.t_done:
    cmp qword [rsp+16],0
    jne .whole
    mov qword [rsp+16],1
    mov rax,r13
    sub rax,r12
    mov rcx,[rsp]
    lea rax,[rax+rcx-1]
    neg rcx
    and rax,rcx                         ; the data's offset
    mov r14,r15
    sub r14,r12
    sub r14,rax
    jnc .pass
.bad:
    mov rax,-1
    jmp .ret
.whole:
    xor eax,eax
.ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
; the cursor's next: CF set when the file ends first
.skip:                                  ; rax bytes
    mov r11,r15
    sub r11,r13
    cmp r11,rax
    jb .ret_cf
    add r13,rax
    clc
.ret_cf:
    ret
.u32:                                   ; -> eax (keeps rcx, rdx)
    mov eax,4
    call .skip
    jc .ret_cf
    mov eax,[r13-4]
    ret
.u64:                                   ; -> rax
    mov eax,8
    call .skip
    jc .ret_cf
    mov rax,[r13-8]
    ret
.str:                                   ; -> rdx = bytes, rcx = length
    call .u64
    jc .ret_cf
    mov rcx,rax
    mov rdx,r13
    jmp .skip
.value:                                 ; ebp = type, not an array
    cmp ebp,8
    je .str
    call .width
    jz .cut
    jmp .skip
.cut:
    stc
    ret
.width:                                 ; ebp = type -> rax its bytes, ZF set: none
    xor eax,eax
    cmp ebp,12
    ja .w
    lea rcx,[rel gw_width]
    movzx eax,byte [rcx+rbp]
.w: test eax,eax
    ret

section .rodata
gw_width:   db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8       ; GGUF value types: u8 .. f64
align 4
; ggml types: the values and the bytes of a block. Every type of prog.asm's type_blocks has to be here
gw_types:   dd 0, 1, 4,  1, 1, 2,  2, 32, 18,  3, 32, 20,  6, 32, 22,  7, 32, 24,  8, 32, 34
            dd 10, 256, 84,  11, 256, 110,  12, 256, 144,  13, 256, 176,  14, 256, 210
            dd 20, 32, 18,  21, 256, 110,  23, 256, 136,  30, 1, 2,  39, 32, 17,  40, 64, 36,  -1, 0, 0
section .text
