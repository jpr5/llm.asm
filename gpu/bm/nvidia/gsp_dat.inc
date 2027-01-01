; ============================================================================
; gpu/bm/nvidia/gsp_dat.inc -- NVIDIA's GSP firmware from the boot volume, for
; the NVIDIA no-OS families (gsp.inc: GA10x, AD10x; gpu/bm/gb20x). Needs
; GSP_BYTES and GSP_CRC32 (scripts/gpu/bm.sh), F_* and crc32 (upstream's
; crc32.inc), payloads, and the k_gsp_* strings
; ============================================================================
extern g_fw, g_fw_len
; ---------------------------------------------------------------------------
; GF_PRELOAD: GSP.DAT from the boot volume, before ExitBootServices.
; -> rax = 0, or -1 (missing, unreadable, wrong length or CRC32: printed)
; ---------------------------------------------------------------------------
ga10x_preload:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,56
    lea rdi,[k_gsp_name]
    call efi_open
    test rax,rax
    jz .missing
    mov rbx,rax
    mov rcx,rbx                         ; size: seek to the end, read the position
    mov rdx,-1
    call [rbx+F_SETPOS]
    mov rcx,rbx
    lea rdx,[rsp+40]
    call [rbx+F_GETPOS]
    mov r12,[rsp+40]
    cmp r12,GSP_BYTES
    jne .bad_close
    mov rcx,rbx
    xor edx,edx
    call [rbx+F_SETPOS]
    mov rdi,r12
    call efi_pages_alloc
    test rax,rax
    jz .bad_close
    mov r13,rax
    xor r14d,r14d                       ; bytes read
.rd:
    mov rax,r12
    sub rax,r14
    jz .read
    mov ecx,1 << 20
    cmp rax,rcx
    cmova rax,rcx
    mov [rsp+40],rax
    mov rcx,rbx
    lea rdx,[rsp+40]
    lea r8,[r13+r14]
    call [rbx+F_READ]
    test rax,rax
    js .bad_close
    mov rax,[rsp+40]
    test rax,rax
    jz .bad_close
    mov rcx,r12
    sub rcx,r14
    cmp rax,rcx                         ; (more than there is left)
    ja .bad_close
    add r14,rax
    jmp .rd
.read:
    mov rcx,rbx
    call [rbx+F_CLOSE]
    mov rsi,r13
    mov rcx,r12
    call crc32
    cmp eax,GSP_CRC32
    jne .bad
    mov [payloads+16],r13
    mov [payloads+24],r12
    mov [g_fw],r13                      ; measured with the model (nitro.asm)
    mov [g_fw_len],r12
    lea rdi,[k_gsp_ok]
    call efi_puts
    xor eax,eax
    jmp .ret
.missing:
    lea rdi,[k_gsp_missing]
    call efi_puts
    mov rax,-1
    jmp .ret
.bad_close:
    mov rcx,rbx
    call [rbx+F_CLOSE]
.bad:
    lea rdi,[k_gsp_bad]
    call efi_puts
    mov rax,-1
.ret:
    add rsp,56
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
