; PCI configuration space accessors.
;
; Every config read and write goes through pci_cfg_read / pci_cfg_write, keyed by a
; per-function config handle:
;   ECAM mode (ACPI MCFG present): the handle is the function's ECAM address, and the
;     access is the same single load or store, of the same width, the code made before.
;   Port mode (no MCFG): the handle is the type-1 address 0x80000000 | bus<<16 | devfn<<8,
;     and the access goes through 0xCF8/0xCFC. Only offsets 0..0xFF exist there: an access
;     above 0xFF reads as all ones, writes nothing, and is logged with its handle and offset.
;
; r10 = handle, r11 = offset | width<<16 (width 1, 2 or 4).
; pci_cfg_read returns the value zero-extended in eax; pci_cfg_write stores eax.
; Both preserve every other register. Use the CFG_RD / CFG_WR macros, which also keep
; r10 and r11, so call sites only lose eax (reads).

%macro CFG_RD 3                         ; width, handle, offset -> eax
    push r10
    push r11
    mov r10,%2
    lea r11,[abs %3 + ((%1) << 16)]
    call pci_cfg_read
    pop r11
    pop r10
%endmacro

%macro CFG_WR 3                         ; width, handle, offset <- eax
    push r10
    push r11
    mov r10,%2
    lea r11,[abs %3 + ((%1) << 16)]
    call pci_cfg_write
    pop r11
    pop r10
%endmacro

pci_cfg_read:
    cmp byte [pci_port_mode],0
    jne .port
    push r10
    push r11
    movzx eax,r11w
    add r10,rax
    shr r11d,16
    cmp r11d,1
    je .ecam8
    cmp r11d,2
    je .ecam16
    mov eax,[r10]
    jmp .ecam_out
.ecam8:
    movzx eax,byte [r10]
    jmp .ecam_out
.ecam16:
    movzx eax,word [r10]
.ecam_out:
    pop r11
    pop r10
    ret
.port:
    movzx eax,r11w
    cmp eax,0xff
    ja .ext
    push rdx
    push r11
    pushfq
    cli
    and eax,0xfc
    or eax,r10d
    mov dx,0xcf8
    out dx,eax
    movzx edx,r11w
    and edx,3
    add edx,0xcfc
    shr r11d,16
    cmp r11d,1
    je .port8
    cmp r11d,2
    je .port16
    in eax,dx
    jmp .port_out
.port8:
    in al,dx
    movzx eax,al
    jmp .port_out
.port16:
    in ax,dx
    movzx eax,ax
.port_out:
    popfq
    pop r11
    pop rdx
    ret
.ext:
    xor eax,eax                         ; 0 = read
    call pci_cfg_ext
    mov eax,0xffffffff
    cmp r11d,0x20000
    jae .ext_out
    mov eax,0xff
.ext_out:
    cmp r11d,0x20000
    jb .ext_ret
    cmp r11d,0x40000
    jae .ext_ret
    mov eax,0xffff
.ext_ret:
    ret

pci_cfg_write:
    cmp byte [pci_port_mode],0
    jne .port
    push r10
    push r11
    push rcx
    movzx ecx,r11w
    add r10,rcx
    shr r11d,16
    cmp r11d,1
    je .ecam8
    cmp r11d,2
    je .ecam16
    mov [r10],eax
    jmp .ecam_out
.ecam8:
    mov [r10],al
    jmp .ecam_out
.ecam16:
    mov [r10],ax
.ecam_out:
    pop rcx
    pop r11
    pop r10
    ret
.port:
    push rax
    movzx eax,r11w
    cmp eax,0xff
    pop rax
    ja .ext
    push rdx
    push rcx
    push r11
    pushfq
    cli
    mov ecx,eax                         ; value
    movzx eax,r11w
    and eax,0xfc
    or eax,r10d
    mov dx,0xcf8
    out dx,eax
    movzx edx,r11w
    and edx,3
    add edx,0xcfc
    mov eax,ecx
    shr r11d,16
    cmp r11d,1
    je .port8
    cmp r11d,2
    je .port16
    out dx,eax
    jmp .port_out
.port8:
    out dx,al
    jmp .port_out
.port16:
    out dx,ax
.port_out:
    popfq
    pop r11
    pop rcx
    pop rdx
    ret
.ext:
    push rax
    mov eax,1                           ; 1 = write
    call pci_cfg_ext
    pop rax
    ret

; Count and log a port-mode access above 0xFF (eax: 0 read, 1 write). Logs the first 32.
pci_cfg_ext:
    inc dword [pci_cfg_ext_count]
    cmp dword [pci_cfg_ext_count],32
    ja .quiet
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push rbp
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    pushfq
    mov rbx,rax
    say k_cfg_ext
    mov rax,rbx
    call hex
    say k_cfg_ext_h
    mov rax,[rsp+48]                    ; saved r10
    call hex
    say k_cfg_ext_o
    mov rax,[rsp+40]                    ; saved r11
    call hex
    call nl
    popfq
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rbp
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
.quiet:
    ret
