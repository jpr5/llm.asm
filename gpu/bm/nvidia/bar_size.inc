; ============================================================================
; gpu/bm/nvidia/bar_size.inc -- a memory BAR's size through upstream's pci_cfg.inc
; accessors, for the NVIDIA no-OS families
; ============================================================================
; ga10x_bar_size(edi = BAR index; r15 = config handle) -> rax = bytes the
; memory BAR decodes (64-bit BARs whole), 0 for none or an I/O BAR. Decoding
; is off while the BAR holds all ones; the BAR and the command register are
; put back. pci_cfg_read / pci_cfg_write keep every register but eax.
ga10x_bar_size:
    push rbx
    push r12
    push r13
    push r14
    lea ebx,[0x10+rdi*4]                ; the BAR's offset
    CFG_RD 2,r15,4
    mov r14d,eax                        ; command register
    and eax,~2
    CFG_WR 2,r15,4                      ; memory decoding off
    mov r10,r15
    lea r11,[rbx+(4 << 16)]             ; low half, 32 bits wide
    call pci_cfg_read
    mov r12d,eax                        ; original low half
    test eax,1
    jnz .none                           ; I/O space
    mov eax,-1
    call pci_cfg_write
    call pci_cfg_read
    mov r13d,eax
    and r13d,0xFFFFFFF0                 ; probed low half, flags off
    mov eax,r12d
    call pci_cfg_write
    mov ecx,r12d
    and ecx,6
    cmp ecx,4
    jne .b32
    lea r11,[rbx+4+(4 << 16)]           ; 64-bit: the high half
    call pci_cfg_read
    mov r8d,eax                         ; original high half
    mov eax,-1
    call pci_cfg_write
    call pci_cfg_read
    mov r9d,eax                         ; probed high half
    mov eax,r8d
    call pci_cfg_write
    mov eax,r9d
    shl rax,32
    or rax,r13
    jmp .neg
.b32:
    test r13d,r13d
    jz .none
    mov eax,0xFFFFFFFF
    shl rax,32
    or rax,r13
.neg:
    test rax,rax
    jz .none
    neg rax                             ; size = ~mask + 1
    jmp .out
.none:
    xor eax,eax
.out:
    push rax
    mov eax,r14d
    CFG_WR 2,r15,4                      ; command register back
    pop rax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
