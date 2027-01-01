; scripts/gpu/trace/pick_vfio.asm - plat.asm alone, looking for its GPU under VFIO_ROOT (scripts/gpu/test_pick_vfio.py): linked with nothing else, the
; names that it wants of the engine left open
%include "plat.asm"
section .text
global pick_start
pick_start:
    mov rax,[rsp]
    lea rcx,[rsp+rax*8+16]
    mov [rel g_envp],rcx
    and rsp,-16
    mov edi,0x1002
    lea rsi,[rel pick_ids]
    call pci_find
    mov edi,3
    mov eax,60
    syscall
section .rodata
pick_ids:   dw 0x7461, 0
