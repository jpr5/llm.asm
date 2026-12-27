; ============================================================================
; gpu/bm/null/family.asm -- a GPU family with no GPU behind it, for testing
; the GPU image off a GPU (QEMU): every layer but the GPU runs for real
; (platform, NIC, HTTP API, the engine's GGUF parse, tokenizer, graph set-up
; and request loop). "Device memory" is host memory, DMA is a copy, and
; kernel launches do nothing, so the numbers the engine reads back are
; zeros and the text it produces is meaningless: what this checks is that
; every path around the GPU works.
; ============================================================================
bits 64
default rel
%include "family.inc"

%ifndef NULL_SMS
%define NULL_SMS 0
%endif
%ifndef NULL_VRAM_BYTES
%define NULL_VRAM_BYTES (1536 << 20)    ; what GF_VRAM_FREE reports: the engine
%endif                                  ; sizes its KV cache from it

extern plat_alloc, kputs
%ifdef NULL_HANG_AT
extern g_wd_beat
%endif
global gpu_family_null

section .text
null_preload:
    xor eax,eax
    ret
null_boot:
    sub rsp,8
    lea rdi,[k_boot]
    call kputs
%ifdef NULL_PCI_ASSIGN_TEST
    call assign_test
%endif
    add rsp,8
    xor eax,eax
    ret

%ifdef NULL_PCI_ASSIGN_TEST
; A test of the platform's pci_assign_bars under QEMU (q35): a modern-only
; virtio-rng-pci (1af4:1044: BAR1 4 KiB of MSI-X table, BAR4 a 64-bit
; prefetchable 16 KiB window of virtio registers) behind a pcie-root-port
; stands in for a GPU whose firmware left its BARs at zero, as EC2 g6 does.
; Its memory BARs are cleared (NULL_PCI_ASSIGN_TEST=1; =2: BAR1 only, as EC2
; g6e.2xlarge leaves the L40S's register BAR alone unassigned), placed again
; by pci_assign_bars, and a register in BAR4 (common config:
; device_feature_select) is written and read back at its address.
extern pci_find, pci_bar, pci_assign_bars, plat_map_mmio, kputx
assign_test:
    push rbx
    push r12
    push r13
    mov edi,0x1af4
    lea rsi,[k_testdev]
    call pci_find
    test rax,rax
    jz .none
    mov rbx,rax
    and word [rbx+4],~2                 ; decoding off, BARs forgotten
    mov dword [rbx+0x14],0
%if NULL_PCI_ASSIGN_TEST != 2               ; 2: BAR4 keeps the firmware's address
    mov dword [rbx+0x20],0
    mov dword [rbx+0x24],0
%endif
    lea rdi,[k_at_cleared]
    call kputs
    mov rdi,rbx
    call pci_assign_bars
    mov r12,rax
    lea rdi,[k_at_placed]
    call kputs
    mov rdi,r12
    call kputx
    mov rdi,rbx
    mov esi,1
    call pci_bar
    test rax,rax
    jz .bad                             ; BAR1 placed
    mov rdi,rbx
    mov esi,4
    call pci_bar
    mov r13,rax
    lea rdi,[k_at_bar2]
    call kputs
    mov rdi,r13
    call kputx
    test r13,r13
    jz .bad
    mov rdi,r13
    mov esi,4096
    call plat_map_mmio
    test rax,rax
    jnz .bad
    mov dword [r13],1                   ; device_feature_select
    mfence
    cmp dword [r13],1
    jne .bad
    lea rdi,[k_at_ok]
    call kputs
    jmp .r
.bad:
    lea rdi,[k_at_bad]
    call kputs
    jmp .r
.none:
    lea rdi,[k_at_none]
    call kputs
.r: pop r13
    pop r12
    pop rbx
    ret
%endif
; (bytes, flags) -> host memory, zeroed; 0 when "device memory" (flags bit 0
; clear) comes to more than null_vram
null_alloc:
    sub rsp,8
    test esi,1
    jnz .a
    mov rax,[rel null_taken]
    add rax,rdi
    cmp rax,[rel null_vram]
    ja .no
    mov [rel null_taken],rax
.a: call plat_alloc
    add rsp,8
    ret
.no:
    xor eax,eax
    add rsp,8
    ret
; (dst, src, bytes) -> 1
null_dma_copy:
%ifdef NULL_LOGITS                      ; a test under Linux (gpu/vfio/choice_test.py): the logits that the
    cmp rdi,[rel g_lhost]               ; engine asks for are the CPU engine's, the next row of file
    je .logits                          ; descriptor 9 (shared/pick.inc pick_tee writes it)
.copy:
%endif
    mov rcx,rdx
    rep movsb
    mov eax,1
    ret
%ifdef NULL_LOGITS
extern g_lhost
.logits:
    test rdi,rdi
    jz .copy
    push rbx
    push r12
    sub rsp,24
    mov rbx,rdi
    mov r12,rdx
    mov edi,9
    mov rsi,rsp
    mov edx,8
    xor r10d,r10d
    mov eax,17                          ; pread64
    syscall
    mov edi,9
    mov rsi,rbx
    mov rdx,r12
    mov r10,[rsp]
    imul r10,r12
    add r10,4096
    mov eax,17
    syscall
    mov rbx,rax
    inc qword [rsp]
    mov edi,9
    mov rsi,rsp
    mov edx,8
    xor r10d,r10d
    mov eax,18                          ; pwrite64
    syscall
    xor eax,eax                         ; no such row: the engine says that the copy failed
    cmp rbx,r12
    sete al
    add rsp,24
    pop r12
    pop rbx
    ret
%endif
null_submit:
    ret
null_wait:
%ifdef NULL_HANG_AT                     ; a test of the watchdog: a kernel that never ends, the
    cmp qword [rel g_wd_beat],0         ; NULL_HANG_AT-th since the server's loop began
    je .done
    inc qword [rel null_waits]
    cmp qword [rel null_waits],NULL_HANG_AT
    jb .done
.hang:
    pause
    jmp .hang
.done:
%endif
%ifdef NULL_WAIT_US                     ; a test under Linux (gpu/vfio/slots_server_test.py): a graph takes this long, so that
    sub rsp,24                          ; requests meet each other
    mov qword [rsp],0
    mov qword [rsp+8],NULL_WAIT_US * 1000
    mov rdi,rsp
    xor esi,esi
    mov eax,35                          ; nanosleep
    syscall
    add rsp,24
%endif
%ifdef NULL_FAIL                        ; a test under Linux (gpu/vfio/slots_test.py --fails): file descriptor 9 has a
    push rbx                            ; byte, 0 or how many answers from now on the GPU gives up: at 1 it doesn't answer
    sub rsp,16
    mov dword [rsp],0
    mov edi,9
    mov rsi,rsp
    mov edx,1
    xor r10d,r10d
    mov eax,17                          ; pread64
    syscall
    mov ebx,[rsp]
    test ebx,ebx
    jz .answers
    dec dword [rsp]
    mov edi,9
    mov rsi,rsp
    mov edx,1
    xor r10d,r10d
    mov eax,18                          ; pwrite64
    syscall
.answers:
    xor eax,eax
    cmp ebx,1
    setne al
    add rsp,16
    pop rbx
    ret
%endif
    mov eax,1
    ret
null_fill_qmd:                          ; NULL_ADA: the pack takes it for an Ada card (kh_sm89)
%ifdef NULL_ADA
    mov byte [rdi+51*4+3],0x89
%endif
    ret
null_sm_count:                          ; no GPU: unknown; NULL_SMS=80: an A10G's, for the models that start
    mov eax,NULL_SMS                    ; on the GPUs that have run them alone
    ret
null_vram_free:
    mov rax,[rel null_vram]
    ret

section .data
align 8
; its size after a mark: a test writes another one into a copy of the program
; (gpu/vfio/refuse_test.py)
k_vram_mark:    db "NULLVRAM"
null_vram:      dq NULL_VRAM_BYTES
section .bss
null_taken:     resq 1
%ifdef NULL_HANG_AT
null_waits:     resq 1
%endif

section .rodata
align 8
gpu_family_null:
    dq k_family, k_isa, null_preload, null_boot
    dq null_alloc, null_dma_copy, null_submit, null_wait, null_fill_qmd, null_vram_free
    dq null_sm_count
k_family:   db "null", 0
k_isa:      db "none", 0
k_boot:     db "gpu: null family: no GPU, kernel launches do nothing (a test image)", 10, 0
%ifdef NULL_PCI_ASSIGN_TEST
align 2
k_testdev:  dw 0x1044, 0
%if NULL_PCI_ASSIGN_TEST == 2
k_at_cleared: db "assign test: virtio-rng BAR1 cleared, BAR4 left as the firmware set it", 10, 0
%else
k_at_cleared: db "assign test: virtio-rng BAR1 and BAR4 cleared", 10, 0
%endif
k_at_placed: db "assign test: pci_assign_bars -> ", 0
k_at_bar2:  db 10, "assign test: BAR4 now ", 0
k_at_ok:    db 10, "assign test: PASS: a BAR4 register written and read back at its new address", 10, 0
k_at_bad:   db 10, "assign test: FAIL", 10, 0
k_at_none:  db "assign test: no virtio-rng (1af4:1044) device", 10, 0
%endif
