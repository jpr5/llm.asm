; ============================================================================
; gpu/bm/null/family.asm -- a GPU family with no GPU behind it, for testing
; the GPU image off a GPU (QEMU): every layer but the GPU runs for real
; (platform, NIC, HTTP API, the engine's GGUF parse, tokenizer, graph set-up
; and request loop). "Device memory" is host memory, DMA is a copy, and
; kernel launches do nothing, so the numbers the engine reads back are
; zeros and the text it produces is meaningless: what this checks is that
; every path around the GPU works.  A word of the state block that says that nobody has written it
; (runtime/ops/pass.inc) is one of those zeros when a graph has ended.
; ============================================================================
bits 64
default rel
%include "family.inc"

%ifndef NULL_SMS
%define NULL_SMS 0
%endif
%define NULL_BLOCKS     4096            ; (NULL_FAIL)
%ifndef NULL_VRAM_BYTES
%define NULL_VRAM_BYTES (1536 << 20)    ; what GF_VRAM_FREE reports: the engine
%endif                                  ; sizes its KV cache from it

extern plat_alloc, kputs
%ifdef NULL_HANG_AT
extern g_wd_beat
%elifdef NULL_LOST_AT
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
%ifdef NULL_FAIL
    mov ecx,20
    call null_turn
    jc .none                            ; (the one that the test counted to: no memory)
    push rdi
    call .take
    pop rdi
    test rax,rax
    jz .r
    mov ecx,[rel null_blocks]
    cmp ecx,NULL_BLOCKS
    jae .many
    inc dword [rel null_blocks]
    shl ecx,4
    lea rdx,[rel null_block]
    mov [rdx+rcx],rax
    mov [rdx+rcx+8],rdi
.r: ret
.none:
    xor eax,eax
    ret
.many:
    lea rdi,[k_many]
    jmp null_wrong
.take:
%endif
    sub rsp,8
    test esi,1
    jnz .a
    mov rax,[rel null_taken]
    add rax,rdi
    cmp rax,[rel null_vram]
    ja .no
    mov [rel null_taken],rax
.a: mov [rel null_ask],rdi              ; (a state block lies in either memory: runtime/ops/prog.asm STATE_VRAM)
    call plat_alloc
    mov rdi,[rel null_ask]
    call null_mine
    add rsp,8
    ret
.no:
    xor eax,eax
    add rsp,8
    ret
%ifdef NULL_FAIL
; null_turn(ecx = where in file descriptor 9 a u32 is, 0 or how many from now on is the one that fails (gpu/vfio/lost_test.py --steps)) ->
; CF set: this one.  Keeps the registers but rax and rcx
null_turn:
    push rdi
    push rsi
    push rdx
    push r8
    push r10
    push r11
    sub rsp,16
    mov r8d,ecx
    mov dword [rsp],0
    mov edi,9
    mov rsi,rsp
    mov edx,4
    mov r10,r8
    mov eax,17                          ; pread64
    syscall
    mov eax,[rsp]
    test eax,eax
    jz .d                               ; (CF = 0)
    dec dword [rsp]
    push rax
    mov edi,9
    lea rsi,[rsp+8]
    mov edx,4
    mov r10,r8
    mov eax,18                          ; pwrite64
    syscall
    pop rax
    cmp eax,2                           ; CF: it was 1
.d: lea rsp,[rsp+16]
    pop r11
    pop r10
    pop r8
    pop rdx
    pop rsi
    pop rdi
    ret
; null_gave_up(): the GPU didn't answer once (NULL_FAIL).  From then on it may still be writing: whatever the engine gives
; it, or writes into memory that it took for it, ends the program here
null_gave_up:
    push rbx
    mov dword [rel null_gone],1
    xor ebx,ebx
.l: cmp ebx,[rel null_blocks]
    jae .d
    mov eax,ebx
    shl eax,4
    lea rdx,[rel null_block]
    mov rdi,[rdx+rax]                   ; (its whole pages)
    mov rsi,[rdx+rax+8]
    add rsi,rdi
    add rdi,4095
    and rdi,-4096
    and rsi,-4096
    sub rsi,rdi
    jbe .n
    mov edx,1                           ; PROT_READ
    mov eax,10                          ; mprotect
    syscall
    test rax,rax
    jz .n
    lea rdi,[k_protect]
    jmp null_wrong
.n: inc ebx
    jmp .l
.d: pop rbx
    ret
null_asked:                             ; keeps every register
    cmp dword [rel null_gone],0
    jne .bad
    ret
.bad:
    lea rdi,[k_after]
null_wrong:
    and rsp,-16
    call kputs
    mov edi,97
    mov eax,231                         ; exit_group
    syscall
%endif
; (dst, src, bytes) -> 1
null_dma_copy:
%ifdef NULL_FAIL
    call null_asked
    mov ecx,16
    call null_turn
    jnc .goes
    call null_gave_up                   ; the one that the test counted to: nobody saw its end
    xor eax,eax
    ret
.goes:
%endif
%ifdef NULL_LOGITS                      ; a test under Linux (gpu/vfio/choice_test.py): the logits that the
    cmp rdi,[rel g_lhost]               ; engine asks for are the CPU engine's, the next row of file
    je .logits                          ; descriptor 9 (shared/pick.inc pick_tee writes it)
.copy:
%endif
%ifndef NULL_ZEROS                      ; a result of zeros alone is no answer (gpu/bm/prove.inc), and nobody computes here: the first number
    push rdi                            ; of what the engine reads its results from is 1 then
    push rdx
%endif
    mov rcx,rdx
    rep movsb
%ifndef NULL_ZEROS
    pop rcx
    pop rdx
    cmp rdx,[rel g_lhost]
    jne .copied
    mov rdi,rdx
    shr rcx,2
    jz .copied
    xor eax,eax
    repe scasd
    jne .copied
    mov dword [rdx],__float32__(1.0)
.copied:
%endif
    mov eax,1
    ret
%ifndef NULL_LOGITS
%ifndef NULL_ZEROS
extern g_lhost
%endif
%endif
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
%ifdef NULL_FAIL
    call null_asked
%endif
    ret
%include "null/answers.inc"
null_answers:                           ; null_wait, and what the graph's launches write into the state block
    sub rsp,8
    call null_wait
    test eax,eax
    jz .r
    call null_answer
    mov eax,1
.r: add rsp,8
    ret
null_wait:
%ifdef NULL_FAIL
    call null_asked
    mov [rel null_sem],rdi
    mov [rel null_sem+8],rsi
%endif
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
%ifdef NULL_LOST_AT                     ; ... and one whose end nobody saw: the NULL_LOST_AT-th since then says that its time is up
    cmp qword [rel g_wd_beat],0
    je .seen
    inc qword [rel null_waits]
    cmp qword [rel null_waits],NULL_LOST_AT
    jne .seen
    xor eax,eax
    ret
.seen:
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
%ifdef NULL_FAIL                        ; a test under Linux (gpu/vfio/gpu_slots_test.py --fails): file descriptor 9 has a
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
    cmp ebx,1
    je .late
    mov rdi,[rel null_sem]              ; (what a GPU writes when it's done: encoders enc_quiet reads it)
    mov rsi,[rel null_sem+8]
    mov [rdi],rsi
    jmp .in_time
.late:
    call null_gave_up
.in_time:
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
null_card:                              ; ... and is that card
%include "runtime/ops/cards.inc"
%define POSE_SMS NULL_SMS
%define POSE_KIND 0x170
%assign CARD_POSED 0
    CARDS CARD_POSE
    mov rax,CARD_POSED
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
%ifdef NULL_FAIL
k_after:        db "null: THE GPU WAS GIVEN WORK AFTER IT HAD NOT ANSWERED", 10, 0
k_many:         db "null: more blocks than NULL_BLOCKS", 10, 0
k_protect:      db "null: a block's pages are not its own", 10, 0
%endif
section .bss
null_taken:     resq 1
null_ask:       resq 1
%ifdef NULL_FAIL
null_sem:       resq 2
null_gone:      resd 1
null_blocks:    resd 1
null_block:     resq 2 * NULL_BLOCKS
%endif
null_waits:     resq 1                  ; (NULL_HANG_AT, NULL_LOST_AT)

section .rodata
align 8
gpu_family_null:
    dq k_family, k_isa, null_preload, null_boot
    dq null_alloc, null_dma_copy, null_submit, null_answers, null_fill_qmd, null_vram_free
    dq null_sm_count, 0, null_card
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
