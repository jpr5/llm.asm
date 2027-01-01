; ============================================================================
; gpu/bm/gb20x/family.asm -- the NVIDIA Blackwell (GB20x, SM120) family adapter
; of TIE's bare-metal image: gpu_family_gb20x, a gpu/bm/family.inc table.
;
; Upstream's Blackwell driver (00-engine/baremetal/drivers/nvidia_gb20x: FSP
; chain of trust, GSP-FMC, GSP-RM, channels, the engine HAL) is a UEFI program
; of its own that never leaves boot services. TIE's platform has left them when
; the GPU starts. So the driver is taken whole, as the PE file nasm makes of
; upstream's bmb.asm (scripts/gpu/bm.sh, BMB_FILE; its engine replaced by
; gpu/bm/gb20x/hook, which its own include finds first), and this file is the
; firmware it sees: the few boot services it calls, one PCI I/O protocol for the
; GPU, a console, and a volume with NVIDIA's seven firmware files, all on TIE's
; platform. What each call does here:
;   pages, pools      plat_alloc_low, never given back (a few hundred MiB, once)
;   Map               device address = host address (no IOMMU, as gsp.inc)
;   memory, config    the BARs as the platform mapped them, its configuration page
;   Stall             the platform's clock; none before the GPU is looked for
;                     (upstream blinks the keyboard's LEDs there)
;   console           TIE's; what goes to its status line, row 0, is dropped
;   a key             always one waiting: upstream's screens for a reader and its
;                     timed waits before a reset end at once
;   ResetSystem       back to GF_BOOT: the GPU did not start
;   watchdog          none
; GF_BOOT runs the program on a stack of its own. With the channels up it calls
; ready (the system table's extra entry), which goes back to GF_BOOT's caller
; with the HAL's addresses; that stack then stays as it is.
;
; The firmware's sums are upstream's pins, checked by upstream's code: GSP.ELF is
; GSP.DAT of the boot volume (gpu/firmware.pins), the six small ones come from
; NVIDIA's open-gpu-kernel-modules of the same release at build time.
; ============================================================================
bits 64
default rel
%define UC_BITS 0x18
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%include "family.inc"
%include "nvrm_consts.inc"

%ifndef GSP_BYTES
%error "GSP_BYTES and GSP_CRC32 come from gpu/firmware.pins (scripts/gpu/bm.sh)"
%endif
%ifndef BMB_FILE
%error "BMB_FILE and FW_DIR come from scripts/gpu/bm.sh"
%endif

extern kputc, kputs, kputu, kputx, plat_alloc, plat_alloc_low, plat_map_mmio, pci_find, pci_bar
extern pci_bdf, pci_bridge_of, acpi_find, pci_assign_bars, pci_write16, clock_delay_us, pt_set
extern efi_open, efi_pages_alloc, efi_puts
%ifdef BM_CC
extern g_sev, g_dma_low, tdx_dma_alloc
%endif
global gpu_family_gb20x

%define EFI_NOT_READY   0x8000000000000006
%define EFI_NOT_FOUND   0x800000000000000E
%define EFI_NO_MEMORY   0x8000000000000009
%define EFI_BAD         0x8000000000000002
%define BMB_STACK       (512 << 10)
%define PG_RW           1
%define PG_CODE         3
; the HAL's calls, in the hook's order (gpu/bm/gb20x/hook)
%define HAL_ALLOC       0
%define HAL_DMA         8
%define HAL_SUBMIT      16
%define HAL_WAIT        24
%define HAL_FREE        32
%define HAL_SMS         40
%ifdef BM_CC                            ; a card in confidential mode: what of its own memory the
%define HAL_SEND        48              ; engine wants there, and back
%define HAL_BACK        56
%define HAL_REPORT      64              ; the card's signed report
%define HAL_ARM         72              ; a token's short way
%define HAL_TURN        80
%define HAL_ENTRIES     11
extern attest_gpu                       ; x86/baremetal/platform/google.asm
global gpu_report
global cc_send, cc_back, cc_arm, cc_turn
%else
%define HAL_ENTRIES     6
%endif
%ifdef BMB_SIM
%define GPU_VENDOR      0x1234          ; QEMU's edu device: upstream's simulated GPU
%else
%define GPU_VENDOR      0x10de
%endif
; PE32+ header fields of the file (upstream's efi_header.inc)
%define PE_OFF          0x3C
%define PE_ENTRY        (24 + 16)
%define PE_BASE         (24 + 24)
%define PE_SIZE         (24 + 56)
%define PE_RELOC        (24 + 112 + 40)
%define PE_TEXT         (24 + 240)      ; its first section: .text

; what pci_cfg.inc prints an access it refuses with
%macro say 1
    lea rdi,[%1]
    call kputs
%endmacro
%macro field 2
    say %1
    mov rdi,%2
    call kputx
%endmacro

section .text
nl: mov edi,10
    jmp kputc
hex:mov rdi,rax
    jmp kputx
%include "pci_cfg.inc"
%include "crc32.inc"
%include "nvidia/gsp_dat.inc"
%include "nvidia/bar_size.inc"

; ---------------------------------------------------------------------------
; GF_BOOT -> rax = 0, or -1 (printed)
; ---------------------------------------------------------------------------
gb20x_boot:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
%ifndef BMB_SIM
    cmp qword [payloads+16],0
    lea rbx,[k_no_fw]
    je .say
%endif
    mov edi,GPU_VENDOR
    lea rsi,[gpu_ids]
    call pci_find
    lea rbx,[k_no_gpu]
    test rax,rax
    jz .say
    mov r12,rax
    mov [g_page],rax
    mov rdi,rax
    call pci_assign_bars
    ; memory decoding on, bus mastering off: the driver turns it on
    movzx edx,word [r12+4]
    and edx,~4
    or edx,2 | (1 << 10)
    mov rdi,r12
    mov esi,4
    call pci_write16
    ; the bridges above it pass memory on, both ways
    mov rbx,r12
    mov r13d,8                          ; (one that isn't set up could be above itself)
.up_one:
    mov rdi,rbx
    call pci_bridge_of
    test rax,rax
    jz .bridged
    mov rbx,rax
    movzx edx,word [rbx+4]
    or edx,6
    mov rdi,rbx
    mov esi,4
    call pci_write16
    dec r13d
    jnz .up_one
.bridged:
    ; a handle for pci_cfg.inc, as gpu/bm/nvidia/gsp.inc makes it
    mov edi,'MCFG'
    call acpi_find
    mov [gpu_ecam],r12
    mov byte [pci_port_mode],0
    test rax,rax
    jnz .bars
    mov rdi,r12
    call pci_bdf
    shl eax,8
    or eax,0x80000000
    mov [gpu_ecam],rax
    mov byte [pci_port_mode],1
.bars:
    ; its memory BARs in order: registers, frame buffer, instance memory
    mov r15,[gpu_ecam]
    xor r13d,r13d                       ; BAR slot
    xor r14d,r14d                       ; memory BARs found
.bar:
    mov rdi,r12
    mov esi,r13d
    call pci_bar
    mov ebp,[r12+0x10+r13*4]
    test rax,rax
    jz .bar_next
    lea rcx,[g_bar]
    mov [rcx+r14*8],rax
    mov edi,r13d
    call ga10x_bar_size
    lea rcx,[g_bar_len]
    mov [rcx+r14*8],rax
    lea rbx,[k_no_map]
    test rax,rax
    jz .say
    lea rcx,[g_bar]
    mov rdi,[rcx+r14*8]
    mov rsi,rax
    call plat_map_mmio
    test rax,rax
    jnz .say
    inc r14d
    cmp r14d,3
    je .placed
.bar_next:
    and ebp,7
    cmp ebp,4                           ; a 64-bit BAR takes two slots
    jne .one
    inc r13d
.one:
    inc r13d
    cmp r13d,6
    jb .bar
.placed:
%ifndef BMB_SIM
    lea rbx,[k_no_bar]
    cmp r14d,2
    jb .say
%endif
    call load_image
    lea rbx,[k_no_mem]
    test rax,rax
    jz .say
    mov r12,rax                         ; the program's entry
    mov edi,BMB_STACK
    call plat_alloc
    test rax,rax
    jz .say
    ; run it
    mov [g_back],rsp
    lea rsp,[rax+BMB_STACK-64]
    lea rcx,[h_image]
    lea rdx,[efi_table]
    call r12
    ; (it returned: stopped before it had touched the GPU)
.gone:
    mov rsp,[g_back]
    lea rbx,[k_failed]
.say:
    mov rdi,rbx
    call kputs
    mov rax,-1
    jmp .r
.up:
    mov rsp,[g_back]
    lea rdi,[k_ready]
    call kputs
    call [g_hal+HAL_SMS]
    mov edi,eax
    call kputu
    lea rdi,[k_sms]
    call kputs
    call [g_hal+HAL_FREE]
    mov rdi,rax
    shr rdi,20
    call kputu
    lea rdi,[k_mib]
    call kputs
%ifdef BM_CC
    call attest_gpu                     ; what this session is, into the TPM
%endif
    xor eax,eax
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; load_image() -> rax = the entry of upstream's program at a fresh address,
; its one kind of relocation applied, its code executable; or 0
load_image:
    push rbx
    push r12
    push r13
    lea r12,[bmb_file]
    mov eax,[r12+PE_OFF]
    lea r13,[r12+rax]                   ; the PE header
    mov edi,[r13+PE_SIZE]
    call plat_alloc_low
    test rax,rax
    jz .r
    mov rbx,rax
    mov rdi,rax                         ; file offsets are the image's own
    mov rsi,r12
    mov ecx,bmb_file_end - bmb_file
    rep movsb
    mov eax,[r13+PE_RELOC]
    mov ecx,[r13+PE_RELOC+4]
    lea rsi,[rbx+rax]                   ; blocks: page, bytes, 16-bit entries
    lea r8,[rsi+rcx]
    mov r9,rbx
    sub r9,[r13+PE_BASE]                ; the move
.block:
    cmp rsi,r8
    jae .fixed
    mov edx,[rsi]
    add rdx,rbx
    mov ecx,[rsi+4]
    lea r10,[rsi+rcx]
    add rsi,8
.fix:
    cmp rsi,r10
    jae .block
    movzx eax,word [rsi]
    add rsi,2
    mov ecx,eax
    shr ecx,12
    cmp ecx,10                          ; IMAGE_REL_BASED_DIR64; 0 pads
    jne .fix
    and eax,0xfff
    add [rdx+rax],r9
    jmp .fix
.fixed:
    mov eax,[r13+PE_TEXT+12]            ; .text: address, bytes
    lea rdi,[rbx+rax]
    mov esi,[r13+PE_TEXT+8]
    add rsi,rdi
    mov edx,PG_CODE
    call pt_set
    test rax,rax
    jnz .no
    mov eax,[r13+PE_ENTRY]
    add rax,rbx
.r: pop r13
    pop r12
    pop rbx
    ret
.no:
    xor eax,eax
    jmp .r

; ---------------------------------------------------------------------------
; The firmware's side: Microsoft x64 calls. MS_IN keeps the registers a System V
; callee may not (rdi, rsi) and aligns the stack; the fifth and sixth arguments
; are at MS_A5 and MS_A6.
; ---------------------------------------------------------------------------
%macro MS_IN 0
    push rdi
    push rsi
    push rbp
    mov rbp,rsp
    and rsp,-16
%endmacro
%define MS_A5   rbp+64
%define MS_A6   rbp+72
%macro MS_OUT 0
    mov rsp,rbp
    pop rbp
    pop rsi
    pop rdi
    ret
%endmacro

ms_ok:                                  ; whatever succeeds with nothing to do
    xor eax,eax
    ret
ms_none:
    mov rax,EFI_NOT_FOUND
    ret

; AllocatePool(type, bytes, **buffer)
ms_pool:
    MS_IN
    push r8
    push r8
    mov rdi,rdx
    call plat_alloc
    pop r8
    pop r8
ms_given:                               ; rax = memory or 0, r8 = where to say
    mov [r8],rax
    test rax,rax
    mov rcx,EFI_NO_MEMORY
    cmovz rax,rcx
    mov ecx,0
    cmovns rax,rcx
    MS_OUT
; PciIo AllocateBuffer(this, how, type, pages, **host, attributes)
ms_pages:
    MS_IN
    mov rdi,r9
    shl rdi,12
%ifdef BM_CC
    cmp qword [g_sev],0                 ; encrypted memory: a part of it that the card can read
    je .low
    call tdx_dma_alloc
    jmp .got
.low:
%endif
    call plat_alloc_low
.got:
    mov r8,[MS_A5]
    jmp ms_given
; PciIo Map(this, operation, host, *bytes, *device, **mapping)
ms_map:
    mov rax,[rsp+48]
    mov [rax],r8
%ifdef BM_CC
    and r8,[g_dma_low]                  ; (we have shared memory at another address than the card)
%endif
    mov rax,[rsp+40]
    mov [rax],r8
    xor eax,eax
    ret
; Stall(microseconds)
ms_stall:
    MS_IN
    cmp byte [g_looked],0
    je .r
    mov rdi,rcx
    call clock_delay_us
.r: xor eax,eax
    MS_OUT
; LocateHandleBuffer(how, *protocol, key, *count, **handles): the GPU
ms_locate:
    mov byte [g_looked],1
    mov qword [r9],1
    lea rax,[g_handles]
    lea rcx,[h_gpu]
    mov [rax],rcx
    mov rcx,[rsp+40]
    mov [rcx],rax
    xor eax,eax
    ret
; HandleProtocol(handle, *protocol, **interface): each handle here has one
ms_protocol:
    lea rax,[h_gpu]
    lea r9,[pci_io_table]
    cmp rcx,rax
    je .r
    lea rax,[h_image]
    lea r9,[loaded_image]
    cmp rcx,rax
    je .r
    lea rax,[h_volume]
    lea r9,[volume_table]
    cmp rcx,rax
    jne ms_none
.r: mov [r8],r9
    xor eax,eax
    ret
; ResetSystem: the GPU did not start
ms_reset:
    jmp gb20x_boot.gone
; the extra entry (rcx = the HAL's addresses)
ms_ready:
    mov rsi,rcx
    lea rdi,[g_hal]
    mov ecx,HAL_ENTRIES
    rep movsq
    jmp gb20x_boot.up

; ConOut: OutputString(this, *text), ClearScreen(this), SetCursorPosition(this,
; column, row)
ms_print:
    MS_IN
    push rbx
    push rbx
    mov rbx,rdx
    cmp byte [g_row0],0
    jne .r
.l: movzx edi,word [rbx]
    add rbx,2
    test edi,edi
    jz .r
    cmp edi,13                          ; (TIE's console adds it)
    je .l
    call kputc
    jmp .l
.r: pop rbx
    pop rbx
    xor eax,eax
    MS_OUT
ms_cursor:
    test r8,r8
    setz [g_row0]
    xor eax,eax
    ret
; ConIn ReadKeyStroke(this, *key)
ms_key:
    mov dword [rdx],0x20 << 16
    xor eax,eax
    ret

; PciIo.Mem Read / Write(this, width, bar, offset, count, *buffer): 32 bits wide
ms_mem_rd:
    MS_IN
    call .where
    jne .bad
.rd:mov eax,[rsi]
    mov [rdi],eax
    add rsi,4
    add rdi,4
    dec rcx
    jnz .rd
    xor eax,eax
    MS_OUT
.bad:
    mov rax,EFI_BAD
    MS_OUT
.where:                                 ; -> rsi = register, rdi = buffer, rcx = count; ZF
    lea rax,[g_bar]
    mov rsi,[rax+r8*8]
    lea rax,[g_bar_len]
    mov r10,[rax+r8*8]
    mov rcx,[MS_A5]
    lea rax,[r9+rcx*4]
    add rsi,r9
    mov rdi,[MS_A6]
    cmp r8,3
    jae .no
    test rcx,rcx
    jz .no
    cmp rax,r10
    ja .no
    cmp edx,2
    ret
.no:
    test rsp,rsp                        ; (not zero)
    ret
ms_mem_wr:
    MS_IN
    call ms_mem_rd.where
    jne ms_mem_rd.bad
.wr:mov eax,[rdi]
    mov [rsi],eax
    add rsi,4
    add rdi,4
    dec rcx
    jnz .wr
    xor eax,eax
    MS_OUT
; PciIo.Pci.Read(this, width, offset, count, *buffer)
ms_cfg_rd:
    mov r10,[g_page]
    mov r11,[rsp+40]
.l: mov eax,[r10+r8]
    mov [r11],eax
    add r8,4
    add r11,4
    dec r9
    jnz .l
    xor eax,eax
    ret
; GetLocation(this, *segment, *bus, *device, *function)
ms_location:
    MS_IN
    push r8
    push r9
    mov rdi,[g_page]
    call pci_bdf
    pop r9
    pop r8
    mov ecx,eax
    shr ecx,16
    mov [rdx],rcx
    movzx ecx,ah
    mov [r8],rcx
    mov ecx,eax
    shr ecx,3
    and ecx,31
    mov [r9],rcx
    and eax,7
    mov rcx,[MS_A5]
    mov [rcx],rax
    xor eax,eax
    MS_OUT
; Attributes(this, operation, attributes, *result): get, enable, disable; the
; bus master bit is all the driver changes
ms_attributes:
    MS_IN
    mov rdi,[g_page]
    movzx eax,word [rdi+4]
    cmp edx,1
    jb .get
    mov ecx,eax
    or ecx,4
    and eax,~4
    test r8d,0x400
    jz .ok
    cmp edx,2
    cmove eax,ecx
    mov edx,eax
    mov esi,4
    call pci_write16
    jmp .ok
.get:
    and eax,7                           ; I/O, memory, bus master: bits 8, 9, 10
    shl eax,8
    mov [r9],rax
.ok:
    xor eax,eax
    MS_OUT
; GetBarAttributes(this, index, *supports, **resources): one ACPI descriptor
ms_bar:
    cmp rdx,3
    jae ms_none
    lea rax,[g_bar_len]
    mov rcx,[rax+rdx*8]
    test rcx,rcx
    jz ms_none
    lea rax,[g_bar]
    mov r8,[rax+rdx*8]
    lea rax,[g_res]
    mov byte [rax],0x8a                 ; QWORD address space, memory
    mov byte [rax+3],0
    mov [rax+14],r8
    mov [rax+38],rcx
    mov byte [rax+46],0x79
    mov [r9],rax
    xor eax,eax
    ret

; the volume: OpenVolume(this, **root); Open(this, **new, *name, mode,
; attributes), GetInfo(this, *type, *bytes, *buffer), Read(this, *bytes, *buffer)
ms_volume:
    lea rax,[file_table]
    mov [rdx],rax
    xor eax,eax
    ret
ms_open:
    push rdi
    push rsi
    lea r10,[files]
.f: mov rdi,[r10]
    test rdi,rdi
    jz .none
    mov rsi,r8
    add rsi,10                          ; past "\BMB\"
.c: movzx eax,byte [rdi]
    cmp ax,[rsi]
    jne .next
    inc rdi
    add rsi,2
    test eax,eax
    jnz .c
    mov rax,[r10+8]
    mov r11,[r10+16]
    test rax,rax
    jnz .found
    mov rax,[payloads+16]               ; GSP.ELF: read before ExitBootServices
    mov r11,[payloads+24]
.found:
    mov [g_file],rax
    mov [g_file_len],r11
    mov qword [g_file_at],0
    lea rax,[file_table]
    mov [rdx],rax
    xor eax,eax
    jmp .r
.next:
    add r10,24
    jmp .f
.none:
    mov rax,EFI_NOT_FOUND
.r: pop rsi
    pop rdi
    ret
ms_info:
    mov rax,[g_file_len]
    mov [r9+8],rax
    xor eax,eax
    ret
ms_read:
    push rdi
    push rsi
    mov rcx,[g_file_len]
    sub rcx,[g_file_at]
    cmp rcx,[rdx]
    cmova rcx,[rdx]
    mov [rdx],rcx
    mov rsi,[g_file]
    add rsi,[g_file_at]
    add [g_file_at],rcx
    mov rdi,r8
    rep movsb
    pop rsi
    pop rdi
    xor eax,eax
    ret

; ---------------------------------------------------------------------------
; The data path: the HAL's calls (gpu/bm/gb20x/hook)
; ---------------------------------------------------------------------------
gb20x_alloc:
    jmp [g_hal+HAL_ALLOC]
gb20x_dma:
    jmp [g_hal+HAL_DMA]
gb20x_submit:
    jmp [g_hal+HAL_SUBMIT]
gb20x_wait:
    jmp [g_hal+HAL_WAIT]
gb20x_vram_free:
    jmp [g_hal+HAL_FREE]
gb20x_sm_count:
    jmp [g_hal+HAL_SMS]
; GF_CARD: the chip by the PCI id (gpu_ids: 0x2bxx is a GB202, 0x2cxx a GB203), and the memory that is free at the start
gb20x_card:
    call [g_hal+HAL_FREE]
    shr rax,20
    shl rax,32
    mov rcx,[g_page]
    movzx ecx,byte [rcx+3]
    add ecx,0x1b2 - 0x2b
    or rax,rcx
    ret
%ifdef BM_CC
cc_send:
    jmp [g_hal+HAL_SEND]
cc_back:
    jmp [g_hal+HAL_BACK]
cc_arm:
    jmp [g_hal+HAL_ARM]
cc_turn:
    jmp [g_hal+HAL_TURN]
gpu_report:                             ; (32 bytes, room, its bytes) -> bytes, or less than 0
    jmp [g_hal+HAL_REPORT]
%endif

; (rdi = descriptor, rsi = program, rdx = its bytes, rcx = constant bank 0,
; r8d = registers, r9d = shared bytes, r10 = the bank's CPU address): upstream's
; gpu_fill_qmd_base (kernels/sm86/dense/nvrm.asm), carried over, for SM120. The
; encoder makes the v05 descriptor of it (runtime/ops/encoders/qmd3.asm)
gb20x_fill_qmd:
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rcx
    mov ecx,QMD_SIZE / 8
    xor eax,eax
    rep stosq
    mov dword [rbx+4*4],QMD_DW4_FLAGS
    mov dword [rbx+5*4],QMD_DW5_INVALIDATE
    mov dword [rbx+11*4],QMD_DW11_FLAGS
    mov dword [rbx+12*4],1              ; grid 1, 1, 1
    mov dword [rbx+13*4],1
    mov dword [rbx+14*4],1
    mov eax,0x400
    cmp r9d,eax
    cmovb r9d,eax
    and r9d,0x3ffff
    or r9d,(0x1a << 25) | (9 << 18)     ; 32 KiB shared, 96 KiB L1
    mov [rbx+17*4],r9d
    mov dword [rbx+18*4],0x00010030     ; v03, block 1, 1, 1
    mov dword [rbx+19*4],0x00010001
    and r8d,0x1ff
    shl r8d,8
    or r8d,(9 << 17) | 1
    mov [rbx+20*4],r8d
    mov dword [rbx+23*4],1 << 27        ; one barrier
    mov [rbx+32*4],r12d
    shr r12,32
    and r12d,0x1ffff
    or r12d,0x30 << 19                  ; 768 bytes of constants
    mov [rbx+33*4],r12d
    mov [rbx+48*4],esi
    mov rax,rsi
    shr rax,32
    and eax,0x1ffff
    mov [rbx+49*4],eax
    shr rsi,8
    mov [rbx+8*4],esi
    shr rsi,32
    and esi,0x1ff
    shr rdx,8                           ; 256-byte units of prefetch, 1 to 511
    mov eax,1
    cmovz edx,eax
    mov eax,0x1ff
    cmp rdx,rax
    cmova rdx,rax
    shl edx,9
    or esi,edx
    or esi,QMD_SASS_SM120 << 24
    mov [rbx+51*4],esi
    mov rax,GPU_SHARED_MEM_WINDOW
    mov [r10+0x18],rax
    mov rax,GPU_LOCAL_MEM_WINDOW
    mov [r10+0x20],rax
    mov qword [r10+0x28],0xfffdc0
    pop r12
    pop rbx
    ret

section .rodata
; the cards: Blackwell GB202 and GB203 device ids of NVIDIA's open-gpu-kernel-
; modules README that clouds and workstations have. The driver checks the
; chip's own architecture register, whatever the id
%ifdef BMB_SIM
gpu_ids:        dw 0x11e8, 0
%else
gpu_ids:        dw 0x2bb5, 0x2bb1, 0x2bb4       ; RTX PRO 6000: Server, Workstation, Max-Q
                dw 0x2bb3, 0x2bbd, 0x2b85       ; RTX PRO 5000, 5500, GeForce RTX 5090
                dw 0x2c31, 0x2c3a               ; RTX PRO 4500: Workstation, Server
                dw 0
%endif
k_family:       db "nvidia-gb20x", 0
k_isa:          db "sm120", 0
k_gsp_name:     db "GSP.DAT", 0
k_gsp_ok:       db "gpu: GSP.DAT read, length and CRC32 as pinned", 13, 10, 0
k_gsp_missing:  db "gpu: no GSP.DAT on the boot volume (NVIDIA's firmware: scripts/gpu/firmware.sh install)", 13, 10, 0
k_gsp_bad:      db "gpu: GSP.DAT unreadable, or not the pinned length and CRC32", 13, 10, 0
k_cfg_ext:      db "gpu: configuration access past 0xff without ECAM: ", 0
k_cfg_ext_h:    db " handle ", 0
k_cfg_ext_o:    db " offset ", 0
k_no_fw:        db "gpu: no firmware loaded", 10, 0
k_no_gpu:       db "gpu: no nvidia-gb20x GPU on PCI", 10, 0
k_no_map:       db "gpu: a BAR of the GPU could not be sized or mapped", 10, 0
k_no_bar:       db "gpu: the GPU's register or memory BAR has no address (see the pci: lines); not started", 10, 0
k_no_mem:       db "gpu: no memory for the driver", 10, 0
k_failed:       db "gpu: nvidia-gb20x bring-up stopped (see above)", 10, 0
k_ready:        db "gpu: nvidia-gb20x ready: GSP-RM up, compute and copy channels, ", 0
k_sms:          db " SMs, ", 0
k_mib:          db " MiB free", 10, 0
f_elf:          db "GSP.ELF", 0
f_fmc:          db "FMC.BIN", 0
f_hash:         db "FMCHASH.BIN", 0
f_sig:          db "FMCSIG.BIN", 0
f_pkey:         db "FMCPKEY.BIN", 0
f_boot:         db "RMBOOT.BIN", 0
f_desc:         db "RMDESC.BIN", 0
%macro FW 2                             ; a file of FW_DIR, and its end
align 16, db 0
%strcat FW_PATH FW_DIR, "/", %2
%1:             incbin FW_PATH
%1 %+ _end:
%endmacro
FW b_fmc, "FMC.BIN"
FW b_hash, "FMCHASH.BIN"
FW b_sig, "FMCSIG.BIN"
FW b_pkey, "FMCPKEY.BIN"
FW b_boot, "RMBOOT.BIN"
FW b_desc, "RMDESC.BIN"
align 16, db 0
bmb_file:       incbin BMB_FILE
bmb_file_end:

section .data
align 8
gpu_family_gb20x:
    dq k_family, k_isa, ga10x_preload, gb20x_boot
    dq gb20x_alloc, gb20x_dma, gb20x_submit, gb20x_wait, gb20x_fill_qmd, gb20x_vram_free
    dq gb20x_sm_count, 0, gb20x_card
; name, bytes (0: GSP.DAT), length
files:
    dq f_elf, 0, 0
    dq f_fmc, b_fmc, b_fmc_end - b_fmc
    dq f_hash, b_hash, b_hash_end - b_hash
    dq f_sig, b_sig, b_sig_end - b_sig
    dq f_pkey, b_pkey, b_pkey_end - b_pkey
    dq f_boot, b_boot, b_boot_end - b_boot
    dq f_desc, b_desc, b_desc_end - b_desc
    dq 0
; the tables, at UEFI's offsets; ms_none where the driver calls nothing
%macro TABLE_TO 2                       ; (table, offset): filled up to it
    times (%2 - ($ - %1)) / 8 dq ms_none
%endmacro
efi_table:                              ; EFI_SYSTEM_TABLE
    times 40 db 0
    dq h_none, con_in_table, h_none, con_out_table, h_none, con_out_table
    dq runtime_table, boot_table, 0, 0
    dq ms_ready                         ; 120: TIE's (hook: ST_TIE_READY)
%ifdef BM_CC
extern cc_table
    dq cc_table                         ; 128: the session with a card in confidential mode (cc/)
%endif
boot_table:
    TABLE_TO boot_table, 64
    dq ms_pool, ms_ok                   ; AllocatePool, FreePool
    TABLE_TO boot_table, 152
    dq ms_protocol
    TABLE_TO boot_table, 248
    dq ms_stall, ms_ok                  ; Stall, SetWatchdogTimer
    TABLE_TO boot_table, 312
    dq ms_locate
runtime_table:
    TABLE_TO runtime_table, 104
    dq ms_reset
con_in_table:
    dq ms_ok, ms_key, 0
con_out_table:
    dq ms_ok, ms_print, ms_ok, ms_ok, ms_ok, ms_ok, ms_ok, ms_cursor, ms_ok, con_mode
con_mode:
    dd 1, 0, 7, 0, 1, 0                 ; cursor at column 0, row 1
pci_io_table:
    TABLE_TO pci_io_table, 16
    dq ms_mem_rd, ms_mem_wr
    TABLE_TO pci_io_table, 48
    dq ms_cfg_rd
    TABLE_TO pci_io_table, 72
    dq ms_map, ms_ok, ms_pages, ms_ok   ; Map, Unmap, AllocateBuffer, FreeBuffer
    TABLE_TO pci_io_table, 112
    dq ms_location, ms_attributes, ms_bar
loaded_image:
    times 24 db 0
    dq h_volume
volume_table:
    dq 0x10000, ms_volume
file_table:
    dq 0x10000, ms_open, ms_ok, ms_none, ms_read
    TABLE_TO file_table, 64
    dq ms_info
h_none:     db 0
h_image:    db 0
h_gpu:      db 0
h_volume:   db 0

section .bss
alignb 16
g_hal:      resq HAL_ENTRIES
g_back:     resq 1                      ; GF_BOOT's stack
g_page:     resq 1                      ; the GPU's configuration page
g_bar:      resq 3
g_bar_len:  resq 3
g_handles:  resq 1
g_file:     resq 1
g_file_len: resq 1
g_file_at:  resq 1
g_res:      resb 48
payloads:   resq 4                      ; +16, +24: GSP.DAT, its bytes
gpu_ecam:   resq 1
pci_cfg_ext_count: resq 1
pci_port_mode: resb 1
g_looked:   resb 1
g_row0:     resb 1
