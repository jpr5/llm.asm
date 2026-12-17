; ============================================================================
; gpu/bm/nvidia/gsp.inc -- the glue of TIE's NVIDIA GSP family adapters
; (gpu/bm/ga10x/family.asm: Ampere GA10x, SM86; gpu/bm/ad10x/family.asm: Ada
; AD10x, SM89), one gpu/bm/family.inc table each. A family file defines, then
; includes this file:
;   NV_TABLE      the table's symbol (gpu_family_ga10x, ...)
;   NV_NAME       its family name, NV_ISA its kernel ISA (strings)
;   NV_TIE_IDS    a macro: rows of TIE's cloud SKUs (hal/gpu_ops.inc layout,
;                 offsets relative to upstream's gpu_pci_id_table)
;   NV_TIE_NAMES  a macro: the strings those rows name
;   GPU_TARGET_AD10X  for Ada: upstream's own compile-time selection (AD102
;                 bindata and signature section, ADA_COMPUTE_A, QMD 0x89, its
;                 PCI table in drivers/nvidia_ad10x)
;   NV_BEFORE_PROBE  optional, a macro: the family's own step after the BARs
;                 are mapped and before the driver's probe (BAR 0 at
;                 [pci_list+8]); may clobber rax, rcx, rdx, rsi, rdi, r8-r11
;
; The driver is upstream's, unmodified: 00-engine/baremetal/drivers/
; nvidia_ga10x (VBIOS FWSEC-FRTS, SEC2 booter, R610 GSP-RM over RPC, GMMU v2,
; compute 0xC7C0 / 0xC9C0 and copy 0xC7B5 channels), assembled here with
; upstream's own data and state files (data.inc, state.inc) and the booter
; blobs the build extracts from NVIDIA's open-gpu-kernel-modules
; (build/ga102_blobs.inc, GA102 or AD102 bindata).
; With `default rel` the whole of it is RIP-relative, so it links into TIE's
; position-independent image like the rest of it.
;
; What upstream's UEFI loader gives the driver, this file gives from TIE's
; platform instead:
;   - the PCI record of the GPU (pci_list, gpu_pci_record), from TIE's scan
;     (pci_find, pci_bar), after TIE's platform has placed any memory BARs
;     the firmware left unassigned (pci_assign_bars: EC2 g6 / g6e leave the
;     GPU's at zero) and turned on memory decoding and bus mastering
;     (pci_enable); configuration through upstream's pci_cfg.inc
;     accessors with an ECAM handle, or a type-1 port handle when ACPI has
;     no MCFG (EC2 x86: TIE's PCI is in port mode there too);
;   - BAR sizes (probed through the same accessors) and their mappings
;     (plat_map_mmio: uncacheable, BAR 1 and 3 above the identity map);
;   - GSP.DAT, NVIDIA's firmware, read from the ESP before ExitBootServices
;     (GF_PRELOAD), its length and CRC32 checked against the values the build
;     took from gpu/firmware.pins, its ELF sections parsed by the driver's
;     fw_sections;
;   - 4 KiB frames for the firmware's radix-3 table (frame_alloc), from
;     plat_alloc (identity-mapped: CPU VA == physical == GPU system address);
;   - the console (puts, emit, hex, nl) through TIE's kputc;
;   - the hand-over: upstream's probe ends by calling the engine
;     (ga102_run_m3); here that returns to GF_BOOT with the GPU ready.
; After the boot the data path is the driver's own m2_* functions, plus
; ga10x_alloc: upstream's bm_gpu_alloc (ga10x_qwen35.inc, the loader's glue),
; carried over: a VRAM bump allocator over 2 MiB GMMU pages, and a coherent
; system-memory pool identity-mapped into the GPU's address space.
; ============================================================================
bits 64
default rel

; what upstream's loader.asm defines before including the driver
%define UC_BITS 0x18
%define WC_BITS 0x80
%define EFI_ERROR 0x8000000000000000
%define GUEST 1
%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro
%macro field 2
    say %1
    mov rax,%2
    call hex
%endmacro
%imacro reserve_align 1
    alignb %1
%endmacro

%include "family.inc"

%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%define SYSPOOL_BYTES   (64 << 20)          ; upstream: Q35_SYSPOOL_PAGES * 4 KiB
%define VRAM_VA_BASE    0x0000002100000000  ; upstream ga102_run_qwen35
%ifndef GSP_BYTES
%error "GSP_BYTES and GSP_CRC32 come from gpu/firmware.pins (scripts/gpu/bm.sh)"
%endif

extern kputc, kputu, plat_alloc, plat_map_mmio, pci_find, pci_bar, pci_bdf, acpi_find
extern pci_assign_bars, pci_enable
extern efi_open, efi_pages_alloc, efi_puts

%ifndef NV_TABLE
%error "a family file defines NV_TABLE, NV_NAME, NV_ISA, NV_TIE_IDS, NV_TIE_NAMES"
%endif
global NV_TABLE

section .text
%include "pci_cfg.inc"
; hal/gpu_ops.inc's table layout; gpu_match_pci_id is this file's (below),
; so that TIE's cloud SKUs (tie_gpu_ids) join upstream's table without an edit
; to it (decision 59: cloud specifics stay TIE-side)
%define GPU_PCI_ENTRY_SIZE  24
%define GPU_PCI_DEV_VENDOR  0
%define GPU_PCI_FLAGS       4
%define GPU_PCI_NAME_OFF    8
%define GPU_PCI_ARCH_OFF    12
%define GPU_PCI_TDP_OFF     16
%include "crc32.inc"
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_ga10x/radix3.asm"
%include "drivers/nvidia_ga10x/vbios_fwsec.asm"
%include "drivers/nvidia_ga10x/gmmu_v2.asm"
%include "drivers/nvidia_ga10x/ga10x_probe.inc"
%include "drivers/nvidia_ga10x/ga10x_m1.inc"
%include "drivers/nvidia_ga10x/ga10x_m2.inc"

; ---------------------------------------------------------------------------
; The loader services the driver calls. Each keeps every register but rax
; (upstream's keep at least that much), and aligns the stack for TIE.
; ---------------------------------------------------------------------------
%macro TSAVE 0
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbp
    mov rbp,rsp
    and rsp,-16
%endmacro
%macro TRESTORE 0
    mov rsp,rbp
    pop rbp
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
%endmacro

; emit(al)
emit:
    push rax
    TSAVE
    movzx edi,al
    cmp edi,13                          ; the driver writes CR LF; TIE's console adds the CR
    je .r
    call kputc
.r: TRESTORE
    pop rax
    ret
; puts(rdi = NUL-terminated)
puts:
    push rax
    push rdi
.l: mov al,[rdi]
    test al,al
    jz .d
    call emit
    inc rdi
    jmp .l
.d: pop rdi
    pop rax
    ret
nl:
    push rax
    mov al,10
    call emit
    pop rax
    ret
; hex(rax): 16 digits
hex:
    push rbx
    push rcx
    push rax
    mov rbx,rax
    mov ecx,16
.d: rol rbx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,7
.e: call emit
    dec ecx
    jnz .d
    pop rax
    pop rcx
    pop rbx
    ret
; gpu_match_pci_id(eax = device << 16 | vendor) -> rax = table entry or 0:
; TIE's cloud SKUs first, then upstream's table. Every entry's name, arch
; and TDP offsets are relative to upstream's gpu_pci_id_table, as its users
; expect. Keeps every register but rax and rdx.
gpu_match_pci_id:
    push rbx
    lea rbx,[tie_gpu_ids]
    call .walk
    test rax,rax
    jnz .r
    lea rbx,[gpu_pci_id_table]
    call .walk
.r: pop rbx
    ret
.walk:
    mov edx,[rbx+GPU_PCI_DEV_VENDOR]
    test edx,edx
    jz .none
    cmp edx,eax
    je .found
    add rbx,GPU_PCI_ENTRY_SIZE
    jmp .walk
.found:
    mov rax,rbx
    ret
.none:
    xor eax,eax
    ret

; frame_alloc() -> rax = a zeroed 4 KiB frame, or 0
frame_alloc:
    TSAVE
    mov edi,4096
    call plat_alloc
    TRESTORE
    ret
; the loader's GOP framebuffer may live in BAR 1; TIE's console is a UART
gpu_restore_bar1_fb:
    ret
; the probe's last step: upstream runs its engine here; TIE's engine runs
; after GF_BOOT returns
ga102_run_m3:
    mov byte [ga10x_ready],1
    mov eax,1
    ret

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

; ---------------------------------------------------------------------------
; GF_BOOT: find a GA10x GPU in TIE's PCI scan, give the driver its record,
; map its BARs, run upstream's gpu_probe (FWSEC-FRTS, booter, GSP-RM, GMMU,
; channels, hello kernel). -> rax = 0, or -1 (printed)
; ---------------------------------------------------------------------------
ga10x_boot:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp qword [payloads+16],0
    je .no_fw
    ; device ids of both tables (vendor 10de), for TIE's pci_find
    lea rdi,[ga10x_ids]
    xor ecx,ecx
    lea rsi,[tie_gpu_ids]
    call .ids
    lea rsi,[gpu_pci_id_table]
    call .ids
    jmp .ids_done
.ids:
    mov eax,[rsi]
    test eax,eax
    jz .ids_r
    cmp ax,0x10de
    jne .ids_next
    shr eax,16
    mov [rdi+rcx*2],ax
    inc ecx
    cmp ecx,63
    jae .ids_r
.ids_next:
    add rsi,GPU_PCI_ENTRY_SIZE
    jmp .ids
.ids_r:
    ret
.ids_done:
    mov word [rdi+rcx*2],0
    mov edi,0x10de
    lea rsi,[ga10x_ids]
    call pci_find
    test rax,rax
    jz .no_gpu
    mov rbx,rax                         ; TIE's page of the function
    ; memory BARs the firmware left at zero (EC2 g6, g6e): placed by TIE's
    ; platform inside the parent bridge's windows; nothing where they are set
    mov rdi,rbx
    call pci_assign_bars
    mov rdi,rbx                         ; memory decoding and bus mastering on
    call pci_enable
    mov rdi,rbx
    call pci_bdf
    mov r12,rax                         ; bus << 8 | devfn
    ; the upstream record: devfn, bus, segment 0, device:vendor, BARs
    lea r13,[pci_list]
    mov [r13],r12b
    mov rax,r12
    shr rax,8
    mov [r13+1],al
    mov eax,[rbx]
    mov [r13+4],eax
    xor r14d,r14d
.bar:
    mov rdi,rbx
    mov esi,r14d
    call pci_bar
    mov [r13+8+r14*8],rax
    inc r14d
    cmp r14d,6
    jb .bar
    mov dword [pci_count],1
    mov [gpu_pci_record],r13
    ; registers (BAR 0) and aperture (BAR 1) must have addresses: the driver
    ; would otherwise write through address 0 into RAM
    cmp qword [r13+8],0
    je .no_bar
    cmp qword [r13+16],0
    je .no_bar
    ; configuration handle: ECAM when ACPI has an MCFG, else type-1 ports
    mov edi,'MCFG'
    call acpi_find
    test rax,rax
    jz .ports
    mov [gpu_ecam],rbx
    mov byte [pci_port_mode],0
    jmp .sizes
.ports:
    mov eax,r12d
    shl eax,8
    or eax,0x80000000
    mov [gpu_ecam],rax
    mov byte [pci_port_mode],1
.sizes:
    ; BAR 0, 1, 3 sized through the accessors (TIE's own probe writes only
    ; its copy in port mode), then mapped
    mov r15,[gpu_ecam]
    lea r13,[pci_list]
    lea r14,[bar_lengths]
    xor ebx,ebx
.size:
    mov rax,[r13+8+rbx*8]
    test rax,rax
    jz .size_next
    mov edi,ebx
    call ga10x_bar_size
    mov [r14+8+rbx*8],rax
    test rax,rax
    jz .size_next
    mov rdi,[r13+8+rbx*8]
    mov rsi,rax
    call plat_map_mmio
    test rax,rax
    jnz .no_map
.size_next:
    inc ebx
    cmp ebx,6
    jb .size
    mov qword [gop_owner],-1
    mov qword [fb],0
    ; the firmware's ELF sections, as upstream's load_file does
    mov rdi,[payloads+16]
    mov rsi,[payloads+24]
    lea rdx,[fw_ranges]
    call fw_sections
    test eax,eax
    jz .bad_fw
    ; the family's own step before the driver touches the GPU, if it has one
    ; (AD10x: the ERoT's grant of the EEPROM, so the VBIOS can be read)
%ifmacro NV_BEFORE_PROBE 0
    NV_BEFORE_PROBE
%endif
    mov byte [ga10x_ready],0
    call gpu_probe
    cmp byte [ga10x_ready],0
    je .failed
    ; the allocators of the data path
    mov edi,SYSPOOL_BYTES
    call plat_alloc
    test rax,rax
    jz .failed
    mov [ga_sys_cur],rax
    add rax,SYSPOOL_BYTES
    mov [ga_sys_end],rax
    mov rax,VRAM_VA_BASE
    mov [ga_vram_va_cur],rax
    mov [ga_vram_va_mapped],rax
    say k_ready
    call nv_query_sms
    xor eax,eax
    jmp .ret
.no_fw:
    say k_no_fw
    jmp .fail
.no_gpu:
    say k_no_gpu_tie
    jmp .fail
.no_map:
    say k_no_map
    jmp .fail
.no_bar:
    say k_no_bar
    jmp .fail
.bad_fw:
    say k_bad_fw
    jmp .fail
.failed:
    say k_failed
.fail:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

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

; ---------------------------------------------------------------------------
; GF_ALLOC: upstream's bm_gpu_alloc (ga10x_qwen35.inc), carried over.
; (rdi = bytes, rsi = flags) -> rax = GPU VA, or 0.
;   flags & 2: coherent system memory, CPU VA == GPU VA == physical
;   otherwise: VRAM, 256-byte bump over 2 MiB GMMU pages
; ---------------------------------------------------------------------------
ga10x_alloc:
    push rbx
    push r12
    push r13
    push r14
    test esi,2
    jnz .sys
    lea r12,[rdi+255]
    and r12,-256
    test r12,r12
    jnz .vsz
    mov r12d,256
.vsz:
    mov rbx,[ga_vram_va_cur]
    lea r13,[rbx+r12]
    cmp r13,[ga_vram_va_mapped]
    jbe .vram_ok
    mov rax,r13
    sub rax,[ga_vram_va_mapped]
    add rax,0x1fffff
    shr rax,21                          ; 2 MiB pages to map
    mov r14,rax
    shl rax,21
    mov rcx,[m2_vram_cur]
    add rcx,rax
    cmp rcx,[m2_vram_limit]
    ja .oom
    mov rdi,[ga_vram_va_mapped]
    mov rsi,[m2_vram_cur]
    mov rdx,r14
    xor ecx,ecx                         ; aperture 0: video memory
    xor r8d,r8d                         ; cached in the GPU's L2
    call m2_map_pages_2m
    test eax,eax
    jz .oom
    shl r14,21
    add [ga_vram_va_mapped],r14
    add [m2_vram_cur],r14
    call m2_tlb_invalidate
.vram_ok:
    mov [ga_vram_va_cur],r13
    mov rax,rbx
    jmp .out
.sys:
    lea r12,[rdi+4095]
    and r12,-4096
    test r12,r12
    jnz .ssz
    mov r12d,4096
.ssz:
    mov rbx,[ga_sys_cur]
    lea r13,[rbx+r12]
    cmp r13,[ga_sys_end]
    ja .oom
    mov rdi,rbx
    mov rcx,r12
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    mov rdi,rbx                         ; GPU VA == physical, coherent system memory
    mov rsi,rbx
    mov rdx,r12
    shr rdx,12
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .oom
    call m2_tlb_invalidate
    mov [ga_sys_cur],r13
    mov rax,rbx
    jmp .out
.oom:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

ga10x_vram_free:
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    ret

; ---------------------------------------------------------------------------
; GF_SM_COUNT: the enabled SMs found at boot (nv_query_sms), 0 if unknown.
; nv_query_sms asks GSP-RM, on the driver's own client and subdevice,
; NV2080_CTRL_CMD_GR_GET_INFO_V2 (0x20801228, NVIDIA's ctrl2080gr.h, 528-byte
; NV0080_CTRL_GR_GET_INFO_V2_PARAMS with the list inline) for
; SHADER_PIPE_SUB_COUNT (0x09: enabled TPCs) and LITTER_NUM_SM_PER_TPC (0x20),
; as the Linux engine does through NVRM. If GSP-RM refuses, the family's SKU
; row (NV_TIE_SMS, by PCI device id) gives it; else 0.
; ---------------------------------------------------------------------------
ga10x_sm_count:
    mov eax,[nv_sms]
    ret

nv_query_sms:
    push rbx
    lea rdi,[m2_params]
    mov rcx,528
    call m2_zero
    mov dword [m2_params+0],2           ; grInfoListSize
    mov dword [m2_params+4],0x09        ; SHADER_PIPE_SUB_COUNT
    mov dword [m2_params+12],0x20       ; LITTER_NUM_SM_PER_TPC
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,0x20801228                  ; NV2080_CTRL_CMD_GR_GET_INFO_V2
    lea rcx,[m2_params]
    mov r8d,528
    call m2_rm_control
    test eax,eax
    jz .sku
    mov eax,[m2_params+8]
    imul eax,[m2_params+16]
    test eax,eax
    jz .sku
    cmp eax,1024
    ja .sku
    mov [nv_sms],eax
    lea rbx,[k_sms_gsp]
    jmp .say
.sku:
    lea rdx,[tie_gpu_sms]
    mov ecx,[pci_list+4]
    shr ecx,16                          ; device id
.row:
    mov eax,[rdx]
    test eax,eax
    jz .none
    cmp eax,ecx
    je .hit
    add rdx,8
    jmp .row
.hit:
    mov eax,[rdx+4]
    mov [nv_sms],eax
    lea rbx,[k_sms_sku]
    jmp .say
.none:
    say k_sms_none
    pop rbx
    ret
.say:
    say k_sms
    mov edi,[nv_sms]
    call kputu
    mov rdi,rbx
    call puts
    pop rbx
    ret

section .rodata
align 8
NV_TABLE:
    dq k_family, k_isa, ga10x_preload, ga10x_boot
    dq ga10x_alloc, m2_dma_copy, m2_submit_comp, m2_wait_u64, m2_fill_qmd_base, ga10x_vram_free
    dq ga10x_sm_count
k_family:       db NV_NAME, 0
k_isa:          db NV_ISA, 0
k_gsp_name:     db "GSP.DAT", 0
k_gsp_ok:       db "gpu: GSP.DAT read, length and CRC32 as pinned", 13, 10, 0
k_gsp_missing:  db "gpu: no GSP.DAT on the boot volume (NVIDIA's firmware: scripts/gpu/firmware.sh install)", 13, 10, 0
k_gsp_bad:      db "gpu: GSP.DAT unreadable, or not the pinned length and CRC32", 13, 10, 0
k_no_fw:        db "gpu: no firmware loaded", 10, 0
k_no_gpu_tie:   db "gpu: no ", NV_NAME, " GPU on PCI", 10, 0
k_no_map:       db "gpu: no memory for the BAR mappings", 10, 0
k_no_bar:       db "gpu: the GPU's BAR 0 or BAR 1 has no address (see the pci: lines); not started", 10, 0
k_bad_fw:       db "gpu: GSP.DAT sections not as expected", 10, 0
k_failed:       db "gpu: ", NV_NAME, " bring-up stopped (see above)", 10, 0
k_ready:        db "gpu: ", NV_NAME, " ready: GSP-RM up, GMMU, compute and copy channels", 10, 0
k_sms:          db "gpu: ", 0
k_sms_gsp:      db " SMs (GSP-RM GR_GET_INFO_V2)", 10, 0
k_sms_sku:      db " SMs (the family's SKU row; GSP-RM did not answer)", 10, 0
k_sms_none:     db "gpu: SM count unknown (the model engine assumes 80)", 10, 0

; upstream's data (strings, tables, the PCI ID table) and the booter blobs
section .data
%ifndef NET_PCI_F_PCH
%define NET_PCI_F_PCH 1                 ; hal/net_ops.inc's, for data.inc's NIC table
%endif
%include "data.inc"
%include "build/ga102_blobs.inc"
; NVIDIA GPUs of cloud instances that upstream's table does not list (the
; family file's NV_TIE_IDS rows); the entries' offsets are relative to
; upstream's table (gpu_match_pci_id).
; TIE_SKU device, flags (3: GSP, no display), name, arch
%macro TIE_SKU 4
    dd (%1 << 16) | 0x10de, %2
    dd (%3 - gpu_pci_id_table), (%4 - gpu_pci_id_table)
    dd (k_tie_cloud - gpu_pci_id_table), 0
%endmacro
align 8, db 0
tie_gpu_ids:
    NV_TIE_IDS
    dd 0, 0, 0, 0, 0, 0
    NV_TIE_NAMES
k_tie_cloud:    db `(CLOUD VM)`, 0
; enabled SMs of TIE's cloud SKUs (NV_TIE_SMS rows: dd device, SMs), used
; only if GSP-RM does not answer GR_GET_INFO_V2
align 4, db 0
tie_gpu_sms:
%ifmacro NV_TIE_SMS 0
    NV_TIE_SMS
%endif
    dd 0, 0
; data.inc's NIC table names upstream's own NIC drivers, which TIE has no use for
align 4, db 0
e1000_ops:      dd 0, 0, 0, 0
rtl8168h_ops:   dd 0, 0, 0, 0

section .bss
%define TCP_MAX_CONNS 32
%define TCP_RX_BUF_CAP 16384
%include "state.inc"
alignb 8
ga10x_ready:        resb 8
ga_sys_cur:         resq 1
ga_sys_end:         resq 1
ga_vram_va_cur:     resq 1
ga_vram_va_mapped:  resq 1
ga10x_ids:          resw 64
nv_sms:             resd 1
