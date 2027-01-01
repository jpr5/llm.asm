; ============================================================================
; gpu/vfio/plat.asm -- the linux-vfio platform: what x86/baremetal/platform
; gives TIE's GPU image, given from a Linux process instead, so that the same
; objects run in a container: the GPU engine (gpu/bm/engine.asm), the family
; adapters (gpu/bm/<family>, gsp.inc, upstream's driver), the kernel packs and
; model engine blobs, all unchanged. The program's front is
; gpu/vfio/worker.asm: the worker protocol of TIE's Go server, which is the
; HTTP front end of the container (the no-OS images keep their own HTTP).
;
; What this file replaces (of x86/baremetal/platform):
;   UEFI start (efi.asm)  lv_entry: from gpu/vfio/loader.asm, then lv_main
;       (worker.asm) with the process's argc, argv, envp; GSP.DAT through
;       efi_open from $TIE_FIRMWARE (default /firmware, read-only from the
;       host) as gsp_ga10x.bin;
;   memory, page tables (kernel.asm, mmu.asm)  plat_alloc from the 1 GiB
;       hugepage the loader moved to VA == PA (gpu/vfio/loader.asm): what the
;       GPU is given by address must be physical (noiommu) or VA == IOVA
;       (type1); plat_alloc_low, stacks, pt_set from mmap / mprotect;
;   PCI (pci.asm, pci_assign.asm, acpi.asm)  one GPU through VFIO: the config
;       region (gpu/vfio/pci_cfg.inc replaces upstream's accessors), BARs
;       mapped at VA == their bus addresses (plat_map_mmio), as the no-OS
;       image's identity map has them; the host's kernel assigned the BARs;
;   console, clock (console.asm, clock.asm)  stderr (stdout carries the
;       worker's frames), CLOCK_MONOTONIC.
; SIGPIPE is blocked: a write to a front end that is gone is an error. The
; other signals keep their default actions (the Go server ends its worker
; with EOF on stdin, then SIGTERM).
;
; With NVRM defined (scripts/gpu/vfio.sh nvidia-linux) it is the platform of
; the program that leaves the GPU to NVIDIA's kernel driver
; (gpu/bm/linux/family.asm): an ordinary static executable (_start here, no
; loader), its memory from mmap, no VFIO, no firmware. With AMDVF beside it
; (vfio.sh amd-v710) the family drives the GPU itself, with VFIO calls of its
; own (gpu/vfio/amd), and gives it no host memory: the same ordinary program.
; ============================================================================
%include "bm.inc"

%define SYS_READ        0
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_FSTAT       5
%define SYS_LSEEK       8
%define SYS_MMAP        9
%define SYS_MPROTECT    10
%define SYS_MUNMAP      11
%define SYS_SIGPROCMASK 14
%define SYS_IOCTL       16
%define SYS_PREAD64     17
%define SYS_PWRITE64    18
%define SYS_NANOSLEEP   35
%define SYS_READLINK    89
%define SYS_GETDENTS64  217
%define SYS_CLOCK_GET   228
%define SYS_EXIT_GROUP  231
%define SYS_SCHED_GETAFF 204
%define MAP_SHARED      0x01
%define MAP_PRIVATE     0x02
%define MAP_ANONYMOUS   0x20
%define MAP_32BIT       0x40
%define MAP_POPULATE    0x8000
%define MAP_NOREPLACE   0x100000
%define EEXIST          17
%define MAPPED          8               ; ranges of the GPU's registers that plat_map_mmio remembers
%define VFIO_SET_IOMMU          0x3B66
%define VFIO_GROUP_SET_CONTAINER 0x3B68
%define VFIO_GROUP_GET_DEVICE_FD 0x3B6A
%define VFIO_DEVICE_GET_REGION_INFO 0x3B6C
%define VFIO_IOMMU_MAP_DMA      0x3B71
%define VFIO_TYPE1V2            3
%define VFIO_NOIOMMU            8
%define CON_BUF         4096
%define PATH_MAX        512
%define HP_BYTES        (1 << 30)


extern lv_main

section .text
global lv_entry, lv_env_get, lv_mmap
global kputc, kwrite, kputs, kputu, kputx
global plat_alloc, plat_alloc_low, plat_free, plat_mem_total, plat_exit
global plat_fatal, plat_ncpus, plat_stack_alloc, plat_stack_free, pt_set
global plat_map_mmio, plat_clock_ns, plat_unix_time, clock_ms, plat_ahead
global g_tsc_hz, g_mem_used
%ifndef NVRM
global g_fw, g_fw_len                   ; gsp_dat.inc leaves the firmware there for the no-OS image's proof; nobody reads it here
%endif
global efi_open, efi_puts
%ifdef NVRM
global _start
%else
global efi_pages_alloc, plat_dma_alloc
global pci_find, pci_bar, pci_bdf, pci_assign_bars, pci_enable, acpi_find
global g_vfio_dev, g_vfio_cfg_off, g_vfio_cfg_size
%endif

; SYS n: a system call that keeps every register but rax (rcx and r11 kept)
%macro SYS 1
    push rcx
    push r11
    mov eax,%1
    syscall
    pop r11
    pop rcx
%endmacro

; ---------------------------------------------------------------------------
; lv_entry(rdi = image base, rsi = initial stack, rdx = first free byte of the
; hugepage, rcx = its end, r8 = the hugepage) -- from gpu/vfio/loader.asm.
; Memory, clock and console, then the program's front: lv_main(rdi = the
; initial stack: argc, argv, envp) -> exit status.
; ---------------------------------------------------------------------------
%ifdef NVRM
_start:
    mov rsi,rsp
    xor edx,edx
    xor ecx,ecx
    xor r8d,r8d
    mov byte [rel g_arena_said],1       ; plat_alloc is mmap: nothing to say
%endif
lv_entry:
    and rsp,-16
    mov [rel g_arena_cur],rdx
    mov [rel g_arena_start],rdx
    mov [rel g_arena_end],rcx
    mov [rel g_hp_base],r8
    mov [rel g_stack0],rsi
    mov rax,[rsi]                       ; argc
    lea rax,[rsi+rax*8+16]              ; envp
    mov [rel g_envp],rax
    mov qword [rel g_t0_ns],0
    call plat_clock_ns
    mov [rel g_t0_ns],rax
    sub rsp,16                          ; SIGPIPE blocked: EPIPE instead
    mov qword [rsp],1 << 12
    xor edi,edi                         ; SIG_BLOCK
    mov rsi,rsp
    xor edx,edx
    mov r10d,8
    SYS SYS_SIGPROCMASK
    add rsp,16
    call tsc_calibrate
%ifdef AMDVF
    KPUTS `tie-gpu: TIE's GPU engine on TIE's own driver for the Radeon PRO V710 (platform linux-amdvf)\n`
%elifdef NVRM
    KPUTS `tie-gpu: TIE's GPU engine on NVIDIA's kernel driver (platform linux-nvidia)\n`
%else
    KPUTS `tie-gpu: TIE's GPU image in a Linux process (platform linux-vfio)\n`
    KPUTS "memory: 1 GiB hugepage at VA == PA "
    mov rdi,[rel g_hp_base]
    call kputx
    KPUTS ", image data and bss there, "
    mov rdi,[rel g_arena_end]
    sub rdi,[rel g_arena_cur]
    shr rdi,20
    call kputu
    KPUTS ` MiB free for the GPU's memory\n`
%endif
    mov rdi,[rel g_stack0]
    call lv_main
    mov edi,eax
    jmp plat_exit

; env_get(rdi = "NAME=") -> rax = the value in the environment, or 0
lv_env_get:
env_get:
    push rbx
    push r12
    mov r12,rdi
    mov rbx,[rel g_envp]
.e: mov rsi,[rbx]
    test rsi,rsi
    jz .none
    mov rdi,r12
.c: mov al,[rdi]
    test al,al
    jz .hit
    cmp al,[rsi]
    jne .next
    inc rdi
    inc rsi
    jmp .c
.hit:
    mov rax,rsi
    jmp .r
.next:
    add rbx,8
    jmp .e
.none:
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; file_slurp(rdi = path, rsi = buffer, rdx = room) -> rax = bytes, or -1
file_slurp:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13,rdx
    xor esi,esi
    SYS SYS_OPEN
    test rax,rax
    js .r
    mov rbx,rax
    xor r8d,r8d                         ; bytes read
.l: mov rdi,rbx
    lea rsi,[r12+r8]
    mov rdx,r13
    sub rdx,r8
    jz .d
    SYS SYS_READ
    test rax,rax
    jle .d
    add r8,rax
    jmp .l
.d: mov rdi,rbx
    SYS SYS_CLOSE
    mov rax,r8
.r: pop r13
    pop r12
    pop rbx
    ret

; mmap_anon(rdi = bytes) -> rax = zeroed private memory, or 0 (lv_mmap:
; the same for gpu/vfio/worker.asm)
lv_mmap:
mmap_anon:
    push rdi
    push rsi
    push rdx
    push r8
    push r9
    push r10
    mov rsi,rdi
    xor edi,edi
    mov edx,3
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS
.go:
    mov r8,-1
    xor r9d,r9d
    SYS SYS_MMAP
    cmp rax,-4095
    jb .r
    xor eax,eax
.r: pop r10
    pop r9
    pop r8
    pop rdx
    pop rsi
    pop rdi
    ret

; ---------------------------------------------------------------------------
; Console: stderr, a line at a time. Every function keeps every register but
; rax (the platform's callers, upstream's driver glue among them, may count
; on more than the ABI gives).
; ---------------------------------------------------------------------------
; kputc(dil = byte)
kputc:
    push rcx
    mov rcx,[rel g_con_len]
    lea rax,[rel g_con_buf]
    mov [rax+rcx],dil
    inc rcx
    mov [rel g_con_len],rcx
    cmp dil,10
    je .flush
    cmp rcx,CON_BUF
    jb .r
.flush:
    call con_flush
.r: pop rcx
    ret

con_flush:
    push rcx
    push rdx
    push rsi
    push rdi
    push r11
    xor esi,esi                         ; written
.l: mov rdx,[rel g_con_len]
    sub rdx,rsi
    jbe .d
    lea rax,[rel g_con_buf]
    add rsi,rax
    push rsi
    mov edi,2
    mov eax,SYS_WRITE
    syscall
    pop rsi
    lea rcx,[rel g_con_buf]
    sub rsi,rcx
    test rax,rax
    jle .d                              ; stderr gone: drop the line
    add rsi,rax
    jmp .l
.d: mov qword [rel g_con_len],0
    pop r11
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

; kwrite(rdi = buffer, rsi = length)
kwrite:
    push rdi
    push rsi
    push rbx
    mov rbx,rdi
.l: test rsi,rsi
    jz .d
    push rdi
    movzx edi,byte [rbx]
    call kputc
    pop rdi
    inc rbx
    dec rsi
    jmp .l
.d: pop rbx
    pop rsi
    pop rdi
    ret

; kputs(rdi = NUL-terminated string)
kputs:
    push rdi
    push rbx
    mov rbx,rdi
.l: movzx edi,byte [rbx]
    test edi,edi
    jz .d
    call kputc
    inc rbx
    jmp .l
.d: pop rbx
    pop rdi
    ret

; kputu(rdi = value): decimal
kputu:
    push rdi
    push rdx
    push rcx
    push rbx
    sub rsp,32
    mov rax,rdi
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov ecx,10
.d: xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    test rax,rax
    jnz .d
    mov rdi,rbx
    call kputs
    add rsp,32
    pop rbx
    pop rcx
    pop rdx
    pop rdi
    ret

; kputx(rdi = value): 16 hex digits
kputx:
    push rdi
    push rcx
    push rbx
    mov rbx,rdi
    mov ecx,16
.d: rol rbx,4
    mov edi,ebx
    and edi,15
    add edi,'0'
    cmp edi,'9'
    jbe .p
    add edi,'A' - '9' - 1
.p: call kputc
    dec ecx
    jnz .d
    pop rbx
    pop rcx
    pop rdi
    ret

efi_puts:
    jmp kputs

; plat_exit(edi = code): does not return
plat_exit:
    call con_flush
    mov eax,SYS_EXIT_GROUP
    syscall
    hlt
; plat_fatal(rdi = message)
plat_fatal:
    call kputs
    mov edi,10
    call kputc
    mov edi,1
    jmp plat_exit

; ---------------------------------------------------------------------------
; Memory
; plat_alloc(rdi = bytes) -> rax = zeroed block (4 KiB aligned, 2 MiB from
; 2 MiB up), or 0: from the hugepage (VA == PA), so that whatever the driver
; gives the GPU by address (frames of the firmware's radix-3 table, the
; system-memory pool, the firmware) is where the GPU looks. Bump allocation,
; as the no-OS platform's; plat_free gives nothing back. When the hugepage is
; full the block comes from mmap and cannot be handed to the GPU: said once.
; plat_dma_alloc(rdi = bytes): the same for memory that the GPU is given (gpu/bm/
; nvidia/gsp.inc, DMA_ALLOC): from the hugepage, or 0.
; ---------------------------------------------------------------------------
%ifndef NVRM
plat_dma_alloc:
    push rcx
    lea rcx,[rdi+4095]                  ; as plat_alloc will take it
    and rcx,-4096
    cmp rcx,1 << 21
    jb .small
    add rcx,(1 << 21) - 1
.small:
    mov rax,[rel g_arena_end]
    sub rax,[rel g_arena_cur]
    cmp rcx,rax
    pop rcx
    ja .none                            ; (nothing else will do)
    jmp plat_alloc
.none:
    KPUTS `memory: the hugepage is full: the GPU can't be given more\n`
    xor eax,eax
    ret
%endif
plat_alloc:
    push rcx
    push rdx
    push rdi
    add rdi,4095
    jc .none                            ; more than there can be: rounded up it would be a small block
    and rdi,-4096
    jnz .sz
    mov edi,4096
.sz:
    mov ecx,4096
    mov edx,1 << 21
    cmp rdi,rdx
    cmovae ecx,edx
    dec rcx
    mov rax,[rel g_arena_cur]
    add rax,rcx
    not rcx
    and rax,rcx
    mov rdx,rax
    add rdx,rdi
    jc .mmap                            ; (which has no room for it either)
    cmp rdx,[rel g_arena_end]
    ja .mmap
    mov [rel g_arena_cur],rdx
    add [rel g_mem_used],rdi
    jmp .r
.mmap:
    cmp byte [rel g_arena_said],0
    jne .m
    mov byte [rel g_arena_said],1
    push rdi
    KPUTS `memory: the hugepage is full: further blocks are not DMA-able\n`
    pop rdi
.m: call mmap_anon                      ; (not counted: plat_mem_total is the hugepage's)
.r: pop rdi
    pop rdx
    pop rcx
    ret
.none:
    xor eax,eax
    jmp .r

%include "host_ahead.inc"
HOST_AHEAD plat_ahead

; plat_alloc_low(rdi = bytes) -> rax: zeroed, below 2 GiB (the model engine
; blob's tables are 32-bit absolute). MAP_32BIT looks in the second GiB only,
; which the hugepage fills when its physical address is 1 GiB (loader.asm
; moves it to VA == PA): thp_alloc then tries the addresses below it
plat_alloc_low:
    push rsi
    mov esi,MAP_32BIT
    call thp_alloc
    pop rsi
    ret

; thp_alloc(rdi = bytes, esi = more mmap flags) -> rax = zeroed private
; memory, 2 MiB aligned and advised for 2 MiB pages (MADV_HUGEPAGE: the
; kernel's transparent hugepages, "madvise" on Ubuntu), or 0
thp_alloc:
    push rsi
    push rdx
    push r8
    push r9
    push r10
    push rdi
    push rbx
    lea rbx,[rdi+0x1FFFFF]
    and rbx,-0x200000                   ; whole 2 MiB pages
    mov r10d,[rsp+48]                   ; the caller's esi
    or r10d,MAP_PRIVATE | MAP_ANONYMOUS
    lea rsi,[rbx+0x200000]              ; and room to align the start
    xor edi,edi
    mov edx,3
    mov r8,-1
    xor r9d,r9d
    SYS SYS_MMAP
    cmp rax,-4095
    jb .got
    test r10d,MAP_32BIT
    jz .fail
    and r10d,~MAP_32BIT
    or r10d,MAP_NOREPLACE
    mov edi,0x10000000
.low:
    SYS SYS_MMAP                        ; at rdi, or an error if it is taken
    cmp rax,-4095
    jb .got
    add edi,0x1000000
    cmp edi,0x40000000
    jb .low
    jmp .fail
.got:
    add rax,0x1FFFFF
    and rax,-0x200000
    push rax
    mov rdi,rax
    mov rsi,rbx
    mov edx,14                          ; MADV_HUGEPAGE
    SYS 28                              ; madvise
    pop rax
    jmp .r
.fail:
    xor eax,eax
.r: pop rbx
    pop rdi
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rsi
    ret

plat_free:
    ret

; plat_stack_alloc(rdi = bytes) -> rax; plat_stack_free(rdi, rsi)
plat_stack_alloc:
    jmp mmap_anon
plat_stack_free:
    push rdi
    push rsi
    SYS SYS_MUNMAP
    pop rsi
    pop rdi
    ret

; plat_mem_total() -> rax = bytes plat_alloc had at start
plat_mem_total:
    mov rax,[rel g_arena_end]
    sub rax,[rel g_arena_start]
    ret

; pt_set(rdi = start, rsi = end, edx = PG_*) -> rax = 0, or -1
; PG_NONE 0, PG_RW 1, PG_RO 2, PG_CODE 3 (mmu.asm)
pt_set:
    push rdi
    push rsi
    push rdx
    and rdi,-4096
    add rsi,4095
    and rsi,-4096
    sub rsi,rdi
    and edx,3
    lea rax,[rel pg_prot]
    movzx edx,byte [rax+rdx]
    SYS SYS_MPROTECT
    test rax,rax
    jz .r
    mov rax,-1
.r: pop rdx
    pop rsi
    pop rdi
    ret

; plat_ncpus() -> rax = CPUs this process may run on
plat_ncpus:
    push rdi
    push rsi
    push rdx
    push rcx
    xor edi,edi
    mov esi,CPUMASK_BYTES
    lea rdx,[rel g_affinity]
    SYS SYS_SCHED_GETAFF
    xor eax,eax
    xor ecx,ecx
    lea rsi,[rel g_affinity]
.l: popcnt rdx,[rsi+rcx*8]
    add rax,rdx
    inc ecx
    cmp ecx,CPUMASK_BYTES / 8
    jb .l
    test rax,rax
    jnz .r
    inc eax
.r: pop rcx
    pop rdx
    pop rsi
    pop rdi
    ret

; ---------------------------------------------------------------------------
; Clock
; plat_clock_ns() -> rax = nanoseconds since the start (CLOCK_MONOTONIC)
; plat_unix_time() -> rax = seconds since 1970
; clock_ms(rdi = TSC ticks) -> rax = milliseconds (boot.asm's marks)
; ---------------------------------------------------------------------------
plat_clock_ns:
    push rdi
    push rsi
    push rdx
    sub rsp,16
    mov edi,1                           ; CLOCK_MONOTONIC
    mov rsi,rsp
    SYS SYS_CLOCK_GET
    mov rax,[rsp]
    imul rax,rax,1000000000
    add rax,[rsp+8]
    sub rax,[rel g_t0_ns]
    add rsp,16
    pop rdx
    pop rsi
    pop rdi
    ret

plat_unix_time:
    push rdi
    push rsi
    sub rsp,16
    xor edi,edi                         ; CLOCK_REALTIME
    mov rsi,rsp
    SYS SYS_CLOCK_GET
    mov rax,[rsp]
    add rsp,16
    pop rsi
    pop rdi
    ret

clock_ms:
    mov rcx,[rel g_tsc_hz]
    test rcx,rcx
    jz .z
    mov rax,rdi
    mov edx,1000
    mul rdx
    div rcx
    ret
.z: xor eax,eax
    ret

; tsc_calibrate(): g_tsc_hz from 20 ms of CLOCK_MONOTONIC
tsc_calibrate:
    push rbx
    push r12
    push r13
    call plat_clock_ns
    mov rbx,rax
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r12,rax
    sub rsp,16
    mov qword [rsp],0
    mov qword [rsp+8],20000000
    mov rdi,rsp
    xor esi,esi
    SYS SYS_NANOSLEEP
    add rsp,16
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r12
    mov r13,rax
    call plat_clock_ns
    sub rax,rbx
    mov rcx,rax
    mov rax,r13
    mov edx,1000000000
    mul rdx
    div rcx
    mov [rel g_tsc_hz],rax
    pop r13
    pop r12
    pop rbx
    ret

%ifdef NVRM
efi_open:                               ; no firmware, and the model is one file
    xor eax,eax
    ret
%else
; ---------------------------------------------------------------------------
; GSP.DAT, NVIDIA's firmware: efi_open gives the family adapter's preload
; (gsp.inc ga10x_preload) a file object with UEFI's file protocol layout and
; calling convention (Microsoft x64: rcx, rdx, r8), over a file of the
; firmware directory: $TIE_FIRMWARE (default /firmware), gsp_ga10x.bin as
; scripts/gpu/firmware.sh leaves it. The adapter checks its length and CRC32
; against the pins the build took from gpu/firmware.pins. Any other name
; (the model's second part, MODEL.GGUF.2) is not there: the model is one file.
; efi_pages_alloc(rdi = bytes) -> plat_alloc (VA == PA: the GSP reads it)
; ---------------------------------------------------------------------------
%define EF_FD   64
efi_open:
    push rbx
    push r12
    sub rsp,8
    lea rsi,[rel s_gsp_dat]
    call streq
    test rax,rax
    jz .none
    lea rdi,[rel s_env_fw]
    call env_get
    test rax,rax
    jnz .dir
    lea rax,[rel s_def_fw]
.dir:
    lea rdi,[rel g_fw_path]             ; dir + "/gsp_ga10x.bin"
    lea rcx,[rdi + PATH_MAX - 32]
.c: mov dl,[rax]
    test dl,dl
    jz .cd
    cmp rdi,rcx
    jae .cd
    mov [rdi],dl
    inc rax
    inc rdi
    jmp .c
.cd:
    lea rsi,[rel s_gsp_file]
.c2:
    mov dl,[rsi]
    mov [rdi],dl
    inc rsi
    inc rdi
    test dl,dl
    jnz .c2
    lea rdi,[rel g_fw_path]
    xor esi,esi
    SYS SYS_OPEN
    test rax,rax
    js .missing
    lea rbx,[rel g_efile]
    mov [rbx+EF_FD],rax
    lea rax,[rel ef_close]
    mov [rbx+16],rax
    lea rax,[rel ef_read]
    mov [rbx+32],rax
    lea rax,[rel ef_getpos]
    mov [rbx+48],rax
    lea rax,[rel ef_setpos]
    mov [rbx+56],rax
    KPUTS "gpu: firmware "
    lea rdi,[rel g_fw_path]
    call kputs
    KPUTS `\n`
    mov rax,rbx
    jmp .r
.missing:
    KPUTS "gpu: no NVIDIA GSP firmware at "
    lea rdi,[rel g_fw_path]
    call kputs
    KPUTS ` (mount scripts/gpu/firmware.sh's directory read-only at /firmware, or set TIE_FIRMWARE)\n`
.none:
    xor eax,eax
.r: add rsp,8
    pop r12
    pop rbx
    ret

; the file protocol's calls (Microsoft x64: rbx, rbp, rdi, rsi, r12-r15 kept)
ef_close:                               ; (rcx = file)
    push rdi
    push rsi
    mov rdi,[rcx+EF_FD]
    mov eax,SYS_CLOSE
    syscall
    pop rsi
    pop rdi
    xor eax,eax
    ret
ef_read:                                ; (rcx = file, rdx = &bytes, r8 = buffer)
    push rdi
    push rsi
    push rbx
    push r12
    push r13
    mov rbx,rdx
    mov r12,[rcx+EF_FD]
    xor r13d,r13d
.l: mov rdx,[rbx]
    sub rdx,r13
    jz .d
    mov rdi,r12
    lea rsi,[r8+r13]
    push r8
    mov eax,SYS_READ
    syscall
    pop r8
    test rax,rax
    js .err
    jz .d
    add r13,rax
    jmp .l
.d: mov [rbx],r13
    xor eax,eax
    jmp .r
.err:
    mov rax,0x8000000000000007          ; EFI_DEVICE_ERROR
.r: pop r13
    pop r12
    pop rbx
    pop rsi
    pop rdi
    ret
ef_getpos:                              ; (rcx = file, rdx = &position)
    push rdi
    push rsi
    push rbx
    mov rbx,rdx
    mov rdi,[rcx+EF_FD]
    xor esi,esi
    mov edx,1                           ; SEEK_CUR
    mov eax,SYS_LSEEK
    syscall
    mov [rbx],rax
    xor eax,eax
    pop rbx
    pop rsi
    pop rdi
    ret
ef_setpos:                              ; (rcx = file, rdx = position; -1: the end)
    push rdi
    push rsi
    mov rdi,[rcx+EF_FD]
    mov rsi,rdx
    xor edx,edx                         ; SEEK_SET
    cmp rsi,-1
    jne .s
    xor esi,esi
    mov edx,2                           ; SEEK_END
.s: mov eax,SYS_LSEEK
    syscall
    xor eax,eax
    pop rsi
    pop rdi
    ret

efi_pages_alloc:
    jmp plat_dma_alloc

; ---------------------------------------------------------------------------
; PCI: the one GPU the container was given, through VFIO.
; pci_find(edi = vendor, rsi = 0-terminated 16-bit device ids) -> rax = a page
;   holding the function's configuration space (read through VFIO), or 0.
;   The device: $TIE_GPU (a PCI address, 0000:00:1e.0), else the first
;   function bound to vfio-pci with this vendor (/sys/bus/pci/drivers/
;   vfio-pci) whose group opens: one that another program has, or that isn't
;   this container's, doesn't. Its group: /dev/vfio/noiommu-N (no IOMMU: the GPU reaches all
;   memory, and the hugepage is at VA == PA) or /dev/vfio/N (an IOMMU: the
;   hugepage is mapped for the GPU at IOVA == VA == PA; not yet run).
; pci_bar(rdi = page, esi = BAR) -> rax = the address the BAR holds (vfio-pci
;   gives the host's), 0 for I/O or none; pci_bdf(rdi) -> bus << 8 | devfn;
; pci_assign_bars: nothing (the host's kernel placed them); pci_enable:
;   memory space and bus master on, INTx off, through the config region;
; acpi_find -> 0: no ACPI tables here (gsp.inc then takes its port-mode
;   handle, which gpu/vfio/pci_cfg.inc ignores).
; ---------------------------------------------------------------------------
pci_find:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13,rsi
    cmp qword [rel g_vfio_dev],0
    jne .have
    mov edi,r12d
    call vfio_open
    test rax,rax
    jnz .none
.have:
    lea rbx,[rel g_cfg_page]
    movzx eax,word [rbx]
    cmp eax,r12d
    jne .none
    movzx ecx,word [rbx+2]
.ids:
    movzx eax,word [r13]
    test eax,eax
    jz .none
    cmp eax,ecx
    je .hit
    add r13,2
    jmp .ids
.hit:
    mov rax,rbx
    jmp .r
.none:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; vfio_open(edi = vendor) -> rax = 0, or -1 (printed)
vfio_open:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov r15d,edi
    lea rdi,[rel s_env_gpu]
    call env_get
    test rax,rax
    jz .scan
    lea rdi,[rel g_bdf]
    mov ecx,15
.cpy:
    mov dl,[rax]
    mov [rdi],dl
    test dl,dl
    jz .chosen
    inc rax
    inc rdi
    dec ecx
    jnz .cpy
    mov byte [rdi],0
    jmp .chosen
.scan:
    mov byte [rel g_vfio_scan],1
    mov edi,r15d
    call vfio_scan
    test rax,rax
    jnz .no_more
.chosen:
    ; its IOMMU group: the last part of /sys/bus/pci/devices/BDF/iommu_group
    lea rdi,[rel g_path]
    lea rsi,[rel s_sys_dev]
    call str_cat0
    lea rsi,[rel g_bdf]
    call str_cat
    lea rsi,[rel s_iommu_group]
    call str_cat
    lea rdi,[rel g_path]
    lea rsi,[rel g_link]
    mov edx,PATH_MAX - 1
    SYS SYS_READLINK
    test rax,rax
    jle .no_group
    lea rsi,[rel g_link]
    mov byte [rsi+rax],0
    lea rcx,[rsi+rax]
.slash:
    cmp rcx,rsi
    je .grp
    cmp byte [rcx-1],'/'
    je .grp
    dec rcx
    jmp .slash
.grp:
    mov r14,rcx                         ; the group's number (text)
    lea rdi,[rel g_path]                ; /dev/vfio/noiommu-N first
    lea rsi,[rel s_dev_noiommu]
    call str_cat0
    mov rsi,r14
    call str_cat
    lea rdi,[rel g_path]
    mov esi,0x80002                     ; O_RDWR | O_CLOEXEC (worker.asm start_anew)
    SYS SYS_OPEN
    mov byte [rel g_noiommu],1
    test rax,rax
    jns .noiommu
    lea rdi,[rel g_path]                ; else /dev/vfio/N
    lea rsi,[rel s_dev_vfio]
    call str_cat0
    mov rsi,r14
    call str_cat
    lea rdi,[rel g_path]
    mov esi,0x80002
    SYS SYS_OPEN
    mov byte [rel g_noiommu],0
    test rax,rax
    js .no_group_dev
    jmp .group
.noiommu:
    ; no IOMMU: the GPU can read and write all of the host's memory, so this
    ; runs only when the operator grants that (TIE_GPU_FULL_HOST_ACCESS=1)
    mov r12,rax
    lea rdi,[rel s_env_noiommu]
    call env_get
    test rax,rax
    jz .no_allow
    cmp word [rax],'1'                  ; "1", NUL
    jne .no_allow
    mov rax,r12
    jmp .group
.no_allow:
    mov rdi,r12
    SYS SYS_CLOSE
    KPUTS "pci: "
    lea rdi,[rel g_bdf]
    call kputs
    KPUTS `: this host has no IOMMU, so the GPU could read and write all of the host's memory.\n`
    KPUTS `pci: refused: set TIE_GPU_FULL_HOST_ACCESS=1 to allow it, on a VM dedicated to TIE only (docker run -e TIE_GPU_FULL_HOST_ACCESS=1; gpu/README.md)\n`
    jmp .fail
.group:
    mov r12,rax
    lea rdi,[rel s_dev_container]
    mov esi,0x80002
    SYS SYS_OPEN
    test rax,rax
    js .no_container
    mov r13,rax
    mov [rsp],r13d
    mov rdi,r12
    mov esi,VFIO_GROUP_SET_CONTAINER
    mov rdx,rsp
    SYS SYS_IOCTL
    test rax,rax
    jnz .no_container
    mov rdi,r13
    mov esi,VFIO_SET_IOMMU
    mov edx,VFIO_NOIOMMU
    cmp byte [rel g_noiommu],0
    jne .iommu
    mov edx,VFIO_TYPE1V2
.iommu:
    SYS SYS_IOCTL
    test rax,rax
    jnz .no_iommu
    cmp byte [rel g_noiommu],0
    jne .dev
    ; type1: the hugepage for the GPU at IOVA == VA (== PA)
    mov dword [rsp],32                  ; argsz
    mov dword [rsp+4],3                 ; READ | WRITE
    mov rax,[rel g_hp_base]
    mov [rsp+8],rax                     ; vaddr
    mov [rsp+16],rax                    ; iova
    mov qword [rsp+24],HP_BYTES
    mov rdi,r13
    mov esi,VFIO_IOMMU_MAP_DMA
    mov rdx,rsp
    SYS SYS_IOCTL
    test rax,rax
    jnz .no_iommu
.dev:
    mov rdi,r12
    mov esi,VFIO_GROUP_GET_DEVICE_FD
    lea rdx,[rel g_bdf]
    SYS SYS_IOCTL
    test rax,rax
    js .no_devfd
    mov [rel g_vfio_dev],rax
    mov [rel g_vfio_group],r12
    mov [rel g_vfio_container],r13
    ; regions: BARs 0-5, ROM 6, config 7
    xor ebx,ebx
.reg:
    mov dword [rsp],32
    mov dword [rsp+4],0
    mov [rsp+8],ebx
    mov dword [rsp+12],0
    mov qword [rsp+16],0
    mov qword [rsp+24],0
    mov rdi,[rel g_vfio_dev]
    mov esi,VFIO_DEVICE_GET_REGION_INFO
    mov rdx,rsp
    SYS SYS_IOCTL
    lea rcx,[rel g_reg_size]
    lea rdx,[rel g_reg_off]
    xor r8d,r8d
    xor r9d,r9d
    test rax,rax
    jnz .reg_set
    mov r8,[rsp+16]
    mov r9,[rsp+24]
.reg_set:
    mov [rcx+rbx*8],r8
    mov [rdx+rbx*8],r9
    inc ebx
    cmp ebx,8
    jb .reg
    mov rax,[rel g_reg_off + 7*8]
    mov [rel g_vfio_cfg_off],rax
    mov rax,[rel g_reg_size + 7*8]
    test rax,rax
    jz .no_cfg
    cmp rax,4096
    jbe .csz
    mov eax,4096
.csz:
    mov [rel g_vfio_cfg_size],rax
    mov rdi,[rel g_vfio_dev]            ; the configuration space, into the page
    lea rsi,[rel g_cfg_page]
    mov rdx,rax
    mov r10,[rel g_vfio_cfg_off]
    SYS SYS_PREAD64
    test rax,rax
    jle .no_cfg
    KPUTS "pci: "
    lea rdi,[rel g_bdf]
    call kputs
    KPUTS " "
    movzx edi,word [rel g_cfg_page]
    call put_hex4
    KPUTS ":"
    movzx edi,word [rel g_cfg_page+2]
    call put_hex4
    KPUTS " through VFIO, "
    lea rdi,[rel s_mode_iommu]
    cmp byte [rel g_noiommu],0
    je .mode
    lea rdi,[rel s_mode_noiommu]
.mode:
    call kputs
    KPUTS `\n`
    xor eax,eax
    jmp .r
.no_more:
    cmp dword [rel g_vfio_skip],0
    je .no_dev
    KPUTS `pci: each GPU that is bound to vfio-pci is another program's, or not this container's\n`
    jmp .fail
.no_dev:
    KPUTS `pci: no GPU bound to vfio-pci (TIE_GPU, or /sys/bus/pci/drivers/vfio-pci)\n`
    jmp .fail
.no_group:
    KPUTS "pci: no IOMMU group for "
    jmp .fail_bdf
.no_group_dev:
    KPUTS "pci: cannot open the VFIO group of "
    lea rdi,[rel g_bdf]
    call kputs
    KPUTS ` (the container needs --device /dev/vfio/vfio --device /dev/vfio/noiommu-N and --cap-add SYS_RAWIO)\n`
    cmp byte [rel g_vfio_scan],0        ; (TIE_GPU names one: that one or none)
    je .fail
    inc dword [rel g_vfio_skip]         ; the next: VFIO gives a group to one program at a time
    jmp .scan
.no_container:
    KPUTS "pci: no VFIO container for "
    jmp .fail_bdf
.no_iommu:
    KPUTS "pci: VFIO refused the IOMMU model for "
    jmp .fail_bdf
.no_devfd:
    KPUTS "pci: VFIO gave no device for "
    jmp .fail_bdf
.no_cfg:
    KPUTS "pci: no configuration region for "
.fail_bdf:
    lea rdi,[rel g_bdf]
    call kputs
    KPUTS `\n`
.fail:
    mov rax,-1
.r: add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; vfio_scan(edi = vendor) -> rax = 0 with g_bdf set, or -1: the first entry
; of /sys/bus/pci/drivers/vfio-pci named like a PCI address whose vendor file
; says this vendor, behind the g_vfio_skip that didn't open
vfio_scan:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15d,edi
    lea rdi,[rel s_drv_dir]
    mov esi,0x10000                     ; O_RDONLY | O_DIRECTORY
    SYS SYS_OPEN
    test rax,rax
    js .none
    mov rbx,rax
    mov rdi,rbx
    lea rsi,[rel g_dents]
    mov edx,8192
    SYS SYS_GETDENTS64
    mov r12,rax
    mov rdi,rbx
    SYS SYS_CLOSE
    mov ebx,[rel g_vfio_skip]
    test r12,r12
    jle .none
    lea r13,[rel g_dents]
    lea r12,[r13+r12]
.ent:
    cmp r13,r12
    jae .none
    lea r14,[r13+19]                    ; d_name
    movzx eax,word [r13+16]             ; d_reclen
    add r13,rax
    cmp byte [r14+4],':'                ; DDDD:BB:DD.F
    jne .ent
    cmp byte [r14+7],':'
    jne .ent
    cmp byte [r14+10],'.'
    jne .ent
    cmp byte [r14+12],0
    jne .ent
    lea rdi,[rel g_path]                ; its vendor file
    lea rsi,[rel s_drv_dir]
    call str_cat0
    lea rsi,[rel s_slash]
    call str_cat
    mov rsi,r14
    call str_cat
    lea rsi,[rel s_vendor]
    call str_cat
    lea rdi,[rel g_path]
    lea rsi,[rel g_link]
    mov edx,16
    call file_slurp
    cmp rax,6                           ; (an error is below 0)
    jl .ent
    lea rsi,[rel g_link]                ; "0x10de\n"
    xor eax,eax
    mov ecx,2
.hx:
    movzx edx,byte [rsi+rcx]
    sub edx,'0'
    cmp edx,9
    jbe .hd
    sub edx,'a' - '0' - 10
.hd:
    shl eax,4
    or eax,edx
    inc ecx
    cmp ecx,6
    jb .hx
    cmp eax,r15d
    jne .ent
    dec ebx
    jns .ent
    lea rdi,[rel g_bdf]
    mov rsi,r14
    call str_cat0
    xor eax,eax
    jmp .r
.none:
    mov rax,-1
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; str_cat0(rdi = dst, rsi = src): dst = src; str_cat: dst += src (PATH_MAX)
str_cat0:
    mov byte [rdi],0
str_cat:
    push rdi
    mov rcx,rdi
    add rcx,PATH_MAX - 1
.e: cmp byte [rdi],0
    je .c
    inc rdi
    jmp .e
.c: cmp rdi,rcx
    jae .z
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .d
    inc rsi
    inc rdi
    jmp .c
.z: mov byte [rdi],0
.d: pop rdi
    ret

; put_hex4(edi = 16 bits): 4 lowercase hex digits
put_hex4:
    push rbx
    push rcx
    mov ebx,edi
    shl ebx,16
    mov ecx,4
.d: rol ebx,4
    mov edi,ebx
    and edi,15
    add edi,'0'
    cmp edi,'9'
    jbe .p
    add edi,'a' - '9' - 1
.p: call kputc
    dec ecx
    jnz .d
    pop rcx
    pop rbx
    ret

pci_bar:
    lea rdi,[rel g_cfg_page]
    cmp esi,6
    jae .none
    mov eax,[rdi+0x10+rsi*4]
    test eax,1
    jnz .none                           ; I/O
    mov ecx,eax
    and eax,0xFFFFFFF0
    and ecx,6
    cmp ecx,4
    jne .r
    cmp esi,5
    jae .none
    mov ecx,[rdi+0x14+rsi*4]
    shl rcx,32
    or rax,rcx
.r: ret
.none:
    xor eax,eax
    ret

pci_bdf:
    push rbx
    lea rbx,[rel g_bdf]
    lea rdi,[rbx+5]
    mov ecx,2
    call hexn
    shl eax,8
    push rax
    lea rdi,[rbx+8]
    mov ecx,2
    call hexn
    shl eax,3
    push rax
    lea rdi,[rbx+11]
    mov ecx,1
    call hexn
    pop rcx
    or eax,ecx
    pop rcx
    or eax,ecx
    pop rbx
    ret
; hexn(rdi = text, ecx = digits) -> eax
hexn:
    xor eax,eax
.l: movzx edx,byte [rdi]
    or edx,0x20
    sub edx,'0'
    cmp edx,9
    jbe .d
    sub edx,'a' - '0' - 10
.d: shl eax,4
    or eax,edx
    inc rdi
    dec ecx
    jnz .l
    ret

pci_assign_bars:
    xor eax,eax
    ret

pci_enable:
    push r10
    push r11
    mov r11d,4 + (2 << 16)              ; the command register, 16 bits
    call pci_cfg_read
    or eax,0x406                        ; memory, bus master, INTx disabled
    call pci_cfg_write
    mov [rel g_cfg_page+4],ax
    pop r11
    pop r10
    ret

acpi_find:
    xor eax,eax
    ret

; plat_map_mmio(rdi = address, rsi = bytes) -> rax = 0, or -1: the GPU's BAR
; that holds the range, mapped from VFIO at VA == the address (uncached), as
; the no-OS image's identity map has it; a range mapped before is left alone
plat_map_mmio:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    xor ebx,ebx
.bar:
    mov rdi,r12
    mov esi,ebx
    call pci_bar
    test rax,rax
    jz .next
    lea rcx,[rel g_reg_size]
    mov rcx,[rcx+rbx*8]
    test rcx,rcx
    jz .next
    cmp r12,rax
    jb .next
    lea rdx,[rax+rcx]
    cmp r12,rdx
    jae .next
    mov r14,r12                         ; page-aligned start, its offset in the BAR
    and r14,-4096
    mov r15,r14
    sub r15,rax
    lea rsi,[r12+r13+4095]
    and rsi,-4096
    cmp rsi,rdx
    cmova rsi,rdx
    sub rsi,r14
    mov rdi,r14
    mov edx,3
    mov r10d,MAP_SHARED | MAP_NOREPLACE
    mov r8,[rel g_vfio_dev]
    lea r9,[rel g_reg_off]
    mov r9,[r9+rbx*8]
    add r9,r15
    SYS SYS_MMAP
    add rsi,r14                         ; its end
    lea rcx,[rel g_mapped]
    cmp rax,r14
    je .new
    cmp rax,-EEXIST
    jne .no
    mov edx,MAPPED                      ; something is there already: a range of the GPU's that was mapped before, or not
.seen:
    cmp r14,[rcx]
    jb .other
    cmp rsi,[rcx+8]
    ja .other
    jmp .ok
.other:
    add rcx,16
    dec edx
    jnz .seen
    jmp .no
.new:
    mov edx,MAPPED
.free:
    cmp qword [rcx+8],0
    je .note
    add rcx,16
    dec edx
    jnz .free
    jmp .ok                             ; (no room to remember it: a second time is refused)
.note:
    mov [rcx],r14
    mov [rcx+8],rsi
    jmp .ok
.no:
    KPUTS "pci: cannot map the GPU's BAR at "
    mov rdi,r12
    call kputx
    KPUTS `\n`
    jmp .fail
.next:
    inc ebx
    cmp ebx,6
    jb .bar
    KPUTS "pci: not a BAR of the GPU: "
    mov rdi,r12
    call kputx
    KPUTS `\n`
.fail:
    mov rax,-1
    jmp .r
.ok:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%include "pci_cfg.inc"
%endif


; streq(rdi, rsi) -> rax = 1 if the NUL-terminated strings are equal, else 0
streq:
    push rdi
    push rsi
    xor eax,eax
.l: mov cl,[rdi]
    cmp cl,[rsi]
    jne .r
    test cl,cl
    jz .y
    inc rdi
    inc rsi
    jmp .l
.y: mov eax,1
.r: pop rsi
    pop rdi
    ret


section .rodata
s_env_fw:       db "TIE_FIRMWARE=", 0
s_env_gpu:      db "TIE_GPU=", 0
s_env_noiommu:  db "TIE_GPU_FULL_HOST_ACCESS=", 0
s_def_fw:       db "/firmware", 0
s_gsp_dat:      db "GSP.DAT", 0
s_gsp_file:     db "/gsp_ga10x.bin", 0
%ifndef VFIO_ROOT                       ; (a test's: scripts/gpu/trace/pick_vfio.asm)
%define VFIO_ROOT ""
%endif
s_sys_dev:      db VFIO_ROOT, "/sys/bus/pci/devices/", 0
s_iommu_group:  db "/iommu_group", 0
s_dev_noiommu:  db VFIO_ROOT, "/dev/vfio/noiommu-", 0
s_dev_vfio:     db VFIO_ROOT, "/dev/vfio/", 0
s_dev_container: db VFIO_ROOT, "/dev/vfio/vfio", 0
s_drv_dir:      db VFIO_ROOT, "/sys/bus/pci/drivers/vfio-pci", 0
s_slash:        db "/", 0
s_vendor:       db "/vendor", 0
s_mode_noiommu: db "no IOMMU, full host access granted (TIE_GPU_FULL_HOST_ACCESS=1): the GPU can read and write all of the host's memory", 0
s_mode_iommu:   db "type1 IOMMU (the GPU reaches only the hugepage)", 0
pg_prot:        db 0, 3, 1, 5           ; PG_NONE, PG_RW, PG_RO, PG_CODE

; empty and writable: lets ld's -z text accept the constants' relocations
; (x86/baremetal/platform/efi.asm has the same; this image does not link it)
section .wconst write noexec

section .bss
alignb 4096
g_cfg_page:     resb 4096
g_con_buf:      resb CON_BUF
g_dents:        resb 8192
g_path:         resb PATH_MAX
g_link:         resb PATH_MAX
g_fw_path:      resb PATH_MAX
g_efile:        resb 128
g_affinity:     resb CPUMASK_BYTES
g_bdf:          resb 16
alignb 8
g_con_len:      resq 1
g_envp:         resq 1
g_stack0:       resq 1
g_t0_ns:        resq 1
g_tsc_hz:       resq 1
g_arena_cur:    resq 1
g_arena_start:  resq 1
g_arena_end:    resq 1
g_hp_base:      resq 1
g_mem_used:     resq 1
%ifndef NVRM
g_fw:           resq 1
g_fw_len:       resq 1
%endif
g_vfio_skip:    resd 1                  ; how many GPUs didn't open
g_vfio_scan:    resb 1                  ; 1: nobody named one
alignb 8
g_vfio_dev:     resq 1
g_vfio_group:   resq 1
g_vfio_container: resq 1
g_vfio_cfg_off: resq 1
g_vfio_cfg_size: resq 1
g_reg_size:     resq 8
g_reg_off:      resq 8
g_noiommu:      resb 1
g_arena_said:   resb 1
%ifndef NVRM
alignb 8
g_mapped:       resq 2 * MAPPED
%endif
