; ============================================================================
; efi.asm -- UEFI application entry (boot services phase), x86-64.
;
; efi_entry(ImageHandle = rcx, SystemTable = rdx), UEFI (Microsoft) ABI:
;   1. apply the image's own R_X86_64_RELATIVE relocations
;   2. read \LLM.CFG from the boot volume (Loaded Image -> Simple File
;      System), so no disk driver is needed
;   3. find the ACPI RSDP and the cores (MADT)
;   4. the payload file LLM.CFG names: engine_load reads the byte ranges it
;      asks for (verify.asm vf_read) into memory it asks for (efi_load_alloc); if
;      the engine leaves the file alone, read all of it into memory. A model
;      over FAT32's 4 GiB is stored in parts and read as one file (parts.asm).
;      A GPU image on AWS reads the bytes after ExitBootServices (late.asm)
;   5. one page below 1 MiB for the other cores' start code (smp.asm), the
;      TSC measured against the firmware's Stall() (clock.asm cross-check),
;      the wall-clock time
;   6. GetMemoryMap + ExitBootServices, then jump to kernel_main
; Same sequence as aarch64/baremetal/platform/efi.s. Nothing here knows what
; the payload file contains: byte ranges only.
; ============================================================================

%include "bm.inc"

; EFI_SYSTEM_TABLE
%define ST_CONOUT       64
%define ST_RUNTIME      88
%define ST_BOOT         96
%define ST_NTABLES      104
%define ST_TABLES       112
; EFI_BOOT_SERVICES
%define BS_ALLOC_PAGES  40
%define BS_FREE_PAGES   48
%define BS_GET_MMAP     56
%define BS_HANDLE_PROT  152
%define BS_EXIT_BS      232
%define BS_STALL        248
%define BS_WATCHDOG     256
%define BS_LOCATE_PROT  320
; EFI_FILE_PROTOCOL
%define F_OPEN          8
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%define EFI_NOT_FOUND   0x800000000000000E
%define READ_CHUNK      0x800000        ; 8 MiB per Read call
%define MMAP_BUF_SIZE   65536
%define STALL_US        20000           ; TSC against Stall(): 20 ms

extern _image_base, _rela, _erela
extern cfg_parse, cfg_defaults, cfg_check, g_cfg, g_rsdp
extern cpu_discover, plat_ncpus, env_fill, engine_load
extern boot_mark, g_boot_t0, g_boot_load_tsc, kernel_main
extern g_tsc_stall_hz, g_tramp_page, wd_efi, efi_time_to_unix

section .text
global efi_entry, efi_file_read, efi_load_alloc, efi_load_free
global g_efi_image, g_efi_systab, g_payload, g_payload_len, g_epoch_base, g_epoch_tsc
global g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_load, g_efi_volume, g_efi_model, g_tmp2
extern st_load                          ; steer.asm
%ifdef BM_PAGER
extern pg_load                          ; pager.asm: a model larger than the memory for it
extern ple_load                         ; ple.asm: a second file
extern late_file, g_late                ; late.asm: read after ExitBootServices
%endif
global efi_cfg, g_open_err, efi_puts, efi_open, efi_pages_alloc, efi_pages_free, efi_slurp
extern vf_begin, vf_absent, vf_end, vf_failed, vf_read, vf_feed, g_vf_ticks
extern file_open, parts_one, parts_close, g_part_file, g_part_size, g_part_n
%ifdef BM_CVMPROBE
global efi_puthex, efi_putu
extern cvm_probe_efi
%endif
%ifdef BM_ATTEST
global efi_puthex, efi_putu
extern attest_efi_cfg, attest_efi_files
%endif
%ifdef BM_TLS
extern tls_key
%endif
%ifdef BM_NITRO_CPU
extern attest_will, g_att_fail, vf_again
%endif
%ifdef BM_CVM
extern tdx_detect, cvm_detect, sev_detect
%ifdef BM_TDXSIM
extern tdx_sim_efi, tdx_sim_acpi
%endif
%endif

efi_entry:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 64                     ; shadow space + stack arguments

    ; ---- self-relocation: *(base + r_offset) = base + r_addend ----
    lea     r8, [rel _image_base]
    lea     r9, [rel _rela]
    lea     r10, [rel _erela]
.rel:
    cmp     r9, r10
    jae     .rel_done
    mov     rax, [r9]                   ; r_offset
    mov     r11, [r9 + 16]              ; r_addend
    cmp     dword [r9 + 8], 8           ; R_X86_64_RELATIVE
    jne     .rel_next
    add     r11, r8
    mov     [r8 + rax], r11
.rel_next:
    add     r9, 24
    jmp     .rel
.rel_done:
    mov     [rel g_efi_image], rcx
    mov     [rel g_efi_systab], rdx
    rdtsc                               ; boot time is counted from here
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_boot_t0], rax
    mov     rbx, [rel g_efi_systab]
    mov     r12, [rbx + ST_BOOT]
%ifdef BM_CVM
    call    cvm_detect                  ; before anything that differs in a
    call    tdx_detect                  ; confidential VM
    call    sev_detect
    test    rax, rax
    js      .sev_es
%endif

    lea     rdi, [rel s_banner]
    call    efi_puts

    ; no watchdog reset while a large file loads
    xor     ecx, ecx
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
    call    [r12 + BS_WATCHDOG]

    ; boot volume: image handle -> loaded image -> device -> file system
    mov     rcx, [rel g_efi_image]
    lea     rdx, [rel guid_loaded_image]
    lea     r8, [rel g_tmp]
    call    [r12 + BS_HANDLE_PROT]
    test    rax, rax
    js      .no_volume
    mov     rax, [rel g_tmp]
    mov     rcx, [rax + 24]             ; DeviceHandle
    mov     [rel g_efi_volume], rcx
    lea     rdx, [rel guid_sfs]
    lea     r8, [rel g_tmp]
    call    [r12 + BS_HANDLE_PROT]
    test    rax, rax
    js      .no_volume
    mov     rcx, [rel g_tmp]
    lea     rdx, [rel g_efi_root]
    call    [rcx + 8]                   ; OpenVolume
    test    rax, rax
    js      .no_volume

%ifdef BM_TDXSIM
    call    tdx_sim_efi
%endif
    ; ---- configuration file (optional) ----
    call    efi_cfg
%ifdef BM_CVM
    cmp     qword [rel g_cfg + CFG_TOKEN], 0 ; LLM.CFG is measured: the token
    jne     .cvm_token                  ; comes from the user data instead
%endif
    call    cfg_defaults

    ; ---- ACPI RSDP from the configuration tables (2.0, else 1.0) ----
    lea     rdi, [rel guid_acpi20]
    call    efi_config_table
    test    rax, rax
    jnz     .rsdp
    lea     rdi, [rel guid_acpi10]
    call    efi_config_table
.rsdp:
    mov     [rel g_rsdp], rax
%ifdef BM_TDXSIM
    call    tdx_sim_acpi
%endif
    call    cpu_discover                ; core count, for the engine's load step
    mov     rax, [rel g_cfg_err]        ; LLM.CFG not read, or not all of it,
    test    rax, rax
    jnz     .cfg_bad
    call    cfg_check                   ; or a key or a number that is none: nothing is loaded or served
    test    rax, rax
    jnz     .cfg_bad
    call    st_load                     ; steer=
    test    rax, rax
    jnz     .cfg_bad

    ; ---- payload file: the engine's load step reads what it needs through
    ; vf_read; an engine that does not gets the whole file in memory ----
%ifdef BM_PAGER
    call    env_fill                    ; a Qwen4 model's table comes first: it has to stay
    mov     r13, rax                    ; in memory (ple.asm)
    xor     r15d, r15d
    xor     r14d, r14d
    mov     rdi, r13
    call    ple_load
    test    rax, rax
    js      .vf_fail
%endif
    lea     rax, [rel g_cfg]
    mov     r13, [rax + CFG_MODEL]
    lea     rdi, [rel s_loading]
    call    efi_puts
    mov     rdi, r13
    call    efi_puts
    mov     rdi, r13
    call    file_open
    mov     r15, rax                    ; file
    mov     r14, rdx                    ; size
    cmp     rax, -1                     ; it is there, and cannot be read
    je      .no_model
    mov     [rel g_efi_model], rax
    test    rax, rax
    jnz     .size
    lea     rdi, [rel s_no_payload]     ; the engine decides if it needs one
    call    efi_puts
    jmp     .have_size
.size:
    mov     rdi, r15
    call    parts_one
    test    r14, r14
    jz      .no_model
.have_size:
    mov     [rel g_load + LOAD_FILE], r14
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_boot_load_tsc], rax
    call    env_fill                    ; main.asm: what LLM.CFG says
    mov     r13, rax                    ; env
    mov     [r13 + ENV_FILE_SIZE], r14
    lea     rax, [rel vf_read]
    mov     [r13 + ENV_READ], rax
    lea     rax, [rel efi_load_alloc]
    mov     [r13 + ENV_ALLOC], rax
    lea     rax, [rel efi_load_free]
    mov     [r13 + ENV_FREE], rax
    mov     qword [r13 + ENV_ERRMSG], 0
    test    r15, r15                    ; the model check (verify.asm), when there is a file
    jz      .absent
    mov     rdi, r14
    mov     rsi, r13
    call    vf_begin
    test    rax, rax
    js      .vf_fail
    mov     r14, [r13 + ENV_FILE_SIZE]  ; all of its parts
    jmp     .load
.absent:
    mov     rdi, r13                    ; no file: nor a later part of one
    call    vf_absent
    test    rax, rax
    js      .vf_fail
.load:
%ifdef BM_COPY
    test    r15, r15                    ; whole into memory first: what is measured
    jz      .load_copy                  ; (attest.asm, nitro.asm) is then what the engine
%ifdef BM_NITRO_CPU                     ; gets, whatever the disk says next
    call    attest_will                 ; (on AWS with a TPM only)
    test    rax, rax
    jz      .load_copy
%endif
    mov     qword [rel g_copy_first], 1
    jmp     .load_whole
.load_copy:
%endif
    mov     rdi, r13
    call    engine_load
%ifdef BM_COPY
    mov     [rel g_payload_spent], rax  ; LOAD_DONE is 0
    cmp     qword [rel g_copy_first], 0
    je      .load_said
    test    rax, rax
    jg      .load_ok                    ; LOAD_WHOLE: it is there already
.load_said:
%endif
    test    rax, rax
    jz      .load_ok
    jns     .load_whole
    call    vf_failed                   ; a block did not match: that is the error
    test    rax, rax
    jnz     .vf_fail_end
%ifdef BM_NITRO_CPU
    cmp     qword [rel g_copy_first], 0 ; no room for the engine's image beside the copy:
    je      .load_err                   ; again without one, and without evidence
    cmp     qword [rel g_load + LOAD_WANT], 0
    je      .load_err
    cmp     qword [rel g_load + LOAD_MEM], 0
    jne     .load_err
    mov     rdi, [rel g_payload]
    mov     rsi, [rel g_payload_len]
    call    efi_pages_free
    xor     eax, eax
    mov     [rel g_payload], rax
    mov     [rel g_payload_len], rax
    mov     [rel g_load + LOAD_WANT], rax
    mov     [r13 + ENV_ERRMSG], rax
    lea     rax, [rel vf_read]
    mov     [r13 + ENV_READ], rax
    call    vf_again                    ; the model check starts again, too
.no_copy:
    mov     qword [rel g_copy_first], 0
    mov     qword [rel g_att_fail], 1
    lea     rdi, [rel s_no_copy]
    call    efi_puts
    jmp     .load_copy
.load_err:
%endif
    mov     qword [rel g_load + LOAD_FAILED], 1 ; said again on the platform's console
    lea     rdi, [rel s_nl]
    call    efi_puts
    mov     rdi, [r13 + ENV_ERRMSG]
    test    rdi, rdi
    jz      .load_nl
    call    efi_puts
    jmp     .load_close
.load_whole:
    test    r15, r15                    ; no file: nothing to read
    jz      .payload_done
%ifdef PG_TEST_FRAMES
    jmp     .in_pieces                  ; a test
%endif
    lea     rdi, [r14 + 0xFFF]          ; above 4 GiB where there is room
    shr     rdi, 12                     ; (efi_alloc_high), else anywhere
    call    efi_alloc_high
    mov     [rel g_tmp], rax
    test    rax, rax
    jnz     .whole_mem
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    lea     r8, [r14 + 0xFFF]
    shr     r8, 12
    lea     r9, [rel g_tmp]
    call    [r12 + BS_ALLOC_PAGES]
    test    rax, rax
    jns     .whole_mem
%ifdef BM_PAGER
.in_pieces:
    mov     rdi, r14
    call    pg_load
    test    rax, rax
    jz      .load_ok
    call    vf_failed
    test    rax, rax
    jnz     .vf_fail_end
    jmp     .no_model
%else
%ifdef BM_NITRO_CPU
    cmp     qword [rel g_copy_first], 0
    jne     .no_copy
%endif
    jmp     .no_mem
%endif
.whole_mem:
%ifdef BM_PAGER
    xor     edi, edi
    mov     rsi, r14
    mov     rdx, [rel g_tmp]
    call    late_file
    test    rax, rax
    jz      .whole_ok
%endif
    xor     edi, edi
    mov     rsi, r14
    mov     rdx, [rel g_tmp]
    call    vf_read
    test    rax, rax
    jz      .whole_ok
    call    vf_failed
    test    rax, rax
    jnz     .vf_fail_end
    jmp     .no_model
.whole_ok:
    mov     rax, [rel g_tmp]
    mov     [rel g_payload], rax
    mov     [rel g_payload_len], r14
%ifdef BM_COPY
    cmp     qword [rel g_copy_first], 0
    je      .load_ok                    ; the engine has asked for it whole
    lea     rax, [rel efi_copy_read]
    mov     [r13 + ENV_READ], rax
    jmp     .load_copy
%endif
.load_ok:
    lea     rdi, [rel s_nl]
    call    efi_puts
    test    r15, r15
    jz      .load_close
%ifdef BM_PAGER
    cmp     qword [rel g_late], 0       ; not read yet
    jne     .load_close
%endif
    mov     rdi, r13                    ; blocks not yet checked, then the verdict
    call    vf_end
    test    rax, rax
    jns     .load_close
    jmp     .vf_fail
.vf_fail_end:
    mov     rdi, r13                    ; the message of the block that did not match
    call    vf_end
.vf_fail:
    mov     qword [rel g_load + LOAD_FAILED], LOAD_FAILED_CHECK ; said again on the platform's console
    lea     rdi, [rel s_nl]
    call    efi_puts
    mov     rdi, [r13 + ENV_ERRMSG]
    call    efi_puts
    jmp     .load_close
.cfg_bad:
    mov     r14, rax
    call    env_fill
    mov     r13, rax
    mov     [r13 + ENV_ERRMSG], r14     ; said again on the platform's console
    mov     qword [rel g_load + LOAD_FAILED], LOAD_FAILED_CFG
    mov     rdi, r14
    call    efi_puts
    xor     r15d, r15d                  ; no file
    jmp     .load_close
.load_nl:
    lea     rdi, [rel s_nl]
    call    efi_puts
.load_close:
    test    r15, r15
    jz      .load_mark
    call    parts_close
    mov     rcx, r15
    call    [r15 + F_CLOSE]
    mov     qword [rel g_efi_model], 0
.load_mark:
%ifdef BM_PAGER
    cmp     qword [rel g_late], 0
    jne     .payload_done               ; (late.asm marks it)
%endif
    mov     edi, BOOT_MODEL
    call    boot_mark
.payload_done:

    ; ---- one page below 1 MiB for the other cores' start code ----
    mov     qword [rel g_tmp], 0x9F000  ; highest address of the page
    mov     ecx, 1                      ; AllocateMaxAddress
    mov     edx, 2                      ; EfiLoaderData
    mov     r8d, 1
    lea     r9, [rel g_tmp]
    call    [r12 + BS_ALLOC_PAGES]
    test    rax, rax
    js      .no_low
    mov     rax, [rel g_tmp]
    mov     [rel g_tramp_page], rax
    jmp     .stall
.no_low:
    lea     rdi, [rel s_no_low]
    call    efi_puts
.stall:
    ; ---- the TSC against the firmware's Stall(), a cross-check of clock.asm ----
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
    mov     ecx, STALL_US
    call    [r12 + BS_STALL]
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13
    imul    rax, rax, 1000000 / STALL_US
    mov     [rel g_tsc_stall_hz], rax

    ; ---- does the firmware offer a network stack? (reported only) ----
    lea     rdi, [rel s_fw_net]
    call    efi_puts
    lea     rdi, [rel guid_snp]
    call    efi_has
    lea     rdi, [rel s_fw_tcp]
    call    efi_puts
    lea     rdi, [rel guid_tcp4_sb]
    call    efi_has
    lea     rdi, [rel s_nl]
    call    efi_puts

    ; ---- wall clock (RuntimeServices->GetTime), best effort ----
    mov     rax, [rbx + ST_RUNTIME]
    lea     rcx, [rel g_efi_time]
    xor     edx, edx
    call    [rax + 24]
    test    rax, rax
    js      .no_time
    lea     rdi, [rel g_efi_time]
    call    efi_time_to_unix
    test    rax, rax
    jz      .no_time
    mov     [rel g_epoch_base], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_epoch_tsc], rax
.no_time:
    call    wd_efi                      ; did the watchdog end the last start?
    ; ---- what the ACPI tables say, while the firmware console still works ----
    call    efi_acpi_report
%ifdef BM_CVMPROBE
    call    cvm_probe_efi
%endif
%ifdef BM_TLS
    call    tls_key                     ; the key of HTTPS, which is measured next
    mov     rdi, rax
    test    rax, rax
    jnz     .fail
%endif
%ifdef BM_ATTEST
    call    attest_efi_files            ; the manifest, the model, the event log
%endif
%ifdef BM_COPY
    cmp     qword [rel g_payload], 0    ; a file the engine made its own image of
    je      .kept                       ; (GGUF): measured, and not needed again
    cmp     qword [rel g_payload_spent], 0
    jne     .kept
    mov     rdi, [rel g_payload]
    mov     rsi, [rel g_payload_len]
    call    efi_pages_free
    xor     eax, eax
    mov     [rel g_payload], rax
    mov     [rel g_payload_len], rax
.kept:
%endif

    lea     rdi, [rel s_exit_bs]
    call    efi_puts

    ; ---- memory map + ExitBootServices (retry once on a stale key) ----
    mov     r13d, 2
.map:
    mov     qword [rel g_mmap_size], MMAP_BUF_SIZE
    lea     rcx, [rel g_mmap_size]
    lea     rdx, [rel g_mmap_buf]
    lea     r8, [rel g_tmp]             ; map key
    lea     r9, [rel g_mmap_desc_size]
    lea     rax, [rel g_tmp2]           ; descriptor version
    mov     [rsp + 32], rax
    call    [r12 + BS_GET_MMAP]
    test    rax, rax
    js      .no_map
    mov     rcx, [rel g_efi_image]
    mov     rdx, [rel g_tmp]
    call    [r12 + BS_EXIT_BS]
    test    rax, rax
    jns     .exited
    dec     r13d
    jnz     .map
    jmp     .no_map
.exited:
    mov     edi, BOOT_EBS
    call    boot_mark
    jmp     kernel_main                 ; boot services are gone

%ifdef BM_CVM
.sev_es:
    lea     rdi, [rel s_err_sev]
    jmp     .fail
%endif
.no_volume:
    lea     rdi, [rel s_err_volume]
    jmp     .fail
.no_model:
    lea     rdi, [rel s_err_model]
    jmp     .fail
.no_mem:
    lea     rdi, [rel s_err_mem]
    jmp     .fail
.no_map:
    lea     rdi, [rel s_err_map]
%ifdef BM_CVM
    jmp     .fail
.cvm_token:
    lea     rdi, [rel s_err_token]
%endif
.fail:
    call    efi_puts
    mov     rax, 0x8000000000000001     ; EFI_LOAD_ERROR
    lea     rsp, [rbp - 56]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret

; efi_read_on(rdi = file, rsi = destination, rdx = most) -> rax = bytes read, up to the file's end or `most` of them, however
; few the firmware gives at a time; -1: a read failed
efi_read_on:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 40
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14d, r14d
.l: mov     rax, r13
    sub     rax, r14
    jz      .all
    mov     [rsp + 32], rax
    mov     rcx, rbx
    lea     rdx, [rsp + 32]
    lea     r8, [r12 + r14]
    call    [rbx + F_READ]
    test    rax, rax
    js      .bad
    mov     rax, [rsp + 32]
    test    rax, rax
    jz      .all
    mov     rcx, r13
    sub     rcx, r14
    cmp     rax, rcx
    ja      .bad
    add     r14, rax
    jmp     .l
.all:
    mov     rax, r14
    jmp     .r
.bad:
    mov     rax, -1
.r: add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; efi_cfg(): \LLM.CFG into g_cfg, or g_cfg_err = why not. Only a file that is not there
; leaves the defaults: with one that cannot be read, or not all of it, the line that asks for a
; token could be missing without a word
; ----------------------------------------------------------------------------
efi_cfg:
    push    rbx
    push    r12
    sub     rsp, 40
    lea     rdi, [rel s_cfg_name]
    call    efi_open
    mov     rbx, rax
    test    rax, rax
    jnz     .open
    cmp     qword [rel g_open_err], 0
    je      .r
    lea     rax, [rel s_cfg_unread]
    mov     [rel g_cfg_err], rax
    jmp     .r
.open:
    mov     rdi, rbx
    lea     rsi, [rel g_cfg_buf]
    mov     edx, CFG_BUF_SIZE           ; one byte more than it may have
    call    efi_read_on
    mov     r12, rax
    test    rax, rax
    jns     .read
    lea     rax, [rel s_cfg_unread]
    mov     [rel g_cfg_err], rax
    xor     r12d, r12d
.read:
    cmp     r12, CFG_BUF_SIZE
    jb      .fits
    lea     rax, [rel s_cfg_long]
    mov     [rel g_cfg_err], rax
.fits:
    mov     rcx, rbx
    call    [rbx + F_CLOSE]
%ifdef BM_ATTEST
    lea     rdi, [rel g_cfg_buf]        ; measured as read (cfg_parse changes it)
    mov     rsi, r12
    call    attest_efi_cfg
%endif
    lea     rdi, [rel g_cfg_buf]
    mov     rsi, r12
    call    cfg_parse
.r: add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; efi_config_table(rdi = GUID) -> rax = the table's pointer, or 0
; ----------------------------------------------------------------------------
efi_config_table:
    mov     rax, [rel g_efi_systab]
    mov     rcx, [rax + ST_NTABLES]
    mov     rdx, [rax + ST_TABLES]
    mov     r8, [rdi]
    mov     r9, [rdi + 8]
.l: test    rcx, rcx
    jz      .none
    cmp     [rdx], r8
    jne     .n
    cmp     [rdx + 8], r9
    jne     .n
    mov     rax, [rdx + 16]
    ret
.n: add     rdx, 24
    dec     rcx
    jmp     .l
.none:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; The platform's side of the engine's load step (ENV_READ, ENV_ALLOC,
; ENV_FREE), System V ABI: byte ranges of the payload file through the
; firmware's file protocol, and memory that stays the engine's after
; ExitBootServices (EfiLoaderData). Valid during engine_load. A file stored
; in parts (parts.asm) is one file here: a read may cross from one part to
; the next. Everybody but the model check reads through vf_read (verify.asm).
;
; efi_file_read(rdi = offset, rsi = length, rdx = destination) -> 0, or -1
; ----------------------------------------------------------------------------
efi_file_read:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; shadow space, offset, check ticks, part,
                                        ; bytes left in it; rsp 16-aligned
    mov     r12, rsi                    ; left
    mov     r13, rdx                    ; destination
    mov     [rsp + 40], rdi             ; file offset
    mov     rax, [rel g_vf_ticks]       ; the model check's time is not the read's
    mov     [rsp + 48], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r14, rax                    ; start
    mov     rbx, [rel g_efi_model]
    test    rbx, rbx
    jz      .fail
    mov     qword [rsp + 56], -1        ; the part the file position is set in
.chunk:
    test    r12, r12
    jz      .ok
    mov     rax, [rsp + 40]
    xor     edx, edx
    mov     rcx, [rel g_part_size]
    div     rcx                         ; rax: the part this offset is in, rdx: where in it
    sub     rcx, rdx
    mov     [rsp + 64], rcx             ; bytes to that part's end
    cmp     rax, [rsp + 56]
    je      .same
    cmp     rax, [rel g_part_n]
    jae     .fail
    mov     [rsp + 56], rax
    lea     rcx, [rel g_part_file]
    mov     rbx, [rcx + rax * 8]
    mov     rcx, rbx                    ; (rdx: the position)
    call    [rbx + F_SETPOS]
    test    rax, rax
    js      .fail
.same:
    mov     rax, READ_CHUNK
    cmp     r12, rax
    cmovb   rax, r12
    cmp     rax, [rsp + 64]
    cmova   rax, [rsp + 64]
    mov     [rel g_rd_len], rax
    mov     [rsp + 32], rax             ; (shadow space ends before it)
    mov     rcx, rbx
    lea     rdx, [rel g_rd_len]
    mov     r8, r13
    call    [rbx + F_READ]
    test    rax, rax
    js      .fail
    mov     rax, [rel g_rd_len]
    test    rax, rax
    jz      .fail                       ; the file ends early
    cmp     rax, [rsp + 32]
    ja      .fail                       ; more than it was asked for
    mov     rdi, [rsp + 40]             ; the model check, while the bytes are fresh
    mov     rsi, r13
    mov     rdx, rax
    call    vf_feed
    test    rax, rax
    jnz     .fail
    mov     rax, [rel g_rd_len]
    add     [rsp + 40], rax
    add     r13, rax
    sub     r12, rax
    mov     rcx, [rel g_load + LOAD_READ]
    lea     rdx, [rcx + rax]
    mov     [rel g_load + LOAD_READ], rdx
    xor     rcx, rdx                    ; a dot per READ_CHUNK bytes read
    shr     rcx, 23
    jz      .chunk
    lea     rdi, [rel s_dot]
    call    efi_puts
    jmp     .chunk
.ok:
    xor     r15d, r15d
    jmp     .done
.fail:
    mov     r15, -1
.done:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r14
    mov     rcx, [rel g_vf_ticks]
    sub     rcx, [rsp + 48]
    sub     rax, rcx
    add     [rel g_load + LOAD_TICKS], rax
    mov     rax, r15
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

%ifdef BM_COPY
; efi_copy_read(rdi = offset, rsi = length, rdx = destination) -> 0, or -1: the
; same from the copy in memory (g_payload)
efi_copy_read:
    mov     rax, [rel g_payload_len]
    cmp     rdi, rax
    ja      .no
    sub     rax, rdi
    cmp     rsi, rax
    ja      .no
    mov     rcx, rsi
    mov     rsi, [rel g_payload]
    add     rsi, rdi
    mov     rdi, rdx
    rep     movsb
    xor     eax, eax
    ret
.no:
    mov     rax, -1
    ret
%endif

; ----------------------------------------------------------------------------
; For the model check (verify.asm): memory given back before ExitBootServices,
; and a small file read whole.
; efi_pages_alloc(rdi = bytes) -> rax = memory or 0
; efi_pages_free(rdi = block, rsi = bytes)
; efi_slurp(rdi = ASCII name) -> rax = memory holding the file, rdx = bytes;
;   rax = 0, rdx = 0: no such file; rax = -1: unreadable, empty, or over 64 MiB
; ----------------------------------------------------------------------------
efi_pages_alloc:
    sub     rsp, 56
    lea     r8, [rdi + 0xFFF]
    shr     r8, 12
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    mov     eax, 0
    js      .r
    mov     rax, [rsp + 40]
.r: add     rsp, 56
    ret

efi_pages_free:
    sub     rsp, 40
    lea     rdx, [rsi + 0xFFF]
    shr     rdx, 12
    mov     rcx, rdi
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_FREE_PAGES]
    add     rsp, 40
    ret

efi_slurp:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48
    call    file_open
    test    rax, rax
    jle     .r                          ; no such file, or one that cannot be read
    mov     rbx, rax
    mov     r12, rdx
    test    r12, r12
    jz      .close
    cmp     r12, 0x4000000
    ja      .close
    mov     rdi, r12
    call    efi_pages_alloc
    test    rax, rax
    jz      .close
    mov     r13, rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r12
    call    efi_read_on
    cmp     rax, r12
    jne     .free
    mov     rcx, rbx
    call    [rbx + F_CLOSE]
    mov     rax, r13
    mov     rdx, r12
    jmp     .r
.free:
    mov     rdi, r13
    mov     rsi, r12
    call    efi_pages_free
.close:
    mov     rcx, rbx
    call    [rbx + F_CLOSE]
    mov     rax, -1
.r: add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; efi_alloc_high(rdi = pages) -> rax = that many pages of EfiLoaderData above
; 4 GiB (2 MiB aligned, at the top of the highest free range of at least 2.5
; times their size: the engine's own memory goes beside them), or
; 0: no such range, or the firmware said no. For the model: AllocateAnyPages
; fills memory below 4 GiB first, top down, and a model there leaves too
; little of it for what must sit below 4 GiB after ExitBootServices
; (plat_alloc_low: page tables, the GPU engine's blob below 2 GiB, which a
; Qwen3.5-4B file of 2.74 GB left without room on a g5.xlarge's 3 GiB).
; The memory map is read into g_mmap_buf, which ExitBootServices reads again.
efi_alloc_high:
    push    r12
    push    r13
    push    r14
    sub     rsp, 48
    mov     r12, rdi                    ; pages
    mov     qword [rel g_mmap_size], MMAP_BUF_SIZE
    lea     rcx, [rel g_mmap_size]
    lea     rdx, [rel g_mmap_buf]
    lea     r8, [rsp + 40]              ; map key (unused)
    lea     r9, [rel g_mmap_desc_size]
    lea     rax, [rel g_tmp2]           ; descriptor version
    mov     [rsp + 32], rax
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_GET_MMAP]
    test    rax, rax
    js      .none
    mov     rcx, [rel g_mmap_desc_size]
    test    rcx, rcx
    jz      .none
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi                     ; end of the map
    mov     r13, r12
    shl     r13, 12                     ; bytes
    xor     r14d, r14d                  ; the best address so far
    mov     r9, 0x100000000
    lea     r10, [r13 + r13]            ; a range it may go in: at least 2.5
    mov     r11, r13                    ; times its size, so the rest of it
    shr     r11, 1                      ; still holds what the engine asks
    add     r10, r11                    ; for (an 8 GiB n2-standard-2 keeps
                                        ; the model below 4 GiB, as before)
.d: lea     rax, [rsi + rcx]
    cmp     rax, r8
    ja      .pick
    cmp     dword [rsi], 7              ; EfiConventionalMemory
    jne     .n
    mov     rdx, [rsi + 8]              ; PhysicalStart
    mov     rax, [rsi + 24]             ; NumberOfPages
    shl     rax, 12
    cmp     rax, r10
    jb      .n
    add     rax, rdx                    ; end
    sub     rax, r13
    jb      .n
    and     rax, -0x200000
    cmp     rax, rdx
    jb      .n
    cmp     rax, r9
    jb      .n
    cmp     rax, r14
    jbe     .n
    mov     r14, rax
.n: add     rsi, rcx
    jmp     .d
.pick:
    test    r14, r14
    jz      .none
    mov     [rsp + 40], r14
    mov     ecx, 2                      ; AllocateAddress
    mov     edx, 2                      ; EfiLoaderData
    mov     r8, r12
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .none
    mov     rax, [rsp + 40]
    jmp     .r
.none:
    xor     eax, eax
.r: add     rsp, 48
    pop     r14
    pop     r13
    pop     r12
    ret

; efi_load_alloc(rdi = bytes, rsi = flags) -> rax = memory or 0, zeroed with
; LOAD_ALLOC_ZERO. Above 4 GiB where there is room (efi_alloc_high), else
; anywhere.
efi_load_alloc:
    push    rbx
    push    r12
    sub     rsp, 56
    mov     r12, rsi
    lea     rbx, [rdi + 0xFFF]
    cmp     rbx, rdi                    ; (a size close to 2^64)
    jb      .wraps
    shr     rbx, 12                     ; pages
    mov     rdi, rbx
    call    efi_alloc_high
    test    rax, rax
    jnz     .got
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    mov     r8, rbx
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .no
    mov     rax, [rsp + 40]
.got:
    shl     rbx, 12
    mov     rcx, [rel g_load + LOAD_MEM]
    add     rcx, rbx
    mov     [rel g_load + LOAD_MEM], rcx
    cmp     rcx, [rel g_load + LOAD_PEAK]
    jbe     .zero
    mov     [rel g_load + LOAD_PEAK], rcx
.zero:
    test    r12d, LOAD_ALLOC_ZERO
    jz      .r
    mov     r12, rax
    mov     rdi, rax
    mov     rcx, rbx
    shr     rcx, 3
    xor     eax, eax
    rep     stosq
    mov     rax, r12
    jmp     .r
.wraps:
    mov     rbx, -1
    shr     rbx, 12
.no:
    shl     rbx, 12
    mov     [rel g_load + LOAD_WANT], rbx
    xor     eax, eax
.r: add     rsp, 56
    pop     r12
    pop     rbx
    ret

; efi_load_free(rdi = block, rsi = bytes)
efi_load_free:
    sub     rsp, 40
    lea     rdx, [rsi + 0xFFF]
    shr     rdx, 12
    mov     rax, rdx
    shl     rax, 12
    sub     [rel g_load + LOAD_MEM], rax
    mov     rcx, rdi
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_FREE_PAGES]
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; efi_puts(rdi = NUL-terminated ASCII): ConOut->OutputString, "\n" as CR LF.
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
efi_puts:
    push    rbx
    push    r12
    sub     rsp, 200                    ; 32 shadow + 160 bytes of UTF-16 + pad
    mov     rbx, rdi
.chunk:
    lea     r12, [rsp + 32]
    xor     ecx, ecx
.c: movzx   eax, byte [rbx]
    test    eax, eax
    jz      .flush
    cmp     ecx, 76
    jae     .flush
    inc     rbx
    cmp     eax, 10
    jne     .s
    mov     word [r12 + rcx * 2], 13
    inc     ecx
.s: mov     [r12 + rcx * 2], ax
    inc     ecx
    jmp     .c
.flush:
    mov     word [r12 + rcx * 2], 0
    test    ecx, ecx
    jz      .done
    mov     rax, [rel g_efi_systab]
    mov     rcx, [rax + ST_CONOUT]
    mov     rdx, r12
    call    [rcx + 8]                   ; OutputString
    jmp     .chunk
.done:
    add     rsp, 200
    pop     r12
    pop     rbx
    ret

; efi_puthex(rdi = value): "0x" and the significant hex digits
efi_puthex:
    sub     rsp, 40
    mov     word [rsp], '0x'
    lea     rsi, [rsp + 2]
    mov     ecx, 60
    xor     r8d, r8d                    ; a digit has been written
.l: mov     rax, rdi
    shr     rax, cl
    and     eax, 15
    or      r8d, eax
    jnz     .d
    test    ecx, ecx
    jnz     .n
.d: lea     edx, [rax + '0']
    cmp     eax, 10
    jb      .s
    lea     edx, [rax + 'a' - 10]
.s: mov     [rsi], dl
    inc     rsi
.n: sub     ecx, 4
    jns     .l
    mov     byte [rsi], 0
    mov     rdi, rsp
    call    efi_puts
    add     rsp, 40
    ret

; efi_putu(rdi = value): decimal
efi_putu:
    sub     rsp, 40
    lea     rsi, [rsp + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    call    efi_puts
    add     rsp, 40
    ret

; efi_has(rdi = protocol GUID): print "yes" or "no" (LocateProtocol)
efi_has:
    sub     rsp, 56
    mov     rcx, rdi
    xor     edx, edx
    lea     r8, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_LOCATE_PROT]
    lea     rdi, [rel s_yes]
    test    rax, rax
    jns     .p
    lea     rdi, [rel s_no]
.p: call    efi_puts
    add     rsp, 56
    ret

; efi_open(rdi = ASCII file name in the volume root) -> rax = file or 0; then
; g_open_err = 0: no such file, else what the firmware says is wrong with it
efi_open:
    sub     rsp, 312                    ; 32 shadow + args + 8 handle + 256 name
    lea     rdx, [rsp + 48]             ; UTF-16 "\name"
    mov     word [rdx], '\'
    add     rdx, 2
    xor     ecx, ecx
.l: movzx   eax, byte [rdi]
    inc     rdi
    mov     [rdx], ax
    add     rdx, 2
    test    eax, eax
    jz      .open
    inc     ecx
    cmp     ecx, 120
    jb      .l
    mov     word [rdx], 0
.open:
    mov     rcx, [rel g_efi_root]
    lea     rdx, [rsp + 40]             ; NewHandle
    lea     r8, [rsp + 48]              ; FileName
    mov     r9d, 1                      ; EFI_FILE_MODE_READ
    mov     qword [rsp + 32], 0         ; Attributes
    call    [rcx + F_OPEN]
    test    rax, rax
    js      .no
    mov     rax, [rsp + 40]
    jmp     .r
.no:
    mov     rcx, EFI_NOT_FOUND
    sub     rax, rcx
    mov     [rel g_open_err], rax
    xor     eax, eax
.r: add     rsp, 312
    ret

; ----------------------------------------------------------------------------
; efi_acpi_report(): MADT, HPET, FADT PM timer, SPCR, MCFG as the tables
; give them, printed through the firmware's console.
; ----------------------------------------------------------------------------
efi_acpi_report:
    push    rbx
    lea     rdi, [rel s_acpi]
    call    efi_puts
    mov     rdi, [rel g_rsdp]
    call    efi_puthex
    lea     rdi, [rel s_cpus]
    call    efi_puts
    call    plat_ncpus
    mov     rdi, rax
    call    efi_putu
    mov     edi, 'HPET'
    call    acpi_find
    test    rax, rax
    jz      .fadt
    mov     rbx, rax
    lea     rdi, [rel s_hpet]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.fadt:
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .spcr
    mov     rbx, rax
    lea     rdi, [rel s_pmt]
    call    efi_puts
    mov     edi, [rbx + 76]             ; PM_TMR_BLK
    call    efi_puthex
.spcr:
    mov     edi, 'SPCR'
    call    acpi_find
    test    rax, rax
    jz      .mcfg
    mov     rbx, rax
    lea     rdi, [rel s_spcr]
    call    efi_puts
    movzx   edi, byte [rbx + 36]
    call    efi_puthex
    lea     rdi, [rel s_space]
    call    efi_puts
    movzx   edi, byte [rbx + 40]
    call    efi_puthex
    lea     rdi, [rel s_addr]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.mcfg:
    mov     edi, 'MCFG'
    call    acpi_find
    test    rax, rax
    jz      .end
    mov     rbx, rax
    lea     rdi, [rel s_mcfg]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.end:
    lea     rdi, [rel s_nl]
    call    efi_puts
    pop     rbx
    ret

extern acpi_find

; An empty writable section at the head of the constants' output section
; (link.ld): it makes that section writable as far as ld's -z text check is
; concerned, since the constants carry R_X86_64_RELATIVE relocations that
; efi_entry applies before mmu.asm maps them read-only.
section .wconst write noexec

section .rodata
align 8
guid_loaded_image:
    dd      0x5B1B31A1
    dw      0x9562, 0x11D2
    db      0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_sfs:
    dd      0x964E5B22
    dw      0x6459, 0x11D2
    db      0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_acpi20:
    dd      0x8868E871
    dw      0xE4F1, 0x11D3
    db      0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81
guid_acpi10:
    dd      0xEB9D2D30
    dw      0x2D88, 0x11D3
    db      0x9A, 0x16, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_snp:                               ; EFI_SIMPLE_NETWORK_PROTOCOL
    dd      0xA19832B9
    dw      0xAC25, 0x11D3
    db      0x9A, 0x2D, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_tcp4_sb:                           ; EFI_TCP4_SERVICE_BINDING_PROTOCOL
    dd      0x00720665
    dw      0x67EB, 0x4A99
    db      0xBA, 0xF7, 0xD3, 0xC3, 0x3A, 0x1C, 0x7C, 0xC9
s_banner:       db 10, "llm.asm bare metal (UEFI, x86-64)", 10, 0
s_cfg_name:     db "LLM.CFG", 0
s_cfg_unread:   db "error: LLM.CFG cannot be read", 10, 0
s_cfg_long:     db "error: LLM.CFG has more than 4095 bytes", 10, 0
%if CFG_BUF_SIZE != 4096
%error "s_cfg_long"
%endif
s_loading:      db "loading ", 0
s_dot:          db ".", 0
s_no_payload:   db ": not found", 10, 0
s_nl:           db 10, 0
s_no_low:       db "warning: no page below 1 MiB: one core only", 10, 0
s_fw_net:       db "firmware network protocols present: SNP ", 0
s_fw_tcp:       db ", TCP4 ", 0
s_yes:          db "yes", 0
s_no:           db "no", 0
s_acpi:         db "acpi: RSDP ", 0
s_cpus:         db ", MADT cpus ", 0
s_hpet:         db ", HPET ", 0
s_pmt:          db ", PM timer port ", 0
s_spcr:         db ", SPCR type ", 0
s_space:        db " space ", 0
s_addr:         db " address ", 0
s_mcfg:         db ", MCFG ecam ", 0
s_exit_bs:      db "leaving boot services", 10, 0
s_err_volume:   db "error: cannot open the boot volume", 10, 0
s_err_model:    db 10, "error: cannot read the payload file", 10, 0
s_err_mem:      db 10, "error: not enough memory for the payload file", 10, 0
%ifdef BM_NITRO_CPU
s_no_copy:      db `\nattest: no room to measure the model in memory first: this start gives no evidence\n`, 0
%endif
s_err_map:      db "error: ExitBootServices failed", 10, 0
%ifdef BM_CVM
s_err_sev:      db "error: AMD SEV-ES or SEV-SNP without a paravisor: this image runs with plain SEV only", 10, 0
s_err_token:    db "error: api_key= in LLM.CFG; LLM.CFG is measured, so this image takes the token only as TIE_API_KEY in the user data", 10, 0
%endif

section .bss
alignb 16
g_efi_image:    resq 1
g_efi_volume:   resq 1                  ; the handle of the volume the image was started from
g_payload:      resq 1
g_payload_len:  resq 1
%ifdef BM_COPY
g_payload_spent: resq 1                 ; 0: the engine has its own image of it
g_copy_first:   resq 1                  ; 1: read whole before the load step
%endif
g_load:         resb LOAD_SIZE          ; the load step's figures (bm.inc)
g_epoch_base:   resq 1
g_epoch_tsc:    resq 1
g_mmap_size:    resq 1
g_mmap_desc_size: resq 1
g_tmp2:         resq 1
g_rd_len:       resq 1
g_efi_time:     resb 16
g_cfg_err:      resq 1                  ; LLM.CFG was not read: why
g_open_err:     resq 1                  ; efi_open
g_cfg_buf:      resb CFG_BUF_SIZE + 1
alignb 16
g_mmap_buf:     resb MMAP_BUF_SIZE

; what says which function runs next: in front of every buffer (link.ld)
section .bss.front nobits alloc noexec write align=64
alignb 64
g_efi_systab:   resq 1
g_efi_root:     resq 1
g_efi_model:    resq 1                  ; payload file, while it is open
g_tmp:          resq 1
