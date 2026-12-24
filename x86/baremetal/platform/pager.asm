; ============================================================================
; pager.asm -- a model that is larger than the memory left for it (the GPU images,
; BM_PAGER: a 24 GB card in a machine with 16 GB).  The GPU engine copies the
; weights to the card and needs the file no more, so it need not be in memory
; all at once.
;
; Before ExitBootServices (pg_load) the file is read once, through the firmware,
; in chunks of 2 MiB.  Its SHA-256 is taken as the chunks pass: that is what
; the image attests.  A chunk stays in memory where there is room (above 4 GiB: what
; is below is the engine's); of every other one its own SHA-256 is kept.
; After it (pg_open) the file has an address range of its own, PG_BASE, read-only,
; with the chunks that are in memory mapped.  Touching another one faults, and
; the fault (pg_fault, from kernel.asm) gives the oldest chunk's place
; to it, reads it from the disk (nvme.asm) and compares its SHA-256 with the one
; from the first pass, before anything sees a byte of it.  So the engine gets the bytes
; that were hashed, or the machine stops: whoever changes the disk in between
; gains nothing.  A chunk that leaves memory is hashed first, from memory.
;
; Where the file's pieces lie on the disk comes from the FAT32 volume itself
; (fat_*), read through the firmware.  Nothing depends on that being right but
; the start: a wrong place gives a chunk with another SHA-256.
;
; The boot core alone touches the range (the GPU engine's loader), so no other
; core has it in its TLB.
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define BS_GET_MMAP     56
%define BS_HANDLE_PROT  152
%define BIO_MEDIA       8               ; EFI_BLOCK_IO_PROTOCOL
%define BIO_READ        24
%define BM_ID           0               ; its media: u32 id, u32 block bytes
%define BM_BLOCK        12

%define PG_SHIFT        21
%define PG_CHUNK        (1 << PG_SHIFT)
%define PG_BASE         (1 << 46)       ; far above RAM and every BAR: PML4 entry 128
%define PG_PML4         128
%define PTE_P           1
%define PTE_RW          2
%define PTE_PS          0x80
%define CH_FRAME        0               ; a chunk: u32 1 + its frame (0: not in memory),
%define CH_HASHED       4               ; u32 the digest is there,
%define CH_SHA          8
%define CH_SIZE         40
%define FR_ADDR         0               ; a frame: its address, u64 the chunk in it
%define FR_CHUNK        8
%define FRAME_SIZE      16
%define EX_FILE         0               ; a piece of the file: byte in the file,
%define EX_VOL          8               ; byte on the volume, bytes
%define EX_BYTES        16
%define EX_SIZE         24
%define EX_MAX          8192
%define FAT_WIN         0x10000         ; bytes of the FAT looked at at once
%define CLUSTER_MAX     0x20000
%define NAME_MAX        260
%ifndef PG_TEST_FRAMES
%define PG_TEST_FRAMES  0               ; a test: this many chunks in memory, and never the whole file
%endif

extern g_efi_systab, g_efi_volume, g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_tmp2
extern efi_pages_alloc, efi_file_read, efi_puts, part_name, g_part_size, g_part_n
extern nvme_efi_note, nvme_open, nvme_read
extern sha256_init, sha256_update, sha256_final
extern plat_alloc, plat_clock_ns, plat_fatal, g_pml4, g_nx, g_mmu_live, kputs, kputu
extern g_payload, g_payload_len

section .text
global pg_load, pg_open, pg_fault, g_pg_on, g_pg_sha

; ----------------------------------------------------------------------------
; pg_load(rdi = bytes of the file) -> rax = 0, g_payload at PG_BASE and the file's SHA-256
; in g_pg_sha; or -1 (said why, or the model check has the message)
; ----------------------------------------------------------------------------
pg_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     r15, rdi
    mov     [rel g_pg_len], rdi
    mov     rdi, [rel g_efi_volume]
    call    nvme_efi_note
    lea     rdi, [rel s_no_disk]
    test    rax, rax
    jnz     .say
    call    fat_files                   ; g_pg_ext
    test    rax, rax
    jnz     .r                          ; (said)
    ; the table of chunks
    lea     rbx, [r15 + PG_CHUNK - 1]
    shr     rbx, PG_SHIFT
    mov     [rel g_pg_chunks], rbx
    imul    rdi, rbx, CH_SIZE + FRAME_SIZE
    call    efi_pages_alloc
    lea     rdi, [rel s_no_mem]
    test    rax, rax
    jz      .say
    mov     [rel g_pg_ch], rax
    mov     rdi, rax
    imul    rcx, rbx, (CH_SIZE + FRAME_SIZE) / 8
    imul    rdx, rbx, CH_SIZE
    add     rdx, rax
    mov     [rel g_pg_fr], rdx
    xor     eax, eax
    rep     stosq
    call    frames
    lea     rdi, [rel s_no_mem]
    mov     r14, [rel g_pg_nfr]
    cmp     r14, 4                      ; (the engine's copies cross from one to the next)
    jb      .say
    lea     rdi, [rel s_paged]
    call    efi_puts
    ; one pass over the file: chunk rbx
    lea     rdi, [rel g_pg_ctx]
    call    sha256_init
    xor     ebx, ebx
.chunk:
    cmp     rbx, [rel g_pg_chunks]
    jae     .read
    mov     rbp, rbx                    ; its frame: the last one is everybody's
    lea     rax, [r14 - 1]
    cmp     rbp, rax
    cmova   rbp, rax
    mov     rdx, rbp
    shl     rdx, 4                      ; FRAME_SIZE
    add     rdx, [rel g_pg_fr]
    mov     r13, [rdx + FR_ADDR]
    mov     [rdx + FR_CHUNK], rbx
    mov     r12, rbx
    shl     r12, PG_SHIFT               ; byte of the file
    mov     rsi, r15
    sub     rsi, r12
    mov     eax, PG_CHUNK
    cmp     rsi, rax
    cmova   rsi, rax
    mov     [rsp + 40], rsi             ; its bytes
    mov     rdi, r12
    mov     rdx, r13
    call    efi_file_read
    test    rax, rax
    jnz     .fail
    lea     rdi, [rel g_pg_ctx]
    mov     rsi, r13
    mov     rdx, [rsp + 40]
    call    sha256_update
    imul    r12, rbx, CH_SIZE
    add     r12, [rel g_pg_ch]
    lea     eax, [rbp + 1]
    mov     [r12 + CH_FRAME], eax
    lea     rax, [rbx + 1]              ; does the next one take its place?
    cmp     rax, r14
    jb      .keep
    cmp     rax, [rel g_pg_chunks]
    jae     .keep
    mov     dword [r12 + CH_FRAME], 0
    mov     rdi, rbx
    mov     rsi, r13
    call    hash
.keep:
    inc     rbx
    jmp     .chunk
.read:
    lea     rdi, [rel g_pg_ctx]
    lea     rsi, [rel g_pg_sha]
    call    sha256_final
    mov     rax, PG_BASE
    mov     [rel g_payload], rax
    mov     [rel g_payload_len], r15
    mov     qword [rel g_pg_on], 1
    xor     eax, eax
    jmp     .r
.say:
    call    efi_puts
.fail:
    mov     rax, -1
.r: add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; bytes_of(rdi = chunk) -> rax = its bytes (the last one is shorter). Clobbers rcx
bytes_of:
    mov     rcx, rdi
    shl     rcx, PG_SHIFT
    mov     rax, [rel g_pg_len]
    sub     rax, rcx
    mov     ecx, PG_CHUNK
    cmp     rax, rcx
    cmova   rax, rcx
    ret

; hash(rdi = chunk, rsi = its bytes in memory): its digest into the table
hash:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rdi, [rel g_pg_ctx1]
    call    sha256_init
    mov     rdi, rbx
    call    bytes_of
    lea     rdi, [rel g_pg_ctx1]
    mov     rsi, r12
    mov     rdx, rax
    call    sha256_update
    imul    rbx, rbx, CH_SIZE
    add     rbx, [rel g_pg_ch]
    lea     rdi, [rel g_pg_ctx1]
    lea     rsi, [rbx + CH_SHA]
    call    sha256_final
    mov     dword [rbx + CH_HASHED], 1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; frames(): all free memory above 4 GiB as frames, as many as there are chunks at
; most -> g_pg_nfr. The map is read again after each allocation, which changes it
frames:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48
    mov     r12, [rel g_pg_chunks]
%if PG_TEST_FRAMES
    mov     eax, PG_TEST_FRAMES
    cmp     r12, rax
    cmova   r12, rax
%endif
    xor     r13d, r13d                  ; frames so far
    mov     ebx, 64                     ; ranges looked at, at most
.range:
    cmp     r13, r12
    jae     .done
    mov     qword [rel g_mmap_size], 65536
    lea     rcx, [rel g_mmap_size]
    lea     rdx, [rel g_mmap_buf]
    lea     r8, [rsp + 40]
    lea     r9, [rel g_mmap_desc_size]
    lea     rax, [rel g_tmp2]
    mov     [rsp + 32], rax
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_GET_MMAP]
    test    rax, rax
    js      .done
    ; the largest free range above 4 GiB, by its whole chunks
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .done
    xor     r10d, r10d                  ; its chunks, its start
    xor     r11d, r11d
.d: lea     rax, [rsi + r9]
    cmp     rax, r8
    ja      .pick
    cmp     dword [rsi], 7              ; EfiConventionalMemory
    jne     .n
    mov     rcx, [rsi + 8]
    mov     rdx, [rsi + 24]
    shl     rdx, 12
    add     rdx, rcx                    ; end
%if PG_TEST_FRAMES == 0
    mov     rax, 0x100000000
    cmp     rcx, rax
    cmovb   rcx, rax
%endif
    add     rcx, PG_CHUNK - 1
    and     rcx, -PG_CHUNK
    sub     rdx, rcx
    jbe     .n
    shr     rdx, PG_SHIFT
    cmp     rdx, r10
    jbe     .n
    mov     r10, rdx
    mov     r11, rcx
.n: add     rsi, r9
    jmp     .d
.pick:
    test    r10, r10
    jz      .done
    mov     rax, r12
    sub     rax, r13
    cmp     r10, rax
    cmova   r10, rax
    mov     [rsp + 40], r11
    mov     rdx, r10
    mov     r8, r10
    shl     r8, PG_SHIFT - 12           ; pages
    mov     [rsp + 32], rdx
    mov     ecx, 2                      ; AllocateAddress
    mov     edx, 2                      ; EfiLoaderData
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    sub     rsp, 32
    call    [rax + BS_ALLOC_PAGES]
    add     rsp, 32
    test    rax, rax
    js      .done
    mov     rcx, [rsp + 32]
    mov     rax, [rsp + 40]
.f: mov     rdx, r13
    shl     rdx, 4
    add     rdx, [rel g_pg_fr]
    mov     [rdx + FR_ADDR], rax
    add     rax, PG_CHUNK
    inc     r13
    dec     rcx
    jnz     .f
    dec     ebx
    jnz     .range
.done:
    mov     [rel g_pg_nfr], r13
    add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; The volume: FAT32, through the firmware's block protocol of the partition
; ----------------------------------------------------------------------------
; vol_read(rdi = byte, rsi = bytes, rdx = where) -> rax = 0 or -1. Whole blocks
vol_read:
    push    rbx
    sub     rsp, 48
    mov     rbx, [rel g_pg_bio]
    mov     r9, rsi                     ; bytes
    mov     [rsp + 32], rdx             ; where
    mov     rcx, [rbx + BIO_MEDIA]
    mov     r10d, [rcx + BM_BLOCK]
    mov     r11d, [rcx + BM_ID]
    mov     rax, rdi
    xor     edx, edx
    div     r10
    test    rdx, rdx
    jnz     .no
    mov     r8, rax                     ; block
    mov     rax, r9
    xor     edx, edx
    div     r10
    test    rdx, rdx
    jnz     .no
    mov     rcx, rbx
    mov     edx, r11d
    call    [rbx + BIO_READ]
    test    rax, rax
    js      .no
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: add     rsp, 48
    pop     rbx
    ret

; fat_files() -> rax = 0 and the pieces of every part of the model in g_pg_ext, or -1
; (said why)
fat_files:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    mov     rbx, [rel g_efi_systab]
    mov     rbx, [rbx + ST_BOOT]
    mov     rcx, [rel g_efi_volume]
    lea     rdx, [rel guid_bio]
    lea     r8, [rel g_pg_bio]
    call    [rbx + BS_HANDLE_PROT]
    test    rax, rax
    js      .bad
    mov     edi, FAT_WIN + CLUSTER_MAX + EX_MAX * EX_SIZE
    call    efi_pages_alloc
    test    rax, rax
    jz      .bad
    mov     [rel g_fat_win], rax
    add     rax, FAT_WIN
    mov     [rel g_fat_dir], rax
    add     rax, CLUSTER_MAX
    mov     [rel g_pg_ext], rax
    ; the first sector
    xor     edi, edi
    mov     esi, 4096
    mov     rdx, [rel g_fat_dir]
    call    vol_read
    test    rax, rax
    jnz     .bad
    mov     r12, [rel g_fat_dir]
    movzx   r8d, word [r12 + 11]        ; bytes a sector
    cmp     r8d, 512
    jb      .bad
    cmp     r8d, 4096
    ja      .bad
    cmp     word [r12 + 17], 0          ; FAT32 has no fixed root folder,
    jne     .bad
    cmp     word [r12 + 22], 0          ; and its FAT's length further on
    jne     .bad
    movzx   eax, byte [r12 + 13]
    imul    eax, r8d                    ; bytes a cluster: whole pages for nvme_read
    cmp     eax, 4096
    jb      .bad
    cmp     eax, CLUSTER_MAX
    ja      .bad
    lea     ecx, [rax - 1]
    test    eax, ecx
    jnz     .bad
    mov     [rel g_fat_cluster], rax
    movzx   eax, word [r12 + 14]        ; sectors before the FAT
    imul    rax, r8
    mov     [rel g_fat_at], rax
    mov     ecx, [r12 + 36]             ; a FAT's sectors
    imul    rcx, r8
    mov     [rel g_fat_bytes], rcx
    movzx   edx, byte [r12 + 16]        ; FATs
    imul    rcx, rdx
    add     rax, rcx
    mov     [rel g_fat_data], rax       ; cluster 2
    mov     eax, [r12 + 44]
    mov     [rel g_fat_root], eax
    mov     qword [rel g_fat_have], -1
    ; every part of the file
    xor     r13d, r13d                  ; byte of the file its first one has
    mov     r14d, 1
.part:
    mov     rax, [rel g_pg_len]
    sub     rax, r13
    jbe     .ok
    mov     rcx, [rel g_part_size]
    cmp     rax, rcx
    cmova   rax, rcx
    mov     r15, rax                    ; its bytes
    mov     rdi, r14
    call    part_name
    mov     rdi, rax
    call    fat_find                    ; rax = first cluster, rdx = its length
    test    rax, rax
    jz      .bad
    cmp     rdx, r15
    jne     .bad
    mov     rdi, rax
    mov     rsi, r13
    mov     rdx, r15
    call    fat_chain
    test    rax, rax
    jnz     .bad
    add     r13, r15
    inc     r14
    jmp     .part
.ok:
    xor     eax, eax
    jmp     .r
.bad:
    lea     rdi, [rel s_no_map]
    call    efi_puts
    mov     rax, -1
.r: add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; fat_next(edi = cluster) -> eax = the one after it, 0: none, or it is no cluster. The FAT is
; read FAT_WIN bytes at a time
fat_next:
    push    rbx
    push    r12
    push    r12
    mov     ebx, edi
    shl     rbx, 2
    lea     rax, [rbx + 4]
    cmp     rax, [rel g_fat_bytes]
    ja      .none
    mov     r12, rbx
    and     r12, -FAT_WIN
    cmp     r12, [rel g_fat_have]
    je      .there
    mov     qword [rel g_fat_have], -1
    mov     rsi, [rel g_fat_bytes]
    sub     rsi, r12
    mov     eax, FAT_WIN
    cmp     rsi, rax
    cmova   rsi, rax
    mov     rdi, r12
    add     rdi, [rel g_fat_at]
    mov     rdx, [rel g_fat_win]
    call    vol_read
    test    rax, rax
    jnz     .none
    mov     [rel g_fat_have], r12
.there:
    sub     rbx, r12
    add     rbx, [rel g_fat_win]
    mov     eax, [rbx]
    and     eax, 0x0FFFFFFF
    cmp     eax, 0x0FFFFFF7
    jae     .none
    cmp     eax, 2
    jae     .r
.none:
    xor     eax, eax
.r: pop     r12
    pop     r12
    pop     rbx
    ret

; fat_byte(edi = cluster, 2 or more) -> rax = where it is on the volume
fat_byte:
    mov     eax, edi
    sub     rax, 2
    imul    rax, [rel g_fat_cluster]
    add     rax, [rel g_fat_data]
    ret

; fat_chain(rdi = first cluster, rsi = byte of the file, rdx = bytes) -> rax = 0: the
; pieces appended to g_pg_ext, neighbours as one; -1: the chain ends early, or too many
fat_chain:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.l: cmp     ebx, 2
    jb      .no
    mov     edi, ebx
    call    fat_byte
    mov     r14, rax
    mov     rcx, [rel g_pg_next]
    imul    rdx, rcx, EX_SIZE
    add     rdx, [rel g_pg_ext]
    lea     rsi, [r13 + 4095]           ; the last cluster: as far as its file goes, in whole
    and     rsi, -4096                  ; pages (a part's length is a multiple of 64 KiB)
    cmp     rsi, [rel g_fat_cluster]
    cmova   rsi, [rel g_fat_cluster]
    test    rcx, rcx
    jz      .new
    mov     rax, [rdx - EX_SIZE + EX_VOL]
    add     rax, [rdx - EX_SIZE + EX_BYTES]
    cmp     rax, r14
    jne     .new
    mov     rax, [rdx - EX_SIZE + EX_FILE]
    add     rax, [rdx - EX_SIZE + EX_BYTES]
    cmp     rax, r12
    jne     .new
    add     [rdx - EX_SIZE + EX_BYTES], rsi
    jmp     .on
.new:
    cmp     rcx, EX_MAX
    jae     .no
    mov     [rdx + EX_FILE], r12
    mov     [rdx + EX_VOL], r14
    mov     [rdx + EX_BYTES], rsi
    inc     qword [rel g_pg_next]
.on:
    add     r12, rsi
    sub     r13, rsi
    jbe     .ok
    mov     edi, ebx
    call    fat_next
    mov     ebx, eax
    jmp     .l
.ok:
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: pop     r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; fat_find(rdi = name) -> rax = first cluster and rdx = length of that file of the root folder,
; or rax = 0. Long names, and short ones where a file has no other
fat_find:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r15, rdi
    mov     ebp, [rel g_fat_root]
    mov     r14d, 0x10000               ; clusters at most: a chain may be a ring
    call    name_clear
.cluster:
    cmp     ebp, 2
    jb      .none
    mov     edi, ebp
    call    fat_byte
    mov     rdi, rax
    mov     rsi, [rel g_fat_cluster]
    mov     rdx, [rel g_fat_dir]
    call    vol_read
    test    rax, rax
    jnz     .none
    mov     rbx, [rel g_fat_dir]
    mov     r12, rbx
    add     r12, [rel g_fat_cluster]
.entry:
    movzx   eax, byte [rbx]
    test    eax, eax
    jz      .none                       ; the folder's end
    cmp     eax, 0xE5
    je      .drop
    movzx   ecx, byte [rbx + 11]
    cmp     ecx, 0x0F
    je      .long
    test    ecx, 0x18                   ; a folder, the volume's label
    jnz     .drop
    cmp     byte [rel g_fat_name], 0
    jne     .compare
    call    name_short
.compare:
    lea     rsi, [rel g_fat_name]
    mov     rdi, r15
.c: movzx   eax, byte [rsi]
    movzx   ecx, byte [rdi]
    call    lower
    xchg    eax, ecx
    call    lower
    cmp     eax, ecx
    jne     .drop
    inc     rsi
    inc     rdi
    test    eax, eax
    jnz     .c
    movzx   eax, word [rbx + 20]
    shl     eax, 16
    mov     ax, [rbx + 26]
    mov     edx, [rbx + 28]
    jmp     .r
.long:                                  ; 13 characters of the long name, the last ones first
    movzx   eax, byte [rbx]
    and     eax, 0x3F
    dec     eax
    cmp     eax, NAME_MAX / 13
    jae     .drop
    imul    eax, eax, 13
    lea     rdi, [rel g_fat_name]
    add     rdi, rax
    lea     rsi, [rel lfn_at]
    mov     ecx, 13
.lc:
    movzx   eax, byte [rsi]
    movzx   eax, word [rbx + rax]
    cmp     eax, 0xFFFF                 ; after the name's end
    jne     .l1
    xor     eax, eax
.l1:
    cmp     eax, 0x7F
    jbe     .l2
    mov     eax, '?'                    ; (no name here has one)
.l2:
    mov     [rdi], al
    inc     rdi
    inc     rsi
    dec     ecx
    jnz     .lc
    jmp     .next
.drop:
    call    name_clear
.next:
    add     rbx, 32
    cmp     rbx, r12
    jb      .entry
    mov     edi, ebp
    call    fat_next
    mov     ebp, eax
    dec     r14d
    jnz     .cluster
.none:
    xor     eax, eax
    xor     edx, edx
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lower(eax) -> eax: a capital letter's small one
lower:
    lea     r8d, [rax - 'A']
    cmp     r8d, 25
    ja      .r
    or      eax, 0x20
.r: ret

name_clear:
    lea     rdi, [rel g_fat_name]
    xor     eax, eax
    mov     ecx, (NAME_MAX + 4) / 8
    rep     stosq
    ret

; name_short(rbx = entry): NAME.EXT into g_fat_name
name_short:
    lea     rdi, [rel g_fat_name]
    xor     ecx, ecx
.n: mov     al, [rbx + rcx]
    cmp     al, ' '
    je      .dot
    stosb
    inc     ecx
    cmp     ecx, 8
    jb      .n
.dot:
    cmp     byte [rbx + 8], ' '
    je      .r
    mov     al, '.'
    stosb
    mov     ecx, 8
.e: mov     al, [rbx + rcx]
    cmp     al, ' '
    je      .r
    stosb
    inc     ecx
    cmp     ecx, 11
    jb      .e
.r: mov     byte [rdi], 0
    ret

; ----------------------------------------------------------------------------
; pg_open(): after ExitBootServices, on the image's own page tables, with a clock: the file's
; address range, and the disk where a chunk is not in memory
; ----------------------------------------------------------------------------
pg_open:
    cmp     qword [rel g_pg_on], 0
    je      .none
    push    rbx
    push    r12
    push    r13
    lea     rdi, [rel s_no_tables]
    cmp     qword [rel g_mmu_live], 0
    je      .fatal
    mov     r12, [rel g_pg_chunks]
    lea     r13, [r12 + 511]
    shr     r13, 9                      ; page directories
    cmp     r13, 512
    ja      .fatal
    lea     rdi, [r13 + 1]
    shl     rdi, 12
    call    plat_alloc
    lea     rdi, [rel s_no_tables]
    test    rax, rax
    jz      .fatal
    mov     rbx, rax                    ; the PDPT, the directories after it
    lea     rax, [rbx + 4096]
    mov     [rel g_pg_pd], rax
    xor     ecx, ecx
.l3:
    mov     rdx, rcx
    shl     rdx, 12
    add     rdx, rax
    or      rdx, PTE_P | PTE_RW         ; (each 2 MiB page is read-only)
    mov     [rbx + rcx * 8], rdx
    inc     rcx
    cmp     rcx, r13
    jb      .l3
    xor     r13d, r13d                  ; chunks that are not in memory
    xor     ebx, ebx
.map:
    imul    rcx, rbx, CH_SIZE
    add     rcx, [rel g_pg_ch]
    mov     eax, [rcx + CH_FRAME]
    test    eax, eax
    jnz     .in
    inc     r13
    jmp     .next
.in:
    lea     esi, [rax - 1]
    mov     rdi, rbx
    call    map
.next:
    inc     rbx
    cmp     rbx, r12
    jb      .map
    mov     rcx, [rel g_pml4]
    mov     rax, [rel g_pg_pd]
    lea     rax, [rax - 4096 + (PTE_P | PTE_RW)]
    mov     [rcx + PG_PML4 * 8], rax
    mov     rax, cr3
    mov     cr3, rax
    test    r13, r13
    jz      .r
    call    nvme_open
    lea     rdi, [rel s_no_nvme]
    test    rax, rax
    jnz     .fatal
    KPUTS   "model: larger than the memory for it: "
    mov     rdi, r13
    add     rdi, rdi
    call    kputu
    KPUTS   " MiB will be read from the disk again, each piece checked against the first reading", 10
%ifdef PG_TEST_WAIT                     ; a test: time to change the disk (gpu/vfio/pager_test.py)
    KPUTS   "model: test: the disk may change now", 10
    call    plat_clock_ns
    mov     rbx, rax
.wait:
    pause
    call    plat_clock_ns
    sub     rax, rbx
    mov     rcx, PG_TEST_WAIT * 1000000
    cmp     rax, rcx
    jb      .wait
%endif
.r: pop     r13
    pop     r12
    pop     rbx
.none:
    ret
.fatal:
    jmp     plat_fatal

; map(rdi = chunk, rsi = frame): the chunk's page, read-only and not executable. Clobbers rax, rdx
map:
    mov     rax, rsi
    shl     rax, 4
    add     rax, [rel g_pg_fr]
    mov     rax, [rax + FR_ADDR]
    or      rax, PTE_P | PTE_PS
    or      rax, [rel g_nx]
    mov     rdx, [rel g_pg_pd]
    mov     [rdx + rdi * 8], rax
    ret

; ----------------------------------------------------------------------------
; pg_fault(rdi = address, rsi = the fault's error code) -> rax = 1: the chunk is there now, 0: this
; is no fault of ours. On the core's exception stack; the caller keeps every register
; ----------------------------------------------------------------------------
pg_fault:
    xor     eax, eax
    cmp     qword [rel g_pg_pd], 0
    je      .none
    test    esi, 1 | 2 | 8 | 16         ; a read of a page that is not present
    jnz     .none
    mov     rcx, PG_BASE
    sub     rdi, rcx
    jb      .none
    cmp     rdi, [rel g_pg_len]
    jae     .none
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8 + 32
    mov     r12, rdi
    shr     r12, PG_SHIFT               ; the chunk
    ; the frame whose turn it is, and the chunk in it
    mov     r13, [rel g_pg_hand]
    lea     rax, [r13 + 1]
    cmp     rax, [rel g_pg_nfr]
    jb      .turn
    xor     eax, eax
.turn:
    mov     [rel g_pg_hand], rax
    mov     rbp, r13
    shl     rbp, 4
    add     rbp, [rel g_pg_fr]
    mov     r14, [rbp + FR_ADDR]
    mov     rbx, [rbp + FR_CHUNK]
    imul    r15, rbx, CH_SIZE
    add     r15, [rel g_pg_ch]
    cmp     dword [r15 + CH_HASHED], 0
    jne     .hashed
    mov     rdi, rbx
    mov     rsi, r14
    call    hash
.hashed:
    mov     dword [r15 + CH_FRAME], 0
    mov     rdx, [rel g_pg_pd]
    mov     qword [rdx + rbx * 8], 0
    shl     rbx, PG_SHIFT
    mov     rax, PG_BASE
    add     rbx, rax
    invlpg  [rbx]
    ; the new one, piece by piece
    mov     [rbp + FR_CHUNK], r12
    mov     rdi, r12
    call    bytes_of
    mov     rbp, rax                    ; bytes
    mov     rbx, r12
    shl     rbx, PG_SHIFT               ; byte of the file
    mov     r15, rbp
    add     r15, 4095                   ; (the file's last cluster is whole on the disk)
    and     r15, -4096
.piece:
    test    r15, r15
    jz      .check
    mov     rdi, rbx
    call    place                       ; rax = byte on the volume, rdx = bytes that follow there
    test    rdx, rdx
    jz      .disk
    cmp     rdx, r15
    cmova   rdx, r15
    mov     [rsp], rdx
    mov     rdi, rax
    mov     rsi, rdx
    mov     rdx, rbx
    and     edx, PG_CHUNK - 1
    add     rdx, r14
    call    nvme_read
    test    rax, rax
    jnz     .disk
    add     rbx, [rsp]
    sub     r15, [rsp]
    jmp     .piece
.check:
    lea     rdi, [rel g_pg_ctx1]
    call    sha256_init
    lea     rdi, [rel g_pg_ctx1]
    mov     rsi, r14
    mov     rdx, rbp
    call    sha256_update
    lea     rdi, [rel g_pg_ctx1]
    mov     rsi, rsp
    call    sha256_final
    imul    r15, r12, CH_SIZE
    add     r15, [rel g_pg_ch]
    cmp     dword [r15 + CH_HASHED], 0
    je      .changed
    mov     rax, [rsp]
    xor     rax, [r15 + CH_SHA]
    mov     rcx, [rsp + 8]
    xor     rcx, [r15 + CH_SHA + 8]
    or      rax, rcx
    mov     rcx, [rsp + 16]
    xor     rcx, [r15 + CH_SHA + 16]
    or      rax, rcx
    mov     rcx, [rsp + 24]
    xor     rcx, [r15 + CH_SHA + 24]
    or      rax, rcx
    jnz     .changed
    lea     eax, [r13 + 1]
    mov     [r15 + CH_FRAME], eax
    inc     qword [rel g_pg_again]
    mov     rdi, r12
    mov     rsi, r13
    call    map
    mov     eax, 1
    add     rsp, 8 + 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.none:
    ret
.disk:
    lea     rdi, [rel s_unread]
    jmp     plat_fatal
.changed:
    lea     rdi, [rel s_changed]
    jmp     plat_fatal

; place(rdi = byte of the file) -> rax = where it is on the volume, rdx = bytes from there on
; in one piece (0: nowhere). The pieces are in the file's order
place:
    mov     r8, [rel g_pg_ext]
    xor     ecx, ecx                    ; the first piece that starts after it: rcx .. r9
    mov     r9, [rel g_pg_next]
.l: cmp     rcx, r9
    jae     .found
    lea     r10, [rcx + r9]
    shr     r10, 1
    imul    r11, r10, EX_SIZE
    cmp     [r8 + r11 + EX_FILE], rdi
    ja      .left
    lea     rcx, [r10 + 1]
    jmp     .l
.left:
    mov     r9, r10
    jmp     .l
.found:
    xor     edx, edx
    test    rcx, rcx
    jz      .r
    imul    rcx, rcx, EX_SIZE
    lea     r8, [r8 + rcx - EX_SIZE]
    mov     rax, rdi
    sub     rax, [r8 + EX_FILE]
    mov     rdx, [r8 + EX_BYTES]
    sub     rdx, rax
    ja      .in
    xor     edx, edx
    ret
.in:
    add     rax, [r8 + EX_VOL]
.r: ret

section .rodata
align 4
guid_bio:       dd 0x964E5B21
                dw 0x6459, 0x11D2
                db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
lfn_at:         db 1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30
s_paged:        db " (larger than the memory for it: read in pieces)", 0
s_no_disk:      db 13, 10, "error: the model is larger than this machine's memory. Reading it in pieces needs an NVMe disk, and this is none", 13, 10, 0
s_no_map:       db 13, 10, "error: the model is larger than this machine's memory, and where it lies on the disk cannot be read (FAT32 with clusters of 4 KiB or more)", 13, 10, 0
s_no_mem:       db 13, 10, "error: the model is larger than this machine's memory, and there is too little above 4 GiB to read it in pieces", 13, 10, 0
s_no_tables:    db "the model is larger than the memory for it, and there are no page tables to read it in pieces", 0
s_no_nvme:      db "the model is larger than the memory for it, and the disk cannot be read", 0
s_unread:       db "a piece of the model could not be read from the disk again", 0
s_changed:      db "the model on the disk is not the one that was read at the start: a piece has another SHA-256", 0

section .bss
alignb 16
g_pg_sha:       resb 32                 ; the file's
g_pg_ctx:       resb (SHA_SIZE + 15) & ~15
g_pg_ctx1:      resb (SHA_SIZE + 15) & ~15
g_fat_name:     resb NAME_MAX + 4 + 16
alignb 8
g_pg_on:        resq 1
g_pg_len:       resq 1
g_pg_chunks:    resq 1
g_pg_ch:        resq 1                  ; the chunks' table (CH_*)
g_pg_fr:        resq 1                  ; the frames' (FR_*)
g_pg_nfr:       resq 1
g_pg_hand:      resq 1                  ; the frame that goes next
g_pg_again:     resq 1                  ; chunks read a second time
g_pg_pd:        resq 1                  ; the page directories
g_pg_ext:       resq 1                  ; the file's pieces (EX_*), and how many
g_pg_next:      resq 1
g_pg_bio:       resq 1
g_fat_win:      resq 1
g_fat_dir:      resq 1
g_fat_cluster:  resq 1
g_fat_at:       resq 1
g_fat_bytes:    resq 1
g_fat_data:     resq 1
g_fat_have:     resq 1                  ; the byte of the FAT that g_fat_win starts with
g_fat_root:     resd 1
