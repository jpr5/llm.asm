; ============================================================================
; gpu/vfio/amd/load.inc -- a model file into the VF's VRAM from the CPU,
; through BAR0, and TIE's model check on what landed there. The GPU is given
; no host memory (bus mastering stays off), so it cannot fetch weights itself:
; the CPU writes them, as it writes everything else the GPU reads. BAR0 shows
; the VF's whole framebuffer (32 GB on NV24), write-combined when the kernel
; lets us map it so (vfio.inc, map_bar0_wc).
;
; The check is the one TIE's server and bare-metal images make before the
; engine starts (docs/VERIFICATION.md, "The model check"): one CRC32C per
; block of the file (64 KiB by default) in MODEL.crc, written by tie-crc or
; scripts/tiecrc.py. Here it runs on the bytes read back from VRAM through
; BAR0 after the copy, so it covers the file, the copy and the BAR path. With
; no check file the CRCs of the bytes read from disk stand in for it.
;
;   tie-amdvf load GROUP BDF MODEL [reset]
; ============================================================================
%define LD_CHUNK        (8 << 20)               ; file bytes per read
%define LD_MINBLK       (4 << 10)               ; smallest and largest check block (tiecrc.py)
%define LD_MAXBLK       (8 << 20)
%define CRC_MAGIC       0x43524354              ; "TCRC"
%define LD_CRC_MAX      (32 + 4 * 524288)       ; up to 32 GB at 64 KiB blocks
%define LD_PATH_BYTES   512
%define SYS_LSEEK       8

section .text

; crc32c_buf(edi = crc, rsi = bytes, rdx = length) -> eax: CRC32C (Castagnoli) continued over
; the bytes, as tiecrc.py's crc32c(data, crc). SSE4.2 crc32, 8 bytes at a time.
crc32c_buf:
    mov eax,edi
    not eax
    mov ecx,eax
.q:
    cmp rdx,8
    jb .b
    crc32 rcx,qword [rsi]
    add rsi,8
    sub rdx,8
    jmp .q
.b:
    test rdx,rdx
    jz .e
    crc32 ecx,byte [rsi]
    inc rsi
    dec rdx
    jmp .b
.e:
    mov eax,ecx
    not eax
    ret

; bar_write(rdi = BAR0 destination, rsi = source, rdx = bytes; all multiples of 32 bytes,
; destination 32-byte aligned): non-temporal 32-byte stores, so a write-combined BAR gets
; whole lines.
bar_write:
    mov rcx,rdx
    shr rcx,7
    jz .t
.l:
    vmovdqu ymm0,[rsi]
    vmovdqu ymm1,[rsi+32]
    vmovdqu ymm2,[rsi+64]
    vmovdqu ymm3,[rsi+96]
    vmovntdq [rdi],ymm0
    vmovntdq [rdi+32],ymm1
    vmovntdq [rdi+64],ymm2
    vmovntdq [rdi+96],ymm3
    add rsi,128
    add rdi,128
    dec rcx
    jnz .l
.t:
    and edx,127
    shr edx,5
    jz .d
.s:
    vmovdqu ymm0,[rsi]
    vmovntdq [rdi],ymm0
    add rsi,32
    add rdi,32
    dec edx
    jnz .s
.d:
    sfence
    vzeroupper
    ret

; bar_read(rdi = destination (RAM, 32-byte aligned), rsi = BAR0 source (32-byte aligned),
; rdx = bytes, a multiple of 32): streaming loads (VMOVNTDQA), whole lines from a
; write-combined BAR instead of one round trip per load.
bar_read:
    mov rcx,rdx
    shr rcx,7
    jz .t
.l:
    vmovntdqa ymm0,[rsi]
    vmovntdqa ymm1,[rsi+32]
    vmovntdqa ymm2,[rsi+64]
    vmovntdqa ymm3,[rsi+96]
    vmovdqa [rdi],ymm0
    vmovdqa [rdi+32],ymm1
    vmovdqa [rdi+64],ymm2
    vmovdqa [rdi+96],ymm3
    add rsi,128
    add rdi,128
    dec rcx
    jnz .l
.t:
    and edx,127
    shr edx,5
    jz .d
.s:
    vmovntdqa ymm0,[rsi]
    vmovdqa [rdi],ymm0
    add rsi,32
    add rdi,32
    dec edx
    jnz .s
.d:
    vzeroupper
    ret

; model_load(rdi = path, rsi = VRAM offset (32-byte aligned)) -> eax 0 (copied and checked),
; 1 (a block differs), -1 (cannot run). Prints the write and read-back rates.
model_load:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp,8
    mov r12,rdi
    mov [ld_off],rsi
    mov byte [ld_have_crc],0
    ; the check file, MODEL.crc (header 32 bytes, then one CRC32C per block)
    lea rdi,[ld_crcpath]
    mov rsi,r12
    lea rdx,[s_dotcrc]
    mov ecx,LD_PATH_BYTES
    call strcpy2
    lea rdi,[ld_crcpath]
    lea rsi,[ld_crc]
    mov edx,LD_CRC_MAX
    call file_read
    cmp rax,-2                              ; ENOENT: there is none. Anything else is one that can't be used
    je .nocrc
    cmp rax,32
    jl .badcrc
    cmp dword [ld_crc],CRC_MAGIC
    jne .badcrc
    cmp dword [ld_crc+4],1
    jne .badcrc
    mov ecx,[ld_crc+16]                     ; block
    cmp ecx,LD_MINBLK
    jb .badcrc
    cmp ecx,LD_MAXBLK
    ja .badcrc
    lea edx,[ecx-1]
    test ecx,edx
    jnz .badcrc
    ; the header's own CRC: crc32c(table, crc32c(header 28 bytes))
    mov [ld_crclen],rax
    xor edi,edi
    lea rsi,[ld_crc]
    mov edx,28
    call crc32c_buf
    mov edi,eax
    lea rsi,[ld_crc+32]
    mov rdx,[ld_crclen]
    sub rdx,32
    call crc32c_buf
    cmp eax,[ld_crc+28]
    jne .badcrc
    mov byte [ld_have_crc],1
    LOG "load: check file "
    lea rdi,[ld_crcpath]
    call puts
    LOG ": "
    mov eax,[ld_crc+20]
    LOGD rax
    LOG " blocks of "
    mov eax,[ld_crc+16]
    LOGD rax
    LOG " bytes"
    LOGNL
    jmp .open
.badcrc:
    LOG "load: the check file is not a TIE check file (or damaged)"
    LOGNL
    jmp .fail
.nocrc:
    LOG "load: no check file (MODEL.crc): checking against the bytes read from disk"
    LOGNL
    mov dword [ld_crc+16],65536
.open:
    mov rdi,r12
    xor esi,esi
    xor edx,edx
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .nofile
    mov [ld_fd],rax
    mov rdi,rax
    xor esi,esi
    mov edx,2                               ; SEEK_END
    mov eax,SYS_LSEEK
    syscall
    mov [ld_size],rax
    test rax,rax
    jle .nosize                             ; a pipe has none
    mov rdi,[ld_fd]
    xor esi,esi
    xor edx,edx
    mov eax,SYS_LSEEK
    syscall
    test rax,rax
    jnz .nosize
    cmp byte [ld_have_crc],0
    je .sz
    mov rax,[ld_size]
    cmp rax,[ld_crc+8]
    jne .wrongsize
    ; the table has a CRC for every block, and no other
    mov ecx,[ld_crc+16]
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
    mov ecx,[ld_crc+20]
    cmp rax,rcx
    jne .badcrc
    lea rax,[rcx*4+32]
    cmp rax,[ld_crclen]
    jne .badcrc
.sz:
    mov rax,[ld_size]
    add rax,[ld_off]
    add rax,DISC_TMR_BYTES
    cmp rax,[av_vram_bytes]
    ja .toobig
    LOG "load: "
    mov rdi,r12
    call puts
    LOG ", "
    LOGD qword [ld_size]
    LOG " bytes, to VRAM offset "
    LOGX qword [ld_off]
    LOGNL
    ; buffers: a chunk for the file, one block for the read-back
    xor edi,edi
    mov esi,LD_CHUNK + LD_MAXBLK
    mov edx,PROT_RW
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jae .fail
    mov [ld_buf],rax
    ; ---- pass 1: file -> BAR0, CRC per block of what was read from disk (no check file)
    xor r13d,r13d                           ; file offset
    xor r14d,r14d                           ; us in BAR writes
    xor r15d,r15d                           ; us in file reads
.w:
    mov rdx,[ld_size]
    sub rdx,r13
    jz .wdone
    cmp rdx,LD_CHUNK
    jbe .wn
    mov edx,LD_CHUNK
.wn:
    mov rbx,rdx                             ; this chunk
    call now_us
    mov rbp,rax
    xor ecx,ecx                             ; read it all
.rd:
    mov rdi,[ld_fd]
    mov rsi,[ld_buf]
    add rsi,rcx
    mov rdx,rbx
    sub rdx,rcx
    push rcx
    mov eax,SYS_READ
    syscall
    pop rcx
    test rax,rax
    jle .ioerr
    add rcx,rax
    cmp rcx,rbx
    jb .rd
    call now_us
    sub rax,rbp
    add r15,rax
    ; zero-pad to 32 bytes (the last chunk)
    mov rdi,[ld_buf]
    lea rcx,[rbx+31]
    and rcx,-32
.pad:
    cmp rbx,rcx
    jae .padded
    mov byte [rdi+rbx],0
    inc rbx
    jmp .pad
.padded:
    cmp byte [ld_have_crc],0
    jne .nosrc
    ; CRCs of the source blocks (64 KiB) into ld_crc's table
    xor ecx,ecx
.sb:
    mov rax,[ld_size]
    sub rax,r13
    sub rax,rcx
    jbe .nosrc
    cmp rcx,rbx
    jae .nosrc
    cmp rax,65536
    jbe .sl
    mov eax,65536
.sl:
    push rcx
    mov rsi,[ld_buf]
    add rsi,rcx
    mov rdx,rax
    xor edi,edi
    call crc32c_buf
    pop rcx
    lea rdx,[r13+rcx]
    shr rdx,16
    cmp rdx,(LD_CRC_MAX - 32) / 4
    jae .toobig
    mov [ld_crc+32+rdx*4],eax
    add rcx,65536
    jmp .sb
.nosrc:
    call now_us
    mov rbp,rax
    mov rdi,[av_vram]
    add rdi,[ld_off]
    add rdi,r13
    mov rsi,[ld_buf]
    mov rdx,rbx
    call bar_write
    call now_us
    sub rax,rbp
    add r14,rax
    mov rax,[ld_size]
    sub rax,r13
    cmp rax,LD_CHUNK
    jbe .wdone
    add r13,LD_CHUNK
    jmp .w
.wdone:
    call hdp_flush
    LOG "load: written through BAR0 in "
    mov rax,r14
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG " ms ("
    mov rdi,[ld_size]
    call rate
    LOG " MB/s); file read in "
    mov rax,r15
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG " ms"
    LOGNL
    ; ---- pass 2: VRAM -> CPU through BAR0, the model check block by block
    mov rdi,[ld_fd]
    mov eax,SYS_CLOSE
    syscall
    xor r13d,r13d                           ; offset
    xor r15d,r15d                           ; blocks that differ
    xor ebx,ebx                             ; block index
    call now_us
    mov rbp,rax
.c:
    mov rdx,[ld_size]
    sub rdx,r13
    jbe .cdone
    mov eax,[ld_crc+16]
    cmp rdx,rax
    jbe .cn
    mov rdx,rax
.cn:
    mov r14,rdx                             ; bytes in this block
    mov rdi,[ld_buf]
    add rdi,LD_CHUNK
    mov rsi,[av_vram]
    add rsi,[ld_off]
    add rsi,r13
    lea rdx,[r14+31]
    and rdx,-32
    call bar_read
    xor edi,edi
    mov rsi,[ld_buf]
    add rsi,LD_CHUNK
    mov rdx,r14
    call crc32c_buf
    cmp eax,[ld_crc+32+rbx*4]
    je .same
    inc r15
    cmp r15,4
    ja .same
    LOG "load: block "
    LOGD rbx
    LOG " differs in VRAM (CRC32C "
    LOGX rax
    LOG ", want "
    mov eax,[ld_crc+32+rbx*4]
    LOGX rax
    LOG ")"
    LOGNL
.same:
    add r13,r14
    inc rbx
    jmp .c
.cdone:
    call now_us
    sub rax,rbp
    mov r14,rax
    LOG "load: read back through BAR0 and checked in "
    mov rax,r14
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG " ms ("
    mov rdi,[ld_size]
    call rate
    LOG " MB/s): "
    LOGD rbx
    LOG " blocks, "
    LOGD r15
    LOG " differ"
    cmp byte [ld_have_crc],0
    je .src
    LOG " from the check file"
    jmp .ln
.src:
    LOG " from the file's own bytes"
.ln:
    LOGNL
    mov eax,1
    test r15,r15
    jnz .out
    LOG "load: model check passed on VRAM"
    LOGNL
    xor eax,eax
    jmp .out
.wrongsize:
    LOG "load: the check file is for a file of another size"
    LOGNL
    jmp .fail
.nosize:
    LOG "load: the model has no size: a file is needed, not a pipe"
    LOGNL
    jmp .fail
.toobig:
    LOG "load: the file does not fit in VRAM here"
    LOGNL
    jmp .fail
.ioerr:
    LOG "load: read error"
    LOGNL
    jmp .fail
.nofile:
    LOG "load: cannot open the model"
    LOGNL
.fail:
    mov eax,-1
.out:
    add rsp,8
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rate(rdi = bytes; r14 = us) -> prints MB/s. Keeps all registers.
rate:
    push rax
    push rdx
    push rcx
    mov rax,rdi
    mov rcx,r14
    test rcx,rcx
    jnz .d
    inc rcx
.d:
    xor edx,edx
    div rcx                                 ; bytes per us = MB/s
    LOGD rax
    pop rcx
    pop rdx
    pop rax
    ret

section .rodata
s_dotcrc:       db ".crc", 0
section .bss
alignb 8
ld_off:         resq 1
ld_fd:          resq 1
ld_size:        resq 1
ld_buf:         resq 1
ld_crclen:      resq 1
ld_have_crc:    resb 1
ld_crcpath:     resb LD_PATH_BYTES
alignb 64
ld_crc:         resb LD_CRC_MAX
section .text
