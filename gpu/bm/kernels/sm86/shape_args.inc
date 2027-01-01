; shape_args.inc -- conditions of the packs' tables that ask for a call's sizes alone: what a kernel's threads and tiles cut a
; row into. A grid is a quotient: a row of another size would lose its rest, or its threads would read the next one's.
; (sm86 and sm70; tests/exact/gpu/test_rows.py runs each row at the least and at the next sizes that its condition takes)

p_k256d:                                ; K % 256 == 0
    xor eax,eax
    test dword [rdi+OPA_K],255
    setz al
    ret

p_w256:                                 ; K % 32 == 0, and 256 or more: 256 threads a row, each with one value at least
    mov eax,[rdi+OPA_K]
shape_w256:
    cmp eax,256
    jb .no
    test eax,31
    jnz .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

p_short:                                ; one matrix, K % 32 == 0, and less than 256 (p_w256)
    xor eax,eax
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_K],256
    jae .r
    test dword [rdi+OPA_K],31
    setz al
.r: ret

p_every_row:                            ; a norm of all rows, or the only one, not of a chunk's last alone
    mov eax,1
    cmp dword [rdi+OPA_ROWS],1
    jbe .r
    test dword [rdi+NRA_FLAGS],NRF_LAST
    setz al
.r: ret

p_k256_m64:                             ; ... and M % 64 == 0: the tiles of the FP16 GEMMs
    xor eax,eax
    test dword [rdi+OPA_M],63
    jz p_k256d
    ret

p_gn128:                                ; heads of 128 values, a group of threads a head
    xor eax,eax
    cmp dword [rdi+GNA_HDIM],128
    sete al
    ret

p_head_128:                             ; ... the attention's, turned as a whole
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],128
    jne .r
    cmp dword [rdi+ATA_ROT],0
    je .y
    cmp dword [rdi+ATA_ROT],128
    jne .r
.y: mov eax,1
.r: ret
