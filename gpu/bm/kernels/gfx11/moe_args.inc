; ============================================================================
; kernels/gfx11/moe_args.inc - predicates and argument writers of moe_rows.inc
; (ops_pack.asm has the registers' meanings).  The router's logits and the
; experts' h, quantized, lie in the attention's scratch (OC_KQ_FX, KQ_FX_ROOM
; bytes): every launch has a barrier before it, and no launch of an attention
; reads what an earlier one left there.
; ============================================================================
%define MOE_USED        16              ; routes a token at most (k_moe_sum, k_moe_route)
%define MOE_NEXP        512             ; experts at most (k_moe_route)

%macro MVA 2                            ; kernarg offset, the OPA's field (rbx)
    mov rax,[rbx+%2]
    mov [rdi+%1],rax
%endmacro
%macro MU 2
    mov eax,[rbx+%2]
    mov [rdi+%1],eax
%endmacro

%define MOE_ROUTES      8192            ; by lists: routes of a chunk at most (k_moe_lists' MOE_TILES has room for them)
%define MOE_TILES       768
%define MOE_FAST        0x100           ; moe_kernels: | a type, for fast mode
%define MOE_LISTS       (KQ_FX_ROOM - 65536)    ; the tiles, then the list, behind h

%macro MOE_ENTER 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov rbp,[r12+OC_KQ_FX]
    mov r14d,[rbx+OPA_ROWS]
    imul r14d,[rbx+MOA_USED]
    lea r15d,[r14+31]
    and r15d,-32
%endmacro

; moe_stride(eax = values, r8d = weight type) -> eax: bytes of an expert's row
; (moe_layouts.inc); 0: no such type
moe_stride:
    push rdx
    xor edx,edx
    cmp r8d,WT_Q8_0
    jne .q4
    mov edx,272
.q4:
    cmp r8d,WT_Q4_K
    jne .q5
    mov edx,144
.q5:
    cmp r8d,WT_Q5_K
    jne .q6
    mov edx,176
.q6:
    cmp r8d,WT_Q6_K
    jne .m
    mov edx,210
.m: shr eax,8
    imul eax,edx
    add eax,15
    and eax,-16
    pop rdx
    ret

; ---- the router
p_moe_route:
    xor eax,eax
    mov ecx,[rdi+OPA_M]
    cmp ecx,MOE_NEXP
    ja .r
    cmp dword [rdi+MOA_USED],MOE_USED
    ja .r
    cmp dword [rdi+MOA_USED],0
    je .r
    cmp [rdi+MOA_USED],ecx
    ja .r
    test dword [rdi+MOA_FLAGS],1        ; weights over their sum
    jz .r
    test dword [rdi+OPA_K],31
    jnz .r
    mov ecx,[rdi+OPA_ROWS]
    mov edx,[rdi+OPA_M]
    imul rcx,rdx
    cmp rcx,KQ_FX_ROOM / 4
    setbe al
.r: ret

; the logits (k_dot35), then the choice (k_moe_route)
a_moe_route:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov rax,[r12+OC_KQ_FX]
    mov [rdi+0],rax
    MVA 8, OPA_W
    MVA 16, OPA_IN_VA
    MU 24, OPA_K
    MU 28, OPA_WSTRIDE
    MU 32, OPA_K
    MU 36, OPA_M
    mov dword [rdi+40],0
    mov eax,[rbx+OPA_M]
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8d,1
    lea rdi,[r13+1024]
    lea rsi,[rel k_moe_route_kd]
    xor edx,edx
    xor ecx,ecx
    mov r8d,32
    call ops_qmd
    lea rcx,[r13+1024]
    lea rdi,[rcx+256]
    MVA 0, OPA_OUT_VA
    mov rax,[r12+OC_KQ_FX]
    mov [rdi+8],rax
    MU 16, OPA_M
    MU 20, MOA_USED
    MU 24, OPA_M
    mov eax,[rbx+OPA_ROWS]
    GRID eax,1,1
    pop r13
    pop r12
    pop rbx
    ret

; ---- the experts: gate and up of a token's routes into A4 [routes][2 M]; h = silu(gate) up, quantized, into
; the scratch; down into A4 [routes][K]; the sum
p_moe_glu:
    push rbx
    mov rbx,rdi
    mov eax,[rbx+OPA_WT]
    cmp eax,[rbx+OPA_WT1]
    jne .no
    mov eax,[rbx+OPA_M]
    mov r8d,[rbx+OPA_WT2]
    call moe_stride
    test eax,eax
    jz .no
    mov ecx,[rbx+OPA_K]
    mov edx,[rbx+OPA_M]
    test edx,edx
    jz .no
    mov eax,ecx
    or eax,edx
    test eax,255
    jnz .no
    add edx,edx
    cmp edx,ecx                         ; gate | up fit in a route's K floats of A4
    ja .no
    cmp dword [rbx+OPA_A3+4],NO_ACT
    je .no
    mov eax,[rbx+MOA_USED]
    test eax,eax
    jz .no
    cmp eax,MOE_USED
    ja .no
    imul eax,[rbx+OPA_ROWS]
    add eax,31
    and eax,-32
    mov ecx,[rbx+OPA_M]
    imul rax,rcx                        ; codes; xs and xsum are a quarter of them
    mov rcx,rax
    shr rcx,2
    add rax,rcx
    cmp rax,KQ_FX_ROOM
    ja .no
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; a prompt's chunk whose experts have two routes each or more, if all are taken alike: by lists (a tile of 32
; routes takes about what two routes take by themselves, and a matrix's rows are read once)
p_moe_lists:
    push rbx
    mov rbx,rdi
    call p_moe_glu
    test eax,eax
    jz .r
    mov eax,[rbx+OPA_ROWS]
    imul eax,[rbx+MOA_USED]
    mov ecx,[rbx+MOA_NEXP]
    test ecx,ecx
    jz .no
    cmp ecx,MOE_NEXP
    ja .no
    cmp eax,MOE_ROUTES
    ja .no
    add ecx,ecx
    cmp eax,ecx
    jb .no
    add eax,31
    and eax,-32
    mov ecx,[rbx+OPA_M]
    imul rax,rcx
    mov rcx,rax
    shr rcx,2
    add rax,rcx
    cmp rax,MOE_LISTS
    setbe al
    movzx eax,al
    jmp .r
.no:
    xor eax,eax
.r: pop rbx
    ret

align 4
moe_kernels:                            ; a type's: the products a route at a time, by lists; log2 of the first one's rows a
                                        ; workgroup (in the code: .data goes on with the pack's table, moe_rows.inc)
%macro MOE_KERNEL 4
    dd %1, %2 - moe_kernels, %3 - moe_kernels, %4
%endmacro
    MOE_KERNEL WT_Q4_K, k_moe_gv_q4k_kd, k_moe_mm_q4k_kd, 5
    MOE_KERNEL WT_Q8_0, k_moe_gv_q80_kd, k_moe_mm_q80_kd, 5
    MOE_KERNEL WT_Q5_K, k_moe_gv_q5w_kd, k_moe_mm_q5w_kd, 8
    MOE_KERNEL WT_Q6_K, k_moe_gv_q6w_kd, k_moe_mm_q6w_kd, 8
    ; fast mode: the rows as the file has them
    MOE_KERNEL MOE_FAST | WT_Q5_K, k_moe_gv_q5k_kd, k_moe_mm_q5k_kd, 5
    MOE_KERNEL MOE_FAST | WT_Q6_K, k_moe_gv_q6k_kd, k_moe_mm_q6k_kd, 5

; The launches of both: rbx the OPA, r12 the context, r13 the record being written, rbp h's codes, r14d the routes,
; r15d h's ldb, [rsp] the tiles (0: a route at a time). A row's first launch has its record already
a_moe_glu:
    MOE_ENTER
    mov dword [rsp],0
    mov r8d,[rbx+OPA_WT]
    call moe_kernel
    call moe_this                       ; (the row's own kernel is exact mode's)
    jmp moe_gu
a_moe_lists:
    MOE_ENTER
    mov eax,r14d
    shr eax,5
    mov ecx,[rbx+MOA_NEXP]
    cmp ecx,r14d
    cmova ecx,r14d
    add eax,ecx
    mov [rsp],eax                       ; whole tiles, and one that isn't for each expert
    lea rcx,[rbp+MOE_LISTS]
    mov [rdi+0],rcx
    add rcx,8 * MOE_TILES
    mov [rdi+8],rcx
    mov [rdi+36],eax
    MVA 16, OPA_IN2_VA
    MU 24, OPA_ROWS
    MU 28, MOA_USED
    MU 32, MOA_NEXP
    mov rcx,r13
    GRID 1,1,1
    mov r8d,[rbx+OPA_WT]
    call moe_kernel
    call moe_next
moe_gu:                                 ; gate | up
    mov rax,[r12+OC_Q8E]
    mov [rdi+16],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+24],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+32],rax
    MVA 8, OPA_W
    MVA 72, OPA_W1
    MU 44, OPA_K
    mov r8d,[rbx+OPA_WT]
    call moe_stride
    mov [rdi+48],eax
    mov r10d,[rbx+OPA_M]                ; W's rows
    mov ecx,[rbx+OPA_ROWS]
    add ecx,31
    and ecx,-32
    mov [rdi+56],ecx
    lea ecx,[r10+r10]                   ; all rows: a route's floats
    mov r11d,0                          ; x is the token's
    call moe_rows
    ; h
    call moe_exact
    lea rsi,[rel k_swiglu_kd]
    lea rax,[rel k_swigluf_kd]
    cmovz rsi,rax
    xor ecx,ecx
    mov r8d,256
    call moe_next
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0],rax
    mov [rdi+16],rax
    mov ecx,[rbx+OPA_M]
    lea rax,[rax+rcx*4]
    mov [rdi+8],rax
    call moe_h
    mov [rdi+48],ecx                    ; M
    mov [rdi+72],ecx
    lea eax,[rcx+rcx]
    mov [rdi+52],eax
    mov [rdi+56],eax
    mov [rdi+60],r15d
    mov dword [rdi+64],2                ; FMT_Q8E (k_swigluf: and the floats, over gate's)
    mov dword [rdi+68],0
    lea eax,[rcx+1023]
    shr eax,10                          ; 1,024 values a workgroup
    shr ecx,8                           ; ... 256
    call moe_exact
    cmovnz eax,ecx
    mov rcx,r13
    GRID eax,r14d,1
    ; down
    mov r8d,[rbx+OPA_WT2]
    call moe_kernel
    call moe_next
    call moe_h
    mov rax,[rdi+24]                    ; (k_swiglu has them 8 further on)
    mov [rdi+16],rax
    mov rax,[rdi+32]
    mov [rdi+24],rax
    mov rax,[rdi+40]
    mov [rdi+32],rax
    MVA 8, OPA_W2
    mov qword [rdi+72],0
    MU 44, OPA_M
    mov r8d,[rbx+OPA_WT2]
    call moe_stride
    mov [rdi+48],eax
    mov [rdi+56],r15d
    mov r10d,[rbx+OPA_K]
    mov ecx,r10d
    mov r11d,1                          ; x is the route's
    call moe_rows
    ; the sum
    lea rsi,[rel k_moe_sum_kd]
    xor ecx,ecx
    mov r8d,256
    call moe_next
    MVA 0, OPA_OUT_VA
    MVA 8, (OPA_A3_VA+8)
    MVA 16, OPA_IN2_VA
    MU 24, OPA_K
    MU 28, MOA_USED
    mov eax,[rbx+OPA_ADD]
    and eax,1
    mov [rdi+32],eax
    mov eax,[rbx+OPA_K]
    shr eax,8
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8d,1
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; moe_exact() -> ZF clear: the run is in exact mode
moe_exact:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    ret
; moe_kernel(r8d = a type) -> rsi its products' kernel, ecx its LDS, r8d its block, r9d log2 of a workgroup's rows
moe_kernel:
    lea rax,[rel moe_kernels]
    cmp r8d,WT_Q5_K
    je .w
    cmp r8d,WT_Q6_K
    jne .l
.w: call moe_exact
    jnz .l
    or r8d,MOE_FAST
.l: cmp [rax],r8d
    je .t
    add rax,16
    jmp .l                              ; (p_moe_glu knows the type)
.t: movsxd rsi,dword [rax+4]
    mov r9d,[rax+12]
    xor ecx,ecx
    mov r8d,256
    cmp dword [rsp+8],0
    je .r
    movsxd rsi,dword [rax+8]
    mov r9d,5
    mov ecx,16384
    mov r8d,128
.r: mov [rel moe_sh],r9d
    lea rax,[rel moe_kernels]
    add rsi,rax
    ret
; the next launch (rsi its kernel, ecx LDS, r8d block) -> rcx, r13 its record, rdi its arguments
moe_next:
    add r13,1024
moe_this:
    mov rdi,r13
    xor edx,edx
    sub rsp,8
    call ops_qmd
    add rsp,8
    mov rcx,r13
    lea rdi,[r13+256]
    ret
; h's codes, xs and xsum where k_swiglu has them; ecx = M
moe_h:
    mov [rdi+24],rbp
    mov ecx,[rbx+OPA_M]
    mov eax,r15d
    imul rax,rcx
    add rax,rbp
    mov [rdi+32],rax
    mov edx,ecx
    shr edx,3                           ; M / 32 floats a route
    imul edx,r15d
    add rax,rdx
    mov [rdi+40],rax
    ret
; the products' other arguments and their grid: eax a row's bytes, r10d W's rows, ecx those and W1's, r11d 1: x by route
moe_rows:
    imul eax,r10d                       ; an expert's bytes
    mov [rdi+40],ecx
    mov [rdi+60],ecx
    mov dword [rdi+52],0
    mov edx,eax
    MVA 0, (OPA_A3_VA+8)
    mov eax,[rsp+8]
    test eax,eax
    jnz .lists
    mov [rdi+80],edx
    mov [rdi+88],r10d
    mov [rdi+92],r11d
    MVA 64, OPA_IN2_VA
    MU 84, MOA_USED
    mov eax,[rdi+40]
    mov ecx,[rel moe_sh]
    shr eax,cl
    mov rcx,r13
    mov r8d,[rbx+MOA_USED]
    mov r9d,[rbx+OPA_ROWS]
    GRID eax,r8d,r9d
    ret
.lists:
    mov dword [rdi+64],0
    mov [rdi+68],r10d
    lea r8,[rbp+MOE_LISTS]
    mov [rdi+80],r8
    add r8,8 * MOE_TILES
    mov [rdi+88],r8
    mov [rdi+96],edx
    xor r11d,1
    shl r11d,4
    mov [rdi+100],r11d
    shr ecx,5
    mov r8d,ecx
    mov rcx,r13
    GRID eax,r8d,1
    ret
section .bss
alignb 4
moe_sh:         resd 1
section .text

; ---- the shared expert behind its gate
p_gate_add:
    xor eax,eax
    test dword [rdi+OPA_K],31
    setz al
    ret
a_gate_add:
    push rbx
    mov rbx,rsi
    MVA 0, OPA_W
    MVA 8, OPA_IN2_VA
    MVA 16, OPA_IN_VA
    mov qword [rdi+24],0
    cmp dword [rbx+OPA_A3],NO_ACT
    je .o
    MVA 24, OPA_A3_VA
.o: MVA 32, OPA_OUT_VA
    MU 40, OPA_K
    mov eax,[rbx+OPA_ROWS]
    GRID eax,1,1
    pop rbx
    ret
