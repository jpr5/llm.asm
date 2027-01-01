; ============================================================================
; kernels/sm86/exact_q35_args.inc - the argument writers and predicates of
; exact mode's rows for the dense Qwen3.5 files (exact_q35.inc, the rows in
; exact_q35_rows.inc) and the weight rows made at load for them
; (x35_derive, from pack_derive_alt)
; ============================================================================

%define X35_ABM         64              ; (ssm_alpha, ssm_beta: below)

; x35_derive(rbx = tensor record) -> eax layout (0: none), rdx bytes, ecx
; stride: a matrix of a file without experts. Q4_K: the dense pack's rows
; (LAY_Q4ROWS: the certified GEMMs' and GEMVs'); Q6_K and Q5_K: Q8_0 rows
; (the CPU loaders' integer and float routes), which every graph reads.
x35_derive:
    xor eax,eax
    mov ecx,[rbx+TR_NE0]
    test ecx,ecx
    jz .r
    test ecx,255
    jnz .r
    cmp qword [rbx+TR_NE1],X35_ABM      ; (ssm_alpha, ssm_beta: k_x_dot_*)
    jbe .r
    mov eax,[rbx+TR_TYPE]
    cmp eax,WT_BF16                     ; (Qwen4's: its other matrices as qwen35moe's)
    je .bf16
    cmp eax,WT_Q4_K
    je .q4
    cmp eax,WT_Q6_K
    je .q8
    cmp eax,WT_Q5_K
    je .q8
    xor eax,eax
.r: ret
.bf16:
    mov eax,ecx
    call x_q8_stride
    mov ecx,eax
    mov eax,LAY_Q8ROWS
    mov edx,ecx
    imul rdx,[rbx+TR_NE1]
    ret
.q8:
    mov eax,ecx
    shr eax,4
    add ecx,eax
    add ecx,15
    and ecx,-16
    mov eax,LAY_Q8ROWS
    jmp .n
.q4:
    shr ecx,8
    imul ecx,ecx,176
    mov eax,LAY_Q4ROWS
.n:
%ifdef SASS_SM120                       ; a Blackwell GPU has the memory for all but the experts
    mov edx,[rbx+TR_NLEN]
    add rdx,[rbx+TR_NAME]
    cmp dword [rdx-12],'_exp'           ; ("_exps.weight"; no name of the family's is shorter)
    je .no
    mov edx,ecx
    imul rdx,[rbx+TR_NE1]
    ret
%endif
    mov edx,[rbx+TR_NLEN]
    add rdx,[rbx+TR_NAME]
    cmp dword [rdx-13],'_she'           ; ("_shexp.weight": the shared expert's are small)
    je .made
    push rax
    push rcx
    lea rdi,[rel moe_name]              ; experts: the rows on the file's blocks
    mov esi,moe_name_n
    call t_find
    pop rcx
    pop rdx
    test rax,rax
    jnz .no
    mov eax,edx
.made:
    mov edx,ecx
    imul rdx,[rbx+TR_NE1]
    ret
.no:
    xor eax,eax
    ret

; x35_inplace(rdi = tensor record) -> eax layout (0: none), rdx bytes of scratch, ecx
; 1: a Q8_0 matrix of a file with experts as the exact Q8_0 rows, the same bytes,
; made where it is (k_x_ip_q80); not ssm_alpha and ssm_beta (k_x_dot_q8g)
x35_inplace:
    mov r8d,1                           ; (of a file with experts alone)
    jmp x35_rows
; the same for the layer for drafts, whatever the file
x35_block:
    xor r8d,r8d
x35_rows:
    xor eax,eax
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    jne .r
    mov rcx,[rdi+TR_NE0]
    test ecx,ecx
    jz .r
    test ecx,255
    jnz .r
    cmp rcx,8192
    ja .r
    cmp qword [rdi+TR_NE1],X35_ABM
    jbe .r
    test r8d,r8d
    jz .yes
    push rdi
    push rsi
    sub rsp,8
    lea rdi,[rel moe_name]
    mov esi,moe_name_n
    call t_find
    add rsp,8
    pop rsi
    pop rdi
    test rax,rax
    jz .r
.yes:
    mov edx,256                         ; (no scratch: shared memory)
    mov ecx,1
    mov eax,LAY_Q8ROWS
.r: ret

p_x35_ip:                               ; in place: the matrix is its own source
    xor eax,eax
    mov rcx,[rdi+OPA_W]
    cmp rcx,[rdi+OPA_W1]
    jne .r
    cmp dword [rdi+OPA_K],8192
    ja .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_x35_ip:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x168],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x16c],eax
    mov eax,[rsi+OPA_M]
    QG rcx, eax, 1, 1
    ret

; ---- the shared expert's gate over its output and the routed sum
p_x35_ga:
    xor eax,eax
    cmp dword [rdi+OPA_A3],NO_ACT
    je .r
    cmp dword [rdi+OPA_K],512           ; (its kernels load two steps of 256 before they look how many there are)
    jb .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

a_x35_ga:
    mov rax,[rsi+OPA_W]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x178],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x180],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x188],eax
    mov eax,[rsi+OPA_ROWS]
    QG rcx, eax, 1, 1
    ret

; the load-time rows: grid (rows, K / 256)
a_x35_cv:
    call a_x_cv
    mov eax,[rsi+OPA_K]
    shr eax,8
    mov r8d,[rsi+OPA_M]
    QG rcx, r8d, eax, 1
    ret

; ---- alpha and beta (a row a value head: X35_ABM rows at most) are f32 dots
; in the contract, whatever the file's type; every other matrix is an integer
; product. Q8_0, F32 and Q4_K have a row for the first (p_x35_dot), and the
; integer rows refuse a matrix that small (p_x35_mv, p_xwv): no wrong bytes
p_x35_mv:
    xor eax,eax
    cmp dword [rdi+OPA_M],X35_ABM
    ja p_x_mv
    ret

p_x35_mm:
    xor eax,eax
    cmp dword [rdi+OPA_M],X35_ABM
    ja p_x_mm
    ret

p_x35_dot:
    xor eax,eax
    cmp dword [rdi+OPA_M],X35_ABM
    ja .r
    cmp dword [rdi+OPA_M1],0
    jne .r
    cmp dword [rdi+OPA_ADD],0
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret

p_x35_dotf:                             ; and of rows of 512 k values, where x_newn says so
    call x_newn
    jz .no
    test dword [rdi+OPA_K],511
    jz p_x35_dot
.no:
    xor eax,eax
    ret

a_x35_dot:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x170],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+0x178],eax
    mov [rdi+0x180],eax
    mov eax,[rsi+OPA_WSTRIDE]
    mov [rdi+0x17c],eax
    mov eax,[rsi+OPA_LDY]
    test eax,eax
    jnz .ld
    mov eax,[rsi+OPA_M]
.ld:
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_M]
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

%ifndef SASS_SM120
p_x35_dot4:
    call x35_new
    mov eax,0
    jz .r
    cmp dword [rdi+OPA_ROWS],4
    jb .r
    test dword [rdi+OPA_M],3
    jz p_x35_dot
.r: ret

a_x35_dot4:
    call a_x35_dot
    mov eax,[rsi+OPA_M]
    mov [rdi+0x188],eax
    mov r8d,[rsi+OPA_ROWS]
    mov [rdi+0x18c],r8d
    add eax,15
    shr eax,4
    add r8d,3
    shr r8d,2
    GRID eax,r8w,1
    ret
%endif

; ---- the convolution, silu and the q / k norms; then the state after the
; chunk, from the same input rows
p_x35_conv:
    xor eax,eax
    test dword [rdi+OPA_M],127
    jnz .r
    mov ecx,[rdi+CVA_NQK]
    add ecx,ecx
    add ecx,[rdi+CVA_NV]
    shl ecx,7
    cmp ecx,[rdi+OPA_M]
    sete al
.r: ret

a_x35_conv:
    push rbx
    mov rbx,rsi
    call .bank
    mov eax,[rbx+OPA_M]
    shr eax,7
    mov r8d,[rbx+OPA_ROWS]
    GRID eax,r8w,1
    QNEW k_x_cstate35, 40, 0x400, 256, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    call .bank
    mov eax,[rbx+OPA_M]
    add eax,255
    shr eax,8
    QG rcx, eax, 1, 1
.r: pop rbx
    ret
.bank:
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rbx+CVA_STATE]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x180],rax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x188],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x190],eax
    mov eax,[rbx+CVA_NQK]
    mov [rdi+0x194],eax
    mov eax,[rbx+CVA_NV]
    shl eax,7
    mov [rdi+0x198],eax
    mov eax,[rbx+CVA_EPS]
    mov [rdi+0x19c],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x1a0],eax
    ret

%ifdef SASS_SM120
; ... four heads a CTA, for a chunk (exact_elem.inc)
p_x35_conv4:
    cmp dword [rdi+OPA_ROWS],16
    jb .no
    test dword [rdi+OPA_M],511
    jz p_x35_conv
.no:
    xor eax,eax
    ret
P_NEWB p_x35_conv4
a_x35_conv4:
    push rcx
    call a_x35_conv
    pop rcx
    shr dword [rcx+12*4],2
    ret
p_x35_gnorm4:
    cmp dword [rdi+OPA_ROWS],16
    jb .no
    test dword [rdi+OPA_M],511
    jz p_x35_gnorm
.no:
    xor eax,eax
    ret
P_NEWB p_x35_gnorm4
a_x35_gnorm4:
    push rcx
    call a_x35_gnorm
    pop rcx
    shr dword [rcx+12*4],2
    ret
%endif

; ---- the delta rule: decay and beta in place of the alpha and beta rows,
; then a CTA a value head over the chunk's tokens in order
p_x35_delta:                            ; (rows with A6 are Qwen4's, [beta | alpha]: p_x4_delta)
    xor eax,eax
    cmp dword [rdi+OPA_A3+12],NO_ACT
    jne .r
.any:
    cmp dword [rdi+DTA_NV],0
    je .r
    cmp dword [rdi+DTA_NQK],0
    setne al
.r: ret

a_x35_delta:
    push rbx
    mov rbx,rsi
    call a_x35_gate
    call x35_delta_new                  ; -> r11d CTAs a value head
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_IN2_VA]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x178],rax
    mov rax,[rbx+OPA_A3_VA+16]
    mov [rdi+0x180],rax
    mov rax,[rbx+DTA_STATE]
    mov [rdi+0x188],rax
    mov rax,[rbx+OPA_OUT_VA]
    mov [rdi+0x190],rax
    mov eax,[rbx+DTA_NQK]
    mov [rdi+0x198],eax
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x1a0],eax
    mov eax,[rbx+DTA_NV]
    mov [rdi+0x19c],eax
    imul eax,r11d
    QG rcx, eax, 1, 1
.r: pop rbx
    ret

; x35_delta_new(rbx = OPA) -> rax a launch or 0, r11d CTAs a value head: k_x_delta35, or for a prompt's chunk
; exact_delta35.inc's on the GPUs that have run it (x_new)
x35_delta_new:
%ifndef X5D_OFF                         ; (to compare them on a card)
%ifdef SASS_SM120
    call x_newb
%else
    call x_new
%endif
    jz .o
    cmp dword [rbx+OPA_ROWS],8
    jb .o
    sub rsp,8
    QNEW k_x_delta35p, 252, 0x1800, 32, 0, 0
    add rsp,8
    mov r11d,4
    ret
.o:
%endif
    sub rsp,8
    QNEW k_x_delta35, 240, 1024, 128, 0, 0
    add rsp,8
    mov r11d,1
    ret

; k_x_gate35's bank and grid (rbx = OPA, rdi = cbuf, rcx = its QMD)
a_x35_gate:
    mov rax,[rbx+OPA_A3_VA+8]
    mov [rdi+0x160],rax
    mov rax,[rbx+OPA_A3_VA+16]
    mov [rdi+0x168],rax
    mov rax,[rbx+OPA_W]
    mov [rdi+0x170],rax
    mov rax,[rbx+OPA_W2]
    mov [rdi+0x178],rax
    push rcx
    push rdx
    mov ecx,[rbx+DTA_NV]
    mov [rdi+0x184],ecx
    call x35_nth
    mov [rdi+0x188],eax
    pop rdx
    pop rcx
    mov eax,[rbx+DTA_NV]
    imul eax,[rbx+OPA_ROWS]
    mov [rdi+0x180],eax
    add eax,31
    shr eax,5
    GRID eax,1,1
    ret

; x35_nth(ecx) -> eax ceil(2^31 / ecx): n / ecx = 2 n eax >> 32, for n ecx < 2^31
x35_nth:
    push rdx
    mov eax,0x7fffffff
    xor edx,edx
    add eax,ecx
    div ecx
    pop rdx
    ret

; ---- the norm a head, times silu(z)
p_x35_gnorm:
    xor eax,eax
    cmp dword [rdi+GNA_HDIM],128
    jne .r
    test dword [rdi+OPA_M],127
    setz al
.r: ret

a_x35_gnorm:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+OPA_W]
    mov [rdi+0x168],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x170],rax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x178],rax
    mov eax,[rsi+GNA_EPS]
    mov [rdi+0x184],eax
    mov eax,[rsi+OPA_M]
    mov [rdi+0x180],eax
    shr eax,7
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    ret

; ---- gated attention: heads of 256, 64 rotary dims, q | gate a head
p_x35_rope:
    xor eax,eax
    cmp dword [rdi+ATA_ROT],64
    jne .r
    test dword [rdi+ATA_FLAGS],ATF_QGATE
    jz .r
    test dword [rdi+ATA_FLAGS],ATF_QKNORM
    jz .r
    cmp dword [rdi+ATA_KVSTRIDE],0
    je .r
    cmp dword [rdi+ATA_HDIM],256
    sete al
.r: ret

a_x35_rope:
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+0x160],rax
    mov rax,[rsi+ATA_QNORM]
    mov [rdi+0x168],rax
    mov rax,[rsi+ATA_KNORM]
    mov [rdi+0x170],rax
    mov rax,[rsi+ATA_KCACHE]
    mov [rdi+0x178],rax
    mov rax,[rsi+ATA_VCACHE]
    mov [rdi+0x180],rax
    mov rax,[rsi+ATA_COS]
    mov [rdi+0x188],rax
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x190],rax
    mov rax,[rsi+OPA_A3_VA]
    mov [rdi+0x1a0],rax
    mov eax,[rsi+ATA_KVSTRIDE]
    mov [rdi+0x1b0],eax
    mov eax,[rsi+ATA_EPS]
    mov [rdi+0x1b4],eax
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0x1b8],rax
    mov eax,[rsi+ATA_NH]
    mov [rdi+0x1a8],eax
    mov r8d,[rsi+ATA_NKV]
    mov [rdi+0x1ac],r8d
    add eax,r8d
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,r8w,1
    mov ecx,0x198                       ; the state block (exact_moe_args.inc)
    jmp q3_state

p_x35_att_t:                            ; the tile: a group of 4
    mov eax,[rdi+ATA_NKV]
    shl eax,2
    cmp eax,[rdi+ATA_NH]
    je p_x35_att
    xor eax,eax
    ret

p_x35_att_48:                           ; groups of 4, or of 6 to 8 as two of them
    call x35_ctas
    test eax,eax
    jnz p_x35_att_any
    ret

; x35_ctas(rdi = OPA) -> eax CTAs of four query heads (x_att_groups), 0: none
x35_ctas:
    push rcx
    push rdx
    xor eax,eax
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    test edx,edx
    jnz .n
    cmp eax,4
    je .r1
    sub eax,6
    cmp eax,2
    ja .n
    add ecx,ecx
.r1:
    mov eax,ecx
    jmp .r
.n: xor eax,eax
.r: pop rdx
    pop rcx
    ret

p_x35_att_b:                            ; at most 65,536 positions
    cmp dword [rdi+ATA_KVSTRIDE],65536 * 1024
    jbe p_x35_att_48
    xor eax,eax
    ret

%ifndef SASS_SM120
p_x35_att_q:                            ; groups of 2 to 8, a cache of whole groups of 4
    call x35_new                        ; positions, at most 32,768
    jz .no
    mov eax,[rdi+ATA_KVSTRIDE]
    test eax,4 * 1024 - 1
    jnz .no
    cmp eax,32768 * 1024
    ja .no
    mov ecx,[rdi+ATA_NKV]
    cmp [rdi+ATA_NH],ecx
    jne p_x35_att_any
.no:
    xor eax,eax
    ret
%endif

a_x35_attn_q:                           ; 32 queries a CTA, a warp eight
    push rcx
    push rdx
    call a_x35_attn
    pop rdx
    pop rcx
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    push rbx
    push rdx
    mov ebx,[rsi+ATA_NKV]
    mov eax,[rsi+ATA_NH]
    xor edx,edx
    div ebx
    mov r8d,eax                         ; the group
    add eax,65535
    xor edx,edx
    div r8d
    shl eax,16
    or eax,r8d
    mov [rdi+0x1b4],eax
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    imul eax,r8d
    add eax,31
    shr eax,5
    pop rdx
    GRID ebx,ax,1
    pop rbx
    ret

p_x35_att_r:                            ; groups of 1 to 8, at most 65,536 positions
    cmp dword [rdi+ATA_KVSTRIDE],65536 * 1024
    jbe p_x35_att_any
    xor eax,eax
    ret
%ifdef SASS_SM120
P_NEWB p_x35_att_r
%else
P_NEW p_x35_att_r
%endif

a_x35_attn_r:                           ; no window, no ring; the gate rows after them
    push rcx
    push rdx
    call a_x35_attn
    pop rdx
    pop rcx
    mov eax,[rdi+0x1a8]
    mov [rdi+0x1b8],eax
    mov rax,[rdi+0x1a0]
    mov [rdi+0x1c0],rax
    mov dword [rdi+0x1a4],0x7fffffff
    mov dword [rdi+0x1a8],-1
    mov r9d,128 * 256
    jmp x_attnc

p_x35_att_c:                            ; a cache of whole tiles of 32 positions, at
    mov eax,[rdi+ATA_KVSTRIDE]          ; most 128 chunks, whose outputs fit FMT_Q8E's
    test eax,32 * 1024 - 1              ; int8 rows
    jnz .no
    add eax,512 * 1024 - 1
    shr eax,19
    cmp eax,128
    ja .no
    mov ecx,eax
    call x35_ctas
    imul eax,ecx
    imul eax,eax,4096 + 32
    cmp eax,[rel x_q8e_n]
    jbe p_x35_att_48
.no:
    xor eax,eax
    ret

p_x35_att:                              ; heads of 256, a group of 4 at most
    mov r8d,4
    jmp p_x35_att_n
p_x35_att_any:                          ; (x35_ctas', and k_x_attn35 with a warp a query head)
    mov r8d,8
p_x35_att_n:
    call q4_lists                       ; (every cell: past Qwen4's dense positions p_x4_att's row alone)
    xor eax,1
    jnz p_x35_att_l
    ret
p_x35_att_l:
    xor eax,eax
    cmp dword [rdi+ATA_HDIM],256
    jne .r
    test dword [rdi+ATA_FLAGS],ATF_GATE
    jz .r
    cmp dword [rdi+ATA_KVSTRIDE],0
    je .r
    mov ecx,[rdi+ATA_NKV]
    test ecx,ecx
    jz .r
    push rdx
    mov eax,[rdi+ATA_NH]
    xor edx,edx
    div ecx
    mov ecx,edx
    pop rdx
    test ecx,ecx
    jnz .no
    dec eax
    cmp eax,r8d
    jae .no
    mov eax,1
    ret
.no:
    xor eax,eax
.r: ret

a_x35_attn:
    call a_x_attn35                     ; out, q, K, V, state, group, block, grid
    mov eax,[rsi+ATA_NH]
    shl eax,8
    mov [rdi+0x188],eax                 ; q rows: the rotated queries alone
    add eax,eax
    mov [rdi+0x1a8],eax                 ; q | gate rows
    mov rax,[rsi+OPA_IN2_VA]
    mov [rdi+0x1a0],rax
    mov dword [rdi+0x194],0x3d800000    ; 1 / sqrt(256)
    ret

a_x35_attn_b:                           ; 4 tokens a CTA, a warp a token
    push rcx
    call a_x35_attn
    pop rcx
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION   ; (a_x_attn's: 32 a group)
    mov eax,[rsi+OPA_ROWS]
    mov [rdi+0x19c],eax
    add eax,3
    shr eax,2
    mov r8d,eax
    call x_att_groups
    GRID eax,r8w,1
    ret

a_x35_attn_c:                           ; as a_x_attn_c
    push rcx
    call a_x35_attn
    pop rcx
    mov dword [rcx+18*4],(128 << 16) | X_QMD_VERSION
    push rbx
    push r12
    mov eax,[rsi+ATA_KVSTRIDE]
    add eax,512 * 1024 - 1
    shr eax,19
    mov [rdi+0x1b0],eax                 ; chunks of the cache
    mov r8d,eax
    call x_att_groups
    mov ebx,eax
    mov eax,r8d
    GRID ebx,ax,1
    imul eax,ebx
    shl rax,12
    mov r8,[rdx+OC_Q8E]
    mov [rdi+0x1b8],r8
    add r8,rax
    mov [rdi+0x1c0],r8
    mov r12,rdi
    QNEW k_x_attn35_m, 88, 0x1000, 128, 0, 0
    test rax,rax
    jz .r
    mov rcx,rax
    xor r8d,r8d
.cp:                                    ; the same bank
    mov rdx,[r12+0x160+r8]
    mov [rax+256+0x160+r8],rdx
    add r8d,8
    cmp r8d,0x68
    jb .cp
    QG rcx, ebx, 1, 1
.r: pop r12
    pop rbx
    ret

; ---- gate, up, silu(gate) up as FMT_Q8E: gate | up into the scratch A3
p_x35_glu1:
    xor eax,eax
    mov ecx,[rdi+OPA_WT]                ; (both of the row's type)
    cmp [rdi+OPA_WT1],ecx
    jne .r
    mov ecx,[rdi+OPA_M]
    cmp ecx,[rdi+OPA_M1]
    jne .r
    test ecx,31
    jnz .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
p_x35_glub:
    xor eax,eax
    test dword [rdi+OPA_M],63
    jz p_x35_glu1
    ret

; .bank(rdi = cbuf, rbx = OPA, r12 = ctx, rax = W, r8d = the output's column)
x35_glu_bank:
    mov [rdi+0x168],rax
    mov r8d,r8d
    shl r8,2
    add r8,[rbx+OPA_A3_VA]
    mov [rdi+0x160],r8
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x178],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+0x180],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x188],eax
    mov eax,[rbx+OPA_K]
    mov [rdi+0x18c],eax
    mov eax,[rbx+OPA_WSTRIDE]
    mov [rdi+0x190],eax
    mov dword [rdi+0x194],0
    ret

%macro X35_GLU 5                        ; writer, kernel, registers, 1: a chunk (2: exact_gemms.inc's, 3: exact_gemmw.inc's, 4, 5: exact_gemml.inc's Q4_K, Q8_0), log2 a CTA's rows (0: one token's)
%1:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov rax,[rbx+OPA_W]
    xor r8d,r8d
    call .one
%if %4 == 4
    QNEW %2, %3, XGL_SHM_Q4K, 256, 26, 0
%elif %4 == 5
    QNEW %2, %3, XGL_SHM_Q80, 256, 26, 0
%elif %4 == 3
    QNEW %2, %3, 0x15800, 256, 26, 0
%elif %4 == 2
    QNEW %2, %3, 0x12000, 256, 26, 0
%else
    QNEW %2, %3, 0x400, 128, 0, 0
%endif
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_W1]
    mov r8d,[rbx+OPA_M]
    call .one
    jmp x35_glu_mul
.r: pop r13
    pop r12
    pop rbx
    ret
.one:
    call x35_glu_bank
%if %4
    mov eax,[rbx+OPA_M]
    mov r8d,eax
%if %4 >= 3
    add r8d,127
    shr r8d,7
%else
    shr r8d,6
%endif
    add eax,eax
    mov [rdi+0x198],eax                 ; gate | up a row
    mov eax,[rbx+OPA_ROWS]
    mov [rdi+0x19c],eax
    XLDB
    mov [rdi+0x1a0],eax
%if %4 >= 2
    add eax,32
    shr eax,6
%else
    shr eax,5
%endif
    QG rcx, eax, r8d, 1
%else
    mov dword [rdi+0x198],32
    mov eax,[rbx+OPA_M]
    add eax,(1 << %5) - 1
    shr eax,%5
    QG rcx, eax, 1, 1
%endif
    ret
%endmacro
X35_GLU a_x35_glu1, k_x_mv_q4k, 72, 0, 4
X35_GLU a_x35_glub, k_x_mm_q4k, 216, 1, 0
X35_GLU a_x35_glu1q8, k_x_mv_q80, 48, 0, 2
X35_GLU a_x35_glu1r, k_x_gr_q4k, 96, 0, 4
X35_GLU a_x35_glu1q8r, k_x_gr_q80, 88, 0, 4
X35_GLU a_x35_glubs, k_x_gs_q4k, 240, 2, 0
X35_GLU a_x35_glubq8s, k_x_gs_q80, 240, 2, 0
X35_GLU a_x35_glubw, k_x_gw_q4k, 252, 3, 0
X35_GLU a_x35_glubq8w, k_x_gw_q80, 252, 3, 0
X35_GLU a_x35_glubl, k_x_gl_q4k, 254, 4, 0
X35_GLU a_x35_glubq8l, k_x_gl_q80, 254, 5, 0
X35_GLU a_x35_glubq8, k_x_mm_q80, 200, 1, 0

%ifdef SASS_SM120
; one token's gate and up in one launch, in even shares of the rows (k_x_ge_q80, exact_moe_args.inc x_even)
a_x35_glu1e:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rcx
    mov rax,[rbx+OPA_W]
    xor r8d,r8d
    call x35_glu_bank
    mov dword [rdi+0x198],32
    mov dword [rdi+0x1a8],1
    mov dword [rdi+0x1ac],0
    mov qword [rdi+0x1b0],0
    mov rax,[rbx+OPA_W1]                ; up: the rows from M on
    mov [rdi+0x1c0],rax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x1b8],eax
    add eax,eax
    mov [rdi+0x188],eax
    mov r8d,1
    mov r9d,[rel xev_warps88]
    call x_even
    mov rcx,r13
    QG rcx, eax, 1, 1
    jmp x35_glu_mul
%endif

; the last launch of either: k_x_swiglu (the writers' frame)
x35_glu_mul:
%ifdef SASS_SM120
    call xe_on
    jz .o
    QNEW k_x_swiglu_l, 126, 0x400, 128, 0, 0
    jmp .k
.o:
%endif
    QNEW k_x_swiglu, 56, 0x400, 256, 0, 0
.k:
    test rax,rax
    jz .r
    mov rcx,rax
    lea rdi,[rax+256]
    mov rax,[rbx+OPA_A3_VA]
    mov [rdi+0x160],rax
    mov rax,[r12+OC_Q8E]
    mov [rdi+0x168],rax
    mov rax,[r12+OC_Q8E_XS]
    mov [rdi+0x170],rax
    mov rax,[r12+OC_Q8E_XSUM]
    mov [rdi+0x178],rax
    mov qword [rdi+0x188],0
    mov eax,[rbx+OPA_ROWS]
    mov r8d,eax
    XLDB
    mov [rdi+0x194],eax
    mov eax,[rbx+OPA_M]
    mov [rdi+0x180],eax
    mov [rdi+0x190],eax
    lea edx,[rax+rax]
    mov [rdi+0x184],edx
    shr eax,5
%ifdef SASS_SM120
    call xe_on
    jz .g
    push rcx
    mov ecx,eax
    mov eax,[rbx+OPA_ROWS]
    call xe_grid
    pop rcx
    QG rcx, eax, 1, 1
    jmp .r
.g:
%endif
    add eax,7
    shr eax,3
    QG rcx, eax, r8d, 1
.r: pop r13
    pop r12
    pop rbx
    ret
