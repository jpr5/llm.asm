; gguf_ds.inc -- gguf.asm: a deepseek41 file (DeepSeek V4.1). It is read as a gpt-oss file (gg_arch
; GA_GPTOSS, gg_ds 1) with the keys of ds_rules.inc and tensors of its own; what the two share is in
; gguf.asm. The ARM64 loader's gguf_ds.inc does the same checks in the same order. Two parts:
; DS_PART 1 the keys and the shape, DS_PART 2 the tensors.
%if DS_PART == 1

; ----------------------------------------------------------------------------
; gg_ds_key(ebp = key - KEY_DS_QLORA): its value, by its MR_OWN row, into g_dsk
; ----------------------------------------------------------------------------
gg_ds_key:
    push    rbx
    push    r12
    push    r13
    push    r15
    sub     rsp, 8
    mov     ebx, ebp
    imul    ebx, ebx, DSO_SIZE
    lea     rax, [rel gg_ds_own]
    add     rbx, rax
    bts     qword [rel gg_dshave], rbp
    mov     r13d, [rbx + DSO_SLOT]
    lea     rax, [rel g_dsk]
    lea     r13, [rax + r13*8]          ; where it goes
    call    gg_u32                      ; value type
    mov     r15d, eax
    mov     r12d, 1                     ; numbers to read
    cmp     dword [rbx + DSO_N], 0
    je      .next
    cmp     r15d, 9
    jne     .type
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    mov     ecx, [rbx + DSO_N]
    cmp     rax, rcx
    ja      .type
    mov     r12, rax
    mov     [r13], rax
    add     r13, 8
    cmp     dword [rbx + DSO_KIND], DST_MAP
    jne     .next
    mov     eax, r15d                   ; its place: gg_ds_shape checks the values
    and     eax, ~1
    cmp     eax, 4
    jne     .type
    mov     rax, [rel gg_pos]
    mov     [r13], rax
    lea     rdi, [r12*4]
    call    gg_adv
    jmp     .ret
.next:
    test    r12, r12
    jz      .ret
    dec     r12
    mov     ecx, [rbx + DSO_KIND]
    cmp     ecx, DST_REAL
    je      .real
    cmp     ecx, DST_LONG
    je      .long
    cmp     ecx, DST_FLAG
    je      .flag
    cmp     r15d, 4                     ; UINT32
    je      .u32
    cmp     r15d, 5                     ; INT32
    jne     .type
    call    gg_u32
    movsxd  rax, eax
    jmp     .value
.real:
    cmp     r15d, 6                     ; FLOAT32
    jne     .type
.u32:
    call    gg_u32
    jmp     .value
.long:
    mov     eax, r15d                   ; UINT64, INT64
    and     eax, ~1
    cmp     eax, 10
    jne     .type
    call    gg_u64
    jmp     .value
.flag:
    cmp     r15d, 7                     ; BOOL
    jne     .type
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
.value:
    cmp     rax, [rbx + DSO_LOW]
    jl      .bad
    cmp     rax, [rbx + DSO_HIGH]
    jg      .bad
    test    eax, [rbx + DSO_MASK]
    jnz     .bad
    mov     [r13], rax
    add     r13, 8
    jmp     .next
.ret:
    add     rsp, 8
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    mov     dword [rel gg_badval], 1
.type:
    mov     rax, [rel gg_kidx]
    jmp     gg_fail_key

; ----------------------------------------------------------------------------
; gg_ds_shape: the numbers against each other: what deepseek.inc runs, and what keeps every
; index it makes inside its table. The widths that are made of others (MR_WIDTH). Then the RoPE
; scaling as gpt-oss's. rbx = gg_hdr (gg_header).
; ----------------------------------------------------------------------------
%define DSK(x) (r9 + 8*DSK_%+x)
gg_ds_shape:
    lea     r9, [rel g_dsk]
    lea     r10, [rel gg_val]
    mov     r11, [r10 + 1*8]            ; layers
    lea     rax, [r11 - 1]
    cmp     rax, DS_MAX_L
    jae     .shape
    mov     rax, [r10 + 3*8]            ; dim
    test    rax, rax
    jz      .shape
    test    eax, 31
    jnz     .shape
    cmp     rax, DS_MAX_DIM
    ja      .shape
    cmp     qword [r10 + 6*8], 1        ; one KV head
    jne     .shape
    mov     rcx, [r10 + 7*8]            ; key_length = value_length
    test    rcx, rcx
    jz      .shape
    test    ecx, 31
    jnz     .shape
    cmp     rcx, DS_MAX_HD
    ja      .shape
    bt      qword [rel gg_gohave], 9
    jnc     .hd
    cmp     [rel gg_go + 9*8], rcx
    jne     .shape
.hd:
    mov     [DSK(KVM)], rcx
    mov     rax, [DSK(ROT)]
    cmp     rax, rcx
    ja      .shape
    cmp     rax, [DSK(IKL)]
    ja      .shape
    mov     rax, [r10 + 5*8]            ; heads
    lea     rdx, [rax - 1]
    cmp     rdx, DS_MAX_ROW
    jae     .shape
    imul    rax, rcx
    cmp     rax, DS_MAX_ROW
    ja      .shape
    xor     edx, edx                    ; their results in groups of whole blocks
    div     qword [DSK(GROUPS)]
    test    rdx, rdx
    jnz     .shape
    test    eax, 31
    jnz     .shape
    mov     [DSK(OGK)], rax
    mov     rax, [DSK(GROUPS)]
    imul    rax, [DSK(OLORA)]
    cmp     rax, DS_MAX_ROW
    ja      .shape
    mov     [DSK(OBK)], rax
    mov     rax, [rel gg_go + 3*8]      ; the window
    dec     rax
    cmp     rax, DS_MAX_WIN
    jae     .shape
    mov     rax, [DSK(HCN)]             ; the streams: HCN * dim, 2 HCN + HCN^2 rows
    lea     rcx, [rax + 2]
    imul    rcx, rax
    mov     [DSK(HCM)], rcx
    imul    rax, [r10 + 3*8]
    cmp     rax, DS_MAX_ROW
    ja      .shape
    mov     [DSK(HCK)], rax
    add     rax, [r10 + 3*8]
    mov     [DSK(EKM)], rax
    mov     rax, [DSK(IKL)]
    mov     [DSK(IKM)], rax
    lea     rcx, [rax + rax*8]          ; a key (IKL + IKL / 8 bytes) in a cached row's place (hd * 4)
    mov     rdx, [r10 + 7*8]
    shl     rdx, 5
    cmp     rcx, rdx
    ja      .shape
    imul    rax, [DSK(IH)]
    mov     [DSK(IQM)], rax
    mov     rax, [DSK(NG)]              ; n-gram rows of a token
    dec     rax
    imul    rax, [DSK(PER)]
    cmp     rax, 32
    ja      .shape
    mov     r8, rax
    imul    rax, [DSK(PHD)]
    cmp     rax, DS_MAX_ROW
    ja      .shape
    mov     [DSK(EKK)], rax
    mov     rcx, [DSK(PLEL)]            ; their layers, and the lists they read
    mov     rax, rcx
    imul    rax, [DSK(NG)]
    cmp     [DSK(MULT)], rax
    jb      .list
    imul    rcx, r8
    cmp     [DSK(OFF)], rcx
    jb      .list
    cmp     [DSK(VOC)], rcx
    jb      .list
    lea     rdi, [DSK(PLEL)]
    call    .layers
    cmp     [DSK(RATIO)], r11           ; a number for each layer
    jb      .list
    cmp     [DSK(CLX)], r11
    jb      .list
    cmp     [DSK(CLS)], r11
    jb      .list
    lea     rdi, [DSK(IXSRC)]
    call    .layers
    mov     r8, rsi
    lea     rdi, [DSK(KVSRC)]
    call    .layers                     ; rsi = the source layers, r8 = those with an index
    mov     rax, r8
    or      rax, rsi
    cmp     rax, r8                     ; rows no index reads
    jne     .list
    xor     edx, edx                    ; a source, or a choice, only of compressed rows, and
    xor     ecx, ecx                    ; every layer that reads them after a source
.comp:
    bt      rsi, rcx
    adc     edx, 0
    cmp     qword [r9 + rcx*8 + 8*(DSK_RATIO + 1)], 0
    jne     .has
    bt      r8, rcx
    jc      .list
    jmp     .comp_n
.has:
    test    edx, edx
    jz      .list
.comp_n:
    inc     ecx
    cmp     rcx, r11
    jb      .comp
    mov     rcx, [DSK(CSRC)]            ; the layer that makes the pool chooses, or there is none
    test    rcx, rcx
    js      .pool
    bt      r8, rcx
    jnc     .list
.pool:
    mov     rcx, [rel gg_tok_n]         ; a compressed number for each token
    cmp     [DSK(TMAP)], rcx
    jne     .map_bad
    cmp     [DSK(PAD)], rcx
    jae     .map_bad
    mov     rdi, [r9 + 8*(DSK_TMAP + 1)]
    mov     edx, [DSK(CVOC)]
.map:
    test    rcx, rcx
    jz      .mapped
    dec     rcx
    cmp     [rdi + rcx*4], edx          ; (unsigned: below 0 too)
    jb      .map
.map_bad:
    FAIL    gg_e_dsmap
.shape:
    FAIL    gg_e_dsshape
.list:
    FAIL    gg_e_dslist
.rope:
    FAIL    gg_e_dsrope
.mapped:
    cmp     qword [rel gg_go + 4*8], 1  ; YaRN, for the layers with compressed rows
    jne     .rope
    mov     r8, [rel gg_gohave]
    jmp     gg_header_go.yarn
; .layers(rdi = a list): layers of the model, each after the one before -> rsi: a bit for each. Clobbers rax, rcx, rdx
.layers:
    mov     rcx, [rdi]
    mov     rdx, -1
    xor     esi, esi
.l:
    test    rcx, rcx
    jz      .l_done
    dec     rcx
    add     rdi, 8
    mov     rax, [rdi]
    cmp     rax, rdx                    ; (signed: -1 is before all)
    jle     .list
    cmp     rax, r11
    jae     .list
    mov     rdx, rax
    bts     rsi, rax
    jmp     .l
.l_done:
    ret

%else
; ----------------------------------------------------------------------------
; gg_ds_layer(ebp = layer): gg_go_layer's work for a deepseek41 file: its tensors and where they
; are (gg_ds_lt), its experts as gpt-oss's (gg_go_lt). rbx = gg_hdr, r14 = dim, r15 = F, r12 = the
; layer's first record; it keeps them.
; ----------------------------------------------------------------------------
%assign mr_lay LAY_DS
gg_ds_layer:
    push    r13
    sub     rsp, 8
    imul    r13d, ebp, 8 * DSL_N
    lea     rax, [rel gg_ds_lt]
    add     r13, rax
    MR_READ MR_P_ds_layer
    lea     rdi, [rel g_dsk + 8*DSK_KVSRC]
    call    gg_ds_in
    jnc     .no_comp
    MR_READ MR_P_ds_comp
    lea     rax, [rel g_dsk + 8*(DSK_RATIO + 1)]
    cmp     qword [rax + rbp*8], 1
    jbe     .no_comp
    MR_READ MR_P_ds_gate
.no_comp:
    lea     rdi, [rel g_dsk + 8*DSK_IXSRC]
    call    gg_ds_in
    jnc     .no_index
    MR_READ MR_P_ds_index
.no_index:
    lea     rdi, [rel g_dsk + 8*DSK_PLEL]
    call    gg_ds_in
    jnc     .no_ngram
    MR_READ MR_P_ds_ngram
.no_ngram:
    add     rsp, 8
    pop     r13
    ret
%assign mr_lay LAY_STD

; gg_ds_in(rdi = a list, ebp = layer) -> carry: the layer is in it. Clobbers rcx, rdi
gg_ds_in:
    mov     rcx, [rdi]
.l:
    sub     rcx, 1
    jb      .no
    add     rdi, 8
    cmp     [rdi], rbp
    jne     .l
    stc
    ret
.no:
    clc
    ret

; gg_ds_after: past the layers (gg_walk_go, both passes): the stride, as the layers differ (a
; share of what they take, as Inkling 2's), and the token map
gg_ds_after:
    mov     rax, [rel gg_wpos]
    sub     rax, [rbx + GH_OFF_LAYERS]
    mov     ecx, [rbx + GH_LAYERS]
    xor     edx, edx
    div     rcx
    and     rax, -64
    mov     [rbx + GH_STRIDE], rax
    PAD64
    WPOS_TO [rel gg_x_dsmap]
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     rsi, [rel g_dsk + 8*(DSK_TMAP + 1)]
    mov     rcx, [rel g_dsk + 8*DSK_TMAP]
    rep     movsd
.adv:
    mov     rax, [rel g_dsk + 8*DSK_TMAP]
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    ret

; gg_ds_publish (gg_publish, after gpt-oss's part; rcx = the image): the tensors at their addresses
gg_ds_publish:
    lea     rsi, [rel gg_ds_lt]
    mov     [rel g_ds_lt], rsi
    mov     eax, [rel gg_hdr + GH_LAYERS]
    imul    eax, eax, DSL_N
.l:
    cmp     qword [rsi], 0
    je      .none
    add     [rsi], rcx
.none:
    add     rsi, 8
    dec     eax
    jnz     .l
    add     rcx, [rel gg_x_dsmap]
    mov     [rel g_dsk + 8*(DSK_TMAP + 1)], rcx
    mov     qword [rel g_gm_on], 4
    ret
%endif
