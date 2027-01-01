; ============================================================================
; runtime/ops/recode.inc -- a matrix whose GGUF type its place in the graph
; program doesn't take gets a type that it does take, a stand-in: each row is
; rewritten as a GGUF row of that type while it is uploaded, and from
; plan_tensors on the tensor is one of that type (TR_TYPE, TR_SRCSTR;
; TR_SRCT: the file's, with RC_MARK, since F32's number is 0). Everything behind reads it as if the file had it so.
;
; Which one: shared/stand_in.inc, the table that the Mac's engine goes by, too (stand_in: the first line that fits).  Q6_K holds
; the two types of its first lines:
;   Q3_K   d (sc - 32) q     sc 6 bits for each 16 weights, q -4 .. 3
;   IQ3_S  d (2 sc + 1) k    sc 4 bits for each 32, k odd, -15 .. 15
;   (Q6_K's w = d s q: d FP16, s an int8 for each 16 weights, q -32 .. 31)
; A place that takes none of them refuses the file, by the tensor's name.
; A program that takes the file's own layout (weights gguf) uploads the file's
; bytes without the rewritten tensors', which come behind them.
; ============================================================================
%include "gguf_rows.inc"
%define RC_COLS         65536           ; a rewritten row's values at most
%define RC_MARK         0x100           ; in TR_SRCT: rewritten, from the type in its low byte
%define RC_ROW_MAX      (RC_COLS * 4)

section .rodata
align 8
recodes:                                ; the types that Q6_K holds, as pack_layouts
    dd WT_Q3_K, 256, 110, 210, 1, 0
    dq rc_q3k
    dd WT_IQ3_S, 256, 110, 210, 1, 0
    dq rc_iq3s
recodes_end:
; the table's lines: when it counts (1 fast mode, 2 exact mode, 4: only where the stand-in holds each value), from, to
%define ST_FAST  1
%define ST_HOLDS (2 | 4)
%define ST_BOTH  3
%define WT_ANY   0xff
%macro ST_NOTE 0-*
%endmacro
%macro ST_RULE 3
    db ST_%1, WT_%2, WT_%3
%endmacro
st_rules:
%include "stand_in.inc"
    db 0
align 8
rc_file:                                ; a weights gguf program's rows: as they are
    dd WT_NONE, 1, 1, 1, 1, 0
    dq rc_copy

section .bss
alignb 16
rc_q:           resb 256                ; a block's q + 32
rc_row:         resb RC_ROW_MAX         ; a row of the stand-in type, as a GGUF file has it
rc_tmp:         resb RC_COLS + RC_COLS / 16     ; gg_row_q8's
rc_scratch:     resb GG_Q8_SCRATCH(RC_COLS)
rc_any:         resd 1                  ; 1: a tensor of this file has a stand-in

section .text
; stand_in(rdi = tensor record, eax = the types its place takes, as type_ok's
; bits) -> eax 1: the record is one of its stand-in type; 0: none. Keeps rdi, rsi
stand_in:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    mov rbx,rdi
    mov r12d,eax
    cmp qword [rbx+TR_NE0],RC_COLS
    ja .no
    mov edi,[rbx+TR_TYPE]
    mov rsi,[rbx+TR_NE0]
    call gg_row_bytes                   ; a type and a row that the converters know?
    test rax,rax
    jz .no
    lea rsi,[rel st_rules]
.rule:
    movzx ecx,byte [rsi]
    test ecx,ecx
    jz .no                              ; no line fits
    movzx r13d,byte [rsi+2]
    movzx edx,byte [rsi+1]
    add rsi,3
    mov eax,1
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .when
    mov eax,2
.when:
    test ecx,eax
    jz .rule
    cmp edx,WT_ANY
    je .to
    cmp edx,[rbx+TR_TYPE]
    jne .rule
.to:
    bt r12d,r13d
    jnc .rule
    cmp r13d,WT_Q8_0
    jne .holds
    test dword [rbx+TR_NE0],31          ; (whole blocks)
    jnz .rule
.holds:
    test ecx,4
    jz .is
    push rsi
    call f16_holds
    pop rsi
    test eax,eax
    jz .rule
.is:
    mov edi,r13d
    mov rsi,[rbx+TR_NE0]
    call gg_row_bytes
    test rax,rax
    jz .no
    mov [rbx+TR_SRCSTR],eax
    mov eax,[rbx+TR_TYPE]               ; (a byte: gg_row_bytes knows it)
    or eax,RC_MARK
    mov [rbx+TR_SRCT],eax
    mov [rbx+TR_TYPE],r13d
    mov dword [rel rc_any],1
    mov eax,1
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; f16_holds(rbx = a BF16 tensor's record) -> eax 1: every value of it is one of F16's
f16_holds:
    mov rsi,[rbx+TR_OFF]
    add rsi,[rel g_data]
    mov rcx,[rbx+TR_NE0]
    imul rcx,[rbx+TR_NE1]
.v: test rcx,rcx
    jz .y
    movzx eax,word [rsi]
    shl eax,16
    vmovd xmm0,eax
    vcvtps2ph xmm1,xmm0,0
    vcvtph2ps xmm1,xmm1
    vmovd edx,xmm1
    add rsi,2
    dec rcx
    cmp edx,eax
    je .v
    xor eax,eax
    ret
.y: mov eax,1
    ret

; lone_half(rdi = tensor record, eax = the types its place takes) -> CF 1: a dense Qwen3.5 file's ffn_gate or ffn_up that is read as
; Q8_0 for its other half's sake, eax that type alone.  Exact mode: a Q4_K one whose other half isn't Q4_K (docs/EXACT.md: the two
; are one matrix to the CPU engines).  Fast mode: one whose other half is or becomes Q8_0, whose kernels take both.  The other
; dense families: mark_groups, and kernels of their own for each half.  Keeps rdi, rsi
lone_half:
    cmp dword [rdi+TR_TYPE],WT_Q8_0
    je .r
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .fam
    cmp dword [rdi+TR_TYPE],WT_Q4_K
    jne .r
.fam:
    mov rcx,[rel g_arch]
    cmp dword [rcx],'qwen'
    jne .r
    cmp word [rcx+4],'35'
    jne .r
    cmp byte [rcx+6],0
    jne .r
    mov ecx,[rdi+TR_NLEN]
    cmp ecx,64
    ja .r
    push rbx
    push rsi
    push rdi
    push rax
    sub rsp,8
    mov rsi,[rdi+TR_NAME]
    lea rdi,[rel rc_scratch]
    lea rbx,[rdi+rcx]                   ; the copy's end
    rep movsb
    mov rax,'e.weight'                  ; "ffn_gate.weight"
    cmp [rbx-8],rax
    jne .up
    cmp dword [rbx-12],'_gat'
    jne .both
    mov dword [rbx-11],'up.w'           ; "ffn_up.weight"
    mov dword [rbx-7],'eigh'
    mov byte [rbx-3],'t'
    sub rbx,2
    jmp .find
.up:
    mov rax,'p.weight'
    cmp [rbx-8],rax
    jne .both
    cmp dword [rbx-12],'fn_u'
    jne .both
    mov dword [rbx-9],'gate'
    mov dword [rbx-5],'.wei'
    mov word [rbx-1],'gh'
    mov byte [rbx+1],'t'
    add rbx,2
.find:
    lea rdi,[rel rc_scratch]
    mov rsi,rbx
    sub rsi,rdi
    call t_find
    test rax,rax
    jz .both
    mov ecx,[rax+TR_TYPE]
    cmp ecx,WT_Q4_K
    je .both
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .alone
    cmp ecx,31
    ja .alone
    mov eax,(1 << WT_Q5_K) | (1 << WT_Q6_K) | (1 << WT_Q3_K) | (1 << WT_IQ3_S) | (1 << WT_IQ4_XS) | (1 << WT_IQ4_NL)
    bt eax,ecx                          ; (these stay what they are, or become Q6_K)
    jc .both
.alone:
    add rsp,8
    pop rax
    mov eax,1 << WT_Q8_0
    pop rdi
    pop rsi
    pop rbx
    stc
    ret
.both:
    add rsp,8
    pop rax
    pop rdi
    pop rsi
    pop rbx
.r: clc                                 ; (rax: as it was)
    ret

; src_stride(rbx = tensor record) -> rax = the file's bytes a row
src_stride:
    mov edi,[rbx+TR_SRCT]
    test edi,edi
    jz .own
    movzx edi,dil
    mov rsi,[rbx+TR_NE0]
    jmp gg_row_bytes
.own:
    mov eax,[rbx+TR_SRCSTR]
    ret

; rc_one(rbx = tensor record with a stand-in, rsi = a row of the file) ->
; rsi = the row in the stand-in type (rc_row). Keeps rdi
rc_one:
    push rdi
    movzx edi,byte [rbx+TR_SRCT]
    mov rdx,[rbx+TR_NE0]
    mov eax,[rbx+TR_TYPE]
    cmp eax,WT_Q8_0
    je .q8
    cmp eax,WT_F32
    je .f32
    cmp eax,WT_F16
    je .f16
    push rsi
    call recode_of
    pop rsi
    lea rdi,[rel rc_row]
    call [rax+PL_CONVERT]
    jmp .ok
.f32:
    lea rcx,[rel rc_row]
    call gg_row_f32
    jmp .ok
.f16:
    lea rcx,[rel rc_scratch]
    call gg_row_f32
    lea rsi,[rel rc_scratch]
    lea rdi,[rel rc_row]
    mov rcx,[rbx+TR_NE0]
.h: vmovd xmm0,[rsi]
    vcvtps2ph xmm0,xmm0,0
    vpextrw eax,xmm0,0
    mov [rdi],ax
    add rsi,4
    add rdi,2
    dec rcx
    jnz .h
    jmp .ok
.q8:
    lea rcx,[rel rc_tmp]
    lea r8,[rel rc_scratch]
    call gg_row_q8
    lea rsi,[rel rc_tmp]                ; K int8, K / 32 fp16 -> the file's blocks
    lea rdi,[rel rc_row]
    mov rcx,[rbx+TR_NE0]
    lea r8,[rsi+rcx]
    shr rcx,5
.b: mov ax,[r8]
    mov [rdi],ax
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu [rdi+2],xmm0
    movdqu [rdi+18],xmm1
    add r8,2
    add rsi,32
    add rdi,34
    dec rcx
    jnz .b
.ok:
    lea rsi,[rel rc_row]
    pop rdi
    ret

; rc_copy(rdi = device row, rsi = GGUF row, rbx = tensor record)
rc_copy:
    mov ecx,[rbx+TR_SRCSTR]
    rep movsb
    ret

; recode_of(edi = GGUF type) -> rax = its entry, or 0 (clobbers rcx)
recode_of:
    lea rax,[rel recodes]
.l: cmp [rax],edi
    je .r
    add rax,PL_SIZE
    lea rcx,[rel recodes_end]
    cmp rax,rcx
    jb .l
    xor eax,eax
.r: ret

; rc_blocks: a converter (rdi = device row, rsi = GGUF row, rdx = columns)
; around the block function r9: rsi = the block; it writes rc_q and the 16
; scales at rdi + 192, and keeps rbx, rsi, rdi
rc_q3k:
    lea r9,[rel rc_b_q3k]
    jmp rc_blocks
rc_iq3s:
    lea r9,[rel rc_b_iq3s]
rc_blocks:
    push rbx
    mov rbx,rdx
    shr rbx,8
    jz .d
.b: call r9
    ; ql [128] and qh [64] of the 256 values: a half's 32 l + i, l = 0 .. 3
    lea r8,[rel rc_q]
    xor ecx,ecx                         ; 0 .. 31, then 64 .. 95 of ql
    mov r10,rdi
    lea r11,[rdi+128]
.h: mov edx,32
.i: movzx eax,byte [r8+64]              ; ql[i]: 0 .. 31 | 64 .. 95 << 4
    shl eax,4
    mov cl,[r8]
    and cl,15
    or al,cl
    mov [r10],al
    movzx eax,byte [r8+96]              ; ql[i + 32]: 32 .. 63 | 96 .. 127 << 4
    shl eax,4
    mov cl,[r8+32]
    and cl,15
    or al,cl
    mov [r10+32],al
    mov al,[r8]                         ; qh[i]: the upper two bits of the four
    shr al,4
    mov cl,[r8+32]
    shr cl,4
    shl cl,2
    or al,cl
    mov cl,[r8+64]
    and cl,0x30
    or al,cl
    mov cl,[r8+96]
    and cl,0x30
    shl cl,2
    or al,cl
    mov [r11],al
    inc r8
    inc r10
    inc r11
    dec edx
    jnz .i
    add r8,96
    add r10,32
    lea rax,[rel rc_q+256]
    cmp r8,rax
    jb .h
    add rsi,110
    add rdi,210
    dec rbx
    jnz .b
.d: pop rbx
    ret

; Q3_K: a mask byte for each i of 32 at 0 (bit j / 32), 2-bit codes at 32 (32
; bytes a half, pair (j / 32) % 4), the scales' 4 + 2 bits at 96, d at 108
rc_b_q3k:
    push rbx
    lea r8,[rel rc_q]
    xor edx,edx                         ; j
.j: mov eax,edx
    and eax,31
    mov ebx,edx
    shr ebx,7
    shl ebx,5
    add ebx,eax
    movzx ebx,byte [rsi+rbx+32]
    movzx eax,byte [rsi+rax]
    mov ecx,edx
    shr ecx,5
    shr eax,cl
    and eax,1                           ; 0: q is 4 less
    add ecx,ecx
    and ecx,6
    shr ebx,cl
    and ebx,3
    lea eax,[rbx+rax*4+28]
    mov [r8+rdx],al
    inc edx
    cmp edx,256
    jb .j
    xor edx,edx
.s: mov eax,edx                         ; scale s: byte s % 8's nibble s / 8, byte 8 + s % 4's pair s / 4
    and eax,7
    movzx eax,byte [rsi+rax+96]
    mov ecx,edx
    shr ecx,3
    shl ecx,2
    shr eax,cl
    and eax,15
    mov ebx,edx
    and ebx,3
    movzx ebx,byte [rsi+rbx+104]
    mov ecx,edx
    shr ecx,2
    add ecx,ecx
    shr ebx,cl
    and ebx,3
    shl ebx,4
    lea eax,[rax+rbx-32]
    mov [rdi+rdx+192],al
    inc edx
    cmp edx,16
    jb .s
    mov ax,[rsi+108]
    mov [rdi+208],ax
    pop rbx
    ret

; IQ3_S: d at 0, 64 numbers of rows of four at 2, their ninth bits at 66, 256
; signs at 74, a 4-bit scale for each 32 at 106
rc_b_iq3s:
    push rbx
    push rbp
    lea r8,[rel rc_q]
    lea r10,[rel gg_iq3s]
    xor ebp,ebp                         ; j
.g: mov edx,ebp
    shr edx,2
    xor eax,eax
    bt [rsi+66],edx
    adc eax,eax
    shl eax,8
    mov al,[rsi+rdx+2]
    movzx ebx,word [r10+rax*2]
.w: mov eax,ebx
    and eax,15
    lea eax,[rax+rax+1]                 ; |k|
    mov ecx,eax
    neg ecx
    bt [rsi+74],ebp
    cmovc eax,ecx
    add eax,32
    mov [r8+rbp],al
    shr ebx,4
    inc ebp
    test ebp,3
    jnz .w
    cmp ebp,256
    jb .g
    xor edx,edx
.s: mov ecx,edx
    shr ecx,1
    shl ecx,2
    mov eax,[rsi+106]
    shr eax,cl
    and eax,15
    lea eax,[rax+rax+1]
    mov [rdi+rdx+192],al
    inc edx
    cmp edx,16
    jb .s
    mov ax,[rsi]
    mov [rdi+208],ax
    pop rbp
    pop rbx
    ret
