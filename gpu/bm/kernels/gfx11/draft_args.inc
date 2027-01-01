; ============================================================================
; kernels/gfx11/draft_args.inc - what drafting asks of the pack
; (runtime/ops/draft.inc): the lanes' scratch, and the writers of the draft
; block's own rows (q35_rows.inc: OP_COPY, OP_HC_CAT).  No family here has a
; history of its own on the host.
; ============================================================================
global pack_run_keep, pack_run_back, pack_run_to, pack_state_plain, pack_draft_alloc, pack_lane, hl_lanes

pack_run_keep:
    ret
pack_run_back:
    ret
pack_run_to:
    ret
; pack_state_plain(pack_state's arguments): the block without its token's word: the pass before chose that, and the
; host may not have read it yet (dr_run; a pass that chooses has pass_begin's)
pack_state_plain:
    mov [rdi],esi
    mov [rdi+4],edx
    mov [rdi+12],ecx
    ret

; pack_draft_alloc(edi = family, rsi = max K) -> rax 0: FMT_Q8E's buffers have a chunk's rows, and a written token
; needs one: a part of them for each lane, and of the attention's partials
pack_draft_alloc:
    mov dword [rel lane_now],0
    mov [rel lane_k],rsi
    xor eax,eax
    ret

; pack_lane(edi = 0 .. DR_LANES - 1): that lane's part from here on
%define LANE_ROWS       (MAX_CHUNK / DR_LANES)
%if LANE_ROWS < 32 || LANE_ROWS % 32
%error "a lane's FMT_Q8E: xs and xsum have 32 rows"
%endif
pack_lane:
    mov eax,edi
    sub eax,[rel lane_now]
    mov [rel lane_now],edi
    movsxd rax,eax
    imul rcx,rax,KQ_FX_ROOM / DR_LANES  ; (a written token's attention, chunk by chunk)
    add [rel ops_ctx+OC_KQ_FX],rcx
    imul rax,[rel lane_k]
    imul rcx,rax,LANE_ROWS              ; int8 [MAX_CHUNK][max K]
    lea rdx,[rel ops_ctx]
    add [rdx+OC_Q8E],rcx
    imul rcx,rax,LANE_ROWS / 8          ; f32 [max K / 32][MAX_CHUNK]
    add [rdx+OC_Q8E_XS],rcx
    add [rdx+OC_Q8E_XSUM],rcx
    ret

section .data
align 8
lane_k:         dq 0
lane_now:       dd 0                    ; the lane at hand
hl_lanes:       dd 1                    ; (heads that split their positions: none here)
section .text

; ---- OP_COPY: k_copy, 32-bit words
a_copy:
    mov rax,[rsi+OPA_OUT_VA]
    mov [rdi+0],rax
    mov rax,[rsi+OPA_IN_VA]
    mov [rdi+8],rax
    mov eax,[rsi+OPA_K]
    mov [rdi+16],eax
    add eax,255
    shr eax,8
    GRID eax,1,1
    ret

; ---- OP_HC_CAT with one stream: [A0 | A1] a row
p_cat35:
    xor eax,eax
    cmp dword [rdi+HCA_HC],1
    jne .r
    test dword [rdi+OPA_K],255
    setz al
.r: ret
a_cat35:
    VA35 0, OPA_IN_VA
    VA35 8, OPA_IN2_VA
    VA35 16, OPA_OUT_VA
    U35 24, OPA_K
    shr eax,8
    mov r8d,[rsi+OPA_ROWS]
    GRID eax,2,r8d
    ret
