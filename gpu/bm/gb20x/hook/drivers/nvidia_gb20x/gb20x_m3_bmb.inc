; ============================================================================
; gpu/bm/gb20x/hook/drivers/nvidia_gb20x/gb20x_m3_bmb.inc -- what upstream's
; Blackwell image (00-engine/baremetal/drivers/nvidia_gb20x/bmb.asm, unmodified)
; runs in place of upstream's engine when TIE builds it: scripts/gpu/bm.sh puts
; gpu/bm/gb20x/hook ahead of upstream's tree on the include path, so bmb.asm's
; own %include finds this file and not upstream's of the same name.
;
; Upstream's places of call: bm_engine_fetch before any GPU step (upstream loads
; the model there: TIE's platform has it already), bm_engine_run with the
; channels up, bm_engine_end after the client is freed, m3b_net_stop on the way
; out. bm_engine_run readies upstream's engine HAL (gb20x_eh.inc: eh_init,
; eh_gpu_init) and hands its calls to TIE's family adapter (gpu/bm/gb20x/
; family.asm) through the system table that adapter made. That call does not
; return while the GPU serves; when it is not made, upstream's image unloads
; GSP-RM and ends as it does by itself.
; ============================================================================
%define ST_TIE_READY    120             ; family.asm EFI table: (rcx = tie_hal)

%ifdef ST_TIE_CC                        ; the calls that the family adapter gets (family.asm HAL_ENTRIES)
%define TIE_HALS        11
%else
%define TIE_HALS        6
%endif

%include "drivers/nvidia_gb20x/gb20x_eh.inc"
%ifdef ST_TIE_CC                        ; a card in confidential mode: the calls go through other channels
%include "gb20x_cc_work.inc"
%endif

bm_engine_fetch:
    mov eax,1
    ret

m3b_net_stop:
    ret

bm_engine_run:
    cmp byte [m2_ok],0
    je .skip
    call tie_boost
%ifdef ST_TIE_CC
    call cc_work_init
    test eax,eax
    jz .no_hal
%else
    call eh_init
    test eax,eax
    jz .no_hal
%ifndef BMB_SIM                         ; (upstream's simulated GPU has no MEM_OP)
    lea rdi,[eh_gpu_init]
    call eh_guard
    cmp dword [eh_fault],0
    jne .no_hal
    cmp eax,1
    jne .no_hal
%endif
%endif
    call tie_sms
    lea rdi,[tie_hal]                   ; (addresses: the image is loaded anywhere)
%macro TIE_HAL 1-*
%if %0 != TIE_HALS
%error "TIE_HALS: so many calls has the table"
%endif
%assign %%i 0
%rep %0
    lea rax,[%1]
    mov [rdi+%%i],rax
%assign %%i %%i+8
%rotate 1
%endrep
%endmacro
%ifdef ST_TIE_CC
    TIE_HAL w_alloc, w_dma, w_submit, w_wait, w_vram, tie_sm_count, w_send, w_back, w_report, w_arm, w_turn
%else
    TIE_HAL tie_alloc, tie_dma, tie_submit, tie_wait, tie_vram_free, tie_sm_count
%endif
    mov rax,[sys_table]
    mov rax,[rax+ST_TIE_READY]
    call efi_call
    ret
.no_hal:
    lea rdi,[tie_k_no_hal]
    call puts
    movzx eax,byte [eh_why]
    call print_dec
    lea rdi,[tie_k_nl]
    jmp puts
.skip:
    ret

bm_engine_end:
    cmp byte [m_client_up],0            ; the GPU may still reach the pool
    jne .r
    jmp eh_pool_free
.r: ret

; the clocks up, as upstream's M5 image asks for them; not fatal
; (NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X: flags 0x52, for good)
tie_boost:
    push rbx
    mov ebx,[m_nv_status]
    call m_clear
    mov byte [m_tx+M_CTL_HDR],0x52
    mov dword [m_tx+M_CTL_HDR+4],0xffffffff
    mov edx,0x20800a9a
    mov ecx,8
    call m_ctl
    mov [m_nv_status],ebx
    pop rbx
    ret

; the enabled SMs: NV2080_CTRL_CMD_GR_GET_INFO_V2 (gpu/bm/nvidia/gsp.inc
; nv_query_sms); 0 when GSP-RM does not say
tie_sms:
    push rbx
    mov ebx,[m_nv_status]
    call m_clear
    mov dword [m_tx+M_CTL_HDR],2        ; grInfoListSize
    mov dword [m_tx+M_CTL_HDR+4],0x09   ; SHADER_PIPE_SUB_COUNT
    mov dword [m_tx+M_CTL_HDR+12],0x20  ; LITTER_NUM_SM_PER_TPC
    mov edx,0x20801228
    mov ecx,528
    call m_ctl
    mov [m_nv_status],ebx
    test eax,eax
    jz .r
    mov eax,[rx_wire+48+M_CTL_HDR+8]
    imul eax,[rx_wire+48+M_CTL_HDR+16]
    cmp eax,1024
    ja .r
    mov [tie_n_sms],eax
.r: pop rbx
    ret

; ---------------------------------------------------------------------------
; The calls TIE's engine makes, System V. A GPU wait that runs out (eh_abort)
; comes back here with eh_fault set.
; ---------------------------------------------------------------------------
%macro TIE_CALL 1                       ; (rdi, rsi, rdx) -> rax, or -1
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [eh_jmp_rsp],rsp                ; eh_guard's frame, for three arguments
    mov dword [eh_fault],0
    call %1
    jmp eh_guard.back
%endmacro
; (bytes, flags): flags & 2 coherent system memory, else VRAM
tie_alloc:
    mov rax,rdi                         ; more than a card has: rounded up it would wrap (w_alloc has the same)
    shr rax,40
    jnz .no
    and esi,2
    shr esi,1                           ; nvrm.asm's SYSMEM
    TIE_CALL eh_alloc
.no:xor eax,eax
    ret
tie_flag:                               ; -> eax = 1 when no wait ran out
    xor eax,eax
    cmp dword [eh_fault],0
    sete al
    add rsp,8
    ret
tie_dma:                                ; (dst, src, bytes) -> eax 1 | 0
    sub rsp,8
    call .go
    jmp tie_flag
.go:TIE_CALL eh_dma_copy
tie_submit:                             ; (pushbuffer, dwords)
    TIE_CALL eh_submit_compute
tie_wait:                               ; (semaphore, target) -> eax 1 | 0
    sub rsp,8
    call .go
    jmp tie_flag
.go:TIE_CALL eh_wait_u64
tie_vram_free:
    mov rax,EH_VRAM_VA
    add rax,[eh_vram_limit]
    sub rax,[eh_vram_va_cur]
    ret
tie_sm_count:
    mov eax,[tie_n_sms]
    ret

%macro M3B_DATA 0
%ifdef ST_TIE_CC
CC_WORK_DATA
%endif
tie_k_no_hal: db 'TIE: the engine HAL did not start, why ',0
tie_k_nl: db 13,10,0
%endmacro

%macro M3B_BSS 0
EH_BSS
alignb 8
tie_n_sms: resq 1
tie_hal: resq TIE_HALS
%endmacro
