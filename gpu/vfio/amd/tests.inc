; ============================================================================
; gpu/vfio/amd/tests.inc -- kernels through TIE's own V710 driver, checked on
; the CPU: upstream's hand-assembled gfx1100 test kernels (hello M1/M2 and the
; copy kernel of test_hello, assembled from 00-engine's sources with
; rdna3.inc, as upstream's gfx1100 build does) and TIE's own vadd.
; ============================================================================
%include "rdna3.inc"
section .rodata
align 256
%include "hello_kernel.inc"
align 256
%include "copy_kernel.inc"
align 256
%include "vadd_kernel.inc"
align 256
%include "bw_kernel.inc"
align 256
%include "clk_kernel.inc"
section .text

%define T_KD_HELLO  (VO_CODE + 0x0000)
%define T_KD_COPY   (VO_CODE + 0x1000)
%define T_KD_VADD   (VO_CODE + 0x2000)
%define T_KARG      (VO_DATA + 0x0000)
%define T_OUT       (VO_DATA + 0x100000)
%define T_COPY      (VO_DATA + 0x200000)
%define T_A         (VO_DATA + 0x300000)
%define T_B         (VO_DATA + 0x340000)
%define T_C         (VO_DATA + 0x380000)
%define T_ADD       0x1234
%define T_N2        65536

; karg_q(edi = byte offset in T_KARG, rsi = VRAM offset whose MC address goes there)
karg_q:
    push rdi
    mov rdi,rsi
    call vmc
    pop rdi
    mov rcx,[av_vram]
    mov [rcx+T_KARG+rdi],rax
    ret

; check_hello(edi = items) -> eax = mismatches; out[i] == i*3 + T_ADD
check_hello:
    mov rcx,[av_vram]
    add rcx,T_OUT
    xor eax,eax
    xor edx,edx
.c:
    imul r8d,edx,3
    add r8d,T_ADD
    cmp [rcx+rdx*4],r8d
    je .n
    inc eax
.n:
    inc edx
    cmp edx,edi
    jb .c
    ret

; report(rdi = name, eax = mismatches, esi = items): "[PASS]/[FAIL] name: k/n exact, t us"
report:
    push rbx
    mov ebx,eax
    test eax,eax
    jnz .f
    LOG "[PASS] "
    jmp .n
.f:
    LOG "[FAIL] "
.n:
    call puts
    LOG ": "
    mov eax,esi
    sub eax,ebx
    LOGD rax
    LOG "/"
    LOGD rsi
    LOG " work-items exact, "
    LOGD qword [av_wait_us]
    LOG " us from doorbell to fence (queue rptr "
    push rax
    mov edi,VO_WB
    call vva
    mov rcx,[av_q]
    mov ecx,[rcx+R_WB]
    mov eax,[rax+rcx]
    LOGX rax
    LOG ", wptr "
    mov rcx,[av_q]
    LOGX qword [rcx+R_WPTR]
    LOG ")"
    pop rax
    LOGNL
    mov eax,ebx
    pop rbx
    ret

; clk_test: the shader clock (clk_kernel.inc), ten launches back to back: MHz = shader cycles
; (20-bit counter) per 100 MHz reference tick x 100
%define T_KD_CLK    (VO_CODE + 0x4000)
%define T_CLK_KARG  0x200
%define T_CLK_OUT   (VO_DATA + 0x600000)
%define CLK_SPINS   10000                       ; ~170 us: under the 20-bit counter's wrap at 2.6 GHz
clk_test:
    push rbx
    push r12
    push r13
    mov edi,T_KD_CLK
    lea rsi,[tie_clk_kd]
    mov edx,TIE_CLK_SIZE
    call kernel_upload
    mov edi,T_CLK_KARG
    mov esi,T_CLK_OUT
    call karg_q
    mov rcx,[av_vram]
    mov dword [rcx+T_KARG+T_CLK_KARG+8],CLK_SPINS
    call hdp_flush
    LOG "clk: shader MHz"
    mov r12d,10
.l:
    mov edi,T_KD_CLK
    mov esi,T_KARG + T_CLK_KARG
    mov edx,1
    mov ecx,32
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .out
    mov rcx,[av_vram]
    add rcx,T_CLK_OUT
    mov rax,[rcx+8]
    sub rax,[rcx]                                   ; 10 ns ticks
    mov ebx,[rcx+20]
    sub ebx,[rcx+16]
    and ebx,0xfffff                                 ; shader cycles
    cmp r12d,10
    jne .m
    LOG " (ticks "
    LOGD rax
    LOG ", cycles "
    LOGD rbx
    LOG ")"
.m:
    imul rbx,rbx,100
    test rax,rax
    jz .z
    xchg rax,rbx
    xor edx,edx
    div rbx
.z:
    LOG " "
    LOGD rax
    dec r12d
    jnz .l
.out:
    LOGNL
    pop r13
    pop r12
    pop rbx
    ret

; run_tests -> eax = failures
run_tests:
    push rbx
    push r12
    sub rsp,8
    xor r12d,r12d
    mov edi,T_KD_HELLO
    lea rsi,[amd_hello_kd]
    mov edx,AMD_HELLO_SIZE
    call kernel_upload
    mov edi,T_KD_COPY
    lea rsi,[amd_copy_kd]
    mov edx,AMD_COPY_SIZE
    call kernel_upload
    mov edi,T_KD_VADD
    lea rsi,[tie_vadd_kd]
    mov edx,TIE_VADD_SIZE
    call kernel_upload
    ; bw first, as upstream's test_bw: its 1.5 GB pass is the queue's first work
    cmp byte [av_clk],0
    je .noclk0
    call clk_test                                   ; idle
.noclk0:
    cmp byte [av_bw],0
    je .nobw
    call bw_test
    cmp byte [av_clk],0
    je .nobw
    call clk_test                                   ; right after 1.5 GB passes
.nobw:
    ; M1: 256 work-items, one workgroup (upstream's test_hello M1, output in VRAM here)
    mov edi,T_OUT
    mov esi,T_N2 * 4
    call vram_zero
    mov edi,0
    mov esi,T_OUT
    call karg_q
    mov rcx,[av_vram]
    mov dword [rcx+T_KARG+8],T_ADD
    call hdp_flush
    mov edi,T_KD_HELLO
    mov esi,T_KARG
    mov edx,1
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .timeout
    mov edi,256
    call check_hello
    lea rdi,[s_m1]
    mov esi,256
    call report
    add r12d,eax
    LOG "       out[0] = "
    mov rcx,[av_vram]
    mov eax,[rcx+T_OUT]
    LOGX rax
    LOG ", out[255] = "
    mov eax,[rcx+T_OUT+255*4]
    LOGX rax
    LOGNL
    ; M2: 65536 work-items in 256 workgroups
    mov edi,T_OUT
    mov esi,T_N2 * 4
    call vram_zero
    call hdp_flush
    mov edi,T_KD_HELLO
    mov esi,T_KARG
    mov edx,T_N2 / 256
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .timeout
    mov edi,T_N2
    call check_hello
    lea rdi,[s_m2]
    mov esi,T_N2
    call report
    add r12d,eax
    ; copy: the M2 output to another VRAM buffer, by the GPU
    mov edi,T_COPY
    mov esi,T_N2 * 4
    call vram_zero
    mov edi,0
    mov esi,T_OUT
    call karg_q
    mov edi,8
    mov esi,T_COPY
    call karg_q
    call hdp_flush
    mov edi,T_KD_COPY
    mov esi,T_KARG
    mov edx,T_N2 / 256
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .timeout
    mov rsi,[av_vram]
    lea rdi,[rsi+T_COPY]
    lea rsi,[rsi+T_OUT]
    mov ecx,T_N2
    xor eax,eax
.cc:
    mov edx,[rsi+rcx*4-4]
    cmp edx,[rdi+rcx*4-4]
    je .cn
    inc eax
.cn:
    dec ecx
    jnz .cc
    lea rdi,[s_copy]
    mov esi,T_N2
    call report
    add r12d,eax
    ; vadd (TIE's kernel): c = a + b
    mov rcx,[av_vram]
    xor edx,edx
.va:
    mov [rcx+T_A+rdx*4],edx
    imul eax,edx,3
    add eax,7
    mov [rcx+T_B+rdx*4],eax
    mov dword [rcx+T_C+rdx*4],0
    inc edx
    cmp edx,T_N2
    jb .va
    mov edi,0
    mov esi,T_A
    call karg_q
    mov edi,8
    mov esi,T_B
    call karg_q
    mov edi,16
    mov esi,T_C
    call karg_q
    call hdp_flush
    mov edi,T_KD_VADD
    mov esi,T_KARG
    mov edx,T_N2 / 256
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .timeout
    mov rcx,[av_vram]
    xor edx,edx
    xor eax,eax
.vc:
    lea r8d,[rdx*4+7]                               ; a + b = i + 3i + 7
    cmp [rcx+T_C+rdx*4],r8d
    je .vn
    inc eax
.vn:
    inc edx
    cmp edx,T_N2
    jb .vc
    lea rdi,[s_vadd]
    mov esi,T_N2
    call report
    add r12d,eax
    LOG "       c[0] = "
    mov rcx,[av_vram]
    mov eax,[rcx+T_C]
    LOGX rax
    LOG ", c[1] = "
    mov eax,[rcx+T_C+4]
    LOGX rax
    LOG ", c[65535] = "
    mov eax,[rcx+T_C+65535*4]
    LOGX rax
    LOG ", a[1] = "
    mov eax,[rcx+T_A+4]
    LOGX rax
    LOG ", b[1] = "
    mov eax,[rcx+T_B+4]
    LOGX rax
    LOGNL
    ; GART: VMID 0's page table maps GPU VA 0x7FFF00000000 (64 x 4 KB) onto T_C2 in VRAM; vadd
    ; writes c through that VA. Only inside full access: the TLB invalidate is a GC register.
    cmp byte [g_hold],0
    je .nogart
    cmp byte [av_uq_on],0                           ; VMID 0's GART, not the process VMID's tables
    jne .nogart
    call gart_test
    add r12d,eax
.nogart:
    ; the compute queue's MQD as the CP left it, and the WB page, for comparison with amdgpu's
    lea rdi,[s_mqd_file]
    mov rsi,[av_vram]
    add rsi,VO_KCQ_MQD
    cmp byte [av_uq_on],0
    je .mqd
    add rsi,VO_UQ_MQD - VO_KCQ_MQD
.mqd:
    mov edx,MQD_SIZE
    call file_write
    lea rdi,[s_wb_file]
    mov rsi,[av_vram]
    add rsi,VO_WB
    mov edx,4096
    call file_write
    mov eax,r12d
    jmp .out
.timeout:
    LOG "[FAIL] the kernel did not finish"
    LOGNL
    mov eax,1
    add eax,r12d
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; bw_test (run ... bw): upstream's gfx1100 bw_kernel (test_bw's) streaming a
; VRAM buffer of 98304 work-items x 8 loads x 16 B per iteration, at 128 (1.5 GB),
; 32, 8 and 1 iterations, best of 3 from doorbell to fence each.
%define T_KD_BW     (VO_CODE + 0x3000)
%define T_BW_KARG   0x100
%define T_BW_DST    (VO_DATA + 0x500000)
%define T_BW_SRC    (VO_BASE + 0x10000000)
%define BW_GRID     (96 * 4 * 256)
%define BW_STRIDE   (BW_GRID * 16)
bw_test:
    push rbx
    push r12
    push r13
    mov edi,T_KD_BW
    lea rsi,[amd_bw_kd]
    mov edx,AMD_BW_SIZE
    call kernel_upload
    mov edi,T_BW_KARG
    mov esi,T_BW_SRC
    call karg_q
    mov edi,T_BW_KARG + 8
    mov esi,T_BW_DST
    call karg_q
    mov rcx,[av_vram]
    mov dword [rcx+T_KARG+T_BW_KARG+20],BW_STRIDE
    xor r12d,r12d                                   ; index into bw_iters
.it:
    lea rax,[bw_iters]
    mov ebx,[rax+r12*4]
    test ebx,ebx
    jz .done
    mov rcx,[av_vram]
    mov [rcx+T_KARG+T_BW_KARG+16],ebx
    call hdp_flush
    mov r13,-1                                      ; best us
    mov dword [av_tmp_rep],3
.rep:
    mov edi,T_KD_BW
    mov esi,T_KARG + T_BW_KARG
    mov edx,BW_GRID / 256
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .to
    mov rax,[av_wait_us]
    cmp rax,r13
    cmovb r13,rax
    dec dword [av_tmp_rep]
    jnz .rep
    LOG "bw: "
    mov eax,ebx
    LOGD rax
    LOG " iterations, "
    mov eax,ebx
    imul rax,rax,BW_STRIDE * 8
    shr rax,20
    LOGD rax
    LOG " MB: "
    LOGD r13
    LOG " us, "
    mov eax,ebx
    imul rax,rax,BW_STRIDE * 8                      ; bytes
    xor edx,edx
    mov rcx,r13
    test rcx,rcx
    jz .z
    div rcx                                         ; bytes per us = MB/s
.z:
    xor edx,edx
    mov ecx,1000
    div rcx
    LOGD rax
    LOG "."
    mov eax,edx
    xor edx,edx
    mov ecx,100
    div ecx
    LOGD rax
    LOG " GB/s (doorbell to fence, best of 3)"
    LOGNL
    inc r12d
    jmp .it
.to:
    LOG "[FAIL] bw: the kernel did not finish"
    LOGNL
.done:
    pop r13
    pop r12
    pop rbx
    ret

%define T_C2        (VO_DATA + 0x400000)
%define GART_VA     0x7FFF00000000
; gart_test -> eax = mismatches (vadd's c through VMID 0's page table)
gart_test:
    push rbx
    mov rbx,[av_vram]
    ; PTEs: VRAM physical address | VALID | EXECUTABLE | READABLE | WRITEABLE (amdgpu_vm.h), 4 KB pages
    xor ecx,ecx
.pt:
    mov eax,ecx
    shl eax,12
    add eax,T_C2
    or rax,0x71
    mov [rbx+VO_GART+rcx*8],rax
    inc ecx
    cmp ecx,64
    jb .pt
    mov edi,T_C2
    mov esi,T_N2 * 4
    call vram_zero
    call hdp_flush
    mov edi,GC_GCVM_INVALIDATE_ENG17_REQ
    mov esi,0x00f80001
    call gc_w
    mov edi,GC_GCVM_INVALIDATE_ENG17_ACK
    call gc_r
    mov rcx,GART_VA
    mov [rbx+T_KARG+16],rcx                         ; c through the GART
    call hdp_flush
    mov edi,T_KD_VADD
    mov esi,T_KARG
    mov edx,T_N2 / 256
    mov ecx,256
    mov r8d,1
    call kd_dispatch
    test eax,eax
    jnz .to
    xor edx,edx
    xor eax,eax
.c:
    lea r8d,[rdx*4+7]
    cmp [rbx+T_C2+rdx*4],r8d
    je .n
    inc eax
.n:
    inc edx
    cmp edx,T_N2
    jb .c
    lea rdi,[s_gart]
    mov esi,T_N2
    call report
    jmp .out
.to:
    LOG "[FAIL] vadd through the GART did not finish"
    LOGNL
    mov eax,1
.out:
    pop rbx
    ret

section .data
align 4
bw_iters:   dd 128, 32, 8, 1, 0
av_clk:     db 0
av_tmp_rep: dd 0
av_bw:      db 0
section .rodata
s_gart: db "GART (vadd's c through VMID 0's page table, VA 0x7FFF00000000 -> VRAM)", 0
s_m1:   db "M1 hello (upstream, 1 x 256)", 0
s_m2:   db "M2 hello (upstream, 256 x 256, VRAM)", 0
s_copy: db "copy (upstream, GPU copy of M2's output)", 0
s_vadd: db "vadd (TIE, c = a + b, 256 x 256)", 0
s_mqd_file: db "mqd-kcq.bin", 0
s_wb_file:  db "wb.bin", 0
section .text
