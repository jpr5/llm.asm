; ============================================================================
; q4ksel.inc -- the x86 engine's Q4_K kernel families and the weight layout
; each one reads (included by matmul.asm). The x86 counterpart of the ARM
; adapter's per-kernel layout seam (aarch64/q8sel.inc: q6_kdesc, q8_layout):
; a family names its 1-token kernel, its prompt-chunk kernel and, when it
; reads a layout of its own, the function that writes a matrix in it. The
; loader (transformer.asm q4k_place) hands every Q4_K matrix of the forward
; pass to q4k_layout; the Q4_K matmul entries (q4k_range_body,
; q4_batch_range) ask Q4K_FIND whether a matrix was laid out, and take the
; family's kernels for it. Neither side knows the layout.
;
;   0 q4r1   the engine's rows (K/2 code bytes, then K/16 header bytes):
;            q4k1v_body / q4k_range_a5 (one token), q4kv_batch_range (q4ke,
;            AMX q4ka) for prompt chunks. Every CPU, every mode.
;   1 q4il   16 rows interleaved by 4-byte column (matmul_q4x.inc): q4x_range,
;            q4x_batch_range. AVX-512 VNNI, the exact Q4_K chunk kernels
;            (not with q4kf: --fast, --fast-prompt without --no-q4k-batch).
;
; Both give the bytes of docs/VERIFICATION.md's Q4_K order, at any thread
; count. q4k_kernel_set (end of matmul_isa_init, before the model is read)
; takes the family forced with --q4-kernel if the CPU and the mode can run
; it, else the rule below; the state is read-only after that.
; Exact output (g_exact_cert, docs/EXACT.md "Certification"): only a family
; whose entry is exact-certified (XC_CERT in its flags: the golden suite,
; make test-exact-contract, passes on it); a forced uncertified family is
; refused and the automatic choice made, an uncertified automatic choice
; gives q4r1. -DXC_Q4R1=0 / -DXC_Q4IL=0 clear one (tests).
; Rule: q4il where it can run on a CPU that is not Intel (AMD Zen 4, c7a:
; the 1-token Q4_K rows were the decode's limit there); Intel keeps q4r1,
; whose prompt chunks run on AMX where the CPU has it.
; ============================================================================

%ifdef Q4KSEL_DEFS
global q4k_layout
global q4k_kernel_lookup
global q4k_kernel_name
global g_q4k_force
global q4k_row_unit
global q4k_kernel_set

%ifndef XC_Q4R1
%define XC_Q4R1 XC_CERT
%endif
%ifndef XC_Q4IL
%define XC_Q4IL XC_CERT
%endif
%define Q4KD_SZ         48              ; name, 1-token, prompt, layout, row unit, flags
%define Q4K_TAB_MAX     4096            ; matrices in a family's layout

; Q4K_FIND lo, hi, tmp: rdi = W -> rax = W's rows in the family's layout
; (whole row units), or 0 when W is in the engine's rows. Clobbers the three.
%macro Q4K_FIND 3
    xor     %1, %1
    mov     %2, [rel q4k_tn]
%%l:
    cmp     %1, %2
    jae     %%no
    lea     rax, [%1 + %2]
    shr     rax, 1
    lea     %3, [rel q4k_tw]
    cmp     rdi, [%3 + rax * 8]
    je      %%hit
    jb      %%below
    lea     %1, [rax + 1]
    jmp     %%l
%%below:
    mov     %2, rax
    jmp     %%l
%%hit:
    lea     %3, [rel q4k_tm]
    mov     rax, [%3 + rax * 8]
    jmp     %%done
%%no:
    xor     eax, eax
%%done:
%endmacro

%else

section .rodata
align 8
q4k_kdesc:
    dq q4kn_r1, 0, 0, 0, 1, XC_Q4R1
%if Q8V && !Q4KF35
    dq q4kn_il, q4x_range, q4x_batch_range, q4x_repack, 16, XC_Q4IL
%endif
q4k_kdesc_end:
q4kn_r1:    db "q4r1", 0
q4kn_il:    db "q4il", 0

section .data align=8                   ; (jumped to: in front of every buffer)
q4k_fn1:        dq 0                    ; the selected family's kernels (0: the engine's rows)
q4k_fnb:        dq 0
q4k_fnl:        dq 0                    ; its layout function, or 0
section .bss
alignb 8
q4k_sel:        resd 1                  ; the selected entry
g_q4k_force:    resd 1                  ; --q4-kernel: entry + 1, 0 = automatic
q4k_row_unit:   resd 1                  ; rows per thread-pool unit of a Q4_K matmul (0: 1)
alignb 8
q4k_tn:         resq 1                  ; matrices in the table
q4k_tw:         resq Q4K_TAB_MAX        ; their W, ascending
q4k_tm:         resq Q4K_TAB_MAX        ; their rows in the layout

section Q8X_TEXT

; ----------------------------------------------------------------------------
; q4k_kernel_lookup(rdi = name) -> eax = its entry, or -1. Leaf; clobbers
; rcx, rdx, rsi, r8.
; ----------------------------------------------------------------------------
q4k_kernel_lookup:
    lea     r8, [rel q4k_kdesc]
    xor     eax, eax
.e:
    lea     rcx, [rel q4k_kdesc_end]
    cmp     r8, rcx
    jae     .none
    mov     rsi, [r8]
    xor     ecx, ecx
.c:
    mov     dl, [rdi + rcx]
    cmp     dl, [rsi + rcx]
    jne     .next
    inc     rcx
    test    dl, dl
    jnz     .c
    ret
.next:
    inc     eax
    add     r8, Q4KD_SZ
    jmp     .e
.none:
    mov     eax, -1
    ret

; q4k_kernel_name() -> rax = the selected family's name. Leaf.
q4k_kernel_name:
    mov     eax, [rel q4k_sel]
    imul    eax, eax, Q4KD_SZ
    lea     rcx, [rel q4k_kdesc]
    mov     rax, [rcx + rax]
    ret

; ----------------------------------------------------------------------------
; q4k_kernel_set: the Q4_K family for this run (matmul_isa_init's last step,
; once g_q8vnni, g_q8fast and g_cpu_intel are known). Clobbers rax, rcx,
; rdx, r8.
; ----------------------------------------------------------------------------
q4k_kernel_set:
    xor     r8d, r8d                    ; q4r1
%if Q8V && !Q4KF35
    cmp     dword [rel g_q8vnni], 0     ; q4il: AVX-512 VNNI, exact Q4_K chunks
    je      .set
    cmp     dword [rel g_q8fast], 0
    je      .can
    cmp     dword [rel g_q4kf_off], 0
    je      .set
.can:
    mov     eax, [rel g_q4k_force]
    test    eax, eax
    jz      .rule
    lea     r8d, [rax - 1]
    call    .uncert
    jz      .set                        ; certified, or no exact output asked for
.rule:
    xor     r8d, r8d
    cmp     dword [rel g_cpu_intel], 0
    jne     .auto
    mov     r8d, 1
.auto:
    call    .uncert
    jz      .set
    xor     r8d, r8d                    ; q4r1
%endif
.set:
    mov     [rel q4k_sel], r8d
    imul    eax, r8d, Q4KD_SZ
    lea     rcx, [rel q4k_kdesc]
    add     rcx, rax
    mov     rax, [rcx + 8]
    mov     [rel q4k_fn1], rax
    mov     rax, [rcx + 16]
    mov     [rel q4k_fnb], rax
    mov     rax, [rcx + 24]
    mov     [rel q4k_fnl], rax
    mov     eax, [rcx + 32]
    mov     [rel q4k_row_unit], eax
    ret
; ZF clear when exact output is asked for and entry r8d is not certified
.uncert:
    xor     eax, eax
    cmp     dword [rel g_exact_cert], 0
    je      .u
    imul    ecx, r8d, Q4KD_SZ
    lea     rdx, [rel q4k_kdesc]
    mov     eax, [rdx + rcx + 40]
    not     eax
    and     eax, 1
.u:
    test    eax, eax
    ret

; ----------------------------------------------------------------------------
; q4k_layout(rdi W, rsi M, rdx K) -> eax = 1 when rows [0, M rounded down to
; the family's row unit) of the Q4_K matrix W (the engine's rows, writable)
; are now in the selected family's layout, the rest left as they are; 0 when
; the family reads the engine's rows (or W cannot be taken: K, the table).
; The matmul entries then give W to the family's kernels. Single-threaded
; (the loader, before the thread pool starts). Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
q4k_layout:
    mov     rax, [rel q4k_fnl]
    test    rax, rax
    jz      .no
    test    edx, 255
    jnz     .no
    cmp     rdx, Q8_MAX_K
    ja      .no
    mov     ecx, [rel q4k_row_unit]
    neg     rcx
    and     rsi, rcx                    ; whole units (a power of 2)
    jz      .no
    cmp     qword [rel q4k_tn], Q4K_TAB_MAX
    jae     .no
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    call    rax                         ; the family's layout (W, rows, K)
    mov     rcx, [rel q4k_tn]           ; {W, rows}, kept in ascending W
    lea     r8, [rel q4k_tw]
    lea     r9, [rel q4k_tm]
    xor     eax, eax                    ; W already in the table: update it
.find:
    cmp     rax, rcx
    jae     .ins
    cmp     [r8 + rax * 8], r12
    je      .upd
    inc     rax
    jmp     .find
.upd:
    mov     [r9 + rax * 8], r13
    jmp     .out
.ins:
    test    rcx, rcx
    jz      .put
    cmp     [r8 + rcx * 8 - 8], r12
    jbe     .put
    mov     rax, [r8 + rcx * 8 - 8]
    mov     [r8 + rcx * 8], rax
    mov     rax, [r9 + rcx * 8 - 8]
    mov     [r9 + rcx * 8], rax
    dec     rcx
    jmp     .ins
.put:
    mov     [r8 + rcx * 8], r12
    mov     [r9 + rcx * 8], r13
    inc     qword [rel q4k_tn]
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret
%endif
