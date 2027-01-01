; ============================================================================
; runtime/ops/encoders/pm4.asm - the op runtime's AMD encoder (gfx11: RDNA3,
; the Radeon PRO V710's gfx1101 and gfx1100). The recorder (graph.asm) asks
; it for launch slots, the gfx11 pack's rows fill them (ops_qmd: the kernel
; and its block; the row's argument writer: the kernel arguments and the
; grid), and a finished graph is one PM4 indirect buffer (IB) for the
; compute queue: per launch the shader registers (SET_SH_REG: program,
; rsrc1..3 from the kernel's descriptor, LDS, block, the kernarg pointer in
; user SGPRs 0-1) and a DISPATCH_DIRECT, each launch after a CS partial
; flush and an acquire of the vector, scalar and GL1 caches (the launch
; before it wrote through L2), the IB's first launch after a full acquire
; (the host wrote the state block and the arguments), and at its end a
; RELEASE_MEM that writes the graph's sequence number once every launch is
; done and L2 is written back.
;
; Slots are 1 KiB in host memory, as qmd3.asm's: the launch record at +0
; (below), its kernel arguments at +256 (768 bytes; the pack's argument
; writers fill them). At enc_end the arguments are copied to a device pool
; of the same layout (CPU-visible VRAM) and the IB is written beside them
; (an IB pool, 384 bytes a slot). Persistent graphs (decode) sit at the
; start of the pools; one dynamic graph (a prefill chunk) after them.
;
; What it needs from the GPU driver: gpu/bm/amd/gpu_if.inc (fam_alloc,
; fam_dma, fam_submit: run an IB on the compute queue, fam_wait: a 64-bit
; value reaching a target), the same table the NVIDIA encoder uses.
; Interface (runtime/ops/README.md): enc_init, enc_upload_code,
; enc_kernel_va, enc_reset, enc_begin, enc_slot, ops_qmd, ops_qmd_x,
; enc_end, enc_run, enc_submit, enc_maybe_split, enc_flush.
;
; Profiling (a host that sets enc_prof_buf before enc_init; tieops
; TIE_PROF=PATH): every launch is followed by a CS partial flush and an
; end-of-pipe RELEASE_MEM of the GPU's timestamp (the 100 MHz reference
; clock) to its slot's stamp, and each IB's prologue stamps the moment its
; first launch may start; after enc_run's wait a record per launch goes to
; the host's buffer, as qmd3.asm's (scripts/gpu/prof.py reads them). With
; enc_prof_buf 0 none of this is emitted: the IBs are the same bytes.
; ============================================================================
bits 64
default rel

%include "ops.inc"

%define SLOT_BYTES      1024
%ifdef OPS_MTP                        ; (a pass of four tokens has a decode step's launches four times)
%define MAX_SLOTS       (DYN_SLOT0 + 4096)
%define DYN_SLOT0       16384
%else
%define MAX_SLOTS       6144
%define DYN_SLOT0       3072
%endif
%define IB_SLOT         384             ; IB bytes a slot (a launch needs 140, 180 profiled)
%define ALLOC_SYS       (1 | 2 | 8)     ; coherent system memory, CPU-visible
%define ALLOC_BARVRAM   (2 | 8 | 16)    ; CPU-visible VRAM (write-combined)

; the launch record (slot +0, host)
%define LR_KD           0               ; u64 the kernel descriptor's device VA
%define LR_PGM          8               ; u64 its code's device VA
%define LR_GX           16              ; u32 workgroups x, y, z
%define LR_GY           20
%define LR_GZ           24
%define LR_BLOCK        28              ; u32 threads a workgroup
%define LR_LDS          32              ; u32 LDS bytes
%define LR_RSRC1        36
%define LR_RSRC2        40
%define LR_RSRC3        44
%define LR_FLAGS        48              ; u32 1: no barrier before (independent)
%define LR_OP           52              ; u32 OP_* of the call it is of
%define LR_KCPU         56              ; u64 the descriptor's CPU address

; the kernel descriptor (isa.inc KD)
%define KD_GROUP        0
%define KD_ENTRY        16
%define KD_RSRC3        44
%define KD_RSRC1        48
%define KD_RSRC2        52

; PM4 (type 3): opcode, body dwords - 1
%define PKT3(op, n)     ((3 << 30) | (((n) & 0x3fff) << 16) | (((op) & 0xff) << 8))
%define OP_NOP          0x10
%define OP_DISPATCH     0x15
%define OP_EVENT_WRITE  0x46
%define OP_RELEASE_MEM  0x49
%define OP_ACQUIRE_MEM  0x58
%define OP_SET_SH_REG   0x76
%define SH(r)           ((r) - 0x2c00)
%define R_PGM_LO        0x2e0c
%define R_RSRC1         0x2e12
%define R_RESLIMITS     0x2e15
%define R_TMPRING       0x2e18
%define R_RSRC3         0x2e28
%define R_START_X       0x2e04
%define R_NUM_THREAD_X  0x2e07
%define R_USER_DATA_0   0x2e40
%define CS_PARTIAL_FLUSH 0x407          ; EVENT_TYPE 7, EVENT_INDEX 4
; GCR_CNTL: GLI_INV (1), GLM_WB/INV (4, 5), GLK_INV (7), GLV_INV (8),
; GL1_INV (9), GL2_INV (14), GL2_WB (15)
%define GCR_FULL        ((1 << 0) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14) | (1 << 15))
%define GCR_LAUNCH      ((1 << 7) | (1 << 8) | (1 << 9))
; RELEASE_MEM: end of pipe (CACHE_FLUSH_AND_INV_TS_EVENT, index 5), GL2 and
; GLM written back (gfx_v11_0_ring_emit_fence), 64-bit data
%define REL_DW1         ((1 << 22) | (1 << 21) | (1 << 13) | (1 << 12) | (3 << 25) | 0x14 | (5 << 8))
%define REL_DW2         (2 << 29)
%define INITIATOR       ((1 << 0) | (1 << 2) | (1 << 15))   ; CS_EN, FORCE_START_AT_000, CS_W32_EN
; profiling: RELEASE_MEM of BOTTOM_OF_PIPE_TS (0x28, index 5), no cache
; action, DATA_SEL 3 (the 64-bit GPU timestamp)
%define TS_DW1          (0x28 | (5 << 8))
%define TS_DW2          (3 << 29)
; the host's buffer: per slot u32 kernel CPU address, u32 op, then the
; records (PROF_REC bytes: u32 kernel, u16 op, u8 graph (kind | dynamic <<
; 1), u8 1 at a segment's first launch, u32 ns, u32 graph run)
%define PROF_META       (MAX_SLOTS * 8)
%define PROF_REC        16

; graph record (the runtime owns it: 64 bytes)
%define GRA_KIND        0
%define GRA_N           4
%define GRA_SLOT0       8
%define GRA_DYN         12
%define GRA_ROOT        16              ; u64 the IB's device VA
%define GRA_IBDW        24              ; u32 its dwords
%define GRA_SPLIT       28              ; u16 0, u16 1: split already
%define GRA_TAIL        32              ; u64 device address of the fence's data
%define GRA_CONT        40              ; u32 1: a segment after the graph's first

%define MAX_IMAGES      4

extern ops_lost
extern pack_images, pack_images_end
extern fam_alloc, fam_dma, fam_submit, fam_wait
extern ops_ctx, ops_short

global enc_init, enc_upload_code, enc_kernel_va, enc_reset, enc_begin, enc_slot
%ifdef OPS_MTP
global enc_end_lanes
%endif
global ops_qmd, ops_qmd_x, enc_end, enc_run, enc_flush, enc_cur_graph
global enc_row_cfg, enc_row_pf, enc_forget, enc_split_at, enc_maybe_split, enc_submit, enc_quiet
global enc_row_op, enc_prof_buf, enc_prof_cap, enc_prof_n, enc_prof_meta

section .text

; enc_init(rsi = staging VA) -> rax 0 | -1: the control page (the fence) in
; coherent system memory, the argument and IB pools in CPU-visible VRAM
enc_init:
    push rbx
    mov [rel g_stage],rsi
    mov edi,1 << 16
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_ctrl],rax
    mov qword [rax],0
    mov edi,MAX_SLOTS * SLOT_BYTES
    mov esi,ALLOC_BARVRAM
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_pool],rax
    mov edi,MAX_SLOTS * IB_SLOT
    mov esi,ALLOC_BARVRAM
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_ibpool],rax
    mov dword [rel g_next],0
    mov qword [rel g_seq],0
    cmp qword [rel enc_prof_buf],0
    je .noprof
    mov edi,MAX_SLOTS * 16              ; end stamps, then segment start stamps
    mov esi,ALLOC_SYS
    call fam_alloc
    test rax,rax
    jz .fail
    mov [rel g_stamps],rax
.noprof:
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret

; enc_upload_code() -> rax 0 | -1: the pack's code images to device memory
enc_upload_code:
    push rbx
    push r12
    sub rsp,8
    lea rbx,[rel pack_images]
    xor r12d,r12d
.img:
    lea rax,[rel pack_images_end]
    cmp rbx,rax
    jae .ok
    cmp r12d,MAX_IMAGES
    jae .fail
    mov rdi,[rbx]
    mov rsi,[rbx+8]
    call .up
    test rax,rax
    jz .fail
    lea rcx,[rel g_img_va]
    mov [rcx+r12*8],rax
    inc r12d
    add rbx,16
    jmp .img
.ok:
    xor eax,eax
    jmp .r
.fail:
    mov rax,-1
.r: add rsp,8
    pop r12
    pop rbx
    ret
; (rdi = start, rsi = end) -> rax = VA or 0: 256-aligned VRAM, staged copies
; (the instruction prefetcher may read past a kernel: 4 KiB of slack)
.up:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    sub r13,rdi
    lea rdi,[r13+4096]
    xor esi,esi
    call fam_alloc
    test rax,rax
    jz .up_r
    mov r14,rax
    xor r15d,r15d
.up_l:
    cmp r15,r13
    jae .up_done
    mov rcx,r13
    sub rcx,r15
    mov eax,16 << 20
    cmp rcx,rax
    cmova rcx,rax
    push rcx
    mov rdi,[rel g_stage]
    lea rsi,[r12+r15]
    rep movsb
    sfence
    pop rdx
    push rdx
    lea rdi,[r14+r15]
    mov rsi,[rel g_stage]
    call fam_dma
    pop rdx
    add r15,rdx
    jmp .up_l
.up_done:
    mov rax,r14
.up_r:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; enc_kernel_va(rdi = CPU address in a code image) -> rax = device VA (0: none)
enc_kernel_va:
    lea rdx,[rel pack_images]
    xor ecx,ecx
.l: lea rax,[rel pack_images_end]
    cmp rdx,rax
    jae .no
    cmp rdi,[rdx]
    jb .n
    cmp rdi,[rdx+8]
    jae .n
    mov rax,rdi
    sub rax,[rdx]
    lea r8,[rel g_img_va]
    add rax,[r8+rcx*8]
    ret
.n: add rdx,16
    inc ecx
    jmp .l
.no:
    xor eax,eax
    ret

enc_reset:
    mov dword [rel g_next],0
    ret

; enc_begin(rdi = graph record, esi = GK_*, edx = 1 dynamic | 0 persistent)
enc_begin:
    mov [rel g_cur],rdi
    mov [rdi+GRA_KIND],esi
    mov [rdi+GRA_DYN],edx
    mov dword [rdi+GRA_N],0
    mov dword [rdi+GRA_SPLIT],0
    mov dword [rdi+GRA_CONT],0
    mov eax,DYN_SLOT0
    test edx,edx
    jnz .s
    mov eax,[rel g_next]
.s: mov [rdi+GRA_SLOT0],eax
    mov [rel g_cur_next],eax
    ret

; enc_slot(edi = count) -> rax = host slot of the first (0: out of slots)
enc_slot:
    mov rcx,[rel g_cur]
    mov eax,[rel g_cur_next]
    lea edx,[rax+rdi]
    cmp dword [rcx+GRA_DYN],0
    jne .dyn
    cmp edx,DYN_SLOT0
    ja .full
    jmp .ok
.dyn:
    cmp edx,MAX_SLOTS
    ja .full
.ok:
    mov [rel g_cur_next],edx
    add [rcx+GRA_N],edi
    imul rax,rax,SLOT_BYTES
    lea rcx,[rel g_host]
    add rax,rcx
    ret
.full:
    xor eax,eax
    ret

; ops_qmd(rdi = slot, rsi = kernel descriptor (CPU address), edx = registers
; (unused: the descriptor's rsrc1 has them), ecx = LDS bytes, r8d = threads)
; -> rax 0 | -1 (a kernel that no image has: ops_short 6 fails the call, also
; where a row's further launch is asked for): the launch record, grid (1, 1, 1). ops_qmd_x: the same
; (the NVIDIA encoder's carveout and prefetch, r9d / r10d, mean nothing here)
ops_qmd:
ops_qmd_x:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13d,ecx
    mov r14d,r8d
    mov rdi,rsi
    call enc_kernel_va
    test rax,rax
    jz .bad
    mov [rbx+LR_KD],rax
    mov [rbx+LR_KCPU],r12
    add rax,[r12+KD_ENTRY]
    mov [rbx+LR_PGM],rax
    mov dword [rbx+LR_GX],1
    mov dword [rbx+LR_GY],1
    mov dword [rbx+LR_GZ],1
    mov [rbx+LR_BLOCK],r14d
    mov eax,[r12+KD_GROUP]
    cmp eax,r13d
    cmovb eax,r13d
    mov [rbx+LR_LDS],eax
    mov eax,[r12+KD_RSRC1]
    mov [rbx+LR_RSRC1],eax
    mov eax,[r12+KD_RSRC2]
    mov [rbx+LR_RSRC2],eax
    mov eax,[r12+KD_RSRC3]
    mov [rbx+LR_RSRC3],eax
    mov dword [rbx+LR_FLAGS],0
    mov eax,[rel enc_row_op]
    mov [rbx+LR_OP],eax
    cmp qword [rel g_stamps],0
    je .ok
    ; profiling: the slot's kernel and op for its record
    mov rcx,rbx
    lea rdx,[rel g_host]
    sub rcx,rdx
    shr rcx,10                          ; slot
    mov rdx,[rel enc_prof_buf]
    mov [rdx+rcx*8],r12d
    mov eax,[rel enc_row_op]
    mov [rdx+rcx*8+4],eax
.ok:
    xor eax,eax
    jmp .r
.bad:
    mov dword [rel ops_short],6
    mov rax,-1
.r: pop r14
    pop r13
    pop r12
    pop rbx
    ret

; dev_of(r10 = host address in the slots) -> rax = its device address
dev_of:
    lea rax,[rel g_host]
    neg rax
    add rax,r10
    add rax,[rel g_pool]
    ret

; put(eax): one IB dword at [r11], r11 += 4
%macro PUT 1
    mov dword [r11],%1
    add r11,4
%endmacro

; enc_end() -> rax 0 | -1: the graph's IB written (host), the slots' arguments
; and the IB copied to their device pools
enc_end:
    mov rdi,[rel g_cur]                 ; its launches as they were recorded, a barrier before each that isn't independent
    mov ecx,[rdi+GRA_N]
    mov eax,[rdi+GRA_SLOT0]
    mov esi,eax
    imul rsi,rsi,SLOT_BYTES
    lea rdx,[rel g_host]
    add rsi,rdx
    lea rdi,[rel g_order]
.o: test ecx,ecx
    jz enc_write
    mov edx,[rsi+LR_FLAGS]
    shl edx,31
    or edx,eax
    mov [rdi],edx
    inc eax
    add rsi,SLOT_BYTES
    add rdi,4
    dec ecx
    jmp .o

%ifdef OPS_MTP
; enc_end_lanes(edi = N, esi = copies behind a token, edx = lanes, 2 .. DR_LANES) -> rax 0 | -1 (the lanes are not
; the same launches, or too many): enc_end for a graph of N launches of a first token, the same N of each other one
; on its own buffers, and behind every token but the last a copy per recurrent state (draft.inc).  Launch j of
; all lanes together, with one barrier before them: they read one matrix, which so comes from memory once.  A
; token's keys and values lie where no other lane's launch writes, and the attention that reads them is a later j.
; What goes through a recurrent state (CONV_L2, DELTA) runs lane by lane: the first's, the copy of what
; it left, the second's ..  The copies of a lane are in the order of its operations with a state, one each
%define LE_N        0
%define LE_COPIES   4
%define LE_LANES    8
%define LE_COPY     12                  ; the operation with a state at hand, from 0
enc_end_lanes:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov rbx,[rel g_cur]
    mov [rsp+LE_N],edi
    mov [rsp+LE_COPIES],esi
    mov [rsp+LE_LANES],edx
    mov dword [rsp+LE_COPY],0
    lea eax,[rdx-2]
    cmp eax,DR_LANES - 2
    ja .bad
    lea eax,[rdi+rsi]
    imul eax,edx
    sub eax,esi
    cmp [rbx+GRA_N],eax
    jne .bad
    mov r12d,[rbx+GRA_SLOT0]
    lea r13,[rel g_order]
    xor r14d,r14d                       ; j
.j: cmp r14d,[rsp+LE_N]
    jae .end
    ; launches j .. ebp - 1, of one kind of operation; and every lane has the same kernels
    lea eax,[r12+r14]
    call .rec
    mov r15d,[rcx+LR_OP]
    lea ebp,[r14+1]
.call:
    cmp ebp,[rsp+LE_N]
    jae .called
    lea eax,[r12+rbp]
    call .rec
    cmp [rcx+LR_OP],r15d
    jne .called
    inc ebp
    jmp .call
.called:
    mov edx,r14d
.same:
    lea eax,[r12+rdx]
    call .rec
    mov r8,[rcx+LR_PGM]
    mov r9d,1
.s: add eax,[rsp+LE_N]
    call .rec
    cmp [rcx+LR_PGM],r8
    jne .bad
    cmp [rcx+LR_OP],r15b
    jne .bad
    inc r9d
    cmp r9d,[rsp+LE_LANES]
    jb .s
    inc edx
    cmp edx,ebp
    jb .same
    cmp r15b,OP_CONV_L2
    je .state
    cmp r15b,OP_DELTA
    je .state
    ; side by side: launch j of each lane, j + 1 of each ..
.k: xor r9d,r9d
.w: mov eax,r9d
    imul eax,[rsp+LE_N]
    add eax,r14d
    add eax,r12d
    test r9d,r9d
    jnz .nob
    call .rec                           ; (what follows without a barrier in a lane does in all of them)
    mov edx,[rcx+LR_FLAGS]
    shl edx,31
    or eax,edx
    jmp .put
.nob:
    or eax,1 << 31
.put:
    mov [r13],eax
    add r13,4
    inc r9d
    cmp r9d,[rsp+LE_LANES]
    jb .w
    inc r14d
    cmp r14d,ebp
    jb .k
    jmp .j
.state:
    mov eax,[rsp+LE_COPY]
    cmp eax,[rsp+LE_COPIES]
    jae .bad
    xor r9d,r9d                         ; lane by lane
.l: mov edx,r14d
.m: mov eax,r9d
    imul eax,[rsp+LE_N]
    add eax,edx
    add eax,r12d
    mov [r13],eax
    add r13,4
    inc edx
    cmp edx,ebp
    jb .m
    inc r9d
    cmp r9d,[rsp+LE_LANES]
    jae .ld
    lea eax,[r9-1]                      ; the copy behind it
    imul eax,[rsp+LE_COPIES]
    add eax,[rsp+LE_COPY]
    mov ecx,[rsp+LE_N]
    imul ecx,[rsp+LE_LANES]
    add eax,ecx
    add eax,r12d
    mov [r13],eax
    add r13,4
    jmp .l
.ld:
    inc dword [rsp+LE_COPY]
    mov r14d,ebp
    jmp .j
.end:
    mov eax,[rsp+LE_COPY]
    cmp eax,[rsp+LE_COPIES]
    jne .bad
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    jmp enc_write
.bad:
    mov rax,-1
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.rec:                                   ; eax = a slot -> rcx its launch record
    mov ecx,eax
    imul rcx,rcx,SLOT_BYTES
    lea r11,[rel g_host]
    add rcx,r11
    ret
%endif

; enc_write() -> rax 0 | -1: the launches in g_order's order: a slot each, bit 31: no barrier before it
enc_write:
    cmp dword [rel ops_lost],0          ; (the GPU may still read that memory: enc_submit, too)
    je .go
    mov rax,-1
    ret
.go:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx,[rel g_cur]
    mov eax,[rbx+GRA_N]
    test eax,eax
    jz .ok
    cmp dword [rbx+GRA_DYN],0
    jne .pos
    mov eax,[rel g_cur_next]
    mov [rel g_next],eax
.pos:
    mov r12d,[rbx+GRA_SLOT0]
    mov eax,r12d
    imul rax,rax,IB_SLOT
    lea r11,[rel g_ib]
    add r11,rax                         ; the IB (host)
    mov r15,r11
    ; prologue: what ran before is done; the caches see what the host wrote
    PUT PKT3(OP_EVENT_WRITE, 0)
    PUT CS_PARTIAL_FLUSH
    PUT PKT3(OP_ACQUIRE_MEM, 6)
    PUT 0
    PUT 0xffffffff
    PUT 0xffffff
    PUT 0
    PUT 0
    PUT 0xA
    PUT GCR_FULL
    PUT PKT3(OP_SET_SH_REG, 3)
    PUT SH(R_START_X)
    PUT 0
    PUT 0
    PUT 0
    PUT PKT3(OP_SET_SH_REG, 1)
    PUT SH(R_TMPRING)
    PUT 0
    PUT PKT3(OP_SET_SH_REG, 1)
    PUT SH(R_RESLIMITS)
    PUT 0
    cmp qword [rel g_stamps],0
    je .noseg
    ; profiling: the moment the first launch may start
    mov eax,r12d
    lea rax,[rax*8+MAX_SLOTS*8]
    add rax,[rel g_stamps]
    call put_ts
.noseg:
    ; the launches
    mov r13d,[rbx+GRA_N]
    xor ecx,ecx                         ; index
.l:
    lea rax,[rel g_order]
    mov ebp,[rax+rcx*4]
    mov eax,ebp
    btr eax,31
    imul rax,rax,SLOT_BYTES
    lea r14,[rel g_host]
    add r14,rax                         ; its slot
    test ecx,ecx
    jz .nob                             ; the prologue's flush serves the first
    bt ebp,31
    jc .nob
    PUT PKT3(OP_EVENT_WRITE, 0)
    PUT CS_PARTIAL_FLUSH
    PUT PKT3(OP_ACQUIRE_MEM, 6)
    PUT 0
    PUT 0xffffffff
    PUT 0xffffff
    PUT 0
    PUT 0
    PUT 0xA
    PUT GCR_LAUNCH
.nob:
    PUT PKT3(OP_SET_SH_REG, 2)
    PUT SH(R_PGM_LO)
    mov rax,[r14+LR_PGM]
    shr rax,8
    PUT eax
    shr rax,32
    PUT eax
    PUT PKT3(OP_SET_SH_REG, 2)
    PUT SH(R_RSRC1)
    mov eax,[r14+LR_RSRC1]
    PUT eax
    mov eax,[r14+LR_LDS]                ; LDS_SIZE (bits 23:15): 512-byte blocks
    add eax,511
    shr eax,9
    shl eax,15
    or eax,[r14+LR_RSRC2]
    PUT eax
    PUT PKT3(OP_SET_SH_REG, 1)
    PUT SH(R_RSRC3)
    mov eax,[r14+LR_RSRC3]
    PUT eax
    PUT PKT3(OP_SET_SH_REG, 3)
    PUT SH(R_NUM_THREAD_X)
    mov eax,[r14+LR_BLOCK]
    PUT eax
    PUT 1
    PUT 1
    PUT PKT3(OP_SET_SH_REG, 2)
    PUT SH(R_USER_DATA_0)
    lea r10,[r14+256]
    call dev_of
    PUT eax
    shr rax,32
    PUT eax
    PUT PKT3(OP_DISPATCH, 3)
    mov eax,[r14+LR_GX]
    PUT eax
    mov eax,[r14+LR_GY]
    PUT eax
    mov eax,[r14+LR_GZ]
    PUT eax
    PUT INITIATOR
    cmp qword [rel g_stamps],0
    je .nots
    ; profiling: the launch's end
    PUT PKT3(OP_EVENT_WRITE, 0)
    PUT CS_PARTIAL_FLUSH
    mov eax,ebp
    btr eax,31
    shl rax,3
    add rax,[rel g_stamps]
    call put_ts
.nots:
    inc ecx
    cmp ecx,r13d
    jb .l
    ; epilogue: the fence (its value patched at each submit)
    PUT PKT3(OP_RELEASE_MEM, 6)
    PUT REL_DW1
    PUT REL_DW2
    mov rax,[rel g_ctrl]
    PUT eax
    shr rax,32
    PUT eax
    mov rax,r11
    sub rax,r15                         ; the data's offset in the IB
    PUT 0
    PUT 0
    PUT 0
    ; the IB's device address and length
    mov edx,r12d
    imul rdx,rdx,IB_SLOT
    mov rcx,[rel g_ibpool]
    add rcx,rdx
    mov [rbx+GRA_ROOT],rcx
    add rax,rcx
    mov [rbx+GRA_TAIL],rax
    mov rax,r11
    sub rax,r15
    shr eax,2
    mov [rbx+GRA_IBDW],eax
    ; the arguments, then the IB, to the device
    mov eax,r12d
    imul rax,rax,SLOT_BYTES
    lea r10,[rel g_host]
    add r10,rax
    call dev_of
    mov rdi,rax
    mov rsi,r10
    mov edx,[rbx+GRA_N]
    shl rdx,10
    call stream
    mov rdi,[rbx+GRA_ROOT]
    mov rsi,r15
    mov edx,[rbx+GRA_IBDW]
    shl edx,2
    call stream
.ok:
    xor eax,eax
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; stream(rdi = dst, rsi = src, rdx = bytes): write-combined copy
stream:
    mov rcx,rdx
    shr rcx,6
    jz .t
.l: movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .l
.t: mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret

; put_ts(rax = device address, r11 = IB): a RELEASE_MEM of the GPU's
; timestamp to the address once what came before is done
put_ts:
    PUT PKT3(OP_RELEASE_MEM, 6)
    PUT TS_DW1
    PUT TS_DW2
    PUT eax
    shr rax,32
    PUT eax
    PUT 0
    PUT 0
    PUT 0
    ret

; enc_submit(rdi = graph): its fence value patched, its IB to the queue.
; Does not wait.
enc_submit:
    cmp dword [rel ops_lost],0
    je .go
    ret
.go:
    cmp dword [rdi+GRA_N],0
    je .r
    mov rsi,[rel g_stamps]
    test rsi,rsi
    jz .np
    ; profiling: the segment's stamps cleared (prof_collect waits for its last)
    push rdi
    mov eax,[rdi+GRA_SLOT0]
    mov ecx,[rdi+GRA_N]
    lea rdi,[rsi+rax*8]
    xor eax,eax
    rep stosq
    sfence
    pop rdi
.np:
    inc qword [rel g_seq]
    mov rax,[rdi+GRA_TAIL]
    mov rcx,[rel g_seq]
    mov [rax],rcx
    sfence
    mov esi,[rdi+GRA_IBDW]
    mov rdi,[rdi+GRA_ROOT]
    jmp fam_submit
.r: ret

; enc_run(rdi = graph) -> eax 1 done | 0 timeout: submit, then wait for its
; fence (and so for every segment before it)
enc_run:
    cmp qword [rel g_stamps],0
    jne .prof
    call enc_submit
    mov rdi,[rel g_ctrl]
    mov rsi,[rel g_seq]
    jmp fam_wait
.prof:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    call enc_submit
    mov rdi,[rel g_ctrl]
    mov rsi,[rel g_seq]
    call fam_wait
    mov r12d,eax
    mov rdi,rbx
    call prof_collect
    mov eax,r12d
    add rsp,8
    pop r12
    pop rbx
    ret

; prof_collect(rdi = graph): a record per launch of its last run to the
; host's buffer (as long as it has room); a launch's time runs from the
; end of the launch before it in its segment (or the segment's start) to
; its end, in ns (the stamps count the 100 MHz reference clock)
prof_collect:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx,rdi
    mov eax,[rbx+GRA_N]
    test eax,eax
    jz .r
    mov r12d,[rbx+GRA_SLOT0]            ; the last segment's first slot
    lea r13d,[r12+rax]                  ; end
    mov r14d,r12d                       ; the graph's first slot
    cmp dword [rbx+GRA_DYN],0
    je .first
    cmp dword [rbx+GRA_CONT],0
    je .first
    mov r14d,DYN_SLOT0
.first:
    mov r15,[rel g_stamps]
    lea eax,[r13-1]
    mov ecx,1 << 24
.spin:
    cmp qword [r15+rax*8],0
    jne .go
    pause
    dec ecx
    jnz .spin
.go:
    mov ebp,[rbx+GRA_KIND]
    mov eax,[rbx+GRA_DYN]
    and eax,1
    shl eax,1
    or ebp,eax                          ; graph byte
    mov r8,[rel enc_prof_buf]
    mov r9d,r14d                        ; slot
.l: cmp r9d,r13d
    jae .done
    mov rax,[rel enc_prof_n]
    cmp rax,[rel enc_prof_cap]
    jae .done
    shl rax,4
    lea r10,[r8+rax+PROF_META]          ; the record
    mov r11,[r15+r9*8]                  ; end
    xor edx,edx
    cmp r9d,r14d
    je .seg
    cmp r9d,r12d
    je .seg
    mov rcx,[r15+r9*8-8]                ; the launch before it ended
    jmp .dur
.seg:
    mov rcx,[r15+r9*8+MAX_SLOTS*8]
    mov edx,1
.dur:
    sub r11,rcx
    jae .pos
    xor r11d,r11d
.pos:
    imul r11,r11,10                     ; ns
    mov ecx,0xffffffff
    cmp r11,rcx
    cmova r11,rcx
    mov eax,[r8+r9*8]
    mov [r10],eax
    mov eax,[r8+r9*8+4]
    mov [r10+4],ax
    mov [r10+6],bpl
    mov [r10+7],dl
    mov [r10+8],r11d
    mov eax,[rel g_prof_run]
    mov [r10+12],eax
    inc qword [rel enc_prof_n]
    inc r9d
    jmp .l
.done:
    inc dword [rel g_prof_run]
.r: pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; enc_forget(): the slots as they were at the start: a launch has only as many arguments as its kernel takes, and behind them stands what
; the graph before had there (prompt_check.inc records many that never run).  When none is recorded that still counts
enc_forget:
    lea rdi,[rel g_host]
    mov ecx,MAX_SLOTS * SLOT_BYTES / 8
    xor eax,eax
    rep stosq
    ret

; enc_quiet() -> eax 1 | 0: everything that was submitted has ended (a segment of a graph that could not be made whole, too)
enc_quiet:
    mov rdi,[rel g_ctrl]
    test rdi,rdi
    jz .y
    mov rsi,[rel g_seq]
    cmp [rdi],rsi
    jb fam_wait
.y: mov eax,1
    ret

; enc_maybe_split(): a dynamic graph holding enc_split_at launches (and not
; split yet) goes to the GPU as a segment of its own; recording goes on into
; a second segment (its own IB, which begins with a flush)
enc_maybe_split:
    mov eax,[rel enc_split_at]
    test eax,eax
    jz .r
    mov rcx,[rel g_cur]
    cmp dword [rcx+GRA_DYN],0
    je .r
    cmp word [rcx+GRA_SPLIT+2],0
    jne .r
    cmp [rcx+GRA_N],eax
    jb .r
    push rbx
    mov rbx,rcx
    mov word [rbx+GRA_SPLIT+2],1
    call enc_end
    test rax,rax
    jnz .no
    mov rdi,rbx
    call enc_submit
    mov eax,[rel g_cur_next]
    mov [rbx+GRA_SLOT0],eax
    mov dword [rbx+GRA_N],0
    mov dword [rbx+GRA_CONT],1
    pop rbx
.r: xor eax,eax
    ret
.no:                                    ; (it isn't laid out: not submitted)
    pop rbx
    mov eax,-1
    ret

; enc_flush() -> eax 1 | 0: every cache invalidated after the code is
; written: an IB of a full acquire and the fence
enc_flush:
    mov r11,[rel g_ctrl]
    add r11,0x1000
    mov r8,r11
    PUT PKT3(OP_ACQUIRE_MEM, 6)
    PUT 0
    PUT 0xffffffff
    PUT 0xffffff
    PUT 0
    PUT 0
    PUT 0xA
    PUT GCR_FULL
    inc qword [rel g_seq]
    PUT PKT3(OP_RELEASE_MEM, 6)
    PUT REL_DW1
    PUT REL_DW2
    mov rax,[rel g_ctrl]
    PUT eax
    shr rax,32
    PUT eax
    mov rax,[rel g_seq]
    PUT eax
    shr rax,32
    PUT eax
    PUT 0
    sfence
    mov rdi,r8
    mov esi,16
    call fam_submit
    mov rdi,[rel g_ctrl]
    mov rsi,[rel g_seq]
    jmp fam_wait

enc_cur_graph:
    mov rax,[rel g_cur]
    ret

section .data
align 4
enc_split_at:   dd 24
enc_row_cfg:    dd 0
enc_row_pf:     dd 0
enc_row_op:     dd 0
align 8
enc_prof_meta:  dq PROF_META            ; the host's buffer: where its records begin

section .bss
alignb 8
enc_prof_buf:   resq 1                  ; the host's profile buffer (0: no profiling)
enc_prof_cap:   resq 1                  ; its records
enc_prof_n:     resq 1                  ; records written
g_stamps:       resq 1                  ; the stamps (device; 0: no profiling)
g_prof_run:     resd 1
alignb 64
g_host:         resb MAX_SLOTS * SLOT_BYTES
alignb 64
g_ib:           resb MAX_SLOTS * IB_SLOT
alignb 4
g_order:        resd MAX_SLOTS          ; enc_write's
alignb 8
g_cur:          resq 1
g_img_va:       resq MAX_IMAGES
g_ctrl:         resq 1
g_pool:         resq 1
g_ibpool:       resq 1
g_stage:        resq 1
g_seq:          resq 1
g_next:         resd 1
g_cur_next:     resd 1
