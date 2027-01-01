; ============================================================================
; scripts/gpu/slots_fits.asm -- what sl_step (gpu/bm/runtime/ops/slots.inc) refuses, without a model or a GPU: linked
; ahead of tieops' own main by test_slots.sh, with prog.asm built -DSL_FITS.  test_slots.py --fits writes the cases
; and says what each has to give.
;
; In: cases of 59 dwords: writers, sl_pc_n, sl_pc_slot, sl_n, sl_cur, g_pos, g_max_seq, OC_MAX_CHUNK,
; sl_pc_end, a request for sl_select, sl_row[16], sl_pos[16], vocab, sl_tok[16].  Out: two dwords a case.  The pass: 1 it fits; 0 it is refused, and sl_step said so (-1, ops_failed) and
; wrote none of the pass; 2 one of these is not so.  sl_select: 1 the request is at hand; 0 it is refused, said so, and the one
; at hand stays, with its position; 2 neither
; ============================================================================
bits 64
default rel
%include "ops.inc"
%define CASE            236
%define PASS_IDS        512

extern sl_fits, sl_step, sl_select, sl_pc_end, sl_pos, sl_cur, sl_who, sl_ids, sl_sig, sl_n, sl_row, sl_tok, sl_pc_n, sl_pc_slot, sl_pc_ids
extern vocab, g_prog, pfx_ring, g_chunk_max, g_pos, g_max_seq, ops_ctx, ops_failed, g_env
global _start

section .bss
alignb 16
case:           resb CASE
answer:         resd 2
alignb 16
state:          resb 0x2000
env:            resb 4096
program:        resb 256
ids:            resd 4096

section .text
nothing:
    ret
; same(rdi, ecx = dwords) -> ZF 1: they are all the mark
marks:
    mov eax,0x5a5a5a5a
    repe scasd
    ret
put_marks:
    mov eax,0x5a5a5a5a
    rep stosd
    ret

_start:
    and rsp,-16
    lea rdi,[env]                       ; whatever it is asked for, it does nothing
    lea rax,[nothing]
    mov ecx,512
    rep stosq
    lea rax,[env]
    mov [g_env],rax
    lea rax,[state]
    mov [ops_ctx+OC_STATE],rax
    lea rax,[ids]
    mov [sl_pc_ids],rax
    lea rax,[program]                   ; a model that has nothing but keys and values
    mov [g_prog],rax
    mov qword [pfx_ring],-1
.next:
    xor r12d,r12d
.read:
    xor eax,eax
    xor edi,edi
    lea rsi,[case]
    add rsi,r12
    mov edx,CASE
    sub edx,r12d
    syscall
    test rax,rax
    jle .end
    add r12,rax
    cmp r12,CASE
    jb .read
    lea rbx,[case]
    mov eax,[rbx+4]
    mov [sl_pc_n],eax
    mov eax,[rbx+8]
    mov [sl_pc_slot],eax
    mov eax,[rbx+12]
    mov [sl_n],eax
    mov eax,[rbx+16]
    mov [sl_cur],eax
    mov eax,[rbx+20]
    mov [g_pos],eax
    mov eax,[rbx+24]
    mov [g_max_seq],rax
    mov eax,[rbx+28]
    mov [ops_ctx+OC_MAX_CHUNK],eax
    mov [g_chunk_max],rax
    mov eax,[rbx+32]
    mov [sl_pc_end],eax
    lea rsi,[rbx+40]
    lea rdi,[sl_row]
    mov ecx,16
    rep movsd
    lea rdi,[sl_pos]
    mov ecx,16
    rep movsd
    lodsd
    mov [vocab],rax
    lea rdi,[sl_tok]
    mov ecx,16
    rep movsd
    mov edi,[rbx]
    call sl_fits
    mov dword [answer],2
    cmp edi,[rbx]                       ; (it keeps edi)
    jne .say
    mov [answer],eax
    test eax,eax
    jnz .say
    lea rdi,[sl_who]
    mov ecx,16
    call put_marks
    lea rdi,[sl_ids]
    mov ecx,PASS_IDS
    call put_marks
    lea rdi,[sl_sig]
    mov ecx,33
    call put_marks
    mov dword [ops_failed],0
    mov edi,[rbx]
    call sl_step
    mov dword [answer],2
    cmp eax,-1
    jne .say
    cmp dword [ops_failed],1
    jne .say
    lea rdi,[sl_who]
    mov ecx,16
    call marks
    jne .say
    lea rdi,[sl_ids]
    mov ecx,PASS_IDS
    call marks
    jne .say
    lea rdi,[sl_sig]
    mov ecx,33
    call marks
    jne .say
    mov dword [answer],0
.say:
    mov dword [ops_failed],0
    mov edi,[rbx+36]
    call sl_select
    mov dword [answer+4],2
    test eax,eax
    jnz .refused
    mov eax,[sl_cur]
    cmp eax,[rbx+36]
    jne .out
    cmp dword [ops_failed],0
    jne .out
    lea rcx,[sl_pos]
    mov ecx,[rcx+rax*4]
    cmp ecx,[g_pos]
    jne .out
    mov dword [answer+4],1
    jmp .out
.refused:
    cmp eax,-1
    jne .out
    cmp dword [ops_failed],1
    jne .out
    mov eax,[sl_cur]
    cmp eax,[rbx+16]
    jne .out
    mov eax,[g_pos]
    cmp eax,[rbx+20]
    jne .out
    mov dword [answer+4],0
.out:
    mov eax,1
    mov edi,1
    lea rsi,[answer]
    mov edx,8
    syscall
    jmp .next
.end:
    xor edi,edi
    test r12,r12
    setnz dil
    mov eax,60
    syscall
