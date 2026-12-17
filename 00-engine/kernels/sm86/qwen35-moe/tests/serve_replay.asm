; Run the real pipe protocol and tokenizer. Emit the encoder count and
; prefill IDs on stderr instead of executing a GPU graph.
bits 64
default rel
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
%include "gguf_qwen35.asm"
%include "host_tokenizer.asm"
section .data
max_seq: dq 65536
%ifdef ABI_AHEAD
mtp_ready: db 0
ctrl: dq 0
state_va: dq mock_state
sequence: dq 0
completed: dq 0
mock_state: dq 0,0
%endif
section .bss
vocab: resq 1
position: resq 1
temperature: resd 1
sample_history: resd 65536
calls: resq 1

section .text
global _start
_start:
    mov rdi,[rsp+16]
    call gg_open
    call tokenizer_init
    jmp serve_abi_loop

counted_encode:
    inc qword [calls]
    jmp encode_raw
%define encode_raw counted_encode
%ifdef ABI_AHEAD
; Greedy, non-final replies must have work in flight before
; detokenization. Sampled and final pieces must not.
check_piece:
    xor ecx,ecx
    cmp dword [abi_use_sample],0
    jne .check
    cmp qword [abi_remaining],1
    seta cl
.check:
    cmp [abi_inflight],cl
    jne fail
    jmp decode_token_piece
%define decode_token_piece check_piece
%endif
%include "serve_abi.inc"

clear_state:
    mov qword [position],0
    ret
prefill_ids:
    mov [position],rdx
    mov edi,2
    mov esi,calls
    mov edx,8
    call sys_write_all
    mov edi,2
    mov esi,text_ids
    mov rdx,[position]
    shl rdx,2
    jmp sys_write_all

init_sampling:
    mov dword [sample_history+4],-1
project_head:
flush_graph:
    ret
sample_logits:
    mov eax,[sample_history+4]
    ret
greedy_head:
    mov eax,[text_ids]
    ret
decode_step_and_head:
    inc qword [position]
%ifdef ABI_AHEAD
    cmp byte [abi_inflight],1
    jne fail
    inc qword [sequence]
    mov eax,88                     ; stale until the completion fence
    ret
gpu_wait_u64:
    cmp byte [abi_inflight],1
    jne fail
    cmp rsi,[sequence]
    jne fail
    inc qword [completed]
    cmp rsi,[completed]
    jne fail
    mov dword [mock_state+12],32
%endif
    mov eax,32
    ret
fail:
fatal:
    mov edi,1
    jmp exit
success:
%ifdef ABI_AHEAD
    cmp byte [abi_inflight],0
    jne fail
    ; NEXT, CANCEL and EOF must each wait for their own submission.
    cmp qword [completed],3
    jne fail
%endif
    xor edi,edi
exit:
    mov eax,231
    syscall
