; ============================================================================
; min.asm -- the image without a network (make baremetal-min-x86, BMX_NET=no):
; what the rest of the platform and the engine ask of the files that are left
; out of the link: network cards and PCI, TCP/IP, HTTP and the API, instance
; metadata, receipts and attestation, and the grammar code of JSON answers.
; net_start() says that there is no network, so main.asm goes to the console.
; What only a server calls stops the machine here (NEVER).
; The counterpart of aarch64/baremetal/platform/min.s.
; ============================================================================

%include "bm.inc"

extern kputs, g_cfg

section .text
global net_start, plat_date, jg_vocab, jg_find_token, rule_template, pci_quiet, st_load, st_size

; net_start() -> rax = 1: no network
net_start:
    sub     rsp, 8
    KPUTS   `net: this image is built without a network\n`
    mov     eax, 1
    add     rsp, 8
    ret

; st_load() -> rax = 0, or the message where LLM.CFG has steer= or steering=1: only a server steers
st_load:
    xor     eax, eax
    lea     rcx, [rel s_no_steer]
    cmp     qword [rel g_cfg + CFG_STEER], 0
    cmovne  rax, rcx
    mov     rdx, [rel g_cfg + CFG_STEERING]
    test    rdx, rdx
    jz      .r
    cmp     word [rdx], '0'
    cmovne  rax, rcx
.r: ret

; st_size() -> rax = 0: no request is steered (the engine asks for each)
st_size:
    xor     eax, eax
    ret

; pci_quiet(), before a restart: no file of this image turns a device on
pci_quiet:
    ret

; jg_vocab(..) -> rax = -1: no grammar; the engine then refuses the request
jg_vocab:
    mov     rax, -1
rule_template:                          ; (rdi = the file's chat template, rsi = bytes): nobody asks for functions here
    ret

; what a server alone calls: an undefined instruction, which kernel.asm reports
%macro NEVER 1-*
%rep %0
global %1
%1:
%rotate 1
%endrep
    ud2
%endmacro
    NEVER   md_token, tcp_cap_note, keep_note, http_serve, st_block
    NEVER   ob_s, ob_c, ob_u, nic_json, tools_render, rule_program
    NEVER   jg_new, jg_compile, jg_maskbuf, jg_mask, jg_check, jg_accept, jg_events, jg_notes

%include "date.inc"
%include "jgfind.inc"

section .rodata
s_no_steer:     db "error: steer= in LLM.CFG: an image without a network has no steering", 10, 0
section .bss
alignb 8
global g_st_pack, g_st_taken
g_st_pack:      resq 1
g_st_taken:     resq 1
global g_md_wd, g_md_wd_set
g_md_wd:        resq 1                  ; the user data's TIE_WATCHDOG: there is none
g_md_wd_set:    resq 1
