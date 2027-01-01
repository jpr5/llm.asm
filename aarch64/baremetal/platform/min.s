// ============================================================================
// min.s -- the image without a network (make baremetal-min-a64, BM_NET=no):
// what the rest of the platform and the engine ask of the files that are left
// out of the link: network cards, TCP/IP, HTTP and the API, instance metadata,
// receipts and attestation, and the grammar code of JSON answers.
// net_start() says that there is no network, so main.s goes to the console.
// What only a server calls stops the machine here (NEVER).
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .text
        .global net_start, attest_will, attest_efi_cfg, attest_efi_files, plat_date
        .global jg_vocab, jg_find_token, rule_template, st_load, st_size

// net_start() -> x0 = 1: no network
        .type net_start, %function
net_start:
        ENTER
        KPUTS   "net: this image is built without a network\n"
        mov     x0, #1
        LEAVE
        .size net_start, . - net_start

// attest_will() -> x0 = 0: nothing is measured (nitro.s)
attest_will:
        mov     x0, #0
attest_efi_cfg:
attest_efi_files:
        ret

// st_load() -> x0 = 0, or the message where LLM.CFG has steer= or steering=1: only a server steers
st_load:
        ADRL    x9, g_cfg
        ldr     x10, [x9, #CFG_STEERING]
        ldr     x9, [x9, #CFG_STEER]
        ADRL    x0, s_no_steer
        cbnz    x9, 1f
        cbz     x10, 2f
        ldrb    w9, [x10]
        cmp     w9, #'0'
        b.eq    2f
1:      ret
2:      mov     x0, #0
        ret

// st_size() -> x0 = 0: no request is steered (the engine asks for each)
st_size:
        mov     x0, #0
        ret

// jg_vocab(..) -> x0 = -1: no grammar; main.s then refuses the request
jg_vocab:
        mov     x0, #-1
rule_template:                                  // (x0 = the file's chat template, x1 = bytes): nobody asks for functions here
        ret

// what a server alone calls: an undefined instruction, which kernel.s reports
.macro  NEVER names:vararg
        .irp    n, \names
        .global \n
\n:
        .endr
        udf     #0
.endm
        NEVER   md_token, tcp_cap_note, keep_note, http_serve, st_block
        NEVER   ob_s, ob_c, ob_u, nic_json, tools_render, rule_program
        NEVER   jg_new, jg_compile, jg_maskbuf, jg_mask, jg_check, jg_accept, jg_events, jg_notes

        .include "date.inc"
        .include "jgfind.inc"

        .section .rodata
s_no_steer:     .asciz "error: steer= in LLM.CFG: an image without a network has no steering\n"
        .bss
        .balign 8
        .global g_st_pack, g_st_taken
g_st_pack:      .quad 0
g_st_taken:     .quad 0
        .global g_att_fail, g_md_wd, g_md_wd_set
g_att_fail:     .quad 0                         // efi.s: no room to measure the model
g_md_wd:        .quad 0                         // the user data's TIE_WATCHDOG: there is none
g_md_wd_set:    .quad 0
