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
        .global jg_vocab, jg_find_token, rule_template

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
        NEVER   md_token, tcp_cap_note, keep_note, http_serve
        NEVER   ob_s, ob_c, ob_u, nic_json, tools_render, rule_program
        NEVER   jg_new, jg_compile, jg_maskbuf, jg_mask, jg_check, jg_accept, jg_events, jg_notes

        .include "date.inc"
        .include "jgfind.inc"

        .bss
        .balign 8
        .global g_att_fail, g_md_wd, g_md_wd_set
g_att_fail:     .quad 0                         // efi.s: no room to measure the model
g_md_wd:        .quad 0                         // the user data's TIE_WATCHDOG: there is none
g_md_wd_set:    .quad 0
