#!/usr/bin/env python3
"""bmb_gb20x.py DRIVER_DIR [--sim-96g] [--cc RELEASE BLOBS_PY]: upstream's no-OS Blackwell driver for cards of more than 47 GB

Edits a build tree's copy of 00-engine/baremetal/drivers/nvidia_gb20x, never the
files in 00-engine. The driver keeps its page tables in a window of GPU memory:
the arena's, then one 4 KB table for every 512 MB of memory it maps for the
engine. Upstream's bound for the window is what the largest arena needs, 133
pages, which leaves room for about 47 GB beside the usual arena: enough for the
32 GB of an RTX 5090, not for the 96 GB of an RTX PRO 6000, where the engine's
start then fails ("why 5"). The bound is the end of the space instead, the
context buffers behind the window (1 MiB, 256 pages). No address changes.

  --sim-96g  the simulated card has an RTX PRO 6000's memory regions, for the
             test (scripts/gpu/test_gb20x.sh)
Its firmware is the release of gpu/firmware.pins, which RELEASES has under "610".

  --cc       a card in confidential mode (docs/GPU-CC.md, "Without NVIDIA's
             driver"; being built): the first stage and the signature for that
             mode, the session before the first message, sealed messages, and
             the firmware instead of BAR 1. The code is TIE's, in
             gpu/bm/gb20x/cc; here are the places that lead to it. RELEASE is
             595 or 610, NVIDIA's firmware (gpu/firmware-cc-*.pins), BLOBS_PY
             the tree's copy of upstream's tests/bmb_blobs.py.
"""
import os
import re
import sys

TWIN = "%define M2_TWIN (A_PT + (M2_MAX >> 21) * 0x1000) ; largest table window: 127 page tables\n"
WIDE = "%define M2_TWIN (A_CTX - F_PT)            ; the table window's bound: the context buffers\n"
# the regions as GSP-RM gave them on an RTX PRO 6000 Blackwell Server Edition
SIM = (("    dq 0x0,0x7bfffffff,0x0 ", "    dq 0x0,0x17d393ffff,0x0 "),
       ("    dq 0x7c0000000,0x7ffffffff,0x0 ", "    dq 0x17d6780000,0x17e5efffff,0x0 "),
       ("    dq 0x800000000 ", "    dq 0x17e5f00000 "))


# --cc, by file. A pair (from, to, new) of three replaces all from the one to before the other.
CC = {
    "bmb.asm": (
        ("%define NBUF 11\n", "%define D12 11                          ; the session's buffer, shared\n"
         "%define D13 12                          ; a page on its way to or from the card, shared\n%define NBUF 13\n"),
        ("    dq 1                                ; D11 sysmem flush page\n",
         "    dq 1                                ; D11 sysmem flush page\n    dq 2                                ; D12\n    dq 1                                ; D13\n"),
        ("    db ' FLUSH ',0\n", "    db ' FLUSH ',0,' SPDM  ',0,' MOVE  ',0\n"),
        ("    ; WPR2 down at both candidate offsets.\n", "    jnz .fail_wpr2\n    ; HWCFG2",
         "    call cc_mode                        ; (WPR2 can't be read in this mode)\n    test eax,eax\n    jz .fail_hwcfg2\n    ; HWCFG2"),
        ("    cmp ebx,HWCFG2_TARGET_MASK\n    jne .fail_hwcfg2\n",
         "    test ebx,ebx                        ; in this mode it reads 0 before the start, and not that pattern\n    jnz .fail_hwcfg2\n"),
        ("    mov byte [phase],6\n    call b6_lockdown\n",
         "    call cc_session\n    test eax,eax\n    jz x1\n    mov byte [phase],6\n    call b6_lockdown\n"),
        ("    call queue_pop\n", "    call cc_pop\n"),
        ("    dd NV_GSP_FALCON_OS,0,0             ; W7", "    dd NV_GSP_MAILBOX0,CC_MB_REQUEST,0  ; a frame of the session\n"
         "    dd NV_GSP_MAILBOX0,CC_MB_KEYS,0     ; the keys are made\n    dd NV_GSP_MAILBOX1,CC_MB_BYE,0      ; and gone\n    dd NV_GSP_FALCON_OS,0,0             ; W7"),
        ("s_fwsig: db '.fwsignature_gb20x',0", "s_fwsig: db '.fwsignature_cc_gb20x',0"),
        ("puts:\n%ifdef BMB_QUIET\n", "puts:\n    cmp byte [cc_hush],0                ; two lines for each page of the tables: no\n    je .loud\n    ret\n.loud:\n%ifdef BMB_QUIET\n"),
        (".suspend:\n    poll_until chk_unloaded,2000\n", ".suspend:\n    call cc_goodbye\n    poll_until chk_unloaded,2000\n"),
        ('%include "drivers/nvidia_gb20x/bmb_gpu.inc"\n', '%include "gb20x_cc_defs.inc"\n%include "drivers/nvidia_gb20x/bmb_gpu.inc"\n'),
        ('%include "drivers/nvidia_gb20x/bmb_m2.inc"\n', '%include "drivers/nvidia_gb20x/bmb_m2.inc"\n%include "gb20x_cc.inc"\n'),
        ("sys_table: resq 1\n", 'sys_table: resq 1\n%include "gb20x_cc_bss.inc"\n'),
    ),
    "bmb_build.inc": (
        ("%if QUEUE_PREFILL\n    call build_sysinfo\n", "%if 0                                    ; after the session (cc_session)\n    call build_sysinfo\n"),
        ("    call queue_push\n", "    call cc_push\n"),
        ("    mov byte [rdi+80],1                 ; bDmemStack\n",
         "    mov byte [rdi+80],1                 ; bDmemStack\n    mov qword [rdi+32],CC_HEAD          ; queueElementHdrSize: with the tag\n"),
        ("    mov [rdi+48],rax                    ; gspRmParams.bootArgsOffset\n",
         "    mov [rdi+48],rax                    ; gspRmParams.bootArgsOffset\n    mov dword [rdi+56],GSP_DMA_COHERENT ; gspSpdmParams.target\n"
         "    mov dword [rdi],CC_SETTINGS         ; initParams.regkeys\n"
         "    mov rax,[buf_dev+8*D12]\n    mov [rdi+64],rax                    ; gspSpdmParams.payloadBufferOffset\n"
         "    mov dword [rdi+72],CC_FRAME         ; gspSpdmParams.payloadBufferSize\n"),
    ),
    "bmb_rm.inc": (("    call m_clear\n    mov edx,STATIC_BYTES\n", "    call cc_guest\n    call m_clear\n    mov edx,STATIC_BYTES\n"),),
    "bmb_m2.inc": (
        ("    cmp byte [rcx+30],0                         ; bProtected\n    jne .next\n",
         "    cmp byte [rcx+30],0                         ; bProtected: in this mode that is what nobody else reads\n    je .next\n"),
        ("    mov byte [m2_ctx_fb],1\n    xor edi,edi ", "    mov byte [m2_ctx_fb],1\n    call cc_clear\n    test eax,eax\n    jz .fail\n    xor edi,edi "),
        # the tables are made in memory of ours: the arena is shared with the host, who could change one before it is sealed
        ("m2_tables:\n    push rdi\n", "m2_tables:\n    push rdi\n    call cc_tabs_get\n    test eax,eax\n    jnz .tabs\n    pop rdi\n    ret\n.tabs:\n"),
        ("    mov rdi,[m2_host]\n    lea rdx,[rax+A_PD3+M2_PDE_VID]\n", "    mov rdi,[cc_tabs]\n    lea rdx,[rax+A_PD3+M2_PDE_VID]\n"),
        ("    mov rsi,[m2_host]\n    add rsi,rbx\n    mov edx,r12d\n    call fb_page\n", "    mov rsi,[cc_tabs]\n    add rsi,rbx\n    mov edx,r12d\n    call fb_page\n"),
        ("    mov rdx,[m2_host]\n    add rdx,rbx\n    mov rdx,[rdx+r13*8]\n", "    mov rdx,[cc_tabs]\n    add rdx,rbx\n    mov rdx,[rdx+r13*8]\n"),
        ("    jae .bad\n    add rdx,[m2_host]\n    cmp ecx,21\n", "    jae .bad\n    add rdx,[cc_tabs]\n    cmp ecx,21\n"),
        (".page:\n    cmp rbx,[m2_tbytes]\n    jae .done\n", ".page:\n    mov rax,[m2_tbytes]\n    test r12d,r12d                      ; looking again: the arena's, not all of the card's memory\n    cmovz rax,[cc_tab0]\n    cmp rbx,rax\n    jae .done\n"),
        # shared memory for bulk copies at the arena's end, and the card's own memory in the same tables
        ("    mov [m2_size],r13\n", "    mov [cc_stage],r13d\n    add r13,CC_STAGE_BYTES\n    mov [m2_size],r13\n"),
        ("    cmp rdx,A_CTX\n    jb .sys\n", "    cmp rdx,A_CTX\n    jb .sys\n    cmp edx,[cc_stage]\n    jae .sys\n"),
        ("    jb .pte\n    pop rdi\n    mov esi,1\n    jmp m2_vram\n",
         "    jb .pte\n    call cc_tables\n    pop rdi\n    test eax,eax\n    jz .no_tables\n    mov esi,1\n    jmp m2_vram\n.no_tables:\n    ret\n"),
        ("%define M2_GOLD_FIRST 4 ", "%define M2_GOLD_FIRST 3 "),      # its memory in the card, as NVIDIA's driver
        ("    mov edi,NV_WPR2_LO_PFB\n    call gpu_rd32\n    mov r14d,eax\n", "    jmp .out\n.deny:\n", "    call cc_fb_page\n    jmp .out\n.deny:\n"),
        ("\nbar1_phys:\n", "\nbar1_phys:                               ; BAR 1 is closed; the console isn't there\n    mov byte [lg_live],1\n    ret\n"),
        ("    mov byte [m2_step],0x11\n", "    call cc_sec_open\n    test eax,eax\n    jz .fail\n    call cc_copy_open\n    test eax,eax\n    jz .fail\n    mov byte [m2_step],0x11\n"),
        ("    mov byte [m2_step],0x13\n", "    call cc_compute                             ; and not upstream's two, whose queues are in system memory\n"
         "    test eax,eax\n    jz .fail\n    call cc_names\n    mov byte [m2_ok],1\n    jmp .out\n    mov byte [m2_step],0x13\n"),
        ("\nm2_sfb_reg:\n", "\nm2_sfb_reg:                              ; in this mode the fault buffers are the firmware's\n    ret\n"),
    ),
    "gb20x_eh.inc": (("    cmp byte [rax+30],0\n    jne .next\n", "    cmp byte [rax+30],0                 ; protected, as in m2_fb_pick\n    je .next\n"),),
    "bmb_gpu.inc": (("    cmp esi,[m2_tok_e]\n    je .hit\n", "    cmp esi,[m2_tok_e]\n    je .hit\n    cmp esi,[cc_tok_s]\n    je .hit\n    cmp esi,[cc_tok_a]\n    je .hit\n"),),
    "bmb_sim_data.inc": (("sim_hwcfg2: dd HWCFG2_TARGET_MASK\n", "sim_hwcfg2: dd 0\n"),
        ("    db 1,1,0                            ; supportCompressed, supportISO, bProtected\n", "    db 1,1,1\n"),
        ("    dq 0x7c0000000,0x7ffffffff,0x0      ; region 1: protected (WPR)\n", "    dq 0x7c0000000,0x7ffffffff,0x40000000 ; the firmware's\n"),
        ("sim_di:\n    dd 3,0\n", "sim_di:\n    dd 5,0\n    sim_di_entry CC_RM_SEC,5,'SEC2'\n    sim_di_entry SIM_CE,6,'CE2'\n"),),
    "bmb_sim.inc": (
        ("    sim_reg NV_PMC_BOOT_42,sim_h_boot\n", "    sim_reg NV_PMC_BOOT_42,sim_h_boot\n    sim_reg CC_REG_MODE,sim_h_ccmode\n"),
        ("    mov dword [sim_hwcfg2],HWCFG2_LOCKDOWN\n    mov dword [sim_state],2\n",
         "    mov dword [sim_hwcfg2],HWCFG2_LOCKDOWN\n    mov dword [sim_state],4             ; the session first\n    call sim_cc_up\n"),
        ("    sim_reg NV_GSP_MAILBOX1,sim_h_mb1\n", "    sim_reg NV_GSP_MAILBOX1,sim_h_ccmb1\n"),
        ("    mov dword [sim_mb0],MAILBOX0_UNLOADED\n", "    mov dword [sim_cc_mb1],CC_MB_GONE\n", 2),
        ("    cmp edi,NV_GSP_FALCON_OS\n    je .falcon_os\n", "    cmp edi,NV_GSP_MAILBOX0\n    je .ccmb\n    cmp edi,NV_GSP_MAILBOX1\n    je .ccmb1\n    cmp edi,NV_GSP_FALCON_OS\n    je .falcon_os\n"),
        (".falcon_os:\n", ".ccmb:\n    call sim_cc_mb0\n    jmp .out\n.ccmb1:\n    mov dword [sim_mb0],MAILBOX0_UNLOADED\n    jmp .out\n.falcon_os:\n"),
        ("    cmp eax,M_CMD_DI\n    je .di\n", "    cmp eax,M_CMD_DI\n    je .di\n    cmp eax,CC_CMD_MEMORY\n    je .ccmem\n    cmp eax,CC_CMD_SPDM\n    je .ccspdm\n"),
        (".name:\n    lea rsi,[sim_static+M_STATIC_NAME]\n", ".ccmem:\n    call sim_cc_memory\n    jmp .ctl_echo\n.ccspdm:\n    call sim_cc_spdm\n    jmp .ctl_echo\n.name:\n    lea rsi,[sim_static+M_STATIC_NAME]\n"),
        ("    cmp eax,RPC_FN_FREE\n    je .free\n", "    cmp eax,RPC_FN_FREE\n    je .free\n    cmp eax,CC_FN_GUEST\n    je .guest\n"),
        (".free_echo:\n", ".guest:\n    cmp dword [sim_body],CC_VGX_MAJOR\n    jne .free_echo\n    cmp dword [sim_body+24],CC_FW_IS\n    jne .free_echo\n    mov ecx,CC_FN_GUEST\n    jmp .echo\n.free_echo:\n"),
        ("    call queue_pop\n", "    call sim_cc_pop\n", 2),
        ("    call queue_push\n", "    call sim_cc_push\n"),
        ("%define SIM_MAXCH 4\n", "%define SIM_MAXCH 8\n"),
        ("%define SIM_MAXOBJ 16 ", "%define SIM_MAXOBJ 24 "),
        ("\nsim_m2_gpfifo_ok:\n", "\nsim_m2_gpfifo_ok:\n    cmp dword [sim_body+M_ALLOC_HDR+CH_ENGINE],CC_ENG_SEC\n    je sim_cc_chan\n    cmp dword [sim_body+M_ALLOC_HDR+CH_ENGINE],SIM_CE\n    je sim_cc_cchan\n    cmp dword [sim_body+4],M2_H_TSG\n    je sim_cc_gchan\n"),
        ("\nsim_m2_control:\n    mov eax,[sim_body+8]\n", "\nsim_m2_control:\n    mov eax,[sim_body+8]\n    cmp eax,CC_CMD_READY\n    je sim_cc_ready\n"
         "    cmp eax,CC_CMD_MASKS\n    je sim_cc_masks\n    cmp eax,M2_CMD_PROMOTE\n    jne .cc_other\n    cmp dword [sim_body+M_CTL_HDR+PR_OBJECT],CC_H_SCH\n    je sim_cc_ctx\n.cc_other:\n    cmp eax,CC_CMD_KEYS\n    je sim_cc_keys\n    cmp dword [sim_body+4],CC_H_SGROUP\n    je sim_cc_sched\n    cmp dword [sim_body+4],CC_H_AGROUP\n    je sim_cc_sched\n    cmp eax,CC_CMD_CE\n    je sim_cc_caps\n    cmp eax,CC_CMD_CEMAP\n    je sim_cc_cemap\n    cmp eax,CC_CMD_CEDB\n    je sim_cc_fine\n"),
        ("    mov eax,esi\n    and eax,0xffff0000\n", "    mov eax,esi\n    and eax,0xffff0000\n    cmp eax,(1 << 30) | (5 << 16)\n    je sim_cc_db\n    cmp eax,(1 << 30) | (6 << 16)\n    je sim_cc_cdb\n    cmp eax,(1 << 30) | (SIM_RL_GR << 16)\n    je sim_cc_gdb\n"),
    ),
}
# In this mode NVIDIA's driver takes both stages from other arrays (kernel_gsp_gb100.c,
# kgspGetGspRmBootUcodeStorage_GB100), and a real card was seen to start with these.
CC_BLOBS = (('BOOT = "GspRmBoot_GB202"\n', 'BOOT = "ConcatenatedFMC_GB202"\nDESC = "ConcatenatedFMCDesc_GB202"\n'),
            ('sources = {FMC: bindata(tree, FMC), BOOT: bindata(tree, BOOT)}', 'sources = {a: bindata(tree, a) for a in (FMC, BOOT, DESC)}'),
            ('(BOOT, "UCODE_DESC_PROD"), 92, "6f4ecedadb0a7da00feb59a6d8bff7cc428cdfe32ba9b455c067a9393f4c0c91"',
             '(DESC, "UCODE_DESC_PROD"), 92, "bbdabd5a7c8336526e073cd3405958c87e6402eb6ba02fcb23619a955430b90f"'),
            ('FMC = "GspRmFmcGfwProdSigned_GB202"\n', 'FMC = "GspRmCcFmcGfwProdSigned_GB202"\n'),
            ('b"\\x00.fwimage\\x00.fwversion\\x00.fwsignature_gb20x\\x00.shstrtab\\x00"', 'b"\\x00.fwimage\\x00.fwversion\\x00.fwsignature_cc_gb20x\\x00.shstrtab\\x00"'),
            ('shstr.index(b".fwsignature_gb20x")', 'shstr.index(b".fwsignature_cc_gb20x")'))

# What differs between the releases of NVIDIA's firmware (gpu/firmware-cc-*.pins), beside
# gb20x_cc_defs.inc. All of it is in the headers and generated files of the open kernel module.
RELEASES = {
    "610": {
        "name": "610.57.04",
        "gsp": (84310168, "c0156954f3e048d56011524e0c2ae2881bb6db8173b53f9b2f4eb94197f02999"), "fwimage": 84258816,
        "fmc": ("c005bcbb351c4565e8f86132901f57a790921f323dadbfc989b428f731a94bfb",
                "54513d05bb07447066220ea915524f10bb3edddf940dc0a6ff844c4812aedb6b",
                "d3d0eb1b5afa38e1988aa2f050644c3d9a711e9d536aa1fc370d9db9424659ed"),
        "boot": "a5d9f6656e525d6f247ac43ef72a2a238ca211a96a65c0acf20fc923f9a2b6cf",
        "numbers": {},
    },
    "595": {
        "name": "595.112.07",
        "gsp": (72849392, "310b65a49442dacf42b6820246c321d948f1e74a21ec7d73eccb7ed164920373"), "fwimage": 72806400,
        "fmc": ("bd7a8fb3262d768077f9179919c19c0de2c117f9041be3d7a83667b553da1d71",
                "f6ce3150b899681b16f2d5e8f474719b523fb85a2ae3b5272cf087fed4645bf3",
                "c3e29be697f472c737fcefdde9b766118531595513ad3a3c89c14f1e7c244663"),
        "boot": "0ee0596fad2e6879e13ffbc9f8d192364c0fa91e68de92349389296ea878947d",
        "numbers": {
            "bmb_version.inc": {
                "PMU_RESERVED": ("0x19A0000", "0x1920000"),         # pmu/kern_pmu.c: 0x900000 + 0x1000000 + 0x1000, to 128 KiB
                "FRTS_VIDMEM_OFFSET": ("0x1BC0000", "0x1B40000"),   # and 0x220000 more
                "RMARGS_BYTES": ("152", "136"),                     # gsp_init_args.h: no bindataArgs at the end
            },
            "bmb_m2.inc": {                                         # alloc_channel.h: no hHandleVASpace, so all after it is 8 lower
                "CH_BYTES": ("376", "368"), "CH_USERD_OFF": ("72", "64"), "CH_ENGINE": ("136", "128"), "CH_CID": ("140", "132"),
                "CH_INST": ("152", "144"), "CH_USERD": ("176", "168"), "CH_RAMFC": ("200", "192"), "CH_MTHD": ("224", "216"),
                "CH_IFLAGS": ("252", "244"),
            },
            "../nvidia_ga10x/r610_structs.inc": {                   # gsp_static_config.h: no VBIOS revisions, no bIsCxlDevice
                "ARGS_BYTES": ("152", "136"), "SYSTEM_BYTES": ("952", "944"), "STATIC_BYTES": ("1600", "1592"), "CHANNEL_BYTES": ("376", "368"),
                "STATIC_CLIENT": ("1544", "1536"), "STATIC_DEVICE": ("1548", "1540"), "STATIC_SUBDEVICE": ("1552", "1544"),
                "STATIC_WPR_LAYOUT": ("1576", "1568"),
            },
        },
    },
}


def firmware(r):
    """-> what to change in bmb_version.inc, and in bmb_blobs.py, for another release's GSP-RM"""
    return [("%define FW_NAME '610.43.02'\n", "%%define FW_NAME '%s'\n" % r["name"]),
            ('"610.43.02",0', '"%s",0' % r["name"]),
            ("%define FW_VERSION_BYTES 10 ", "%%define FW_VERSION_BYTES %d " % (len(r["name"]) + 1)),
            ("%define GSP_ELF_BYTES 84277400\n", "%%define GSP_ELF_BYTES %d\n" % r["gsp"][0]),
            ("%define FWIMAGE_BYTES 84226048 ", "%%define FWIMAGE_BYTES %d " % r["fwimage"])], [
            ('84277400, "00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce"', '%d, "%s"' % r["gsp"]),
            ('b"610.43.02\\x00"', 'b"%s\\x00"' % r["name"])]


def release(r):
    """-> what to change in the driver, by file, and in bmb_blobs.py"""
    version, blobs = firmware(r)
    files = {
        "bmb_version.inc": version + [
            ("%define FMC_BYTES 287304\n", "%define FMC_BYTES 257096\n"),
            ("%define RMBOOT_BYTES 290816\n", "%define RMBOOT_BYTES 503808            ; the second stage for this mode\n"),
            ("%define GSP_FW_HEAP 0x8700000 ", "%define GSP_FW_HEAP 0x8400000 "),   # the card doesn't tell its size here: NVIDIA's sum without it
        ],
    }
    for name, numbers in r["numbers"].items():
        files.setdefault(name, []).extend(
            (r"(?m)^%%define %s %s\b" % (n, old), "%%define %s %s" % (n, new), re) for n, (old, new) in numbers.items())
    image, digest, signature = r["fmc"]
    blobs += [('287304, "17a15ce8f0e697f83d6d59ee48dc7beb9f8574ad6206d6956564c33fe5584ce0"', '257096, "%s"' % image),
             ('"80f2ccdfef58a6f574eb919e89d3258bafb559c50b104f61b075e1c2d791ca0b"', '"%s"' % digest),
             ('"9d66bb3cc07227fe429d034bd1fea71fadaeef7d61dc87ec645a351fb740efd8"', '"%s"' % signature),
             ('290816, "146a49168cae2b385d8ae7a79fd11c503004c070550dbca651967bddee0ed0c2"', '503808, "%s"' % r["boot"])]
    return files, blobs


def edit(path, pairs):
    with open(path) as f:
        text = f.read()
    for old, new, *more in pairs:
        n = 1
        if more and more[0] is re:      # a pattern
            text, n = re.subn(old, new, text)
            if n != 1:
                sys.exit("bmb_gb20x.py: upstream's %s changed, %d places like:\n%s" % (os.path.basename(path), n, old))
            continue
        if more and isinstance(more[0], int):
            n = more[0]
        elif more:                      # from old to before new
            i = text.find(old)
            j = text.find(new, i)
            if text.count(old) != 1 or j < 0:
                sys.exit("bmb_gb20x.py: upstream's %s changed: %d places like, or no end after\n%s" % (os.path.basename(path), text.count(old), old))
            text = text[:i] + more[0] + text[j + len(new):]
            continue
        if text.count(old) != n:
            sys.exit("bmb_gb20x.py: upstream's %s changed, %d places like:\n%s" % (os.path.basename(path), text.count(old), old))
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)


if __name__ == "__main__":
    args = sys.argv[2:]
    sim96 = "--sim-96g" in args
    if sim96:
        args.remove("--sim-96g")
    if len(sys.argv) < 2 or args and (len(args) != 3 or args[0] != "--cc" or args[1] not in RELEASES):
        sys.exit(__doc__)
    edit(os.path.join(sys.argv[1], "bmb_m2.inc"), [(TWIN, WIDE)])
    if sim96:
        edit(os.path.join(sys.argv[1], "bmb_sim_data.inc"), SIM)
    if args:
        files, blobs = release(RELEASES[args[1]])
        for part in (CC, files):
            for name, pairs in part.items():
                edit(os.path.join(sys.argv[1], name), pairs)
        edit(args[2], list(CC_BLOBS) + blobs)
    else:                                   # NVIDIA's source has the same FMC and second stage for GB202 in both releases
        version, blobs = firmware(RELEASES["610"])
        edit(os.path.join(sys.argv[1], "bmb_version.inc"), version)
        edit(os.path.join(sys.argv[1], "../../tests/bmb_blobs.py"), blobs)
