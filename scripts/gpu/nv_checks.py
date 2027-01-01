#!/usr/bin/env python3
"""nv_checks.py BAREMETAL_DIR ga10x|gb20x: what the no-OS NVIDIA drivers take from the card is checked before it is used

Edits a build tree's copy of 00-engine/baremetal, never the files in 00-engine.  The drivers believe the card and its firmware;
CHECKS has the places where an answer decides where the CPU reads and writes, or what the card may reach.

ga10x: drivers/nvidia_ga10x, which Ampere's and Ada's images have, gb20x: drivers/nvidia_gb20x and the queue, which is shared.
A place that upstream has changed is an error.  gpu/bm/tests/lying_card.py plays a card that answers wrongly, and leaves out each
check once: some case of its has to see that."""
import os
import sys

from bmb_gb20x import edit

# upstream's driver sources take the data of its whole operating system along: its web page, console font, network cards and
# AMD driver's tables, and a third set of kernels.  None of that is TIE's, and nasm stops at a name that is missing
NOT_OURS = ("font8x8.inc", "drivers/amd_polaris10/pci_ids.inc", "drivers/amd_polaris10/polaris_data.inc", "hal/net_pci_ids.inc", "net/net_data.inc",
            "net/web_ui.inc", "os/os_data.inc", "drivers/nvidia_ga10x/sass_decode_sm86.inc")

RPC, M1, M2, PROBE = ("drivers/nvidia_ga10x/" + n for n in ("r610_rpc.asm", "ga10x_m1.inc", "ga10x_m2.inc", "ga10x_probe.inc"))
BMB, PICK, ENGINE = ("drivers/nvidia_gb20x/" + n for n in ("bmb.asm", "bmb_m2.inc", "gb20x_eh.inc"))
REPLY = '''
; nv_reply(eax = the least that a reply's body has, in bytes) -> ZF = 0: it is shorter.  The message says its length itself, and
; queue_pop has seen that so much came.  Keeps the callee's registers, as say
nv_reply:
    add eax,32                          ; (the RPC header)
    cmp [gsp_rx_wire+16+8],eax
    jb .short
    cmp eax,eax
    ret
.short:
    say k_nv_short
    or eax,1
    ret
k_nv_short: db 'GSP: a reply that is shorter than its answer, or to another question',10,0
'''


def gone(name, bit):                    # all ones is what a register that can't be read gives
    return ("    mov [%s],eax\n    test eax,%s\n    setnz al\n    movzx eax,al\n    ret\n" % (name, bit),
            "    mov [%s],eax\n    cmp eax,-1                          ; (it can't be read)\n    je .gone\n    test eax,%s\n    setnz al\n    movzx eax,al\n    ret\n"
            ".gone:\n    xor eax,eax\n    ret\n" % (name, bit))


# (what, the driver, the file, its places).  "both": the two drivers
CHECKS = (
    ("the queue's place is read once", "both", RPC, (
        ("    mov eax,[rsi+24]\n    add rsi,rax                 ; peer's swapped RX header\n",
         "    mov eax,[rsi+24]            ; (shared memory: what was checked may have changed since)\n    cmp eax,4092\n    ja .unlink\n    test eax,3\n    jnz .unlink\n"
         "    add rsi,rax                 ; peer's swapped RX header\n"),)),
    ("a message isn't longer than what came", "both", RPC, (
        ("    mov [r12],r10d\n    mov rax,r11\n    jmp .out\n",
         "    mov [r12],r10d\n    mov rax,rdx                 ; (it says its length itself, and shared memory may say another one the second time)\n    sub rax,r11\n    mov eax,[rax+24]\n"
         "    add rax,16\n    cmp r11,rax\n    jb .no_space\n    mov rax,r11\n    jmp .out\n"),)),
    ("", "ga10x", M2, (
        ("; ----------------------------------------------------------------------------\n; m2_rm_alloc(edi=hClient,", REPLY + "\n; ----------------------------------------------------------------------------\n; m2_rm_alloc(edi=hClient,"),)),
    ("the reply to an allocation has a status", "ga10x", M2, (
        ("    ; Check inline rpc_gsp_rm_alloc_v.status at gsp_rx_wire + 48 + 16\n",
         "    mov eax,20\n    call nv_reply\n    jnz .fail\n    ; Check inline rpc_gsp_rm_alloc_v.status at gsp_rx_wire + 48 + 16\n"),)),
    ("the reply to a control has a status", "ga10x", M2, (
        ("    mov eax,[gsp_rx_wire+48+12]         ; inline rm_control.status\n",
         "    mov eax,16\n    call nv_reply\n    jnz .fail\n    mov eax,[gsp_rx_wire+48+12]         ; inline rm_control.status\n"),)),
    ("a reply is as long as the answer that is taken out of it", "ga10x", M2, (
        ("    ; Copy returned params back into caller's pParams!\n    test r14d,r14d\n    jz .ok\n",
         "    ; Copy returned params back into caller's pParams!\n    test r14d,r14d\n    jz .ok\n    lea eax,[r14d+40]\n    call nv_reply\n    jnz .fail\n"),)),
    ("a reply is to the question that was asked", "ga10x", M2, (
        ("    mov rdi,r13\n    lea rsi,[gsp_rx_wire+48+40]\n",
         "    cmp [gsp_rx_wire+48+8],r12d\n    je .asked\n    say k_nv_short\n    jmp .fail\n.asked:\n    mov rdi,r13\n    lea rsi,[gsp_rx_wire+48+40]\n"),)),
    ("the memory map is as long as it has to be", "ga10x", M2, (
        ("    mov edx,RPC_GET_STATIC_INFO\n    call m2_rpc_call\n    test eax,eax\n    jz .err1\n",
         "    mov edx,RPC_GET_STATIC_INFO\n    call m2_rpc_call\n    test eax,eax\n    jz .err1\n    mov eax,1600\n    call nv_reply\n    jnz .err1\n"),)),
    ("the card's memory that is used lies in the region that was chosen", "ga10x", M2, (
        ("    lea rax,[r13+r14]\n    and rax,-0x200000\n    mov [m2_vram_limit],rax\n",
         "    lea rax,[r13+r14]\n    and rax,-0x200000\n    mov [m2_vram_limit],rax\n    mov rdx,1 << 40                     ; (no card has so much: nothing below wraps)\n    cmp rax,rdx\n    ja .err2\n"
         "    mov rdx,[m2_vram_base]              ; the first 2 MiB are used at once\n    add rdx,0x200000\n    cmp rdx,rax\n    ja .err2\n"),)),
    # the check that Ada's build has, and a stride by what is mapped, which is the same 16 MiB up to there
    ("the graphics context fits into the memory set aside for it", "ga10x", M2, (
        ("            add rbp,0x40000\n        %endif\n        lea rax,[r15+rbx+4095]\n", "            add rbp,0x40000\n        %endif\n    %endif\n        lea rax,[r15+rbx+4095]\n"),
        ("        ja .err13                       ; GR ctx buffers exceed the coherent sysmem arena\n    %endif\n",
         "        ja .err13                       ; GR ctx buffers exceed the coherent sysmem arena\n"),
        ("    %ifdef GPU_TARGET_AD10X\n        add rax,0xffffff                ;", "        add rax,0xffffff                ;"),
        ("        add r12,rax                     ; rounded up to 16 MiB\n    %else\n        add r12,0x1000000               ; +16 MiB stride (size-aligned for ATTRIBUTE_CB!)\n    %endif\n",
         "        add r12,rax                     ; rounded up to 16 MiB\n"),)),
    ("an address map that the card hasn't taken in isn't used", "ga10x", M2, (
        ("    dec ecx\n    jnz .wait_tlb\n.done:\n", "    dec ecx\n    jnz .wait_tlb\n    xor eax,eax\n    ret\n.done:\n"),)),
    ("the ROM's signature is one that it has", "ga10x", M1, (
        (".sig_found:\n", ".sig_found:\n    movzx eax,byte [rbx+39]             ; (so many are there: vbios_fwsec.asm has checked that they are in the ROM)\n"
         "    imul eax,384\n    cmp esi,eax\n    jae .err_sig\n"),)),
    ("the booter's signature is one that it has", "ga10x", M1, (
        ("    mov ebx,BOOTER_LOAD_NUM_SIGS-1\n    sub ebx,ecx\n", "    mov ebx,BOOTER_LOAD_NUM_SIGS-1\n    sub ebx,ecx\n    jc .err_sig                         ; the fuses want one that isn't there\n"),)),
    # (what comes there follows the ROM's own offsets, out of the ROM's copy too, to print what it finds)
    ("a ROM that doesn't pass isn't followed any further", "ga10x", PROBE, (
        (".fwsec_fail:\n    say k_fwsec_bad\n", ".fwsec_fail:\n    say k_fwsec_bad\n    jmp .done\n"),)),
    ("a region that isn't to be used isn't", "gb20x", PICK, (
        ("    mov rax,[rcx+8]\n    sub rax,[rcx+16]                            ; limit less reserved\n",
         "    cmp byte [rcx+31],0                         ; blackList\n    jne .next\n    mov rax,[rcx+8]\n    sub rax,[rcx+16]                            ; limit less reserved\n"),)),
    ("no address in the card's memory wraps", "gb20x", PICK, (
        ("    sub rax,[rcx+16]                            ; limit less reserved\n",
         "    mov rdx,1 << 40                             ; (no card has so much)\n    cmp rax,rdx\n    jae .next\n    sub rax,[rcx+16]                            ; limit less reserved\n"),)),
    ("the page tables' entries go into their page", "gb20x", ENGINE, (
        ("    mov r13,[eh_vram_limit]\n    add r13,rax\n", "    mov r13,[eh_vram_limit]\n    add r13,rax\n    jc .tbl_fail\n"),)),
    ("a card that is gone hasn't unloaded", "gb20x", BMB, (gone("last_mb0", "MAILBOX0_UNLOADED"),)),
    ("a card that is gone hasn't stopped", "gb20x", BMB, (gone("last_rd", "CPUCTL_HALTED"),)),
    # (queue_pop gives bytes, and so does the confidential queue's cc_pop)
    ("a reply's bytes count as bytes", "gb20x", BMB, (("    shl eax,12                          ; queue_pop returns 4 KiB pages copied\n", ""),)),
)


def checks(driver):
    return [c for c in CHECKS if c[1] in ("both", driver)]


def apply(tree, driver, without=None):
    if driver == "ga10x":
        edit(os.path.join(tree, "data.inc"), [('%%include "%s"\n' % n, "") for n in NOT_OURS])
    for what, _, name, places in checks(driver):
        if not what or what != without:
            edit(os.path.join(tree, name), places)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("ga10x", "gb20x"):
        sys.exit(__doc__)
    apply(sys.argv[1], sys.argv[2])
