#!/usr/bin/env python3
"""nvrm_sm120.py NVRM_ASM [bar1|read|bar0]: the doorbell of a Blackwell GPU

Edits a build tree's copy of upstream's 00-engine/kernels/sm86/dense/nvrm.asm,
never the file in 00-engine. The queue entries, the queue's end pointer and the
launch descriptors go to GPU memory through BAR1, and upstream rings through
BAR0. From Hopper on, NVIDIA's driver and its clients ring through BAR1 too
(HOPPER_USERMODE_A, bBar1Mapping), and where the driver has to ring through
BAR0 it flushes BAR1 first (src/nvidia/src/kernel/gpu/fifo/kernel_fifo.c,
kfifoUpdateUsermodeDoorbell). This does the same.

  bar1   the doorbell page of class C661, mapped through BAR1 (the default)
  read   the BAR0 doorbell, after a read of the end pointer through BAR1
  bar0   upstream's code as it is: for a test on a card

A GPU before Hopper has no class C661: gpu_init of the bar1 form returns -13 on
it, with nothing mapped yet (gpu/bm/linux/family.asm tells the cards apart so).
"""
import sys

ALLOC = """    mov     esi, TURING_USERMODE_A
    xor     edx, edx
    xor     ecx, ecx
"""
HOPPER = """    mov     esi, 0xc661                 ; HOPPER_USERMODE_A {u8 bBar1Mapping, u8 bPriv}
    lea     rdx, [rel g_tmp_params]
    mov     word [rdx], 1
    mov     ecx, 2
"""
PUT = """    mov     dword [r10 + GPFIFO_%s_USERD + USERD_GPPUT], ecx
    sfence
"""
READ = """    mov     ecx, [r10 + GPFIFO_%s_USERD + USERD_GPPUT]
    lfence
"""


def edit(text, form):
    def once(old, new):
        nonlocal text
        if text.count(old) != 1:
            sys.exit("nvrm_sm120.py: upstream's nvrm.asm changed, %d places like:\n%s" % (text.count(old), old))
        text = text.replace(old, new)

    if form == "bar1":
        once(ALLOC, HOPPER)
    elif form == "read":
        for q in ("COMP", "COPY"):
            once(PUT % q, PUT % q + READ % q)
    elif form != "bar0":
        sys.exit(__doc__)
    return text


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        src = f.read()
    src = edit(src, sys.argv[2] if len(sys.argv) == 3 else "bar1")
    with open(sys.argv[1], "w") as f:
        f.write(src)
