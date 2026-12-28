#!/usr/bin/env python3
"""nvrm_sm90.py NVRM_ASM: the driver code of a Blackwell build for a Hopper GPU (H100, H200)

Edits a build tree's copy of upstream's 00-engine/kernels/sm86/dense/nvrm.asm, never the file in
00-engine, after nvrm_sm120.py. The classes are what NVIDIA's open driver lists for GH100
(src/nvidia/generated/g_gpu_class_list.c, from 535 to 620), and the methods used are the same ones
(open-gpu-doc, classes/compute/clcbc0.h, classes/dma-copy/clc8b5.h):

  compute     CBC0 HOPPER_COMPUTE_A, not CEC0
  copies      C8B5 HOPPER_DMA_COPY_A, not CAB5
  descriptor  SASS_VERSION 0x90 (the driver's SM version is 0x900)

The channel (C56F) and the doorbell page (C661, through BAR1) are Blackwell's: GH100 lists both.
"""
import sys

EDITS = (("    mov     esi, BLACKWELL_COMPUTE_B\n", "    mov     esi, 0xcbc0                 ; HOPPER_COMPUTE_A\n"),
         ("GPU_COMPUTE_CLASS], BLACKWELL_COMPUTE_B\n", "GPU_COMPUTE_CLASS], 0xcbc0\n"),
         ("GPU_SASS_VERSION], QMD_SASS_SM120\n", "GPU_SASS_VERSION], 0x90\n"),
         ("    mov     esi, BLACKWELL_DMA_COPY_B   ; GB20x copy engine\n", "    mov     esi, 0xc8b5                 ; HOPPER_DMA_COPY_A\n"),
         ("it is built for SM120 (TARGET=nvidia-gb20x) and RM rejected 0xCEC0 (GB20x). For SM86/SM89 build without TARGET=nvidia-gb20x.",
          "it is built for SM90 (H100, H200), and the driver has no 0xCBC0 for this GPU."))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        text = f.read()
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit("nvrm_sm90.py: upstream's nvrm.asm changed, %d places like:\n%s" % (text.count(old), old))
        text = text.replace(old, new)
    with open(sys.argv[1], "w") as f:
        f.write(text)
