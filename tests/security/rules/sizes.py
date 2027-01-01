"""Every multiplication in what reads a model file, and in the GPU engines in what makes buffers and places out of its numbers, with what holds
its product.  The writers of the kernels' arguments (gpu/bm/kernels, gpu/arm64's and gpu/metal's own) aren't here: the emulator holds what they
give a launch against the buffers' ends, for every number of a file (run.py --edges, --amd-edges).

A size, an offset or an index that is made of two numbers of a file can be larger than each of them is allowed to be: a row that is longer than the
buffer for one, a product that wraps, rows behind the memory for them.  Multiplications by a constant in the instruction itself count on ARM64
only, where the constant stands in a register.  That what the reasons say is true is shown by tests/readers (each number of a file, one by
one), tests/exact/widths_test.py and mk/rooms.mk (products)."""
import re

import base
from base import asm, planted, rule

GPU = (r"^gpu/(vfio/([^/]*/)*[^/]*\.(asm|inc)|bm/((engine|front)\.asm|embed_fits\.inc|gguf\w*\.inc|(linux|amd)/\w+\.asm|runtime/ops/[^/]*\.(asm|inc))|"
       r"metal/((gguf|prog|opsrt|fam|standin|steer|cpuparts|main|worker)\.s|ropes\.inc)|arm64/(prog_nv\.inc|(main|rec|libc)\.s))$")
ONLY = {"shared/ple.inc": ("ple_open",), "aarch64/ple.inc": ("ple_rows", "ple_open")}      # of these files, only these functions
REG = r"(?:[re]?[abcd]x|[re]?[sd]i|[re]bp|r\d+d?)"
NASM = re.compile(r"(?:mul\s|imul\s+[^,]+,\s*(?:\[|%%\d|%s)[^,]*$|imul\s+[^,]+$)" % REG)
GAS = re.compile(r"(?:mul|madd|smull|umull|umulh|smulh|smaddl|umaddl)\s")


LOOK = {"gpu/bm/runtime/ops/prog.asm": r"\n    mul rdx\b.*\n    jc \.bad\b.*\n    mov rdx,rax\n    shr rdx,40\n    jnz \.bad\n",
        "gpu/metal/prog.s": r"\n +umulh +x3, x1, x2\b.*\n +mul +x0, x1, x2\b.*\n +orr +x3, x3, x0, lsr #40\n +cbnz +x3, \.Lbad\n"}


def looked(path, name, why, tree):
    """the reasons go by what the programs' evaluator refuses: that it does so stands in its source"""
    if name == "eval" and path in LOOK and not re.search(LOOK[path], tree[path]):
        return "eval no longer refuses a product from 2^40 on, and the reasons of the GPU engines' other products count on it"


@rule("a number of a file", "what holds the product of two numbers of a model file?", "(?:%s)|(?:%s)" % (r"^(shared/(gguf\.asm|gguf_\w+\.(asm|inc)|parts\.inc|ple\.inc)|aarch64/(gguf\.s|gguf_\w+\.(s|inc)|loader\.s|parts\.inc|ple\.inc))$", GPU), exact=True, holds=looked)
def sizes(path, text):
    for number, function, _, code in asm(path, text):
        if (GAS if path.startswith(("aarch64/", "gpu/arm64/", "gpu/metal/")) else NASM).match(code) and function in ONLY.get(path, (function,)):
            yield number, function


planted("sizes", "shared/gguf.asm", ["f:\n    imul    rax, rdx\n", "f:\n.l: imul    eax, [rbx + GH_HEADS]\n", "f:\n    mul     qword [rel gg_d2]\n", "%macro M 2\n    imul    %1, %2\n%endmacro\n"],
        "f:\n    imul    eax, edx, 210 ; imul rax, rdx\n    vmulps  ymm0, ymm1, ymm2\n")
for path, after, text in (("gpu/bm/runtime/ops/prog.asm", "place:\n", "    imul rax,rcx\n"), ("gpu/bm/amd/family.asm", "family_check:\n", "    imul rax,rdx\n"),
                          ("gpu/arm64/prog_nv.inc", "place_all:\n", "        mul     x9, x9, x10\n"), ("gpu/metal/prog.s", "prog_setup:\n", "        mul     x9, x9, x10\n")):
    base.IN_THE_TREE.append(("sizes", path, after, text))
