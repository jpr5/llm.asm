"""The kind address-from-outside, for AMD's driver: what a register of the card says is a number that somebody outside chose (on Azure the host
stands between the card and us).  Each register that the driver reads (gc_r, rreg) has its reason in card_says.txt: it is a flag that is asked for
or put back changed, or it is held against something of our own before it becomes a place in memory.  A new one fails until somebody has said
which.  What the host writes into the card's memory (the table of its parts, the block of the host) is make test-amd-host's."""
import re

from base import asm, planted, rule


@rule("address-from-outside", "a register that the card answers: what keeps its number from being a place in memory?", r"^gpu/(amd|vfio/amd)/\w+\.(inc|asm)$", exact=True)
def card_says(path, text):
    name = None
    for number, _, _, code in asm(path, text):
        m = re.match(r"\s*(?:mov|lea)\s+edi\s*,\s*([^;]+?)\s*$", code)
        if m:
            name = m[1]
        if re.match(r"\s*call\s+(gc_r|rreg)\s*$", code):
            yield number, name if name and re.fullmatch(r"[A-Z][A-Z0-9]*_\w+", name) else "a register by its number"


planted("card-says", "gpu/amd/gfx.inc", ["x:\n    mov edi,GC_CP_HQD_PQ_BASE\n    call gc_r\n    mov [rbx],rax\n", "x:\n    mov edi,ebx\n    call rreg\n"], "x:\n    mov edi,GC_CP_HQD_PQ_BASE\n    call gc_w\n")
