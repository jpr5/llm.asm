"""Every end of a range in the firmware's memory map that is worked out by hand.

A line of that map is a start and a number of pages.  Their sum can wrap, or lie where the core has no address: walked through page tables, such a
range comes back to pages that are something else.  map_range (x86-64) and MEM_RANGE (ARM64) give a range that can be, or none.  Who shifts the
pages into bytes himself has his reason in memory_map.txt."""
import re

from base import asm, planted, rule

NEAR = 10           # lines behind the load
LOAD = re.compile(r"(?:mov\s+(\w+),\s*\[\w+\s*\+\s*24\]|ldr\s+(\S+),\s*\[\S+,\s*#24\])$")


@rule("wraps first", "why isn't this range's end from map_range or MEM_RANGE?", r"^(aarch64|x86)/baremetal/platform/\w+\.(s|asm|inc)$", exact=True)
def memory_map(path, text):
    if "g_mmap_buf" not in text and "MEM_RANGE" not in text:
        return
    code = asm(path, text)
    for i, (number, function, _, line) in enumerate(code):
        m = LOAD.match(line.strip())
        if m and any(re.match(r"(?:shl\s+%s,\s*12|(?:add|lsl)\s.*%s,\s*(?:lsl\s+)?#12)\b" % ((re.escape(m[1] or m[2]),) * 2), after[3]) for after in code[i + 1:i + 1 + NEAR]):
            yield number, function


planted("memory-map", "x86/baremetal/platform/mmu.asm", ["f:\n    lea     rbx, [rel g_mmap_buf]\n    mov     r15, [rbx + 24]\n    shl     r15, 12\n    add     r15, r14\n",
                                                            "f:\n    ADRL    x9, g_mmap_buf\n    ldr     x14, [x9, #24]\n    add     x14, x13, x14, lsl #12\n"],
        "f:\n    lea     rbx, [rel g_mmap_buf]\n    mov     rsi, rbx\n    call    map_range\n    mov     rdx, [rbx + 24]\n    shl     rcx, 12\n")
