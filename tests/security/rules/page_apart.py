"""ARM64 makes an address in two halves: adrp gives the page, and :lo12: (the Mac: @PAGEOFF) the place in it.  Both have to name the same address.  With the page
of a table and the low bits of an entry of it, the address is right only while both lie on one page: any other line of data in front of them can end that, and
then the engine reads 4,096 bytes too early, without a word"""
import re

from base import planted, rule

ADRP = re.compile(r"^(?:[\\\w.$@()]+:\s*)?adrp\s+(\\?\w+),\s*(.+)$")
LOW = re.compile(r"(\\?\w+)\s*,\s*(?::lo12:([^\],]+)|([^\s\],]+)@PAGEOFF)")


@rule("address-in-two-halves", "does adrp have the page of the very address whose low bits are taken?", r"^(?!00-engine/|gpu/upstream/|0[234]-).*\.(inc|s)$")
def page_apart(path, text):
    page = {}
    for at, line in enumerate(text.split("\n")):
        line = re.sub(r"//.*|/\*.*?\*/", "", line).strip()
        if re.match(r"[\\\w.$@()]+:", line) and not re.match(r"\d+:", line):
            page = {}
        m = ADRP.match(line)
        if m:
            page[m[1]] = re.sub(r"\s|@PAGE$", "", m[2].strip())
            continue
        for reg, low, mac in LOW.findall(line):
            if reg in page and page[reg] != re.sub(r"\s", "", low or mac):
                yield at + 1, line
        w = re.match(r"(?:add|ldr|mov|sub|ldp|ldrb|ldrh|ldrsw)\s+(\\?\w+)", line)
        if w:
            page.pop(w[1], None)


planted("page-apart", "aarch64/q6k.inc", ["        adrp    x9, q8_rp_fn\n        ldr     x9, [x9, :lo12:q8_rp_fn + 24]\n",
        "        adrp    x1, table@PAGE\n        add     x1, x1, other@PAGEOFF\n"],
        "        adrp    x9, q8_rp_fn + 24\n        ldr     x9, [x9, :lo12:q8_rp_fn + 24]\n        adrp    x1, table@PAGE\n        add     x1, x1, table@PAGEOFF\n")
