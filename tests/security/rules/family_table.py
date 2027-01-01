"""The kind one-way-lacks-a-step, for the drivers under the GPU engine: the engine calls a driver through a table (gpu/bm/family.inc, GF_*).  A
driver whose table ends before the last place has the next thing in memory called in its stead.  So each table has every place."""
import re

from base import TREE, asm, planted, rule


@rule("one-way-lacks-a-step", "a driver's table has every place that the engine calls (gpu/bm/family.inc, GF_SIZE)", r"^gpu/bm/\w+/family\.asm$")
def family_table(path, text):
    size = int(re.search(r"%define GF_SIZE\s+(\d+)", TREE.get("gpu/bm/family.inc") or "%define GF_SIZE 104")[1])
    at, places = None, 0
    for number, _, _, code in asm(path, text):
        m = re.match(r"\s*dq\s+(.*)$", code)
        if at is None and m and re.match(r"k_family\b", m[1]):
            at = number
        if at is not None:
            if not m or places * 8 >= size:
                break
            places += len(m[1].split(","))
    if at is not None and places * 8 != size:
        yield at, "%d places" % places


GOOD = "gpu_family_x:\n    dq k_family, k_isa, a, b\n    dq c, d, e, f, g, h\n    dq i, j, k\np_x: dq z\n"
planted("family-table", "gpu/bm/amd/family.asm", [GOOD.replace(", k\n", "\nk_x: db 0\n"), GOOD.replace("    dq i, j, k\n", "section .bss\n")], GOOD)
