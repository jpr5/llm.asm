#!/usr/bin/env python3
"""Write the gfx10 pack's copies of the gfx11 kernels whose global loads and
stores reach past gfx10's 12-bit signed offset (-2048..2047; gfx11's is
13-bit): kernels/gfx11/K.inc -> kernels/gfx10/K.inc, the same kernel with
each run of far accesses through one address VGPR re-based in place (the
VGPR + 4096 before the run, the offsets - 4096, the VGPR back after it).
Everything else, and so the arithmetic and its order, is gfx11's: the gfx10
tests run the copies against the same reference.

Literal offsets are re-based line by line; the offsets %rep computes are the
REP edits below (each a gfx11 line and its gfx10 replacement).
The builds and the tests run it (scripts/gpu/ops_gfx10.sh, tests/isarec10.py): what it writes is in no commit.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
G10 = os.path.dirname(HERE)
G11 = os.path.join(os.path.dirname(G10), "gfx11")

GL = re.compile(r"^(\s*)(global_(?:load|store)_\w+)(\s+)([^;]*?)(\s*(;.*)?)$")
ADD = "    v_add_nc_u32        %s, lit(%s), %s     ; gfx10: re-based for 12-bit offsets"

# %rep-computed offsets: gfx11 line -> gfx10 lines (t, u, hh: the %rep counters)
REP = {
    "k_norm": [
        ("    global_load_b32     v(40 + t), v(3), s(28), 128 * t\n",
         "%if t == 16\n" + ADD % ("v(3)", "4096", "v(3)") + "\n%endif\n"
         "%if t < 16\n    global_load_b32     v(40 + t), v(3), s(28), 128 * t\n"
         "%else\n    global_load_b32     v(40 + t), v(3), s(28), 128 * t - 4096\n%endif\n"
         "%if t == 31\n" + ADD % ("v(3)", "0xfffff000", "v(3)") + "\n%endif\n"),
        ("    global_load_b32     v(40 + t), v(3), s(36), 1024 * t       ; x\n"
         "    global_load_b32     v(44 + t), v(3), s(38), 1024 * t       ; g\n",
         "%if t == 2\n" + ADD % ("v(3)", "4096", "v(3)") + "\n%endif\n"
         "%if t < 2\n    global_load_b32     v(40 + t), v(3), s(36), 1024 * t       ; x\n"
         "    global_load_b32     v(44 + t), v(3), s(38), 1024 * t       ; g\n"
         "%else\n    global_load_b32     v(40 + t), v(3), s(36), 1024 * t - 4096       ; x\n"
         "    global_load_b32     v(44 + t), v(3), s(38), 1024 * t - 4096       ; g\n%endif\n"
         "%if t == 3\n" + ADD % ("v(3)", "0xfffff000", "v(3)") + "\n%endif\n"),
    ],
    "k_attn": [
        ("    global_load_b32     v(112 + u), v(21), s(38), 512 * u\n",
         "%if u == 4\n" + ADD % ("v(21)", "4096", "v(21)") + "\n%endif\n"
         "%if u < 4\n    global_load_b32     v(112 + u), v(21), s(38), 512 * u\n"
         "%else\n    global_load_b32     v(112 + u), v(21), s(38), 512 * u - 4096\n%endif\n"
         "%if u == 7\n" + ADD % ("v(21)", "0xfffff000", "v(21)") + "\n%endif\n"),
    ],
    "k_attn_g": [
        ("    global_load_b32     v(AG_V + u), AG_A, s(38), 512 * (u & 7)\n",
         "%if (u & 7) == 4\n" + ADD % ("AG_A", "4096", "AG_A") + "\n%endif\n"
         "%if (u & 7) < 4\n    global_load_b32     v(AG_V + u), AG_A, s(38), 512 * (u & 7)\n"
         "%else\n    global_load_b32     v(AG_V + u), AG_A, s(38), 512 * (u & 7) - 4096\n%endif\n"
         "%if (u & 7) == 7\n" + ADD % ("AG_A", "0xfffff000", "AG_A") + "\n%endif\n"),
        ("    global_load_b32     v(AG_V + u), v(8), s(38), 512 * u\n",
         "%if u == 4\n" + ADD % ("v(8)", "4096", "v(8)") + "\n%endif\n"
         "%if u < 4\n    global_load_b32     v(AG_V + u), v(8), s(38), 512 * u\n"
         "%else\n    global_load_b32     v(AG_V + u), v(8), s(38), 512 * u - 4096\n%endif\n"
         "%if u == 7\n" + ADD % ("v(8)", "0xfffff000", "v(8)") + "\n%endif\n"),
    ],
}


def far_literals(lines):
    """re-base runs of far literal offsets through one address VGPR"""
    out, shifted = [], None
    for ln in lines:
        m = GL.match(ln.rstrip("\n"))
        ops = [o.strip() for o in m.group(4).split(",")] if m else []
        far = False
        if m and len(ops) >= 4 and re.fullmatch(r"-?\d+", ops[3]) and int(ops[3]) >= 2048:
            far = True
            base = ops[1] if m.group(2).startswith("global_load") else ops[0]
        if shifted and not (far and base == shifted):
            out.append(ADD % (shifted, "0xfffff000", shifted) + "\n")
            shifted = None
        if far:
            if shifted is None:
                out.append(ADD % (base, "4096", base) + "\n")
                shifted = base
            ops[3] = str(int(ops[3]) - 4096)
            ln = "%s%s%s%s%s\n" % (m.group(1), m.group(2), m.group(3), ", ".join(ops), m.group(5) or "")
        out.append(ln)
    return out


def main():
    for k, edits in REP.items():
        src = open(os.path.join(G11, k + ".inc")).read()
        for old, new in edits:
            assert src.count(old) == 1, (k, old)
            src = src.replace(old, new)
        lines = far_literals(src.splitlines(True))
        head = ("; kernels/gfx10/%s.inc - written by tools/far.py from kernels/gfx11/%s.inc: the\n"
                "; same kernel, its global accesses past gfx10's 12-bit offsets re-based; do not edit.\n" % (k, k))
        out = os.path.join(G10, k + ".inc")
        with open(out + ".%d" % os.getpid(), "w") as f:
            f.write(head + "".join(lines))
        os.replace(f.name, out)
        print("wrote kernels/gfx10/%s.inc" % k)


if __name__ == "__main__":
    main()
