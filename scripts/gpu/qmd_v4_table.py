#!/usr/bin/env python3
"""qmd_v4_table.py CLC6C0QMD_H CLCBC0QMD_H > gpu/bm/runtime/ops/encoders/qmd_v4_table.inc

Hopper's launch descriptor, QMD v04_00 (384 bytes): where each field of a finished v03_00 one
goes. The encoder (encoders/qmd3.asm, qmd_to_v5) walks the table as it walks upstream's for
Blackwell's v05_00, so it has that one's names and row format
(00-engine/tools/qmd/gen_qmd_v5_table.py, whose reader of the headers this uses). The bit
positions are from NVIDIA's open-gpu-doc, classes/compute: clc6c0qmd.h (NVC6C0_QMDV03_00_*) and
clcbc0qmd.h (NVCBC0_QMDV04_00_*). Unlike v05's, v04's program address, shared and local memory
sizes are whole; its constant bank addresses are shifted by 6 as v05's.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "00-engine", "tools", "qmd"))
sys.dont_write_bytecode = True
import gen_qmd_v5_table as g  # noqa: E402

g.MW = re.compile(r"#define\s+(NV[0-9A-F]{4}_QMDV0[34]_00_\w+)(\(i\))?\s+MW\((.+)\)\s*$")


def main():
    v3, v4 = g.parse(sys.argv[1], "NVC6C0_QMDV03_00_"), g.parse(sys.argv[2], "NVCBC0_QMDV04_00_")
    rows = []

    def put(s, w, d, dw, shift, what):
        assert w - shift <= dw and w <= 56, what
        rows.append((s, d, w, shift, what))

    def copy(a, b=None, i=None, j=None):
        b = b or a
        s, w = g.at(v3, a, i)
        d, dw = g.at(v4, b, i if j is None else j)
        put(s, w, d, dw, 0, "%s -> %s" % (a if i is None else "%s(%d)" % (a, i), b if i is None and j is None else "%s(%d)" % (b, i if j is None else j)))

    def pair(a, b, shift, i=None, tail=""):
        s, w = g.joined(v3, a + "_LOWER", a + "_UPPER", i)
        d, dw = g.joined(v4, b + "_LOWER" + tail, b + "_UPPER" + tail, i)
        put(s, w, d, dw, shift, "%s%s -> %s%s" % (a, "" if i is None else "(%d)" % i, b, tail))

    for n in ("QMD_GROUP_ID", "INVALIDATE_TEXTURE_HEADER_CACHE", "INVALIDATE_TEXTURE_SAMPLER_CACHE", "INVALIDATE_TEXTURE_DATA_CACHE",
              "INVALIDATE_SHADER_DATA_CACHE", "INVALIDATE_INSTRUCTION_CACHE", "INVALIDATE_SHADER_CONSTANT_CACHE",
              "CWD_REFERENCE_COUNT_ID", "CWD_REFERENCE_COUNT_DELTA_MINUS_ONE", "CWD_REFERENCE_COUNT_INCR_ENABLE",
              "CWD_REFERENCE_COUNT_DECR_ENABLE", "CWD_MEMBAR_TYPE", "API_VISIBLE_CALL_LIMIT", "SAMPLER_INDEX", "DEPENDENT_QMD0_POINTER",
              "MIN_SM_CONFIG_SHARED_MEM_SIZE", "MAX_SM_CONFIG_SHARED_MEM_SIZE", "TARGET_SM_CONFIG_SHARED_MEM_SIZE", "SHARED_MEMORY_SIZE",
              "SHADER_LOCAL_MEMORY_LOW_SIZE", "SHADER_LOCAL_MEMORY_HIGH_SIZE", "CTA_THREAD_DIMENSION0", "CTA_THREAD_DIMENSION1",
              "CTA_THREAD_DIMENSION2", "BARRIER_COUNT", "PROGRAM_PREFETCH_SIZE", "PROGRAM_PREFETCH_TYPE",
              "PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED", "PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED", "SASS_VERSION"):
        copy(n)
    for a, b in (("CTA_RASTER_WIDTH", "GRID_WIDTH"), ("CTA_RASTER_HEIGHT", "GRID_HEIGHT"), ("CTA_RASTER_DEPTH", "GRID_DEPTH"), ("REGISTER_COUNT_V", "REGISTER_COUNT")):
        copy(a, b)
    for n in ("ENABLE", "ACTION", "PREFETCH"):
        copy("DEPENDENT_QMD0_" + n, "DEPENDENT_QMD_" + n, j=0)
    for n in (0, 1):
        for f in ("ENABLE", "STRUCTURE_SIZE", "MEMBAR_TYPE", "REDUCTION_ENABLE", "REDUCTION_OP", "REDUCTION_FORMAT", "PAYLOAD64B"):
            copy("RELEASE%d_%s" % (n, f), "RELEASE_" + f, j=n)
        pair("RELEASE%d_ADDRESS" % n, "RELEASE_SEMAPHORE%d_ADDR" % n, 0)
        for f in ("LOWER", "UPPER"):
            copy("RELEASE%d_PAYLOAD_%s" % (n, f), "RELEASE_SEMAPHORE%d_PAYLOAD_%s" % (n, f))
    pair("PROGRAM_ADDRESS", "PROGRAM_ADDRESS", 0)
    for i in range(8):
        for n in ("CONSTANT_BUFFER_VALID", "CONSTANT_BUFFER_INVALIDATE", "CONSTANT_BUFFER_SIZE_SHIFTED4"):
            copy(n, i=i)
        pair("CONSTANT_BUFFER_ADDR", "CONSTANT_BUFFER_ADDR", 6, i, "_SHIFTED6")

    # no two fields meet, and none leaves the 384 bytes
    seen = 0
    for _, d, w, sh, what in rows:
        m = ((1 << (w - sh)) - 1) << d
        assert not seen & m and d + w - sh <= 3072, what
        seen |= m
    dep, depw = g.at(v4, "DEPENDENT_QMD0_POINTER")
    regs, rw = g.at(v4, "REGISTER_COUNT")
    major, mw = g.at(v4, "QMD_MAJOR_VERSION")
    kind, tw = g.at(v4, "QMD_TYPE")
    addr, _ = g.at(v4, "RELEASE_SEMAPHORE0_ADDR_LOWER")
    pay, _ = g.at(v4, "RELEASE_SEMAPHORE0_PAYLOAD_LOWER")
    assert dep % 8 == 0 and depw == 32 and regs % 8 == 0 and rw == 9 and addr % 8 == 0 and pay % 8 == 0
    print("; Written by scripts/gpu/qmd_v4_table.py from NVIDIA's open-gpu-doc: clc6c0qmd.h (QMD v03_00)")
    print("; and clcbc0qmd.h (QMD v04_00, Hopper's). Not to be edited by hand. The names are those of")
    print("; upstream's qmd_v5_table.inc, whose place it takes (encoders/qmd3.asm)")
    print("; Row: dw src_bit, dw dst_bit, db width, db shift (dst = src >> shift)")
    for n, v, c in (("SIZE", 384, ""), ("ROWS", len(rows), ""), ("MAJOR", 4, ""), ("DEP0_PTR_BIT", dep, "width 32"), ("MAJOR_BIT", major, "width %d" % mw),
                    ("TYPE_BIT", kind, "width %d, GRID_CTA = 2" % tw), ("REGS_BIT", regs, "width %d" % rw),
                    ("REL0_ADDR", addr // 8, "bytes: RELEASE_SEMAPHORE0_ADDR_LOWER"), ("REL0_PAYLOAD", pay // 8, "RELEASE_SEMAPHORE0_PAYLOAD_LOWER")):
        print(("%%define QMD5_%-15s %-6d%s" % (n, v, "; " + c if c else "")).rstrip())
    print("qmd5_rows:")
    for s, d, w, sh, what in rows:
        print("    dw %4d, %4d\n    db %2d, %d            ; %s" % (s, d, w, sh, what))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main()
