#!/usr/bin/env python3
"""redzones.py TREE SOURCE..  |  redzones.py --close PROGRAM  -- a page that nobody can touch behind every array of the engines' own memory.

The engines are assembly: their arrays lie one behind the other in .bss, and one that is read or written past its end gives or changes the next one,
without a word.  The first form changes the sources in TREE, a copy of the repository that is thrown away afterwards: each reservation of several
items (NASM: resb N and the like; GNU as: .skip N after a name, in its line or the next one) is moved to the end of a page, up to 63 bytes before it so
that it stays aligned, and a page of its own follows.  Where a table goes on in the next name on purpose, the line says so with the word "behind" in
its comment, and gets none; nor does one that an ARM64 instruction reaches by its distance from another.  The second form takes those pages out of what the built PROGRAM has mapped: whoever touches one ends with signal 11, on
any Linux, with or without another program that watches it.  It writes PROGRAM.zones, with which scripts/guard_run.c says whose end it was."""
import os
import re
import struct
import subprocess
import sys

NASM = re.compile(r"^(\s*)(\.?[A-Za-z_][\w.]*):?(\s+)res([bwdqo])\s+([^;]+?)\s*(;.*)?$")
GAS = re.compile(r"^(\s*)([A-Za-z_][\w.]*):(\s+)\.(skip|space)\s+(.+?)\s*(//.*)?$")
GAS_NAME = re.compile(r"^([A-Za-z_][\w.]*):\s*(//.*)?$")          # ... a name with its room in a line below
PAGE = 4096
WIDE = {"b": 1, "w": 2, "d": 4, "q": 8, "o": 16}
# a loader that zeroes many arrays as one piece: gg_zero_start to gg_zero_end
ZEROED = re.compile(r"^    lea     rdi, \[rel (\w+)_start\].*\n    mov     ecx, \(\1_end - \1_start\) / 8\n    xor     eax, eax\n    rep     stosq\n", re.M)


def change(path, first):
    """-> how many pages it got"""
    with open(path) as f:
        lines = f.read().split("\n")
    out, n, name, late = [], 0, None, None
    region, within, ifs, group = None, {}, [], []        # group: the tables before this one that go on in it: (line of out, bytes)
    gas = path.endswith(".s") or "/aarch64/" in path
    near_to = {m[1]: m[2] for m in re.finditer(r"#\(?(\w+) - (\w+)", "\n".join(lines))} if gas else {}      # (an instruction holds a small distance alone)
    near_to.update({b: a for a, b in near_to.items()})
    for i, line in enumerate(lines):
        m = None if gas else re.match(r"\s*(%(if|elif|else|endif)\w*.*?)\s*(;.*)?$", line)
        if m and m[2] == "endif":
            ifs.pop()
        elif m and m[2] == "if":
            ifs.append([m[1]])
        elif m:
            ifs[-1].append(m[1])
        m = re.match(r"(\w+zero)_(start|end):", line)
        if m:
            region = m[1] if m[2] == "start" else None
        m, below = (GAS if gas else NASM).match(line), False
        if gas and not m:
            if name and re.match(r"\s+\.(skip|space)\s", line):
                m, below = GAS.match("%s:%s" % (name[1], line)), True
                m = GAS.match("%s:%s %s" % (name[1], line, name[2] or "")) if m and not m[6] else m
            if m or not re.match(r"\s*(//.*)?$", line):
                name = GAS_NAME.match(line)
        near = " ".join(x for x in (m[6] or "", lines[i + 1] if i + 1 < len(lines) and re.match(r"^\s*(;|//)", lines[i + 1]) else "")) if m else ""
        if not m or m[5].strip() in ("1", "4", "8") and (gas or m[4] == "q" or m[5].strip() == "1") or re.search(r"\bbehind (it|them)\b", near) or m[2].startswith(".") or m[2] in near_to:
            if m and re.search(r"\bbehind (it|them)\b", near):
                group.append((len(out), m[5] if gas else "(%s) * %d" % (m[5], WIDE[m[4]])))
            out.append(line)
            if late:
                out += late
                late = None
            continue
        room = " + ".join("(%s)" % s for _, s in group + [(0, m[5] if gas else "(%s) * %d" % (m[5], WIDE[m[4]]))])
        zone = "rz_%d_%s" % (first + n, m[2])
        n += 1
        if gas:
            before = ["        .balign %d" % PAGE, "        .org    . + (((-(%s)) & %d) & ~63)" % (room, PAGE - 1)]
            after = ["        .balign %d" % PAGE, "%s: .skip %d" % (zone, PAGE)]
        else:
            before = ["alignb %d" % PAGE, "resb ((-(%s)) & %d) & ~63" % (room, PAGE - 1)]
            after = ["alignb %d" % PAGE, "%s: resb %d" % (zone, PAGE)]
        if region:
            within.setdefault(region, []).append((zone, [x for c in ifs for x in c], len(ifs)))
        k = len(out)
        while below and not re.match(re.escape(m[2]) + ":", out[k - 1]):       # (the room before it goes in front of the name's own line)
            k -= 1
        k = group[0][0] if group else k - below
        out[k:k] = before
        group = []
        out.append(line)
        if i + 1 < len(lines) and re.match(m[2] + r"_end:\s*([;/].*)?$", lines[i + 1]):       # (the name of its end stays there)
            late = after
        else:
            out += after
    text = "\n".join(out)

    def pieces(m):
        """the same memory zeroed, without the pages in it"""
        code = ["    xor     eax, eax", "%%define RZ_AT %s_start" % m[1]]
        for z, conditions, deep in within.get(m[1], []) + [(m[1] + "_end", [], 0)]:
            code += conditions + ["    lea     rdi, [rel RZ_AT]", "    mov     ecx, (%s - (RZ_AT)) / 8" % z, "    rep     stosq", "%%define RZ_AT %s + %d" % (z, PAGE)] + ["%endif"] * deep
        return "\n".join(code) + "\n"
    text = ZEROED.sub(pieces, text)
    with open(path, "w") as f:
        f.write(text)
    return n


def close(program):
    """the program without the pages: each piece between two of them becomes a segment of its own"""
    said = subprocess.run([os.environ.get("TOOL", "") + "nm", program], capture_output=True, text=True, check=True).stdout
    zones = sorted((int(x[0], 16), re.sub(r"^rz_\d+_", "", x[2])) for x in map(str.split, said.split("\n")) if len(x) == 3 and re.match(r"rz_\d+_", x[2]))
    with open(program, "rb") as f:
        blob = bytearray(f.read())
    phoff, = struct.unpack_from("<Q", blob, 32)
    size, count = struct.unpack_from("<HH", blob, 54)
    heads = [list(struct.unpack_from("<IIQQQQQQ", blob, phoff + i * size)) for i in range(count)]     # type flags offset vaddr paddr filesz memsz align
    out, copies, left = [], [], dict(zones)
    end = (len(blob) + PAGE - 1) & -PAGE
    for h in heads:
        kind, flags, offset, vaddr, _, filesz, memsz, _ = h
        inside = [z for z, _ in zones if vaddr <= z < vaddr + memsz]
        if kind != 1 or not inside:
            out.append(h)
            continue
        at = vaddr
        for z in inside + [vaddr + memsz]:
            if z % PAGE and z != vaddr + memsz:
                sys.exit("redzones: %s isn't at a page's start: %#x" % (left[z], z))
            if z > at:
                here = end + at % PAGE                          # (zeros of a file with holes: every kernel maps them, also between two segments)
                copies.append((here, offset + at - vaddr, max(0, min(z - at, filesz - (at - vaddr)))))
                out.append([1, flags, here, at, at, z - at, z - at, PAGE])
                end = (here + z - at + PAGE - 1) & -PAGE
            left.pop(z, None)
            at = z + PAGE
    if left or not zones:
        sys.exit("redzones: %s: %d pages, %d of them in no segment" % (program, len(zones), len(left)))
    out.sort(key=lambda h: (h[0] == 1, h[3]))
    table = b"".join(struct.pack("<IIQQQQQQ", *h) for h in out)
    if len(table) > 65536:
        sys.exit("redzones: more segments than a kernel reads: %d" % len(out))
    struct.pack_into("<Q", blob, 32, end)
    struct.pack_into("<H", blob, 56, len(out))
    with open(program, "r+b") as f:
        f.write(blob)
        for to, at, n in copies:
            f.seek(to)
            f.write(blob[at:at + n])
        f.seek(end)
        f.write(table)
    with open(program + ".zones", "w") as f:
        f.write("".join("%x %d %s\n" % (z, PAGE, n) for z, n in zones))
    print("redzones: %d pages taken out of %s" % (len(zones), program))
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["--close"] and len(a) == 2:
        return close(a[1])
    if len(a) < 2:
        sys.exit(__doc__)
    if os.path.exists(os.path.join(a[0], ".git")):
        sys.exit("redzones: %s is a checkout: these sources are for a copy" % a[0])
    n = 0
    for s in a[1:]:
        n += change(os.path.join(a[0], s), n)
    print("redzones: %d pages in %d files" % (n, len(a) - 1))
    return int(not n)


if __name__ == "__main__":
    sys.exit(main())
