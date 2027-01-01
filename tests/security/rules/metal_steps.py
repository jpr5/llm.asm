"""one of several ways through the code lacks a step that the others have: the Mac's launches, held against the graph programs.

The families' programs (gpu/bm/runtime/ops/families) are one source for every GPU engine: a call names an op and gives it numbers, a window, a norm,
a bias.  On a Mac a call can go to several kernels: exact mode's, fast mode's for a prompt and for one token, and those of one kind of attention.
Each of them has a function that fills its arguments (gpu/metal/pack.s, fam.s, moe.s, delta.s ...), and a number that this function doesn't read is
a step that this way leaves out, without a word.  So: for every call of every program that is built into tie-metal, every function that its rows of
pack.s can choose reads each number that the call gives, and looks at each bit of its flags."""
import functools
import re

from base import TREE, planted, rule

OPS, METAL = "gpu/bm/runtime/ops/", "gpu/metal/"
CALL = re.compile(r"\b(?:bl?|b\.\w+|cbn?z|tbn?z|LADR)\b(.*)")


@functools.lru_cache(maxsize=2)
def keys(text):
    """{"op_key": its place in the call's record}, from opg.inc"""
    out, bodies, inside = {}, {}, None
    for line in text.split("\n"):
        line = line.split(";")[0].strip()
        m = re.match(r"%macro\s+(\w+)", line)
        if m:
            inside = bodies.setdefault(m[1], [])
        elif line == "%endmacro":
            inside = None
        elif inside is not None:
            inside.append(line)
        else:
            m = re.match(r"(\w+)\s+(\w+)$", line)
            for l in [x.replace("%1", m[2]) for x in bodies[m[1]]] if m and m[1] in bodies else [line]:
                m2 = re.match(r"%define\s+OPG_KO_(\w+)\s+(\d+)$", l)
                if m2:
                    out[m2[1]] = int(m2[2])
    return out


@functools.lru_cache(maxsize=2)
def writers(files):
    """(a function's name -> the places of a call's record that it and what it calls read, and the names of flags' bits there; {function: where it is};
    the pack's rows; {program: PRG_*}; {ATF_*: its bit})"""
    src = dict(files)
    equ = {n: int(v, 0) for n, v in re.findall(r"^\.equ (\w+),\s*(\w+)", src[METAL + "ops.inc"], re.M) if re.match(r"\d", v)}
    place = {n: v for n, v in equ.items() if re.match(r"(?!AR_|OP_|PE_|PF_|PC_|PM_|LD_|BK_|OC_|ST_|AW_)[A-Z0-9]{2,4}A_\w+$", n)}
    code, macros, home = {}, {}, {}
    for path, text in files:
        if not path.startswith(METAL):
            continue
        name = macro = None
        for number, line in enumerate(text.split("\n"), 1):
            line = line.split("//")[0].strip()
            m = re.match(r"\.macro\s+(\w+)", line)
            if m:
                macro = macros.setdefault(m[1], [])
            elif line == ".endm":
                macro = None
            elif macro is not None:
                macro.append(line)
            else:
                m = re.match(r"([A-Za-z_]\w*):\s*(.*)", line)
                if m:
                    if name and code[name] and not re.match(r"(ret|b|br|\w+_LEAVE)\b", code[name][-1]):
                        code[name].append("b " + m[1])
                    name, line = m[1], m[2]
                    code.setdefault(name, [])
                    home.setdefault(name, (path, number))
                if name and line:
                    code[name].append(line)
                m = re.match(r"XWRAP\s+(\w+),\s*(\w+)", line)        # (a function made by a macro: around another one)
                if m:
                    code[m[1]], home[m[1]] = ["b " + m[2]], (path, number)

    @functools.lru_cache(maxsize=None)
    def reads(start):
        seen, todo, places, bits = {start}, [start], set(), set()
        while todo:
            at = todo.pop()
            for line in code.get(at, ()) or macros.get(at, ()):
                for n in re.findall(r"\bAT?F_\w+|\b[A-Z]{2,3}F_\w+", line):
                    bits.add(n)
                for n, more in re.findall(r"#\(?([A-Z0-9]{2,4}A_\w+)(?:\s*\+\s*(\d+))?", line):
                    if n in place:
                        p = place[n] + int(more or 0)
                        two = re.match(r"ldp\s+([wx])", line)
                        places.update([p] + ([p + (8 if two[1] == "x" else 4)] if two else []))
                m = CALL.match(line)
                for n in re.findall(r"\w+", m[1]) if m else [line.split()[0]]:
                    if (n in code if m else n in macros) and n not in seen:
                        seen.add(n)
                        todo.append(n)
        return places, bits
    rows = [(kind, op[3:].lower(), cond, set(re.findall(r"PF_\w+", flags)), args) for kind, op, cond, flags, args in re.findall(
        r"^\s+([EB]?)ROW\s+(OP_\w+),\s*\w+,\s*(?:\([^)]*\)|\w+),\s*\w+,\s*(\w+),\s*(?:\([^)]*\)|-?\w+),\s*(\([^)]*\)|\w+),\s*(\w+)", src[METAL + "pack.s"], re.M)]
    bit = {n: v for n, v in re.findall(r"^\.equ (PRG_\w+),\s*(\d+)", src[METAL + "fam.s"], re.M)}
    programs = {n: sum(int(bit[b]) for b in re.findall(r"PRG_\w+", p)) for n, p in re.findall(r"^\s+\.quad\s+prog_(\w+),\s*(PRG[^\n/]*)", src[METAL + "fam.s"], re.M)}
    return reads, home, rows, programs, {n: v for n, v in equ.items() if re.match(r"ATF_", n)}


def chosen(rows, program, op, bits):
    """the argument writers that a call can come to (opsrt.s, where a row is looked for)"""
    out = set()
    for exact in (False, True):
        for one in (False, True):
            for kind, name, cond, flags, args in rows:
                if name != op or kind == ("" if exact else "E") or cond == ("PC_MANY" if one else "PC_ONE"):
                    continue
                gated = bits & 24
                if "PF_Q35" in flags and not bits & 8 or "PF_OSS" in flags and not program & 8:
                    continue
                if "PF_FAM" in flags and (not program & 3 or exact and not program & 1 and gated):
                    continue
                out.update([args] if args != "0" else [])
                if flags & {"PF_Q35", "PF_OSS"} or "PF_FAM" in flags and (program & 1 or not exact):
                    break
    return out


@functools.lru_cache(maxsize=1)
def lacking(files):
    """{(file, line, "writer:op:key")}: what a program's call says and a writer that it can come to doesn't read"""
    reads, home, rows, programs, atf = writers(tuple(f for f in files if f[0].startswith(METAL)))
    place, ops, out = keys(dict(files)[OPS + "opg.inc"]), {r[1] for r in rows}, set()
    for path, text in files:
        family = path.rsplit("/", 1)[1][:-4]
        if not path.startswith(OPS + "families/") or family not in programs:
            continue
        said = dict(re.findall(r"^\s*%define\s+(\w+)\s+(.*?)\s*(?:;.*)?$", text, re.M))
        for line in text.split("\n"):
            line = line.split(";")[0]
            m = re.match(r"\s*(\w+)\s+(?=\w+=)", line)
            if not m or m[1] not in ops:
                continue
            op, given = m[1], {k: v.strip() for k, v in re.findall(r"(?<![=<>!\w])(\w+)=(?!=)(.*?)(?=\s+\w+=(?!=)|$)", line)}
            flags = given.get("flags", "")
            bits = functools.reduce(lambda a, b: a | int(b), re.findall(r"\b\d+\b", said.get(flags, flags)), 0)
            for args in chosen(rows, programs[family], op, bits):
                places, names = reads(args)
                lacks = [k for k in given if 48 <= place.get("%s_%s" % (op, k), 0) < 176 and place["%s_%s" % (op, k)] not in places]
                if op in ("rope_kv", "attention"):
                    lacks += [n for n, v in atf.items() if bits & v and n not in names]
                out.update(home[args] + ("%s:%s:%s" % (args, op, k),) for k in lacks)
    return out


FILES = r"^gpu/(metal/\w+\.(s|inc)|bm/runtime/ops/(opg\.inc|families/\w+\.asm))$"


@rule("one-way-lacks-a-step", "each kernel that a Mac can choose for a call of a graph program is given all that the call says", FILES, exact=True)
def metal_steps(path, text):
    text, *other = text.split("\n=== ")
    now = dict(TREE, **{path: text}, **dict(o.split("\n", 1) for o in other))
    if METAL + "pack.s" in now and OPS + "opg.inc" in now:
        yield from sorted((number, what) for at, number, what in lacking(tuple(sorted((p, t) for p, t in now.items() if re.match(FILES, p)))) if at == path)


PLANT = ("        ROW  OP_ATTENTION, WT_ANY, FMT_MH, FMT_F32, PC_ANY, K_A, PF_FAM, args_a\n"
         "args_a:\n        ldr x0, [x19, #ATA_KCACHE]\n        bl more\n        ret\nmore:   ldr w0, [x19, #ATA_EPS]\n@        ret\n"
         "\n=== gpu/metal/ops.inc\n.equ ATA_KCACHE, 64\n.equ ATA_EPS, 116\n.equ ATA_WINDOW, 160\n.equ ATF_F16KV, 2\n"
         "\n=== gpu/metal/fam.s\n.equ PRG_FAM, 1\n        .quad   prog_x, PRG_FAM\n"
         "\n=== gpu/bm/runtime/ops/opg.inc\n%define OPG_KO_attention_kcache 64\n%define OPG_KO_attention_window 160\n%define OPG_KO_attention_eps 116\n"
         "\n=== gpu/bm/runtime/ops/families/x.asm\n    attention in=q out=o kcache=kc window=win eps=eps flags=2\n")
BIT, WINDOW = "        tst w1, #ATF_F16KV\n", "        ldr w1, [x19, #ATA_WINDOW]\n"
planted("metal-steps", "gpu/metal/pack.s", [PLANT.replace("@", BIT), PLANT.replace("@", WINDOW)], PLANT.replace("@", BIT + WINDOW))
