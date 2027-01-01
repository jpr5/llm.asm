"""one of several ways through the code lacks a step that the others have: the kernels of the NVIDIA and AMD packs, held against the graph programs.

metal_steps.py's question, for the op runtime's packs (gpu/bm/kernels).  A call of a program goes to the first row of the pack whose family, type
and predicate fit.  Qwen3.5 and Qwen4 are one family there: where Qwen4's own row refuses a call, one of Qwen3.5's may take it, and it doesn't know
what Qwen4's call says beside the rest (a row's stride, a scratch, a flag).  So: for every call of every program, every row of its family that is
for the op looks at each thing that the call says and could have left out (MAY), in its predicate, its argument writer or its shape function.  What
a call may ask for by a bit of the row's mode (graph.asm feat_ok: a window, a sink, more than Qwen's experts) only the rows with that bit are asked."""
import functools
import re

from base import TREE, planted, rule
from gpu_ways import built
from metal_steps import keys

OPS, KERNELS = "gpu/bm/runtime/ops/", "gpu/bm/kernels/"
PACKS = {"sm86": ("sm86", False), "sm120": ("sm86", True), "sm70": ("sm70", False), "gfx11": ("gfx11", False)}
INTO = re.compile(r"(?:call|j[a-z]+|lea\s+\w+\s*,)\s*\[?(?:rel\s+)?([A-Za-z_]\w*)")
DATA = re.compile(r"\s*(?:d[bwdq]|res[bwdq]|align|section|times)\b")
# what a call may say beside what the op is given anyway (docs/GPU-OPS.md): a row that doesn't look takes it for not said
MAY = {"matmul": "ldy add", "swiglu": "ldy", "geglu": "ldy", "conv_l2": "ldx", "gated_norm": "flags ldz", "delta": "a6", "attention": "a4 kpool sink window", "norm": "flags",
       "moe_route": "bias scale flags ds", "moe_glu": "act sum bg bu bd ds gs flags beta beta2", "gate_add": "a3", "conv_ssm": "ldx col", "ssm_scan": "ldz col", "ssm_norm": "ldx",
       "hc_pre": "flags", "hc_act": "ldx", "hc_add": "flags ldx col", "conv_res": "in2 add hdim", "heads": "scale tau cache ring", "res_mix": "in", "addto": "in2 a3",
       "ple_gate": "ldx col", "norm_add": "scale", "norm_mix": "scale in2", "steer": "scale copies", "add_bias": "add"}
STRIDES = {"ldx", "ldy", "ldz"}                 # (of no meaning in a row for one token)
SAID = {"rope_kv": "ATF_BIAS ATF_PAIRS ATF_QGATE ATF_VNORM ATF_VISK ATF_QALONE", "attention": "ATF_QGATE ATF_GATE ATF_VISK ATF_QALONE"}


@functools.lru_cache(maxsize=2)
def places(text):
    """{a name of ops.inc: its number}: OPA_*, the ops' own places in a call's record, ATF_*, PM_*, FAM_*"""
    out = {}
    for name, value in re.findall(r"^\s*%define\s+(\w+)\s+([^;\n]+)", text, re.M):
        value = re.sub(r"[A-Z]\w+", lambda m: str(out.get(m[0], "?")), value.strip())
        if re.fullmatch(r"0x[0-9a-f]+", value):
            out[name] = int(value, 16)
        elif re.fullmatch(r"\(?\s*\d+(\s*\+\s*\d+)*\s*\)?", value):
            out[name] = sum(int(x) for x in re.findall(r"\d+", value))
    return out


def sources(files, folder, sm120):
    """the pack's files, by what its ops_pack.asm includes: its own folder's first, then sm86's"""
    have, out, todo, done = dict(files), [], ["ops_pack.asm"], set()
    while todo:
        name = todo.pop(0)
        path = next((KERNELS + d + "/" + name for d in (folder, "sm86") if KERNELS + d + "/" + name in have), None)
        if path and path not in done:
            done.add(path)
            out.append((path, built(have[path], sm120)))
            todo += re.findall(r"^\s*%include\s+\"(\w+\.\w+)\"", out[-1][1], re.M)
    return out


def functions(texts):
    """({a function: its lines}, {a macro: its lines}) of a pack's sources; a macro that makes functions is written out where it is used"""
    code, macros, macro = {}, {}, None
    for _, text in texts:
        for line in text.split("\n"):
            m = re.match(r"\s*%macro\s+(\w+)", line)
            if m:
                macro = macros.setdefault(m[1], [])
            elif re.match(r"\s*%endmacro", line):
                macro = None
            elif macro is not None:
                macro.append(line.split(";")[0])
    makes = {n for n, b in macros.items() if any(re.match(r"%\{?\d\}?\w*:", x) for x in b)}
    for _, text in texts:
        name, inside = None, False
        for line in text.split("\n"):
            line = line.split(";")[0].rstrip()
            if re.match(r"\s*%(macro|endmacro)", line):
                inside = "endmacro" not in line
            elif not inside:
                m, lines = re.match(r"\s*(\w+)\s+(.+)", line), [line]
                if m and m[1] in makes:
                    given = [a.strip() for a in m[2].split(",")]
                    lines = [re.sub(r"%\{?(\d)\}?", lambda k: given[int(k[1]) - 1] if int(k[1]) <= len(given) else "", x) for x in macros[m[1]]]
                for x in lines:
                    m = re.match(r"([A-Za-z_]\w*):(.*)", x)
                    if m:
                        if name and code[name] and code[name][-1].split()[0] not in ("ret", "jmp"):
                            code[name].append("jmp " + m[1])
                        name, x = m[1], m[2]
                        code.setdefault(name, [])
                    if name and x.strip() and not DATA.match(x):
                        code[name].append(x.strip())
    return code, macros


@functools.lru_cache(maxsize=8)
def pack(files, folder, sm120):
    """(reads(function) -> (places, names of flags' bits), rows) of a pack"""
    at = places(dict(files)[OPS + "ops.inc"])
    texts = sources(files, folder, sm120)
    code, macros = functions(texts)
    more = {n: v for t in [dict(files)[OPS + "ops.inc"], *(t for _, t in texts)] for n, v in re.findall(r"^\s*%define\s+([A-Z]{2,3}F?_\w+)\s+(\([^;\n]*F_[^;\n]*\))", t, re.M)}      # (several flags by one name)
    field = {n: v for n, v in at.items() if re.match(r"[A-Z0-9]{2,4}A_", n)}

    @functools.lru_cache(maxsize=None)
    def reads(start):
        seen, todo, found, bits = {start}, [start], set(), set()
        while todo:
            now = todo.pop()
            for line in code.get(now, ()) or macros.get(now, ()):
                line = re.sub(r"\b[A-Z]{2,3}F?_\w+", lambda m: more.get(m[0], m[0]), line)
                bits.update(re.findall(r"\b[A-Z]{2,3}F_\w+", line))
                for n, plus in re.findall(r"\b([A-Z0-9]{2,4}A_\w+)((?:\s*\+\s*\w+)*)", line):
                    if n in field:
                        add = [x.strip() for x in plus.split("+")[1:]]
                        first = field[n] + sum(int(x) for x in add if x.isdigit())
                        found.add(first)
                        if any(not x.isdigit() for x in add):       # (a place counted by a register: all that follow)
                            found.update(range(first, first + 48, 4))
                m = INTO.match(line)
                for n in [m[1]] if m else line.split()[:1]:
                    if n in (code if m else macros) and n not in seen:
                        seen.add(n)
                        todo.append(n)
        return found, bits
    rows, said = [], {n: v for _, t in texts for n, v in re.findall(r"^\s*%define\s+(\w+)\s+(FAM_\w+|F\w+)\s*(?:;.*)?$", t, re.M)}
    absent = {n for _, t in texts for n in re.findall(r"^\s*%define\s+SM86ONLY_(\w+)", t, re.M)}
    for path, text in texts:
        for number, line in enumerate(text.split("\n"), 1):
            m = re.match(r"\s*(\w*ROWF?_?)\s+(.*?)\s*(?:;.*)?$", line)
            cells = [c.strip() for c in m[2].split(",")] if m else []
            i = next((i for i, c in enumerate(cells[:2]) if re.fullmatch(r"OP_\w+", c)), None)
            if i is None or len(cells) < i + 19:
                continue
            family = cells[i + 4]
            while family in said:
                family = said[family]
            if sm120 and cells[i + 10] in absent:       # (ROW leaves it out: sm120_absent.inc)
                continue
            assert family.isdigit() or family in at, (path, number, family)
            rows.append((cells[i][3:].lower(), int(family) if family.isdigit() else at.get(family, 0), cells[i + 3], [c for c in (cells[i + 8], cells[i + 15], cells[i + 16]) if c != "0"],
                         " ".join(cells[i + 19:] + cells[:i]), cells[i + 10], (path, number)))
    return reads, rows


@functools.lru_cache(maxsize=2)
def calls(files):
    """[(family's number, program, op, {key: value}, its flags' bits)] of the programs"""
    out = []
    for path, text in files:
        m = re.search(r"^family\s+\w+\s+(\d+)", text, re.M)
        if not path.startswith(OPS + "families/") or not m:
            continue
        said = dict(re.findall(r"^\s*%define\s+(\w+)[ \t]+(.*?)\s*(?:;.*)?$", text, re.M))
        for line in text.split("\n"):
            c = re.match(r"\s*(\w+)\s+(?=\w+=)", line.split(";")[0])
            if c:
                given = {k: v.strip() for k, v in re.findall(r"(?<![=<>!\w])(\w+)=(?!=)(.*?)(?=\s+\w+=(?!=)|$)", line.split(";")[0])}
                flags = given.get("flags", "")
                out.append((int(m[1]), path.rsplit("/", 1)[1][:-4], c[1], given, functools.reduce(lambda a, b: a | int(b), re.findall(r"\b\d+\b", said.get(flags, flags)), 0)))
    return out


def asks(op, given, bits):
    """the bits of a row's mode that the call needs (graph.asm feat_ok)"""
    if op == "attention":
        return {b for k, b in (("window", "PM_WINDOW"), ("sink", "PM_SINK")) if given.get(k, "0") != "0"}
    more = op in ("moe_route", "moe_glu") and (bits > 1 or any(given.get(k, "0") != "0" for k in ("act", "sum", "bias", "bg")) or op == "moe_glu" and "w1" not in given)
    return {"PM_MOEX"} if more else set()


@functools.lru_cache(maxsize=2)
def lacking(files):
    """{(file, line, "kernel:what the call says"): {(pack, program)}}"""
    inc = places(dict(files)[OPS + "ops.inc"])
    place, out = keys(dict(files)[OPS + "opg.inc"]), {}
    for name, (folder, sm120) in PACKS.items():
        if not any(p.startswith(KERNELS + folder + "/") for p, _ in files):
            continue
        reads, rows = pack(files, folder, sm120)
        have = {(r[0], f) for r in rows for f in ((1, 2) if r[1] == 0 else (r[1],))}
        # a program with a call that no row of the pack is for doesn't start there
        off = {program for number, program, op, *_ in calls(files) if "OP_" + op.upper() in inc and op != "lane" and (op, number) not in have}
        for op, family, many, fns, mode, kernel, where in rows:
            seen, bits = set(), set()
            for f in fns:
                a, b = reads(f)
                seen, bits = seen | a, bits | b
            for number, program, called, given, flags in calls(files):
                if called != op or program in off or family not in (0, number) or not all(b in mode for b in asks(op, given, flags)):
                    continue
                for k in set(MAY.get(op, "").split()) & set(given):
                    p = place.get("%s_%s" % (op, k), place.get("_" + k))
                    if given[k] == "0" or k in STRIDES and many == "ONE" or p is None or p in seen or 208 <= p < 228 and 232 + (p - 208) * 2 in seen or p == 36 and 184 in seen or p == 32 and 176 in seen:
                        continue
                    out.setdefault(where + ("%s:%s" % (kernel, k),), set()).add((name, program))
                for n in SAID.get(op, "").split():
                    if flags & inc.get(n, 0) and n not in bits:
                        out.setdefault(where + ("%s:%s" % (kernel, n),), set()).add((name, program))
    return out



FILES = r"^gpu/bm/(kernels/(sm86|sm70|gfx11)/\w+\.(asm|inc)|runtime/ops/(opg\.inc|ops\.inc|families/\w+\.asm))$"


@rule("one-way-lacks-a-step", "each kernel that a pack can choose for a call of a graph program looks at all that the call says beside the usual", FILES, exact=True)
def pack_steps(path, text):
    text, *other = text.split("\n=== ")
    now = dict(TREE, **{path: text}, **dict(o.split("\n", 1) for o in other))
    if OPS + "ops.inc" in now and OPS + "opg.inc" in now and KERNELS in path:
        found = lacking(tuple(sorted((p, t) for p, t in now.items() if re.match(FILES, p))))
        yield from sorted((number, what) for at, number, what in found if at == path)


PLANT = ("ROW OP_DELTA, WT_F32, LAY_GGUF, MANY, FAM_QWEN35, 1, 1, 0, p_one, 0, k_one, 32, 0, 128, 1, q_one, 0, 0, 0\n"
         "%macro P_TWO 1\n%1:\n    call more\n    ret\n%endmacro\nP_TWO p_one\nmore:\n    cmp dword [rdi+DTA_NV],0\n@    ret\nq_one:\n    mov rax,[rsi+DTA_STATE]\n    ret\n"
         "\n=== gpu/bm/runtime/ops/ops.inc\n%define OP_DELTA 11\n%define FAM_QWEN35 2\n%define OPA_AUX 48\n%define OPA_A3 208\n%define OPA_A3_VA 232\n%define DTA_STATE (OPA_AUX + 0)\n%define DTA_NV (OPA_AUX + 12)\n"
         "\n=== gpu/bm/runtime/ops/opg.inc\n%define OPG_KO__a6 220\n%define OPG_KO_delta_nv 60\n%define OPG_KO_delta_state 48\n"
         "\n=== gpu/bm/runtime/ops/families/x.asm\nfamily x 2\n    delta in=q a6=hg out=o state=ss nv=hv\n")
LOOK = "    cmp dword [rdi+OPA_A3+12],NO_ACT\n"
planted("pack-steps", KERNELS + "gfx11/ops_pack.asm", [PLANT.replace("@", ""), PLANT.replace("@", "    ret\nother:\n" + LOOK)], PLANT.replace("@", LOOK))
