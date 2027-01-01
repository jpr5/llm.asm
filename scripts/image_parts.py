#!/usr/bin/env python3
"""What a no-OS CPU image can be built without: read from the model file it is for and the cloud it goes to.

  image_parts.py list MODEL.gguf                    what the file needs, and the parts that it doesn't
  image_parts.py build MODEL.gguf CLOUD OUT [ARG..] make the boot file with only what the image can reach
                                                    CLOUD: aws, azure, gcp or any.  ARG: more for make (BM_VIRTIO=1: with QEMU's card)
  image_parts.py prove OUT                          show that the parts are gone from OUT/BOOTAA64.EFI: whatever the linker
                                                    dropped, no 32 bytes of its code in a row are in the file
An image has all parts unless its model file itself is in scripts/image_parts_ran.tsv: it has run in an image without
them.  TRY=yes in the environment: build that image, to run it.
RAW_ARCH=amd64 in the environment: the same for x86-64 (BOOTX64.EFI).

Nobody chooses anything here: the model file and the cloud decide.  The parts are in scripts/image_parts.tsv, x86-64's in
scripts/image_parts_x86.tsv.
"""
import hashlib
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         20: "IQ4_NL", 21: "IQ3_S", 23: "IQ4_XS", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
         16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 22: "IQ2_S", 29: "IQ1_M", 43: "E4M3"}
# what shared/model_rules.inc reads (MR_FAMILY): one that isn't here is built whole
FAMILIES = {"qwen3", "qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp", "llama", "qwen2", "granite", "phi3", "gemma4", "muse-glimmer",
            "gpt-oss", "granitehybrid", "nemotron_h", "nemotron_h_moe", "inkling2_loop", "deepseek41"}
# whose rules for tools an image has (server/internal/rules/tools.rules, "group"): those of every template that a file of this
# architecture can have (server/archtmpl.go)
RULES = {"qwen3": "qwen3", "qwen3moe": "qwen3 plain coder", "qwen35": "qwen35", "qwen35moe": "qwen35", "qwen3next": "plain coder", "qwen4exp": "qwen4", "llama": "llama mistral own",
         "qwen2": "plain own", "granite": "granite3 plain lightning", "granitehybrid": "plain", "phi3": "phi own", "gemma4": "gemma", "muse-glimmer": "muse",
         "gpt-oss": "harmony", "nemotron_h": "lightning", "nemotron_h_moe": "lightning", "inkling2_loop": "inkling", "deepseek41": "dsml"}
CLOUDS = {"any": 0, "aws": 1, "azure": 2, "gcp": 3}
CPU = os.environ.get("RAW_ARCH", "arm64")
X86 = CPU == "amd64"
HOST = platform.machine().replace("AMD64", "x86_64")
# the Makefile's names for a cross build: the release makes the ARM64 images on an x86-64 machine
CROSS = ("" if HOST == "x86_64" else "x86_64-linux-gnu-") if X86 else ("" if HOST == "aarch64" else "aarch64-linux-gnu-")
BOOT = "BOOTX64.EFI" if X86 else "BOOTAA64.EFI"
NAMED = os.path.join(ROOT, "scripts/image_parts_x86" if X86 else "scripts/image_parts")
SETS = NAMED + "_sets.tsv"
TLS = os.path.abspath(os.environ.get("TLS_BUILD") or os.path.join(ROOT, "build/tls"))
Q35 = {"qwen35", "qwen35moe", "qwen3next", "qwen3moe", "qwen4exp"}      # x86-64: the engine's other build (BMX_ENGINE=asmllm-qwen35)


def header(path):
    """a GGUF file's metadata (arrays left out) and the types of its tensors"""
    with open(path, "rb") as f:
        def get(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def text():
            n = get("Q")
            if n > 1 << 20:
                sys.exit("%s: a string of %d bytes" % (path, n))
            return f.read(n).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return text()
            if t == 9:
                kind, n = get("I"), get("Q")
                for _ in range(n):
                    value(kind)
                return None
            return get({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])

        if f.read(4) != b"GGUF":
            return None, None
        get("I")
        tensors, keys = get("Q"), get("Q")
        meta = {}
        for _ in range(keys):
            k = text()
            meta[k] = value(get("I"))
        types = set()
        for _ in range(tensors):
            text()
            for _ in range(get("I")):
                get("Q")
            t = get("I")
            if t not in TYPES:
                sys.exit("%s: tensor type %d is not one the engine knows" % (path, t))
            types.add(TYPES[t])
            get("Q")
    return meta, types


def parts():
    res = []
    with open(NAMED + ".tsv") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                name, when, names = line.rstrip("\n").split("\t")
                res.append((name, when, names.split()))
    return res


LINUX = tuple(name for name, when, _ in parts() if when.startswith("never:"))   # what only the Linux engine has: no model decides about these


def absent(path):
    """the parts that this file never needs"""
    meta, types = header(path)
    gguf = meta is not None
    if not gguf:                                # .asmbin (docs/build-your-own.md): Qwen3's or Qwen3.5's
        with open(path, "rb") as f:
            h = f.read(256)
        version, flags = struct.unpack_from("<4xI52xI", h) if len(h) == 256 else (0, 0)
        if not 1 <= version <= 4 or flags & 64:
            sys.exit("%s is neither a GGUF file nor an .asmbin file" % path)
        stride, flags2 = struct.unpack_from("<Q", h, 88)[0], struct.unpack_from("<I", h, 168)[0]
        q35 = version == 3 and stride == 0      # (a layer table; a version 3 with one stride for all is Qwen3 with Q4)
        meta = {"general.architecture": "qwen35" if q35 else "qwen3", "tokenizer.ggml.model": "gpt2"}
        types = {"F32", "Q8_0"} | ({"Q4_0", "Q4_K"} if flags & 56 or q35 and flags2 & 4 else set())
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        sys.exit("%s names no architecture" % path)
    return arch, sorted(types), unneeded(arch, meta.get(arch + ".expert_count") or 0, meta.get("tokenizer.ggml.model"), types, gguf)


def unneeded(arch, moe, tok, types, gguf):
    """the parts that a model with such a header never needs"""
    if arch not in FAMILIES:
        return []
    need = {"moe": moe > 0 or arch in ("qwen4exp", "gpt-oss", "inkling2_loop", "nemotron_h_moe", "deepseek41"), "asmbin": not gguf, "gguf": gguf,
            **{p: False for p in LINUX},
            "others": arch != "qwen3", "spm": tok != "gpt2"}
    for name, when, _ in parts():
        if name in need:
            continue
        w = when.split()
        need[name] = bool(types & set(w[2:])) if w[0] == "tensor" else arch in w
    # what one family's code borrows from another's file
    need["v3"] = need.get("v3") or not gguf     # (x86-64 has no such part)
    if need["inkling"] or need["qwen4"]:
        need["gemma"] = need["gptoss"] = need["experts4"] = need["moe"] = need["inkling"] = need["qwen4"] = True
    if need["gptoss"] or need["gemma"] or need["mamba"]:
        need["moe"] = True
    if need["moe"]:
        need["q4_0"] = True
    need["nemoe"] = arch == "nemotron_h_moe"
    return [p for p in parts() if not need[p[0]]]


def kind(gone):
    """the parts that a model decides about, as one line"""
    return " ".join(p[0] for p in gone if p[0] not in LINUX)


def tried():
    """(family, parts left out) that image_parts_test.py run has compared with the whole engine"""
    if not os.path.exists(SETS):
        return set()
    with open(SETS) as f:
        return {tuple(l.rstrip("\n").split("\t")) for l in f if l.strip() and not l.startswith("#")}


def ran():
    """(sha256 of a model file, parts left out) that has run in an image without them"""
    if not os.path.exists(NAMED + "_ran.tsv"):
        return set()
    with open(NAMED + "_ran.tsv") as f:
        return {tuple(l.rstrip("\n").split("\t")[1:3]) for l in f if l.strip() and not l.startswith("#")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tools(out, gone):
    """the list for asm_split.py and the linker's script, in the folder out"""
    cut = os.path.join(out, "cut.txt")
    with open(cut, "w") as f:
        for name, when, names in gone:
            for n in names:
                f.write("%s\t%s: %s\n" % (n, name, when))
    if os.path.exists(cut + ".found"):
        os.unlink(cut + ".found")
    ld = os.path.join(out, "ld.sh")
    with open(ld, "w") as f:                    # matmul is joined with its switches with -r: the sections stay apart
        f.write('#!/bin/sh\ncase " $* " in\n*" -r "*) exec ${REAL_LD:-%sld} --unique=".text.*" "$@" ;;\n'
                '*) exec ${REAL_LD:-%sld} --gc-sections --print-gc-sections -Map="%s/image.map" "$@" 2> "%s/dropped" ;;\nesac\n' % (CROSS, CROSS, out, out))
    os.chmod(ld, 0o755)
    return cut, ld


def assembler(cut):
    """make's variable for the assembler, with the list in it"""
    if X86:
        return "NASM=python3 %s nasm %s %s" % (os.path.abspath(__file__), cut, os.environ.get("REAL_NASM", "nasm"))
    return "A64_AS=python3 %s/scripts/asm_split.py --cut %s %s" % (ROOT, cut, os.environ.get("REAL_AS", CROSS + "as"))


def nasm(cut, args):
    """nasm ARGS through nasm_split.py, with those lines of the list whose function this source has"""
    o = args.index("-o")
    text = subprocess.run([args[0], "-E"] + args[1:o] + args[o + 2:], stdout=subprocess.PIPE, check=True).stdout.decode("utf-8", "replace")
    labels = set(re.findall(r"^\s*([A-Za-z_]\w*):", text, re.M))
    with open(cut) as f:
        mine = [l for l in f if l.split()[0] in labels]
    with tempfile.NamedTemporaryFile("w", suffix=".cut") as f:
        f.writelines(mine)
        f.flush()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/nasm_split.py"), "--cut", f.name] + args).returncode
    if not r and mine:
        with open(cut + ".found", "a") as f:
            f.write("".join(l.split()[0] + "\n" for l in mine))
    return r


def rules(arch):
    """the number that says so to the assembler, TR_KINDS"""
    with open(os.path.join(ROOT, "shared/tool_rules.inc")) as f:
        bits = dict(re.findall(r"^TR_NUM RK_(\w+), (\d+)$", f.read(), re.M))
    return sum(int(bits[k]) for k in RULES[arch].split()) if arch in RULES else int(bits["ALL"])


def build(model, cloud, out, more):
    arch, types, gone = absent(model)
    if (arch, kind(gone)) not in tried():
        print("%s (%s): nobody has tried an engine without %s, so this image has all parts" % (os.path.basename(model), arch, kind(gone) or "-"))
        gone = []
    elif os.environ.get("TRY") != "yes" and (sha256(model), kind(gone)) not in ran():
        print("%s (%s): this file hasn't run in an image without %s, so this image has all parts" % (os.path.basename(model), arch, kind(gone)))
        gone = []
    os.makedirs(out, exist_ok=True)
    out = os.path.abspath(out)
    cut, ld = tools(out, gone)
    b = os.path.join(out, "build")
    shutil.rmtree(b, ignore_errors=True)
    tr = rules(arch if gone else None)
    sym = ["--defsym BM_CLOUD=%d" % CLOUDS[cloud], "--defsym TR_KINDS=%d" % tr] + ["--defsym " + a for a in more if a.startswith("BM_VIRTIO=")]
    args = ["make", "-C", ROOT, "-j%d" % (os.cpu_count() or 1), "BUILD=" + b, assembler(cut)]
    if X86:
        name = "asmllm-qwen35" if arch in Q35 else "asmllm"
        args += ["baremetal-x86-nitro-tls", "BMX_ENGINE=" + name, "BMX_PARTS=-DBM_CLOUD=%d -DTR_KINDS=%d" % (CLOUDS[cloud], tr), "TLS_BUILD=" + TLS, "X86_LD=" + ld]
        d = os.path.join(b, "x86/bm/nitro-tls-" + name)
    else:
        args += ["baremetal-a64-tls", "BM_ENGINE=asmllm", "BM_PARTS=" + " ".join(sym), "BM_TLS_LIB=" + os.path.join(TLS, "tls-aarch64.o"), "A64_LD=" + ld]
        d = os.path.join(b, "a64/bm/tls-asmllm-dual")
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(out, "make.log"), "w") as f:
        f.write(r.stdout)
    if r.returncode:
        sys.exit("\n".join(l for l in r.stdout.split("\n") if re.search(r"rror|undefined|cut", l))[-3000:] or r.stdout[-2000:])
    found = set()
    if gone and os.path.exists(cut + ".found"):
        with open(cut + ".found") as f:
            found = set(f.read().split())
    wrong = [n for name, _, names in gone for n in names if n not in found and not (name == "split" and "split_none" in found)]     # (make without SPLITTING=1)
    if wrong and not X86:                       # (x86-64: the engine's two builds don't have the same functions)
        sys.exit("%s.tsv: no source has %s" % (NAMED, " ".join(wrong)))
    smallest = gone and not {p[0] for p in parts()} - {p[0] for p in gone} - {"gguf", "asmbin", "v3"}
    new = unlisted(out) if smallest else []
    if new and os.environ.get("RECORD") != "yes":
        sys.exit("In every model's image, and in no list: %s\nA part that only some models need goes into %s.tsv, what every model needs into %s_all.tsv (docs/BAREMETAL.md, \"A new part\")"
                 % (", ".join("%s (%s)" % (n, o) for o, n in new), os.path.basename(NAMED), os.path.basename(NAMED)))
    if new:
        with open(NAMED + "_all.tsv", "a") as f:
            f.writelines("%s\t%s\n" % x for x in new)
    for f in ("image.elf", BOOT):
        subprocess.run(["cp", os.path.join(d, f), out], check=True)
    print("%s (%s; %s), %s: without %s\n%s: %d bytes" % (os.path.basename(model), arch, " ".join(types), cloud, " ".join(p[0] for p in gone),
          os.path.join(out, BOOT), os.path.getsize(os.path.join(out, BOOT))))


def sections(path):
    """an object's code sections: name -> its bytes, and where the linker writes into them"""
    with open(path, "rb") as f:
        b = f.read()
    off, = struct.unpack_from("<Q", b, 0x28)
    size, n, names = struct.unpack_from("<HHH", b, 0x3A)
    if n == 0:                                  # more than fit into the header
        n, = struct.unpack_from("<Q", b, off + 32)
    if names == 0xFFFF:
        names, = struct.unpack_from("<I", b, off + 40)
    head = [struct.unpack_from("<IIQQQQIIQQ", b, off + i * size) for i in range(n)]
    res = {}
    for i, h in enumerate(head):
        if h[1] == 1 and h[2] & 4:              # PROGBITS, code
            s = head[names][4] + h[0]
            res[i] = [b[s:b.index(b"\0", s)].decode(), b[h[4]:h[4] + h[5]], set()]
    for h in head:
        if h[1] == 4 and h[7] in res:           # RELA
            for o in range(h[4], h[4] + h[5], 24):
                at, info = struct.unpack_from("<QQ", b, o)
                res[h[7]][2].update(range(at, at + (8 if info & 0xFFFFFFFF == 1 else 4)) if X86 else (at & ~3,))
    return {v[0]: (v[1], v[2]) for v in res.values()}


def linked(out):
    """the objects of the image, from the linker's map"""
    with open(os.path.join(out, "image.map")) as f:
        return sorted(set(re.findall(r"^LOAD (\S+\.o)$", f.read(), re.M)))


def prove(out):
    with open(os.path.join(out, BOOT), "rb") as f:
        image = f.read()
    step = 1 if X86 else 4                      # an instruction can start there
    there = {image[i:i + 32] for i in range(0, len(image) - 31, step)}
    dropped = {}
    with open(os.path.join(out, "dropped")) as f:
        for m in re.finditer(r"removing unused section '([^']+)' in file '([^']+)'", f.read()):
            if m.group(1).startswith(".text"):
                dropped.setdefault(m.group(2), set()).add(m.group(1))
    code = found = short = 0
    left = []
    kept = set()                                # code of functions that stay: some have lines in common with one that goes
    objects = {p: sections(p if os.path.isabs(p) else os.path.join(ROOT, p)) for p in linked(out)}
    for path, own in objects.items():
        for n, (b, rel) in own.items():
            if n not in dropped.get(path, ()):
                kept |= {b[i:i + 32] for i in range(0, len(b) - 31, step)}
    for path, names in sorted(dropped.items()):
        for n in names:
            b, rel = objects[path][n]
            code += len(b)
            runs = [b[i:i + 32] for i in range(0, len(b) - 31, 4) if not any(r in rel for r in range(i, i + 32, step))]
            runs = [r for r in runs if len(set(r[i:i + 4] for i in range(0, 32, 4))) > 4]       # (padding, zeros)
            if not runs:
                short += len(b)
            hit = [r for r in runs if r in there and r not in kept]
            if hit:                             # a few: the same lines in a function that stays, with an address in between
                left.append("%s %s: %d of %d, the first at 0x%x" % (os.path.basename(path), n, len(hit), len(runs), image.index(hit[0])))
                found += 4 * len(hit) > len(runs)
    r = subprocess.run([CROSS + "nm", os.path.join(out, "image.elf")], stdout=subprocess.PIPE, text=True).stdout
    names = {l.split()[2] for l in r.splitlines() if len(l.split()) == 3 and l.split()[1] in "tT"}
    with open(os.path.join(out, "cut.txt")) as f:
        cut = [l.split()[0] for l in f if ":" not in l.split()[0]]
    m = subprocess.run([CROSS + "objdump", "-d", "--no-show-raw-insn", os.path.join(out, "image.elf")], stdout=subprocess.PIPE, text=True, errors="replace").stdout
    # (matmul's are there as mf_NAME, and NAME is a jump to it)
    both = lambda n: [p + n for p in ("mf_",) if p + n in names] or [n]
    alive = [n for n in cut if any(x in names and not re.search(r"<%s>:\n[^\n]*\t(b|jmp)\s+[0-9a-f]+ <tie_absent" % re.escape(x), m) for x in both(n))]
    print("%d bytes of code dropped; %d bytes of them in functions too short to look for, or all addresses" % (code, short))
    print("functions that were cut: %d, of which in the image other than as a jump to tie_absent: %d %s" % (len(cut), len(alive), " ".join(alive)))
    print("dropped functions that are in the image (more than a quarter of their runs of 32 bytes): %d%s" % (found, "; a few runs of:" if left else ""))
    for l in left:
        print("  " + l)
    return not found and not alive


def stays(out):
    """what this image is made of: (source, function) for the engine, (source, "*") for the platform's files and HTTPS"""
    dropped = {}
    with open(os.path.join(out, "dropped")) as f:
        for m in re.finditer(r"removing unused section '([^']+)' in file '([^']+)'", f.read()):
            dropped.setdefault(m.group(2), set()).add(m.group(1))
    res = set()
    for o in linked(out):
        where, name = re.search(r"([^/]*)/([^/]+)\.o$", o).groups()
        if where.startswith("platform") or o == os.path.join(TLS, name + ".o"):
            res.add(("platform/" + name if where.startswith("platform") else "tls/tls", "*"))
            continue
        own = {re.sub(r"(\.\d+)?(\.m[xf])?$", "", n[6:]) for n, (b, _) in sections(o if os.path.isabs(o) else os.path.join(ROOT, o)).items()
               if b and n.startswith(".text.") and n not in dropped.get(o, ())}
        res |= {(name, n) for n in own if not n.startswith(".") and not n.endswith(".cut") and not n.isdigit()}
    return res


def unlisted(out):
    """what the smallest images (Qwen3's) still have, and no list names: a new feature that no model asked for"""
    with open(NAMED + "_all.tsv") as f:
        return sorted(stays(out) - {tuple(l.split()) for l in f if l.strip() and not l.startswith("#")})


def main(a):
    if len(a) > 3 and a[0] == "nasm":
        sys.exit(nasm(a[1], a[2:]))
    if len(a) == 2 and a[0] == "list":
        arch, types, gone = absent(a[1])
        print("%s: %s, %s" % (a[1], arch, " ".join(types)))
        for name, when, names in gone:
            print("  without %-8s (%s)" % (name, when))
    elif len(a) == 2 and a[0] == "prove":
        sys.exit(0 if prove(a[1]) else 1)
    elif len(a) >= 4 and a[0] == "build" and a[2] in CLOUDS:
        build(a[1], a[2], a[3], a[4:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
