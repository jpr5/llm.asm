#!/usr/bin/env python3
"""keys.py [check | write] -- which keys of a model file TIE's readers read, found in the readers' sources.

They are written down in keys.tsv, which the tests take them from: a job that tries the numbers of a file on the CPU engines runs
again when a key comes or goes, and not with each change of the GPU engines' sources.  check (the CI job of the tree, on
every push): the sources have exactly these; write: take them down again.

  cpu     both CPU engines, and what the GPU containers and the Mac take from them: shared/model_rules.inc
  graph   the GPU engines' programs: gpu/bm/runtime/ops/families/*.asm (meta(@KEY) and its like)
  loader  what the GPU engines' loaders ask beside their program: gpu/bm, gpu/vfio, gpu/metal, gpu/arm64
  go      tie and the server: server/internal/imagebuild and modelgate, server/ggufname.go
  python  scripts/gguf_to_asmbin.py

cases.py makes files with other values for every one of them. A key that a new line of code reads is in the list by itself;
without a value to begin with (a test file that has it, or a line in cases.py's ABSENT) the test ends with an error.
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# general.architecture -> whose keys the CPU engines read it with (the variant of its line MR_FAMILY)
AS = {"MOE": "qwen35moe", "NEXT": "qwen35moe", "Q3M": "qwen35moe", "Q4X": "qwen35moe", "MUSE": "gemma4", "NEMO1": "granitehybrid", "NEMO2": "granitehybrid", "DS": "gpt-oss"}
KEY = r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*"
FULL = r"(?:general|tokenizer)\.%s" % KEY


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
        return f.read()


def some(*patterns):
    return sorted(os.path.relpath(p, ROOT) for x in patterns for p in glob.glob(os.path.join(ROOT, x)))


def code(path):
    """a source without its comments"""
    mark = {".asm": ";", ".inc": ";", ".s": "//", ".go": "//", ".py": "#"}[os.path.splitext(path)[1]]
    return "\n".join(re.sub(r"(^|\s)%s.*" % re.escape(mark), "", x) for x in read(path).split("\n"))


def cpu():
    """architecture -> its keys, without the prefix; "" -> the keys that have none"""
    rules = read("shared/model_rules.inc")
    nine = re.findall(r'"\.([^"]+)"', re.search(r"^MR_NINE (.*)", rules, re.M).group(1))
    names = re.findall(r'^MR_KEY \w+,\s*"([^"]+)"', rules, re.M)
    names += [p + "." + k for p in re.findall(r'^MR_KEYS9 \w+,\s*"([^"]+)"', rules, re.M) for k in nine]
    out = {"": {k for k in names if re.fullmatch(FULL, k)}}
    for arch, variant in re.findall(r'^MR_FAMILY \w+,\s*\d+,\s*"([^"]+)",\s*(\w+)', rules, re.M):
        if variant != "PLAIN" and variant not in AS:
            sys.exit("keys.py: the variant %s of %s is new: whose keys does it read (AS)?" % (variant, arch))
        prefix = AS.get(variant, arch) + "."
        out[arch] = {k[len(prefix):] for k in names if k.startswith(prefix)}
        if variant == "DS":                     # and those of its own
            out[arch] |= {k[len(prefix):] for k in re.findall(r'^MR_OWN \w+,\s*"([^"]+)"', read("shared/ds_rules.inc"), re.M)}
    return out


def graph():
    out = {"": set()}
    line = r"^\s*arch\s+(.+)$"
    for path in some("gpu/bm/runtime/ops/families/*.asm"):
        if path.endswith("programs.asm"):
            continue
        text = code(path)
        for other in re.findall(r'%include\s+"(\w+\.asm)"', text):      # one family's program with another's text
            text += code(os.path.join(os.path.dirname(path), other))
        archs = [a.strip(' "') for a in re.findall(line, text, re.M)]
        if not archs:
            sys.exit("keys.py: %s has no line arch" % path)
        for a in archs:
            out.setdefault(a, set()).update(re.findall(r"@(%s)" % KEY, text))
        out[""].update(re.findall(r'"(%s)"' % FULL, text))
    return out


def loader():
    out, archs = {"": set(), "*": set()}, set(cpu())      # (a family's own name is no key)
    for path in some("gpu/bm/*.asm", "gpu/bm/*.inc", "gpu/bm/runtime/ops/*.asm", "gpu/bm/runtime/ops/*.inc", "gpu/vfio/*.asm", "gpu/metal/*.s", "gpu/arm64/*.s"):
        text = code(path)
        out[""].update(re.findall(r'"(%s)"' % FULL, text))
        out["*"].update(k for k in re.findall(r'^k_\w+:\s*\.asciz\s+"(%s)"' % KEY, text, re.M) if not re.match(r"general|tokenizer|.*\.weight", k) and k not in archs)
    return out


def go():
    """num("K"), arch + ".K", the lists of a file's keys, and the keys that have no prefix"""
    out = {"": set(), "*": set()}
    for path in some("server/internal/imagebuild/*.go", "server/internal/modelgate/*.go", "server/ggufname.go"):
        if path.endswith("_test.go"):
            continue
        text = code(path)
        of = re.search(r'\bsmallModel\s*=\s*"([\w-]+)"', text)      # the rules of a file that goes beside one family's models
        of = out.setdefault(of.group(1), set()) if of else out["*"]
        out[""].update(re.findall(r'"(%s)"' % FULL, text))
        out["*"].update(re.findall(r'\bnum\("(%s)"\)' % KEY, text) + re.findall(r'\barch ?\+ ?"\.(%s)"' % KEY, text))
        for names in re.findall(r"\[\]string\{([^}]*)\}", text):
            names = re.findall(r'"([^"]+)"', names)
            if any(re.fullmatch(r"(attention|ssm|rope|loop|ple)\.%s" % KEY, n) for n in names):
                of.update(n for n in names if re.fullmatch(KEY, n))
    return out


def python():
    text = code("scripts/gguf_to_asmbin.py")
    out = {"": set(re.findall(r'"(%s)"' % FULL, text))}
    for arch in ("qwen3", "qwen35"):
        out[arch] = set(re.findall(r'"%s\.(%s)"' % (arch, KEY), text))
    return out


READERS = {"cpu": cpu, "graph": graph, "loader": loader, "go": go, "python": python}


def found():
    """(architecture or "", key without the prefix) -> the readers that read it"""
    out = {}
    archs = [a for a in cpu() if a]
    for name, find in READERS.items():
        for arch, keys in find().items():
            for a in archs if arch == "*" else [arch]:
                for k in keys:
                    out.setdefault((a, k), set()).add(name)
    return out


def found_families():
    """the architectures that TIE names: the CPU engines'; the GPU engines' programs and tie check may have no other"""
    archs = {a for a in cpu() if a}
    table = re.search(r"archBuild = map\[string\]string\{(.*?)\}", read("server/internal/imagebuild/rules.go"), re.S).group(1)
    more = ({a for a in graph() if a} | set(re.findall(r'"([\w-]+)":', table))) - archs
    if more:
        sys.exit("keys.py: families that shared/model_rules.inc doesn't have: %s" % ", ".join(sorted(more)))
    return sorted(archs)


LIST = "tests/readers/keys.tsv"


def text():
    """keys.tsv as the sources have it now"""
    rows = ["family\t%s" % a for a in found_families()] + ["%s\t%s\t%s" % (a or "-", k, " ".join(sorted(who))) for (a, k), who in sorted(found().items())]
    return "# Which keys of a model file TIE's readers read: architecture (-: a key without one), key, readers.  Made by tests/readers/keys.py write\n" + "\n".join(rows) + "\n"


def lines():
    return [x.split("\t") for x in read(LIST).splitlines() if x and x[0] != "#"]


def every():
    """(architecture or "", key without the prefix) -> the readers that read it"""
    return {("" if x[0] == "-" else x[0], x[1]): set(x[2].split()) for x in lines() if len(x) == 3}


def families():
    return sorted(x[1] for x in lines() if len(x) == 2)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "write":
        with open(os.path.join(ROOT, LIST), "w", encoding="utf-8") as f:
            f.write(text())
    elif what != "check":
        sys.exit(__doc__)
    if read(LIST) != text():
        sys.exit("keys.py: the readers' sources have other keys than %s: python3 tests/readers/keys.py write, and look at what has changed" % LIST)
    print("%d families, %d keys" % (len(families()), len(every())))
