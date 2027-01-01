"""A test or a script sets something for a program (TIE_X=1, -DX, --defsym X=1) that nothing in the tree reads.

The run is then the ordinary one under another name: a test that compares it with the ordinary one compares a way with itself and can't fail.
Names of ours alone: TIE_, OPS_, XEMU_, NULL_, PFX_, TRACE_, BM_ in the environment, and what nasm, as and a C compiler are given.  An engine reads
a name of the environment in pieces of eight letters ('TIE_CHUN', then 'K='), which counts here, too.  Whether what is read also does something is
another question: rules/second_way.py asks it for each switch of the engines."""
import functools
import re

from base import matching, planted, rule

SCRIPT = r"\.(sh|py|mk|yml|go)$|(^|/)Makefile$|/tie-import$"
SOURCE = r"\.(asm|inc|s|S|c|h|m|metal)$|(^|/)[\w.-]*Dockerfile[\w.-]*$"
ENV = re.compile(r"(?<![\w$({.])((?:TIE|OPS|XEMU|NULL|PFX|TRACE|BM)_[A-Z][A-Z0-9_]*)(?==[^=~]|\"\s*:|'\s*:)")
DEFINED = re.compile(r"(?:^|[\s\"'=(])-D\s?([A-Z][A-Z0-9_]{2,})(?=[=\s\"')]|$)|--defsym[ =]([A-Z][A-Z0-9_]+)=")
THEIRS = re.compile(r"(GGML|LLAMA|CMAKE|LIBSPDM)_|BUILD_SHARED_LIBS$")


@functools.lru_cache(maxsize=4)
def words(files):
    source = "\n".join(re.sub(r"(?m)^\s*(;|//).*$", "", t) for _, t in files)
    return source, frozenset(re.findall(r"\w+", source))


@functools.lru_cache(maxsize=4)
def together(files):
    return "\n".join(t for _, t in files)


@functools.lru_cache(maxsize=None)
def read_by(name, source, scripts):
    rest = (name + "=")[8:]
    if "'%s'" % name[:8] in source and any("'" + rest[:k] + "'" in source for k in (8, 4, 2, 1) if len(rest) >= k):
        return True
    return bool(re.search(r"(?:environ\.get\(|environ\.pop\(|environ\[|[gG]etenv\(|LookupEnv\(|settings\.\w+\(|env\w*\()\s*[\"']%s\b|\$[{(]?%s\b|ifn?def %s\b|\"%s\"\s*,|[\"']%s[\"'] (?:not )?in\b" % ((name,) * 5), scripts))


@rule("set for nobody", "a test or a script sets a name for a program, and no program reads it", r"\.(sh|py|mk|yml)$|(^|/)Makefile$", tests=True)
def set_for_nobody(path, text):
    source, there = words(matching(SOURCE))
    scripts = together(matching(SCRIPT, {path: text}))
    for number, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("#"):
            continue
        for m in [*ENV.finditer(line), *DEFINED.finditer(line)]:
            name = next(x for x in m.groups() if x)
            if not THEIRS.match(name) and name not in there and not read_by(name, source, scripts):
                yield number, name


planted("set-for-nobody", "scripts/gpu/x.sh", ["TIE_NOBODYS=1 python3 t.py\n", 'nasm -DNOBODYS_BUILD=1 x.asm\n', "env OPS_NOBODYS=3 sh x.sh\n"], "TIE_EXACT=t sh t.sh\necho $TIE_EXACT\n# TIE_NOBODYS=1\n")
