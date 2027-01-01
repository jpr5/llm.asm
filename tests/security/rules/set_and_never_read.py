"""A switch or an option that is taken, documented, and then read by nobody: whoever sets it believes that something is on.

  Go       a flag that is bound to a field (fs.StringVar(&a.token, "token", ..)): the field has to be read in its package
           (one that is bound to a variable of its own is the compiler's business)
  Python   ap.add_argument("--slots"): a.slots, or its name as a text for getattr or vars, has to be in the file
  shell    case ... --slots) slots=$2: $slots has to be in the script, or in one that it reads in
  engines  the variables that the command line of an engine sets (opt_.. of the CPU engines and the Mac's, OPTIONS of tie-gpu): each has to be
           read somewhere in that engine's source, not only written"""
import functools
import os
import re

from base import TREE, matching, planted, rule

BOUND = re.compile(r"(?:\boneVar|\.(?:String|Bool|Int|Int64|Uint|Uint64|Float64|Duration|Text)?Var)\((?:\w+,\s*)?\s*(?:\([^()]*\)\()?&(\w+(?:\.\w+)+)\)?,\s*\"([\w-]+)\"")
OPTION = re.compile(r"\.add_argument\(")
CASE = re.compile(r"^\s*(--?[\w-]+(?:\s*\|\s*--?[\w-]+)*)\)\s*(.*)$")
SETS = re.compile(r"(?:^|[;&\s])([a-zA-Z_]\w*)=")


def package(path, field):
    """where a field can be read: in its package, and one with a capital letter in every other"""
    here = os.path.dirname(path)
    return [reads(t) for p, t in TREE.items() if (os.path.dirname(p) == here or field[0].isupper()) and p.endswith(".go") and not p.endswith("_test.go")]


@functools.lru_cache(maxsize=None)
def reads(text):
    """the fields that a Go file reads: not where they are bound to a flag, nor where they are only set"""
    return set(re.findall(r"\.(\w+)\b(?!\s*=[^=])", "\n".join(BOUND.sub("", code(line)) for line in text.split("\n"))))


def code(line):
    return line.split("//")[0]


def go(path, text):
    for m in BOUND.finditer(text):
        field = m[1].split(".")[-1]
        others = package(path, field) or [reads(text)]
        number = text.count("\n", 0, m.start()) + 1
        if not any(field in x for x in others):
            yield number, text.split("\n")[number - 1]


def call(text, at):
    """the text of the call whose bracket is at `at`"""
    depth, quote, i = 0, None, at
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if not depth:
                return text[at:i + 1]
        i += 1
    return text[at:]


@functools.lru_cache(maxsize=None)
def module(name):
    return [t for p, t in TREE.items() if p.endswith("/" + name)]


def imported(text, seen):
    """the text of the modules of ours that a program reads in, and of those that they read in: options are handed on to them"""
    out = ""
    for m in re.finditer(r"^\s*(?:import|from)\s+([\w.]+(?:\s+as\s+\w+)?(?:\s*,\s*[\w.]+(?:\s+as\s+\w+)?)*)", text, re.M):
        for name in re.split(r"\s*,\s*", m[1]):
            name = name.split()[0].split(".")[-1] + ".py"
            if name not in seen:
                seen.add(name)
                for t in module(name):
                    out += t + imported(t, seen)
    return out


def python(path, text):
    if re.search(r"\bvars\(|\*\*a\b|__dict__", text):       # (all of them are handed on)
        return
    for m in OPTION.finditer(text):
        body = call(text, m.end() - 1)
        names = re.findall(r"""^\(\s*["'](-{0,2}[\w-]+)["'](?:\s*,\s*["'](-{1,2}[\w-]+)["'])?""", body)
        dest = re.search(r"""dest\s*=\s*["'](\w+)["']""", body)
        if not names or re.match(r"""\(\s*["'][^"']*["']\s*\+""", body) or re.search(r"""action\s*=\s*["'](help|version)["']""", body):
            continue
        long = next((n for n in names[0] if n.startswith("--")), names[0][0])
        name = dest[1] if dest else long.lstrip("-").replace("-", "_")
        rest = text[:m.start()] + text[m.start() + len(m[0]) - 1 + len(body):]
        reading = r"\.%s\b(?!\s*=[^=])|[\"']%s[\"']" % (name, name)
        if not re.search(reading, rest) and not re.search(reading, imported(text, set())):
            yield text.count("\n", 0, m.start()) + 1, text.split("\n")[text.count("\n", 0, m.start())]


def script(path, text):
    known = text
    for other in re.findall(r"^\s*(?:\.|source)\s+\S*?([\w.-]+)[\"']?\s*$", text, re.M):
        known += "".join(t for p, t in TREE.items() if p.endswith("/" + other))
    for number, line in enumerate(text.split("\n"), 1):
        m = CASE.match(line)
        if not m:
            continue
        for name in set(SETS.findall(m[2])):
            if not re.search(r"\$\{?[#!]?%s\b|\bexport\b[^\n]*\b%s\b|\(\([^)]*\b%s\b|\b%s\b\s*(?:[-+*/<>]|==)" % ((re.escape(name),) * 4), known.replace(line, "", 1)):
                yield number, line


@rule("setting-without-effect", "who reads this switch? Whoever sets it believes that it does something", r"^(?!00-engine/|0[123]-|gpu/upstream/|rock-4d/|scripts/verify-train-np/).*\.(go|py|sh)$", tests=True)
def set_and_never_read(path, text):
    yield from (go if path.endswith(".go") else python if path.endswith(".py") else script)(path, text)


planted("set-and-never-read", "server/cmd/x/x.go", ['\tfs.StringVar(&a.token, "token", "", "bearer token")\n\ta.token = "x"\n', '\tfs.Var(&a.kinds, "kind", "which")\n'],
        '\tfs.StringVar(&a.token, "token", "", "bearer token")\n\tsend(a.token)\n')


ENGINES = {"01-qwen3-inference/main.asm": r"^(01-qwen3-inference|shared)/", "aarch64/main.s": r"^aarch64/[^/]*$", "gpu/metal/main.s": r"^gpu/metal/[^/]*$",
           "gpu/vfio/worker.asm": r"^gpu/(vfio|bm|bm/linux)/[^/]*$"}
OPTIONS = r"g_\w+_(?:arg|ask|path)|g_options|g_worker|g_chat_form|g_slots_mode|gs_mode|s_env_\w+"
VARIABLE = re.compile(r"\b(opt_\w+|%s)\b" % OPTIONS)
WRITES = r"(?:\.?(?:global|globl|extern|comm)\b|%s\s*:|%s\s+(?:res|d)[bdwq]\b|mov\s+(?:qword |dword |byte |word )?\[(?:rel )?%s[^\]]*\]\s*,|v?movss\s+\[(?:rel )?%s|ST[QGR]\w*\s|str\w?\s)"


def asm_lines(name):
    """the code of an engine's source without its comments"""
    return [re.split(r";|//", line)[0].strip() for p, t in matching(ENGINES[name]) if p.endswith((".asm", ".s", ".inc")) for line in t.split("\n")]


@rule("setting-without-effect", "who reads what this option of an engine sets?", r"^(01-qwen3-inference/main\.asm|aarch64/main\.s|gpu/metal/main\.s|gpu/vfio/worker\.asm)$", exact=True)
def option_never_read(path, text):
    here = asm_lines(path) + [re.split(r";|//", line)[0].strip() for line in text.split("\n")]
    uses = {}
    for line in here:
        for name in set(VARIABLE.findall(line)):
            uses.setdefault(name, []).append(line)
    for name in sorted(set(VARIABLE.findall("\n".join(re.split(r";|//", line)[0] for line in text.split("\n"))))):
        n = re.escape(name)
        if all(re.match(WRITES % (n, n, n, n), line) for line in uses.get(name, [])):
            yield 1, name


planted("option-never-read", "01-qwen3-inference/main.asm", ["f:\n    mov [rel opt_new], eax\nopt_new: resd 1\n", "f:\n    mov dword [rel opt_new], 1\n"], "f:\n    mov [rel opt_new], eax\n    cmp dword [rel opt_new], 0\n")
planted("option-never-read", "gpu/vfio/worker.asm", ["f:\n    mov [rel g_new_arg],rax\ng_new_arg: resq 1\n", "s_env_new:      db \"TIE_NEW=\", 0\n"], "f:\n    mov [rel g_new_arg],rax\n    cmp qword [rel g_new_arg],0\n    lea rdi,[rel s_env_new]\ns_env_new: db \"TIE_NEW=\", 0\n")


# The command line of the two GPU engines on ARM64 is one table (gpu/metal/args.s): what a row or a routine there writes is read by each of them
TABLE = "gpu/metal/args.s"
SHARED = r"^gpu/metal/(args|worker|prog|gguf|util|cpu\w+)\.s$|^gpu/metal/(ropes|longrope)\.inc$|^aarch64/(gguf|tokenizer|pretok|jgram)\.s$"
BOTH = {TABLE: SHARED + r"|^gpu/metal/[^/]*$", "gpu/arm64/main.s": SHARED + r"|^gpu/arm64/[^/]*$"}      # the Mac's; the one for NVIDIA's cards
ROWS = re.compile(r"\bAROW\s+\w+,\s*(\w+),\s*AR_(?:TEXT|CTX|NOTED|NUM|SET)\b|\bstr\s+\w+,\s*\[\w+,\s*(\w+)@PAGEOFF\]")
WRITTEN = r"\s*(?:AROW\b|\.\w+\b|str\b|stg\b|adrp\b|%s:)"


@rule("setting-without-effect", "does this GPU engine on ARM64 read what the option sets?", r"^gpu/(metal/args|arm64/main)\.s$", exact=True)
def shared_option_unread(path, text):
    table = text if path == TABLE else TREE.get(TABLE, "") + text
    code = [line.split("//")[0] for p, t in {**TREE, path: text}.items() if re.search(BOTH[path], p) and p.endswith((".s", ".inc")) for line in t.split("\n")]
    for name in sorted({a or b for a, b in ROWS.findall("\n".join(line.split("//")[0] for line in table.split("\n")))}):
        if not any(re.search(r"\b%s\b" % name, line) and not re.match(WRITTEN % name, line) for line in code):
            yield 1, name


planted("shared-option-unread", TABLE, ["        AROW    o_new, g_new_option, AR_NUM\n", "f:\n        adrp    x1, g_new_option@PAGE\n        str     x0, [x1, g_new_option@PAGEOFF]\n"],
        "        AROW    o_new, g_new_option, AR_NUM\nf:\n        LDRG    x0, g_new_option\n")
