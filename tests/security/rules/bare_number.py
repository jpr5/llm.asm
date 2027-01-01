"""A chat template or a model's family is asked for by a bare number (31 is no template's: a set of 32 bits ends there).  Two branches that each bring one take the same number; one of them gets
another in the merge, and the bare number then means the other one's, without a conflict and without a word from the assembler.  By its name
it can't.  And a name has to have the same number everywhere: server/archtmpl.go's."""
import re

import base
from base import TREE, asm, number_of, planted, rule

# where an engine, an image or a GPU's host program keeps the number (0 is none, or Qwen3's own)
KEPT = r"\b(?:EI_TMPL|CR_KIND|TL_FAMILY|g_tok_tpl|g_tpl_form|GG_TPLK|gg_arch|g_arch|OC_FAM)\b"
GO = "server/archtmpl.go"
NAMED = {"LLAMA31": "Llama31", "LLAMA30": "Llama30", "R1": "R1", "R1THINK": "R1Think", "CHATML": "ChatML", "CHATMLTH": "ChatMLTh", "SMOLLM": "SmolLM", "GEMMA4": "Gemma4", "GEMMA4N": "Gemma4N", "MISTRAL": "Mistral", "GPTOSS": "GptOss", "OSS": "GptOss", "QWEN4": "Qwen4", "MUSE": "Muse",
         "INKLING": "Inkling", "INK": "Inkling", "Q3N": "Qwen3N", "DEEPSEEK": "DeepSeek", "DS": "DeepSeek"}
OTHERS = {"ITEMS", "SEQS", "LAST", "MASK"}      # (TPL_: of the tables, no template's number)
BARE = r"#?\s*(?:0x[0-9a-fA-F]+|[0-9]+)"


def register(name):
    """the same for each width of it: eax, rax and al; w9 and x9"""
    m = re.fullmatch(r"[wx](\d+)", name)
    if m:
        return m[1]
    m = re.fullmatch(r"(r\d+)[dwb]?", name)
    return m[1] if m else re.sub(r"^[re]|[xl]$", "", name) if re.fullmatch(r"[re]?[abcd]x|[abcd]l|[re]?[sd]i[l]?|[re]?bp", name) else name


@rule("number-for-a-name", "a chat template or a family is asked for by its name, never by a bare number: the number changes with a merge", r"^(?!00-engine/)(?!.*(?:^|/)tests?/).*\.(asm|inc|s)$", exact=True)
def bare_number(path, text):
    text = text.replace("\t", " ")
    if not re.search(KEPT, text):
        return
    has, at, now = set(), set(), None               # registers with the number, and with its address
    for number, name, _, code in asm(path, text):
        if name != now:
            has, at, now = set(), set(), name
        code = code.strip()
        m = re.match(r"(\w+)\s+(.*)$", code)
        if not m:
            continue
        op, args = m[1].lower(), [a.strip() for a in re.split(r",(?![^\[]*\])", m[2])]
        first = register(args[0])
        if op in ("cmp", "ccmp", "bt", "sub", "subs") and len(args) > 1:
            asked = first in has or re.search(KEPT, args[0])
            if op in ("cmp", "ccmp") and asked and re.fullmatch(BARE, args[1]) and int(args[1].lstrip("# "), 0) not in (0, 31):
                yield number, code
            if op != "sub" and op != "subs":
                continue
        if op in ("call", "bl", "blr"):
            has, at = {r for r in has if re.fullmatch(r"b|r1[2-5]|19|2[0-8]", r)}, set()
            continue
        if re.match(r"(j\w+|b|b\.\w+|cbn?z|tbn?z|test|tst|push|str|stp|st[qg]|ret)$", op) or not args[0] or "[" in args[0]:
            continue
        rest = " ".join(args[1:])
        load = op in ("mov", "movzx", "ldr", "ldg", "ldq", "ldrb")
        address = re.search(r"\[(\w+)", rest)
        new = load and (re.search(KEPT, rest) or address and register(address[1]) in at or rest and register(rest) in has)
        points = op in ("addr", "adrl", "adr", "lea") and re.search(KEPT, rest)
        (has.add if new else has.discard)(first)
        (at.add if points else at.discard)(first)


@rule("names-one-number", "a template's name in assembly has the number that server/archtmpl.go gives it", r"^(?!00-engine/).*\.(asm|inc|s)$")
def template_named(path, text):
    go = {k: int(v) for k, v in re.findall(r"^\ttpl(\w+)\s*=\s*(\d+)", TREE.get(GO, ""), re.M)}
    go = go or {"DeepSeek": 26}                     # (a planted file stands alone)
    for m in re.finditer(r"^\s*(?:%define|\.equ)\s+(?:TPL|KIND)_(\w+?)\s*,?\s+(\d+)\s*(?:[;/].*)?$", text, re.M):
        if m[1] in NAMED and go.get(NAMED[m[1]]) != int(m[2]):
            yield number_of(text, m.start(1)), "%s is %s here, and tpl%s in %s is %s" % (m[1], m[2], NAMED[m[1]], GO, go.get(NAMED[m[1]]))
        elif m[1] not in NAMED and "TPL_" + m[1] in m[0] and m[1] not in OTHERS:
            yield number_of(text, m.start(1)), "TPL_%s: which one of %s is it?" % (m[1], GO)


@rule("number-for-a-name-go", "the server and tie ask for a chat template by its name, too", r"^server/(?!.*_test\.go).*\.go$")
def bare_number_go(path, text):
    kinds = {m[1] for m in re.finditer(r"\b(\w+) :?= chatform\.Sniff\(", text)}
    for number, line in enumerate(text.split("\n"), 1):
        code = line.split("//")[0]
        if re.search(r"\b(?:Arch|t|a|tmpl)\.Kind\s*[=!]=\s*[1-9]", code) or any(re.search(r"\b%s\s*[=!]=\s*[1-9]" % k, code) for k in kinds):
            yield number, code.strip()


planted("bare-number", "x86/x.inc",
        ["f:\n    mov     rcx, [g_engine_info + EI_TMPL]\n    mov     rax, 'medium'\n    cmp     ecx, 13\n    je      .r\n", "f:\n    cmp     qword [rel g_tok_tpl], 11\n    je .r\n",
         "f:\n    mov     rax, [rbx + CR_KIND]\n    mov     [r12 + 8], rax\n    cmp     eax, 23\n    sete    cl\n", "f:\n    mov ebx, [rel gg_arch]\n    call g\n    cmp ebx, 6\n"],
        "f:\n    mov     rcx, [g_engine_info + EI_TMPL]\n    cmp     ecx, KIND_MUSE\n    test    rcx, rcx\n    mov     ecx, [rdi]\n    cmp     ecx, 13\n    cmp     qword [rel g_tok_tpl], 0\n    mov eax, [rel gg_arch]\n    call g\n    cmp eax, 6\n")
planted("bare-number-go", "server/x.go", ["	if info.Arch.Kind == 26 {\n", "	kind := chatform.Sniff(text)\n	if kind != 16 {\n"], "	if info.Arch.Kind == tplMuse || info.Arch.Kind == 0 {\n	if a.kind != 4 {\n")
planted("template-named", "x86/x.inc", ["%define KIND_DEEPSEEK 23\n", ".equ TPL_DS, 23 // DeepSeek\n", "%define TPL_NEWEST 27\n"], "%define KIND_DEEPSEEK 26\n.equ TPL_DS, 26 // DeepSeek\n%define TPL_ITEMS 12\n%define KIND_PM1 1\n")
base.IN_THE_TREE.append(("bare-number", "aarch64/baremetal/platform/receipt.s", "        cmp     x10, #KIND_DEEPSEEK             // when it thinks: high\n", "        cmp     x10, #23\n"))
base.IN_THE_TREE.append(("template-named", "x86/baremetal/platform/bm.inc", "%define KIND_DEEPSEEK   26\n", "%define KIND_MUSE 23\n"))
