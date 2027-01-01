"""A condition asks for a model's, a card's or a chip's name, or for a number that stands for one: a family's number, how many SMs an L4 has, how wide
a model of 12B is.  The next model or card of the same kind isn't meant then, and gets another answer without a word.  A property says it better: a type,
a width that a kernel takes, a layer's window, what the hardware can do.  So each function has its reason in by_name.txt, and how often it asks;
one time more, and somebody has to look at the reason again.  A reason begins with one of

  own:      it's really that one's own: its file's layout, its prompt's form, what a maker's chip does, what a run on the card has shown
  instead:  a property would say it, and this is which one.  Nothing new begins so: the numbers here only get smaller

(ran.inc isn't read: scripts/gpu/cards.py makes it from the table of what has run on which card, and ci-tree-cards sees that nobody has changed it.)"""
import re

from base import asm, planted, rule

MODELS = r"qwen\w*|gemma\w*|gpt-?oss|llama|granite\w*|phi\d\w*|nemotron\w*|inkling\w*|muse[\w-]*|deepseek\w*|mistral\w*"
FAMILY = re.compile(r"(?:cmp|ccmp|cmpq|tst|test)\b.*\b(?:FAM|GA)_[A-Z]\w*|cmp\b.*\bg_arch\w*.*,\s*'")    # a family's number, or letters of its name
CARD = re.compile(r"(?:cmp\s+\w+,\s*(?:58|80|82|142)|cmp\s.*,\s*CARD_(?:L4|A10G|L40S|PRO\d+|SPARK|V100)|dd\s.*(?<![\w.])(?:58|80|82|142)(?![\w.]).*|RAN\s+'.*)$")    # SMs: L4, A10G, RTX PRO 4500, L40S; or cards.inc's names
WIDTH = re.compile(r"cmp\s.*,\s*#?(?:2560|2816|2880|3840|5120|5376)$")                      # of the models that everybody runs (4,096 is a page)
CHIP = re.compile(r"cmp\s+\w+,\s*#0xd[48][0-9a-f]\b", re.I)                                 # an ARM core's part number
GO = re.compile(r"""(?:==|!=|\bcase\b)[^/]*["'](?:%s)["']|\bdim\s*[=!]=\s*\d{4}\b""" % MODELS, re.I)


@rule("asked-by-name", "is that condition a model's, a card's or a chip's own, or is there a property that says it?",
      r"^(?:shared|aarch64|x86|01-qwen3-inference|server|gpu)/(?!upstream/|bm/runtime/ops/ran\.inc$)(?!(?:.*/)?(?:tests?|testdata)/|(?:.*/)?test_|.*_test\.).*\.(?:asm|inc|s|go|h|metal)$", exact=True,
      holds=lambda path, name, why, tree: None if re.match(r"(own|instead): \w", why) else "the reason begins with own: or instead:")
def by_name(path, text):
    if path.endswith((".go", ".h", ".metal")):
        name = ""
        for number, line in enumerate(text.split("\n"), 1):
            m = re.match(r"func (?:\([^)]*\) )?(\w+)", line)
            name = m[1] if m else name
            if GO.search(line.split("//")[0]):
                yield number, name
        return
    card = path.startswith("gpu/bm/")
    for number, name, _, code in asm(path, text):
        code = code.strip()
        if FAMILY.match(code) or CHIP.match(code) or WIDTH.match(code) and card or card and CARD.match(code):
            yield number, name or "-"


planted("by-name", "gpu/bm/x.inc", ["f:\n    cmp dword [rel ops_ctx+OC_FAM],FAM_QWEN35\n    je .q\n", "f:\n    cmp eax,142             ; an L40S\n    je .big\n", "f:\n    cmp dword [rel g_card],CARD_L4\n    je .x\n",
        "ran:\n    dd 58, 80, 142, 0\n", "ran:\n    dd 'gemm', 3840, 58\n", "ran:\nRAN 'qwen4exp', 0, AD10X, 142, RAN_BOTH\n", "f:\n    cmp dword [rel dim],3840\n    jne .no\n"],
        "f:\n    cmp dword [rdi+OPA_WT],WT_Q4_K      ; as an L40S's 142 SMs\n    je .q\n    cmp dword [rel ops_ctx+OC_SMS],128\n    jae .big\nt:\n    dd 64, 128, 256\n")
