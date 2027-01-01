"""The model families and the weight types are listed in shared/model_rules.inc (MR_FAMILY, MR_TYPE).  Who writes them down a second time forgets
the next one.  A list is a file that names four families or more, or a line with four weight types or more, and has its reason in listed_twice.txt:

  all:   it has to be written there, and it has every family (or every type) of model_rules.inc: that is looked at here
  some:  it is a choice among them, by something that model_rules.inc doesn't say, and this is what

(ran.inc isn't read: scripts/gpu/cards.py makes it from cards.tsv.)"""
import re

from base import TREE, planted, rule

RULES = "shared/model_rules.inc"
SOME = "qwen3 qwen35 qwen35moe qwen3moe qwen4exp llama gemma4 gpt-oss"        # (for the planted files, which stand alone)
TYPE = re.compile(r"\b(?:WT_|GT_|T_|K_)?((?:T?Q[1-8]|IQ[1-4])_(?:[01K]|NL|XXS|XS|S|M)|BF16|MXFP4|NVFP4)\b")


def all_of(what, tree):
    """what model_rules.inc has: the families' names, or the types that a matrix may have"""
    return set(re.findall(r'^MR_FAMILY\s.*?"([\w-]+)"' if what == "families" else r"^MR_TYPE\s+(\w+)", tree.get(RULES, ""), re.M))


def bare(path, line):
    """the line without its comment"""
    return re.split(r"(?:^|\s)#(?!\w)" if path.endswith((".py", ".sh")) else "//" if path.endswith((".go", ".s", ".h", ".metal")) or path.startswith(("gpu/metal/", "gpu/arm64/", "aarch64/")) else ";", line)[0]


def families(path, text, known):
    return known & set(re.findall(r"""["']([a-z][\w-]*)["']""", "\n".join(bare(path, line) for line in text.split("\n"))))


def types(path, text):
    """(line, its types)"""
    for number, line in enumerate(text.split("\n"), 1):
        found = set(TYPE.findall(bare(path, line)))
        if len(found) >= 4:
            yield number, found


def whole(path, name, why, tree):
    if not re.match(r"(all|some): \w", why):
        return "the reason begins with all: or some:"
    if why.startswith("some:"):
        return None
    has = families(path, tree[path], all_of(name, tree)) if name == "families" else set(TYPE.findall(tree[path])) | set(re.findall(r"\bF(?:16|32)\b", tree[path]))
    lacks = all_of(name, tree) - has
    return "%s isn't all: it lacks %s" % (path, ", ".join(sorted(lacks))) if lacks else None


@rule("list-left-behind", "why are the families or the weight types listed here once more (shared/model_rules.inc)?",
      r"^(?!00-engine/|0[123]-|gpu/upstream/|rock-4d/|docs/|tests/|shared/model_rules\.inc$|gpu/bm/runtime/ops/ran\.inc$)(?!(?:.*/)?(?:tests?|testdata)/|(?:.*/)?test_|.*_test\.).*\.(?:go|py|sh|asm|inc|s|h|metal)$", exact=True, holds=whole)
def listed_twice(path, text):
    if len(families(path, text, all_of("families", TREE) or set(SOME.split()))) >= 4:
        yield 1, "families"
    for number, _ in types(path, text):
        yield number, "types"


planted("listed-twice", "server/x.go", ['var known = []string{"qwen3", "llama", "gemma4",\n\t"gpt-oss"}\n', 'var kinds = []string{"Q4_K", "Q5_K", "Q6_K", "BF16"}\n'],
        'var few = []string{"qwen3", "llama"} // not "gemma4", "gpt-oss"\nif t == "Q4_K" || t == "Q6_K" { // Q5_K and BF16 not\n')
