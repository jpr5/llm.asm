"""The kind left-from-before, for what the CPU engines keep from one request to the next: the record of a guess-ahead's sequence
(shared/kept_rules.inc) and that of each kept prompt (KP_*).  A record is opened, filled and closed by a few functions, so that what is
half written is never good.  Every write to one is a place, FUNCTION.FIELD, and has its reason in kept_record.txt."""
import re

from base import TREE, asm, planted, rule
from request_record import A64, LOOP, X86

RECORD = "shared/kept_rules.inc"
PROMPT = re.compile(r"(?:st\w+\s.*\[x\d+, #|(?:mov|add|sub|or|and|xor|inc|dec|not|v?mov\w+)\s+(?:[a-z]+ )?\[r\w+ \+ )(KP_\w+)")


def fields():
    """the names of the sequence's record: the list for both CPUs, and what an engine has behind it"""
    return {n for path in (RECORD, *LOOP) for n in re.findall(r"^\s*KS_FIELD (\w+), ", TREE.get(path, ""), re.M)}


@rule("left-from-before", "who else writes what is kept from one request to the next (shared/kept_rules.inc, KP_*)?",
      r"^(aarch64/\w+\.(s|inc)|shared/\w+\.(asm|inc)|01-qwen3-inference/main\.asm)$", exact=True)
def kept_record(path, text):
    if "KP_" not in text and "spec_" not in text and "ks_rec" not in text:
        return
    known, regs, was = fields() | {"ks_rec"}, {}, None
    for number, function, _, code in asm(path, text):
        if function != was:
            regs, was = {}, function
        code = re.sub(r"\s+", " ", code.strip()).replace("[rel  ", "[rel ")
        m = PROMPT.match(code)
        if m:
            yield number, "%s.%s" % (function, m[1])
            continue
        m = (A64 if path.startswith("aarch64/") else X86).match(code)
        if not m:
            continue
        name, reg, of, at = m.groups()
        if reg:
            regs[reg] = of
            continue
        name = name or regs.get(at)
        if name in known:
            yield number, "%s.%s" % (function, name)


planted("kept-record", "aarch64/main.s", ["f:\n        KS_FIELD spec_x, 8\n        STQ     x1, spec_x\n", "f:\n        str     x1, [x0, #KP_N]\n",
                                          "f:\n        KS_FIELD spec_x, 8\n        ADDR    x9, spec_x\n        str     x1, [x9, #8]\n"],
        "f:\n        KS_FIELD spec_x, 8\n        LDQ     x1, spec_x\n        ldr     x1, [x0, #KP_N]\n        STQ     x1, spec_y\n")
