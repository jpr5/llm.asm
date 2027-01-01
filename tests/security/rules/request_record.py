"""The kind left-from-before, for the CPU engines' worker: what one request sets lies in its record (shared/request_rules.inc), which is cleared
in one place whatever the request's end was.  A name outside of it that the worker writes has its reason in request_record.txt: it is the
engine's own, a kept prompt's, a slot's, or a pass's, and which place ends it.  A new global that a request sets goes into the record."""
import re

from base import TREE, asm, planted, rule

RECORD = "shared/request_rules.inc"
# where the worker begins in the file that has the command line, too: at its loop
LOOP = {"aarch64/main.s": r"^\.Lw_loop:", "01-qwen3-inference/main.asm": r"^\.loop:"}
MORE = "aarch64/request_rec.inc"                 # what ARM64's engine and the Mac's have beside the list
# (tie-metal's worker: gpu/metal/worker.s, cpureq.s.  LADR and adrp name a place, a store goes to it)
MAC = re.compile(r"(?!)()|(?:LADR|adrp)\s+(x\d+), (\w+)(?:@PAGE)?$|st\w+\s+.*\[(x\d+)\b")
A64 = re.compile(r"ST[QR]\w*\s+\w+, (\w+)$|ADDR\s+(x\d+), (\w+)$|st\w+\s+.*\[(x\d+)\b")
X86 = re.compile(r"(?:mov|add|sub|or|and|xor|inc|dec|not|neg|bts|btr|xchg|set\w+|v?mov\w+)\s+(?:[a-z]+ )?\[rel (\w+)[^\]]*\]|lea\s+(r\w+), \[rel (\w+)[^\]]*\]$|(?:mov|add|sub|or|and|xor|inc|dec|v?mov\w+)\s+(?:[a-z]+ )?\[(r\w+)\b")


def fields():
    """the record's names: the list for both CPUs, and what an engine has behind it"""
    out = set()
    for path in (RECORD, MORE, *LOOP):
        out |= set(re.findall(r"^\s*RQ_FIELD (\w+), ", TREE.get(path, ""), re.M))
    return out


@rule("left-from-before", "what a request sets lies in its record, which every end of a request clears (shared/request_rules.inc)?",
      r"^(aarch64/main\.s|01-qwen3-inference/main\.asm|(aarch64|shared)/(pick|scores|jgmake|jgpick|keep|keep_calls|keep_ended|keep_cache|keep_many|keep_state|keep_same|guess_rows|prove|logprobs)\.inc|gpu/metal/(worker|cpupick|cpukeep|steer)\.s)$", exact=True)
def request_record(path, text):
    known, regs, was = fields(), {}, None
    kept = {"ks_rec"} | {n for p in ("shared/kept_rules.inc", *LOOP) for n in re.findall(r"^\s*KS_FIELD (\w+), ", TREE.get(p, ""), re.M)}
    begins = re.search(LOOP[path], text, re.M) if path in LOOP else None
    first = text.count("\n", 0, begins.start()) + 1 if begins else 0
    for number, function, _, code in asm(path, text):
        if function != was:
            regs, was = {}, function
        m = (MAC if re.match(r"gpu/metal/(worker|steer)\.s", path) else A64 if path.startswith(("aarch64/", "gpu/")) else X86).match(re.sub(r"\s+", " ", code.strip()).replace("[rel  ", "[rel "))
        if not m:
            continue
        name, reg, of, at = m.groups()
        if reg:
            regs[reg] = of
            continue
        name = name or regs.get(at)
        if name in kept:                                # (kept_record.py asks who writes those)
            continue
        if name and name not in known and number > first:
            yield number, name


planted("request-record", "aarch64/main.s", [".Lw_loop:\n        STQ     wzr, w_left\n", ".Lw_loop:\n        ADDR    x9, w_left\n        str     w1, [x9]\n"],
        "        STQ     wzr, w_before\n.Lw_loop:\n        LDQ     w1, w_left\n        RQ_FIELD w_in, 4\n        STQ     w1, w_in\n")
