"""Every switch of the CPU engines, of the GPU engines' test program (its TIE_ settings) and of tie-metal says whether it makes them go another way, and if it does, a test sees that it's really taken.

Tests compare two ways of an engine: a prompt in chunks and one token at a time, one thread and three.  A switch that does nothing in one of the
builds leaves such a test comparing a way with itself.  So each switch has its reason in second_way.txt, which begins with one of

  way:   it chooses another way of computing the same thing.  tests/exact/ways.txt has a line for it on this processor, which ways.py holds the engine to;
         for the GPU engines tests/exact/card_ways.txt and scripts/gpu/test_card_ways.py
  else:  it says what to run or to print, or chooses another mode, whose answers are others"""
import os
import re

from base import planted, rule

EXACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "exact")
CARDS = "gpu/bm/linux/main.asm"


def has_a_line(path, name, why, tree):
    if not why.startswith(("way:", "else:")):
        return "the reason begins with way: or else:"
    if why.startswith("else:"):
        return None
    if path == CARDS:
        with open(os.path.join(EXACT, "card_ways.txt"), encoding="utf-8") as f:
            for line in f:
                p = [x.strip() for x in line.split(" | ")]
                if not line.startswith("#") and len(p) == 6 and p[4] != "same" and re.search(r"(^|\s)%s=" % name, p[0]):
                    return None
        return "%s has no line in tests/exact/card_ways.txt" % name
    arch = "a64" if path.startswith("aarch64/") else "x86"
    with open(os.path.join(EXACT, "ways.txt"), encoding="utf-8") as f:
        for line in f:
            p = [x.strip() for x in line.split(" | ")]
            if not line.startswith("#") and len(p) == 5 and arch in p[1].split() and p[3] != "same" and name in p[0].split():
                return None
    return "%s has no line in tests/exact/ways.txt for %s" % (name, arch)


@rule("two ways that are one", "does this switch make the engine go another way, and which test sees that it does?", r"^(01-qwen3-inference/main\.asm|aarch64/main\.s|(?:aarch64|shared)/keep_calls\.inc|gpu/bm/linux/main\.asm|gpu/metal/args\.s)$", exact=True, holds=has_a_line)
def second_way(path, text):
    seen = set()
    for number, line in enumerate(text.split("\n"), 1):
        for name in re.findall(r"\b(TIE_[A-Z_]+[A-Z])(?==)", line) if path == CARDS else ():
            if name not in seen:
                seen.add(name)
                yield number, name
        m = re.search(r'(?:\bdb|\.asci[iz])\s+"(--?[a-z][a-z0-9-]*(?:=\d+)?)"', line)
        if m:
            yield number, m[1]


planted("second-way", "aarch64/main.s", ['flg_x: .asciz "--no-tiles"\n', 'flg_y: .asciz "--other=1"\n'], 'msg: .asciz "error: --no-tiles needs a number"\n')
