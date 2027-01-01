"""A program's message tells who reads it to set a switch that is for our tests alone (TIE_EXACT=t, TIE_FAST=t: rows that no card has run).

Whoever starts a container sets TIE_EXACT for the server in front of the engine, which knows yes and no and refuses a t, and an image without
an operating system never takes one.  So the advice leads nowhere.  What a model may do instead is what the message says; the switches stand in docs/GPU-OPS.md.
A string that is the setting and nothing else is what an engine compares its environment with."""
import re

from base import planted, rule

STRING = re.compile(r'"([^"\n]*)"')
SWITCH = re.compile(r"\bTIE_(?:EXACT|FAST)=t(?![\w])")


@rule("setting-without-effect", "a message tells to set a switch that only our tests have", r"^(gpu|shared|aarch64|x86|01-qwen3-inference|server)/(?!.*(?:/tests?/|_test\.)).*\.(asm|inc|s|S|go|m)$")
def switch_told(path, text):
    for number, line in enumerate(text.split("\n"), 1):
        if not line.lstrip().startswith((";", "//")):
            for m in STRING.finditer(line):
                if SWITCH.search(m[1]) and not SWITCH.fullmatch(m[1]):
                    yield number, "a message names " + SWITCH.search(m[1])[0]


planted("switch-told", "gpu/new/x.asm", ['s_no: db "not here (for a test: TIE_FAST=t)", 10, 0\n', 's_no: .asciz "it starts only with TIE_EXACT=t, or not"\n'],
        's_ask: .asciz "TIE_EXACT=t"\n; for a test: "x TIE_FAST=t"\ns_no: db "start it with TIE_EXACT=1", 0\n')
