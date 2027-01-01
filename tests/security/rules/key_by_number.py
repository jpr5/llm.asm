"""A key of a model file is compared by its name (KEY_...), not by its place in the list of shared/model_rules.inc.

The list is counted by the assembler, for each build with the families that it has: a new key moves the ones behind it, and a place that was
written down as a number is another key then.  One new key of Nemotron's made the ARM64 engine refuse every Qwen4 file."""
import re

from base import asm, planted, rule

KEY = re.compile(r"\b\d+\s*-\s*KEY_\w+")


@rule("two-places-one-number", "a key of a model file is compared by its name, not by its place in the list", r"^(shared/gguf\w*\.(asm|inc)|aarch64/gguf\w*\.(s|inc))$")
def key_by_number(path, text):
    for number, _, _, code in asm(path, text):
        if KEY.search(code):
            yield number, code.strip()


planted("key-by-number", "shared/gguf.asm", ["f:\n    cmp     ebp, 115 - KEY_Q4X\n", "f:\n    cmp     x27, #(120 - KEY_GEMMAX)\n"], "f:\n    cmp     ebp, KEY_Q4X_11 - KEY_Q4X\n    sub     ebp, KEY_MOE - KEY_Q35_FIRST\n")
