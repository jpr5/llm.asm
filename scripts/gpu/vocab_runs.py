#!/usr/bin/env python3
"""vocab_runs.py 00-ENGINE: a file's vocabulary can't make each search in the tokenizers' tables a long one

Edits a build tree's copy of upstream's two tokenizers (ops*.sh), never the file in 00-engine.

Both keep the vocabulary's texts and the merges in tables of 2^19 places, and go on to the next place while one is taken.  A
file whose texts all belong in one place, or that has one pair of tokens again and again, made each search walk over all that was
there already: the start of the engine took minutes, and more with every token.  A search now ends after HT_MAX_RUN places
(shared/constants.inc), as in the CPU engines (ht_runs.inc), and the file is refused.

Exit status 1 if upstream's loops have changed."""
import os
import re
import sys

TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
QWEN35 = [("""\
vslot:
    mov eax,2166136261
""", """\
vslot:
    xor r11d,r11d                       ; (scripts/gpu/vocab_runs.py)
    mov eax,2166136261
"""), ("""\
.next:
    inc eax
    jmp .probe
.done:
""", """\
.next:
    inc r11d
    cmp r11d,MAX_RUN
    ja bad_vocab
    inc eax
    jmp .probe
.done:
"""), ("""\
    shr rdx,HT_SHIFT
.probe:
""", """\
    shr rdx,HT_SHIFT
    xor r11d,r11d
.probe:
"""), ("""\
    inc edx
    and edx,524287
    jmp .probe
""", """\
    inc r11d
    cmp r11d,MAX_RUN
    ja bad_vocab
    inc edx
    and edx,524287
    jmp .probe
""")]
DENSE = [("""\
section .bss
word_index: resd 524288
""", """\
section .bss
long_run: resd 1                        ; a search was too long (scripts/gpu/vocab_runs.py)
word_index: resd 524288
"""), ("""\
word_find:
    mov r9, rsi
""", """\
word_find:
    xor r11d, r11d
    mov r9, rsi
"""), ("""\
.next:
    inc eax
    jmp .probe
.hit:
""", """\
.next:
    inc r11d
    cmp r11d, MAX_RUN
    ja .long
    inc eax
    jmp .probe
.long:
    mov dword [long_run], 1
    jmp .miss
.hit:
"""), ("""\
    shr rdx, HT_SHIFT
    mov rdi, [merge_table]
.insert:
""", """\
    shr rdx, HT_SHIFT
    mov rdi, [merge_table]
    xor r11d, r11d
.insert:
"""), ("""\
    inc edx
    and edx, 524287
    jmp .insert
""", """\
    inc r11d
    cmp r11d, MAX_RUN
    ja .fail
    inc edx
    and edx, 524287
    jmp .insert
"""), ("""\
.success:
    xor eax, eax
    jmp .ret
""", """\
.success:
    cmp dword [long_run], 0
    jne .fail
    xor eax, eax
    jmp .ret
""")]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(os.path.join(TOP, "shared", "constants.inc"), encoding="utf-8") as f:
        run = re.search(r"(?m)^%define HT_MAX_RUN +(\d+)", f.read())[1]
    for name, edits in ("qwen35-moe/host_tokenizer.asm", QWEN35), ("dense/tokenizer_gguf.asm", DENSE):
        path = os.path.join(sys.argv[1], "kernels", "sm86", name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for old, new in edits:
            if text.count(old) != 1:
                sys.exit("vocab_runs.py: upstream's %s changed: %d times\n%s" % (name, text.count(old), old))
            text = text.replace(old, new.replace("MAX_RUN", run))
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
