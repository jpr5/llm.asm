#!/usr/bin/env python3
"""test_vocab_runs.py [--plain] -- a file's vocabulary can't make each search in the GPU engines' tables a long one.

Upstream's two tokenizers, staged as the build scripts stage them, read four vocabularies: a usual one, one with 2,000 texts that
all belong in one place of the table (as many as may be), one with 3,000, and one with the same merge 3,000 times.  The first two are
taken, the others refused.  Every script that builds a tokenizer edits it first.
--plain: without vocab_runs.py, which fails: all four are taken.

Needs nasm, GNU ld and an x86-64 Linux.  Exit status 1 when a case fails."""
import glob
import itertools
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
UP = "00-engine/kernels/sm86"
SLOTS = 1 << 19
PRIME = 16777619
QWEN35 = """
%include "tok.asm"
section .rodata
tokens: incbin "tokens"
merges: incbin "merges"
types:  incbin "types"
section .text
global _start
kv_find_typed:                          ; (the key) -> its value's type field
    lea rax,[rel types]
    cmp byte [rdi+15],'t'               ; tokenizer.ggml.token_type, .tokens, .merges
    jne .m
    cmp byte [rdi+20],'s'
    jne .r
    lea rax,[rel tokens]
.r: ret
.m: lea rax,[rel merges]
    ret
prog_gguf_meta:
gg_parse:
gg_encode_prompt:
tok_encode_bpe:
sys_write_all:
    ud2
_start:
    mov edi,2
    call tok_init
    mov edi,eax
    and edi,1
    mov eax,60
    syscall
section .bss
gg_arch: resq 1
gg_im_end: resd 1
g_env: resq 1
vocab: resq 1
"""
DENSE = """
%include "tokenizer_gguf.asm"
%include "gguf_consts.inc"
section .rodata
tokens: incbin "tokens",8
merges: incbin "merges",8
types:  incbin "types",8
section .data
gg_tokens: dq tokens
gg_merges: dq merges
gg_types:  dq types
section .bss
gg_add_bos: resd 1
gg_bos: resq 1
gg_arch: resq 1
g_ctx: resb CTX_SIZE
section .text
global _start
sys_mmap_anon:                          ; (bytes) -> memory
    mov rsi,rdi
    xor edi,edi
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    ret
tok_encode_bpe:
str_len:
    ud2
_start:
    call gg_tokenizer_init
    mov edi,eax
    and edi,1
    mov eax,60
    syscall
"""


def crowd(n):
    """n texts whose hash has the same last 19 bits"""
    letters = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#"
    back = pow(PRIME, -1, SLOTS)
    before = {}                                                 # the hash before the last two bytes -> those bytes
    for a, b in itertools.product(letters, repeat=2):
        before[((4321 * back % SLOTS ^ b) * back % SLOTS) ^ a] = bytes((a, b))
    texts = []
    for head in itertools.product(letters, repeat=4):
        h = 2166136261 % SLOTS
        for x in head:
            h = (h ^ x) * PRIME % SLOTS
        if h in before:
            texts.append(bytes(head) + before[h])
            if len(texts) == n:
                return texts


def letters_of_bytes():
    """what a byte-level vocabulary writes for each byte"""
    own = [*range(33, 127), *range(161, 173), *range(174, 256)]
    more = iter(range(256, 512))
    return [chr(b if b in own else next(more)).encode() for b in range(256)]


def write(folder, extra, again):
    base = letters_of_bytes()
    tokens = base + [b"ab", b"abc", b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>", b"<|endoftext|>"] + extra
    tokens += [b"zz%d" % i for i in range(-len(tokens) % 4)]
    merges = [b"a b", b"ab c"] + [b"a b"] * again

    def strings(v):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(struct.pack("<Q", len(x)) + x for x in v)
    for name, data in (("tokens", strings(tokens)), ("merges", strings(merges)),
                       ("types", struct.pack("<IIQ", 9, 5, len(tokens)) + struct.pack("<I", 1) * len(tokens))):
        with open(os.path.join(folder, name), "wb") as f:
            f.write(data)


def staged():
    """Every script that assembles one of the two edits the tree before it does"""
    for path in sorted(glob.glob(ROOT + "/scripts/gpu/*.sh")):
        with open(path) as f:
            s = re.sub(r"(?m)^\s*#.*", "", f.read())
        built = re.search(r'build/tokenizer_gguf\.o|ops/tok\.asm|build/bm_qwen35_main\.o|make -C "\$src/00-engine"', s)
        if built and re.search(r'cp -R "\$top/00-engine"', s):
            at = s.find('vocab_runs.py" "$src/00-engine"')
            yield os.path.basename(path), 0 <= at < built.start()


def main():
    plain, ok, n = "--plain" in sys.argv, True, 0
    for name, good in staged():
        ok &= good
        n += 1
        print("%s %s edits the tokenizers before it builds them" % ("PASS" if good else "FAIL", name))
    ok &= n >= 8
    many = crowd(3000)
    cases = (("a usual vocabulary", [], 0, 0), ("2,000 texts in one place", many[:2000], 0, 0), ("3,000 texts in one place", many, 0, 1),
             ("one merge 3,000 times", [], 3000, 1))
    with tempfile.TemporaryDirectory() as tmp:
        for part in "dense", "qwen35-moe":
            shutil.copytree(os.path.join(ROOT, UP, part), os.path.join(tmp, UP, part), ignore=shutil.ignore_patterns("build"))
        if not plain:
            subprocess.run([sys.executable, ROOT + "/scripts/gpu/vocab_runs.py", tmp + "/00-engine"], check=True)
        for name, text in ("qwen35", QWEN35), ("dense", DENSE):
            with open("%s/%s.asm" % (tmp, name), "w") as f:
                f.write(text)
            for what, extra, again, want in cases:
                write(tmp, extra, again)
                places = [tmp, "%s/%s/dense" % (tmp, UP), "%s/%s/qwen35-moe" % (tmp, UP), ROOT + "/gpu/upstream/shared", ROOT + "/gpu/bm/runtime/ops"]
                subprocess.run(["nasm", "-f", "elf64", "-w-all", *["-I%s/" % x for x in places], "-o", "%s/%s.o" % (tmp, name), "%s/%s.asm" % (tmp, name)], check=True)
                subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", "%s/%s" % (tmp, name), "%s/%s.o" % (tmp, name)], check=True)
                got = subprocess.run(["%s/%s" % (tmp, name)], timeout=60).returncode
                ok &= got == want
                print("%s %s, %s: %s" % ("PASS" if got == want else "FAIL", name, what, {0: "taken", 1: "refused"}.get(got, "status %d" % got)))
    print("vocab_runs: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
