"""What the CPU engines, the GPU engines and the no-OS images call or jump to through a register or memory lies in front of every buffer.

A buffer that is written past its end changes what lies behind it.  If that is the address of a function, a mistake in reading a model file runs
what the file says.  So those addresses are in .data, which is in front of .bss, where every buffer is; the images have a section .bss.front for them, in
front of the rest of .bss (link.ld).  A reason begins with where the address is from:

  code:    out of the program's own code: an address of a label, a jump table in .rodata or .text
  frame:   the function's own frame, or one of its caller's: on the stack, which has a page without access at its end
  NAMES:   these variables, or what they point to.  That none of them is in .bss (behind .bss.front) is looked at here"""
import functools
import re

from base import asm, planted, rule

NASM = re.compile(r"(?:call|jmp)\s+(?:qword\s+|near\s+)?(?:\[|r(?:[abcd]x|[sd]i|bp|sp|\d+)\b)")
GAS = re.compile(r"blr\s+x\d+\b|br\s+x\d+\b")
WHERE = (r"^(shared/[^/]*\.(asm|inc)|01-qwen3-inference/main\.asm|aarch64/[^/]*\.(s|inc)|(x86|aarch64)/baremetal/(platform|engine)/[^/]*\.(asm|s|inc)"
         r"|gpu/bm/([^/]*|(linux|amd|cc|runtime/ops|runtime/ops/encoders)/[^/]*)\.(asm|inc)|gpu/vfio/(amd/)?[^/]*\.(asm|inc)|gpu/(metal|arm64|spark)/[^/]*\.(s|inc))$")


def arm(path):
    return path.startswith(("aarch64/", "gpu/metal/", "gpu/arm64/", "gpu/spark/"))


@functools.lru_cache(maxsize=None)
def sections(path, text):
    """{variable: the sections that it is in} of one file"""
    out, sec = {}, ".text"
    for line in text.split("\n"):
        m = re.match(r"\s*(?:\.section\s+(?:__\w+,__)?|section\s+)?\.?((?<=\.|_)(?:text|data|bss\.front|bss|rodata|const|cstring)\b)", line)
        sec = "." + m[1] if m else sec
        m = re.match(r"\s*\.zerofill\s+__\w+,__\w+,(\w+)", line)
        if m:
            out.setdefault(m[1], set()).add(".bss")
        m = re.match(r"([A-Za-z_]\w*)(?::|\s+(?:res|d)[bwdq]\b)", line)
        if m:
            out.setdefault(m[1], set()).add(sec)
    return out


def near(p, path):
    """a name in p can be the one in path: the same program or one that it is linked with"""
    gpu = p.startswith("gpu/") and path.startswith("gpu/")
    return arm(p) == arm(path) and (gpu or not p.startswith("gpu/") and not path.startswith("gpu/")) and p.startswith("gpu/metal/") == path.startswith("gpu/metal/")


def in_front(path, place, why, tree):
    for name in re.match(r"([\w ]*):", why)[1].split() if re.match(r"[\w ]*:", why) else [""]:
        if name in ("code", "frame"):
            continue
        at = set().union(*(sections(p, t).get(name, ()) for p, t in tree.items() if re.search(WHERE, p) and near(p, path)))
        if not at or ".bss" in at:
            return "%s %s" % (name or "the reason", "is in .bss, behind buffers" if at else "is nowhere" if name else "has to begin with code:, frame: or the variables")


@rule("a buffer's end", "where does the address come from that is called here?", WHERE, exact=True, holds=in_front)
def jumps(path, text):
    for number, function, _, code in asm(path, text):
        if (GAS if arm(path) else NASM).match(code):
            yield number, function


planted("jumps", "gpu/bm/linux/new.asm", ["f:\n    call    [rel g_fn]\n"], "f:\n    call    rows_do\n")
planted("jumps", "shared/new.asm", ["f:\n    call    [rel g_fn]\n", "f:\n    jmp     rax\n"], "f:\n    call    rows_do\n    jmp .r8x\n")
