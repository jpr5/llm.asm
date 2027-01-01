"""What one request sets lives in one of three places that are cleared whole, and nowhere else (bm.inc of both images): the sections request
(the body that is being read) and pass (the answer that is being written), and the job's record.

A variable of its own beside them keeps what the last request left there until somebody thinks of clearing it, on every way out.  So each variable
of the files that read a request and write its answer that stands in .bss or .data has its reason: what it is, if not a request's."""
import re

from base import planted, rule

FILES = r"^(x86|aarch64)/baremetal/platform/(api|msgs|unused|tools|steer|keep|receipt|vec|decide|http)\.(asm|s)$|^(x86|aarch64)/baremetal/platform/embed\.inc$"


@rule("left from before", "whose is this variable, if not a request's?", FILES, exact=True)
def image_record(path, text):
    section = ".text"
    for number, line in enumerate(text.split("\n"), 1):
        m = re.match(r"\s*\.?section\s+([\w.]+)|\s*(\.(?:bss|data|text))\b", line)
        section = (m[1] or m[2]) if m else section
        m = re.match(r"([A-Za-z_]\w*):?\s+(?:res[bwdq]|\.skip)\b", line) or (section.startswith((".data", ".bss")) and re.match(r"([A-Za-z_]\w*):", line))
        if m and section not in ("request", "pass"):
            yield number, m[1]


planted("image-record", "x86/baremetal/platform/api.asm", ["section .bss\ng_last:  resq 1\n", "section .data\ng_last:  dq 0\n"],
        "section request nobits alloc noexec write align=16\ng_last:  resq 1\nsection .rodata\ns_last: db 0\n")
