"""Linux is asked for a thread's CPUs with room for as many as it can have.  With less it says EINVAL and nothing else, and who takes that for one CPU
runs one thread.  The room is shared/limits.inc's CPUMASK_BYTES everywhere"""
import re

from base import planted, rule


@rule("fixed-limit", "is there room for all CPUs that the kernel can have (CPUMASK_BYTES)?", r"^(?!00-engine/|gpu/upstream/|0[234]-).*\.(asm|inc|s)$")
def cpu_mask(path, text):
    lines = [re.split(r";|//", line)[0].strip() for line in text.split("\n")]
    for at, line in enumerate(lines):
        if not re.search(r"\bmov\b.*\b\w*SETAFFINITY|\bSYS\s+SYS_SCHED_[GS]ETAFF|\bmov\b.*\bSYS_sched_[gs]etaffinity", line):
            continue
        size = next((x for x in reversed(lines[max(0, at - 8):at]) if re.match(r"mov\s+(esi|rsi|x1|w1),", x)), "")
        if "CPUMASK_BYTES" not in size:
            yield at + 1, line


planted("cpu-mask", "shared/threads.asm", ["    mov     esi, 128\n    mov     rdx, rsp\n    mov     eax, SYS_sched_getaffinity\n    syscall\n",
        "        mov     x1, #128\n        add     x2, sp, #96\n        mov     x8, #NUMA_SETAFFINITY\n        svc     #0\n", "    lea rdx,[rel m]\n    SYS SYS_SCHED_GETAFF\n"],
        "    mov     esi, CPUMASK_BYTES\n    mov     rdx, rsp\n    mov     eax, SYS_sched_getaffinity\n    syscall\n")
