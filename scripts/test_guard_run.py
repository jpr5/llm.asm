#!/usr/bin/env python3
"""test_guard_run.py -- scripts/guard_run.c has its guard behind a block, or it stops: a run without one would show nothing and pass.
Linux, x86-64 or ARM64, with a C compiler."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# one block of a page, a byte written at argv[1]; with a second argument the kernel refuses every mprotect
PROGRAM = r"""
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
int main(int n, char **a)
{
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_mprotect, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOMEM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)};
    struct sock_fprog p = {4, f};
    if (n > 2 && (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &p))) return 11;
    volatile char *m = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 12;
    m[atoi(a[1])] = 1;
    return 0;
}
"""


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        src, prog, guard = (os.path.join(d, n) for n in ("p.c", "p", "guard_run"))
        with open(src, "w") as f:
            f.write(PROGRAM)
        subprocess.run(["cc", "-O2", "-static", "-o", prog, src], check=True)
        subprocess.run(["cc", "-O2", "-o", guard, os.path.join(HERE, "guard_run.c")], check=True)
        for what, args, rc, words in (("the last byte of a block", ["4095"], 0, ""),
                                      ("the byte behind it", ["4096"], 139, "guard_run: signal 11"),
                                      ("a kernel that refuses the guard", ["4095", "refuse"], 125, "guard_run: no guard behind a block"),
                                      ("a program that something else traces", None, 125, "another program traces this one already")):
            r = subprocess.run([guard, prog] + args if args else [guard, guard, prog, "4095"], stderr=subprocess.PIPE, timeout=60)
            err = r.stderr.decode()
            ok = r.returncode == rc and words in err and (words or not err)
            bad += not ok
            print("%s %s: %d %s" % ("ok  " if ok else "FAIL", what, r.returncode, err.strip()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
