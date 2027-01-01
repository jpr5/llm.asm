#!/usr/bin/env python3
"""table_ahead_test.py TIE_GPU SYNTH_Q35.gguf

Qwen4's second file, which the engine reads in host memory row by row, is in memory and in the engine's page tables when the engine says that
it's ready (shared/table_ahead.inc); one that the host has no room for is left alone.  A line at the start says which.
The GPU containers' engine without a GPU (scripts/gpu/null_linux.sh); the kernel says how much is mapped (/proc/PID/smaps)."""
import os
import struct
import subprocess
import sys
import tempfile

READY = 0x81


def table(f, size, filled):
    """a GGUF with one F32 tensor; not filled: no bytes on the disk"""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 5) + b"table" + struct.pack("<IQIQ", 1, (size - 4096) // 4, 0, 0)
    f.write(head + bytes(-len(head) % 32))
    while filled and f.tell() < size:
        f.write(os.urandom(min(1 << 20, size - f.tell())))
    f.truncate(size)
    f.flush()
    os.fsync(f.fileno())
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def mapped(pid, path):
    """the file's bytes in the engine's page tables"""
    n, ours = 0, False
    for line in open("/proc/%d/smaps" % pid):
        w = line.split()
        if "-" in w[0] and not w[0].endswith(":"):
            ours = w[-1] == path
        elif ours and w[0] == "Rss:":
            n += int(w[1]) << 10
    return n


def run(engine, model, size, filled):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(engine)) as f:     # (on a disk: /tmp may be memory)
        table(f, size, filled)
        p = subprocess.Popen([engine, "-m", model, "-c", "256", "-t", "1", "--fast", "--ple", f.name, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        head = p.stdout.read(8)
        ready = len(head) == 8 and head[5] == READY
        there = mapped(p.pid, f.name) if ready else 0
        p.kill()
        err = p.communicate()[1].decode("utf-8", "replace")
    if not ready:
        print(err[-600:])
    return ready, there, err


def main():
    engine, model = map(os.path.abspath, sys.argv[1:3])
    size = (256 << 20) + 12288                              # (not a whole number of pieces)
    ready, there, said = run(engine, model, size, True)
    ok = ready and there == size and "is read into memory: %d MiB" % (size >> 20) in said
    print("%s the second file: %d of %d MiB mapped when the engine is ready" % ("ok   " if ok else "FAIL ", there >> 20, size >> 20))
    size = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    ready, there, said = run(engine, model, size, False)
    left = ready and there < 64 << 20 and "no memory for the table of n-gram rows, %d MiB" % (size >> 20) in said
    print("%s one as large as the host's memory: left alone (%d of %d MiB mapped)" % ("ok   " if left else "FAIL ", there >> 20, size >> 20))
    return 0 if ok and left else 1


if __name__ == "__main__":
    sys.exit(main())
