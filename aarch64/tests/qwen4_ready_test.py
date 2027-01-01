#!/usr/bin/env python3
"""qwen4_ready_test.py -- the worker's READY frame for a Qwen4 (qwen4exp) file.

  qwen4_ready_test.py --bin ENGINE [--run RUNNER] [--dir DIR]

The HTTP server writes the chat turns from the template kind and token ids in READY, so a
wrong layout gives Qwen4 another family's prompt.  Generates gen_qwen4_gguf.py's files and
checks the payload's 64 fixed bytes: kind 18, then the ids of <|im_start|>, <|im_end|>, <think> and
</think> from the file's own vocabulary, then two zeros; and what stands behind them: that the engine uses the
table of --ple (shared/file_rules.inc).  Then the n-gram table (--ple):
once the engine is ready, the file is in the page cache, all of it, when it wasn't before.
"""
import argparse
import ctypes
import glob
import mmap
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from worker_test import ready_more, ready_size  # noqa: E402

RULES = dict((n, int(v)) for n, v in re.findall(r"^KP_RULE (\w+), +(\d+)$", open(os.path.join(HERE, "../../shared/file_rules.inc")).read(), re.M))
WANT = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
KIND = 18


def vocab_ids(path):
    """Ids of WANT in a GGUF file's tokenizer.ggml.tokens."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        num = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        string = lambda: f.read(num("Q"))

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = num("I"), num("Q")
                return [value(et) for _ in range(n)]
            return f.read(size[t])

        assert f.read(4) == b"GGUF"
        num("I"), num("Q")
        for _ in range(num("Q")):
            key = string()
            v = value(num("I"))
            if key == b"tokenizer.ggml.tokens":
                return [v.index(w.encode()) for w in WANT]
    raise SystemExit("no tokenizer.ggml.tokens in " + path)


def cached(path):
    """The share of a file's pages that are in the page cache (mincore)."""
    libc = ctypes.CDLL(None, use_errno=True)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE) as m:
        n = (len(m) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vec = (ctypes.c_ubyte * n)()
        here = (ctypes.c_char * len(m)).from_buffer(m)
        rc = libc.mincore(ctypes.byref(here), ctypes.c_size_t(len(m)), vec)
        del here
        return sum(v & 1 for v in vec) / n if rc == 0 else -1.0


def table_test(run, model, ple, tmp):
    """-> 1 if the engine is ready without its table in the page cache."""
    big = os.path.join(tmp, "ple-padded.gguf")
    with open(ple, "rb") as f, open(big, "wb") as g:
        g.write(f.read())
        for _ in range(32):
            g.write(os.urandom(1 << 20))        # (bytes after the table: the file is what is read)
        g.flush()
        os.fsync(g.fileno())
        os.posix_fadvise(g.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    before = cached(big)
    if not 0 <= before < 0.5:
        print("skip the table in the page cache: this file system keeps it there (%.2f)" % before)
        return 0
    r = subprocess.run(run + ["-m", model, "--ple", big, "-t", "2", "--worker"],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    for _ in range(50):                         # (the disk may still be at the last pages)
        after = cached(big)
        if after == 1:
            break
        time.sleep(0.1)
    ok = r.returncode == 0 and after == 1
    print("%s the table in the page cache: %.2f of it before, %.2f once the engine is ready" % ("ok  " if ok else "FAIL", before, after))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
    ap.add_argument("--dir", default="", help="keep the generated files here (default: a temporary directory)")
    a = ap.parse_args()
    tmp = None
    if not a.dir:
        tmp = tempfile.TemporaryDirectory()
        a.dir = tmp.name
    if not glob.glob(os.path.join(a.dir, "synth-q*.gguf")):
        subprocess.run([sys.executable, os.path.join(HERE, "gen_qwen4_gguf.py"), "--out", a.dir],
                       check=True, stdout=subprocess.DEVNULL)
    ple = os.path.join(a.dir, "synth-ple-iq4nl.gguf")
    fails = 0
    for model in sorted(glob.glob(os.path.join(a.dir, "synth-q*.gguf"))):
        r = subprocess.run(shlex.split(a.run) + [os.path.abspath(a.bin), "-m", model, "--ple", ple, "-t", "2", "--worker"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        n, _, _, _ = struct.unpack("<IBBH", r.stdout[:8]) if len(r.stdout) >= 8 else (0, 0, 0, 0)
        p = r.stdout[8:8 + n]
        got = struct.unpack("<7I", p[36:64]) if n >= 64 and ready_size(n) == 64 else None
        used = got is not None and ready_more(p)[1] // RULES["W_FEAT_TABLE"] % 16 == RULES["FR_USED"]
        want = (KIND, *vocab_ids(model), 0, 0)
        ok = r.returncode == 0 and got == want and used
        fails += not ok
        print("%s %s: %d-byte READY, kind and ids %s, the table is %s" % ("ok  " if ok else "FAIL", os.path.basename(model), n, got, "used" if used else "NOT said to be used"))
        if not ok:
            print("     want %s; rc %d; %s" % (want, r.returncode, r.stderr.decode(errors="replace")[-300:]))
    with tempfile.TemporaryDirectory(dir=a.dir) as t:
        fails += table_test(shlex.split(a.run) + [os.path.abspath(a.bin)], model, ple, t)
    if tmp:
        tmp.cleanup()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
