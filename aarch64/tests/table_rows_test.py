#!/usr/bin/env python3
"""table_rows_test.py --bin ENGINE [--dir DIR]: what an engine knows beforehand that it will need of a file on a disk, it asks for together (strace shows it).

A small Qwen4 model with a table of n-gram rows (--ple) of thousands of pages, so long a file (nothing behind the table) that no machine has the memory to
read it before the first prompt.  A prompt is asked with both files out of memory and with both in memory, the same answer:
  the table   out of memory: every page that the prompt needs is asked for before it is read, with those of the tokens after it; in memory: none is
  the model   out of memory: the engine asks for nearly all of the file ahead of where it reads, and for nothing twice
What is slow an engine takes for something from a disk, also when a busy machine was the reason: in memory the best of three runs counts.
Linux with numpy and strace; the directory has to be on a disk."""
import argparse, os, re, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../tests/guess")]
import numpy as np
import bench
import gen_gguf as G
import gen_qwen4_gguf as Q

WRITTEN, TABLE = 8, 32 << 20            # (the table's own bytes, and some)
NEEDED = 2600                           # the prompt's 13,400 rows lie on some 3,060 of the table's 3,515 pages; without the look ahead (ple_ahead) 1,930 are asked for


def primes(first, n):
    out = []
    while len(out) < n:
        if all(first % d for d in range(2, int(first ** 0.5) + 1)):
            out.append(first)
        first += 1
    return out


def files(d):
    """the model and its table, whose heads have 100,000 rows each"""
    model, table = os.path.join(d, "rows.gguf"), os.path.join(d, "rows-table.gguf")
    small, Q.PRIMES = Q.PRIMES, primes(100003, 32)
    blob, rows, width = Q.build(np.random.default_rng(5), open(os.path.join(HERE, "qwen4_chat_template.jinja"), "rb").read(), G.vocabulary(np.random.default_rng(5), q35=True), top_k=512)
    Q.PRIMES = small
    for path, data, size in ((model, blob, len(blob)), (table, Q.build_ple(np.random.default_rng(6), rows, width, Q.T_IQ4_NL), 4 << 40)):
        with open(path, "wb") as f:
            f.write(data)
            f.truncate(size)                        # (nothing behind the table: no block of the disk)
            f.flush()
            os.fsync(f.fileno())
    return model, table


def brought(path, size, cold):
    """the file's first SIZE bytes out of memory, or into it"""
    with open(path, "rb") as f:
        if cold:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        else:
            while f.tell() < size and f.read(1 << 20):
                pass


def asked(log):
    """the places in memory whose pages the engine asked a disk for, by strace's log"""
    return {int(x, 16) for x in re.findall(r"madvise\((0x[0-9a-f]+), \d+, MADV_WILLNEED", open(log).read())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--dir", default="")
    a = ap.parse_args()
    bad = 0

    def check(ok, what):
        nonlocal bad
        bad += not ok
        print("%s %s" % ("ok  " if ok else "FAIL", what), flush=True)
    with tempfile.TemporaryDirectory(dir=a.dir or None) as d:
        model, table = files(d)
        size, log = os.path.getsize(model), os.path.join(d, "calls")
        r = np.random.default_rng(7)
        text = " ".join("".join(chr(97 + c) for c in r.integers(0, 26, r.integers(1, 8))) for _ in range(330))
        for mode in ("--exact", "--fast"):
            got = {}
            for cold in (True, False, False, False):
                if False in got and got[False][2] == 0:
                    break
                brought(model, size, cold)
                e = bench.Engine(types.SimpleNamespace(run="strace -f -qq -e trace=madvise,fadvise64 -o " + log, engine=os.path.abspath(a.bin), model=model, ctx=4096, threads=2),
                                 "%s --ple %s" % (mode, table), 1)
                brought(table, TABLE, cold)
                out = e.ask([text], WRITTEN, 0)[0]
                e.close()
                ahead = sum(int(n) for n in re.findall(r"fadvise64\(\d+, \d+, (\d+), POSIX_FADV_WILLNEED", open(log).read()))
                got[cold] = out["prompt"], out["ids"], len(asked(log)), ahead
            (prompt, ids, rows, ahead), warm = got[True], got[False]
            check((prompt, ids) == warm[:2] and len(prompt) > 1000 and ids, "%s: %d tokens and %d written, the same with the files in memory and out of it" % (mode, len(prompt), len(ids)))
            check(rows > NEEDED and warm[2] == 0, "%s: %d pages of the table on the disk asked for ahead (more than %d); %d with it in memory" % (mode, rows, NEEDED, warm[2]))
            check(size > 64 << 20 and size * 0.75 < ahead < size + (32 << 20), "%s: a model's file of %d MiB on the disk, %d MiB asked for ahead" % (mode, size >> 20, ahead >> 20))
    print("table_rows_test: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
