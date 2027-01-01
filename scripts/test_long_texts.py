#!/usr/bin/env python3
"""test_long_texts.py --bin ENGINE [--bin35 ENGINE] FILE.gguf ... -- a tokenizer whose texts have 4 GiB together is refused, with a line.

The engines keep where a token's text begins in 32 bits, so past that every place would be another one's.  Each FILE (small, generated)
gets as many more tokens as it takes, with texts of 1 MiB, the most that one may have: once ordinary ones and once UNUSED ones, which
not every table has.  The new file is sparse: next to nothing on the disk.  scripts/fuzz_gguf.py makes no such file, for it
would have to hold it in memory."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzz_gguf    # noqa: E402

MIB, SAYS = 1 << 20, b"a text in the header is too long"
TOKENS, TYPES = "tokenizer.ggml.tokens", "tokenizer.ggml.token_type"


def write(g, path, unused):
    more = (1 << 32) // MIB
    count = struct.pack("<Q", len(g.tokens) + more)
    with open(path, "wb") as f:
        f.write(g.b[:24])
        for name, value in g.kv:
            f.write(struct.pack("<Q", len(name)) + name.encode())
            if name == TOKENS:
                f.write(value[:8] + count + value[16:])
                for _ in range(more):
                    f.write(struct.pack("<Q", MIB))
                    f.seek(MIB, 1)
            elif name == TYPES:
                f.write(value[:8] + count + value[16:] + struct.pack("<I", 5 if unused else 1) * more)
            else:
                f.write(value)
        for name, dims, kind, off in g.tn:
            f.write(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, kind, off))
        f.write(bytes(-f.tell() % g.align) + g.b[g.data:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=os.path.abspath)
    ap.add_argument("--bin35", type=os.path.abspath, help="the build for %s, if it's another one" % ", ".join(fuzz_gguf.IN_35))
    ap.add_argument("file", nargs="+")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="long-texts-") as d:
        for file in a.file:
            g, new = fuzz_gguf.Gguf(file), os.path.join(d, "m.gguf")
            arch = dict(g.kv)["general.architecture"][12:].decode()
            engine = a.bin35 if a.bin35 and arch in fuzz_gguf.IN_35 else a.bin
            for unused in (False, True):
                write(g, new, unused)
                r = subprocess.run([engine, "-m", new, "-p", "a", "-n", "1"], capture_output=True, timeout=600)
                ok = r.returncode in (1, 2) and SAYS in r.stderr
                bad += not ok
                print("%s  %s, texts of 4 GiB%s: %s" % ("ok  " if ok else "FAIL", g.name, " that no one uses" if unused else "", "refused" if ok else "status %d, %s" % (
                    r.returncode, r.stderr[-200:].decode("latin1").strip() or "no line")), flush=True)
                os.remove(new)
    print("test_long_texts.py: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
