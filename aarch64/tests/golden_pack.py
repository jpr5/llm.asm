#!/usr/bin/env python3
"""golden_pack.py -- a golden pack (make golden-pack) was made on another machine: here it is data, and nothing in it
chooses a path, a command or an option.

  golden_pack.py unpack PACK.tar.gz DIR    the pack's files into DIR, a new or empty folder

A pack holds plain files and folders below golden/, golden-e2e/, golden-rss/ and golden-q35/. All of it is looked at before
the first file is written; a link, a device, another folder, a name with anything but letters, digits, '.', '_' and '-', the
same name twice, or more than MAX_FILES files or MAX_BYTES bytes: nothing is unpacked.

kernels() reads the kernel goldens' MANIFEST.json for the tests that compare with them; the end-to-end recordings' is read by
load_manifest in e2e.py. Standard library only."""
import json
import os
import re
import shutil
import sys
import tarfile
import zlib

TOP = ("golden", "golden-e2e", "golden-rss", "golden-q35")
MAX_FILES = 100000
MAX_BYTES = 64 << 30


def plain(name):
    """a file name without a folder, that no shell and no program takes for anything else"""
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", name) is not None


def unpack(pack, to):
    with open(pack, "rb") as f:
        seen, size = set(), 0
        with tarfile.open(fileobj=f, mode="r:gz") as t:
            for i in t:
                name = i.name.rstrip("/")
                parts = name.split("/")
                if not (i.isreg() or i.isdir()) or parts[0] not in TOP or len(parts) > 8 or not all(map(plain, parts)):
                    raise ValueError("%s is not a plain file or folder of a golden pack" % ascii(i.name)[:200])
                if name in seen:
                    raise ValueError("%s is there twice" % name)
                seen.add(name)
                size += i.size
                if len(seen) > MAX_FILES or size > MAX_BYTES or i.size < 0:
                    raise ValueError("more than %d files or %d bytes" % (MAX_FILES, MAX_BYTES))
            while t.fileobj.read(1 << 20):          # to the end, where gzip has its checksum
                pass
        os.makedirs(to, exist_ok=True)
        if os.listdir(to):
            raise ValueError("%s is not empty" % to)
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as t:
            for i in t:
                if i.name.rstrip("/") not in seen or not (i.isreg() or i.isdir()):
                    raise ValueError("the pack was changed meanwhile")
                p = os.path.join(to, i.name)
                if i.isdir():
                    os.makedirs(p, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "xb") as out:
                    shutil.copyfileobj(t.extractfile(i), out, 1 << 20)
                if os.path.getsize(p) != i.size:
                    raise ValueError("%s ends early" % i.name)


def kernels(golden):
    """GOLDEN/MANIFEST.json of the kernel goldens; its names become file names, make's arguments and lines on the terminal"""
    path = os.path.join(golden, "MANIFEST.json")
    try:
        with open(path) as f:
            man = json.load(f)
        for k in man["kernels"]:
            ok = re.fullmatch(r"[A-Za-z0-9_]{1,100}", k["name"]) and type(k["cases"]) is int
            ok = ok and k.get("driver") in (None, "test_math") and (k.get("driver") is None or type(k["in_len"]) is int and k["in_len"] > 0)
            for ch in k["chunks"]:
                ok = ok and plain(ch["base"]) and type(ch["cases"]) is int and all(type(x) is str and x.isprintable() for x in ch["labels"])
                ok = ok and (ch["out_lens"] is None or all(type(n) is int and n >= 0 for n in ch["out_lens"]))
            if not ok:
                raise ValueError("the entry of %s is not one that gen_golden.py writes" % ascii(k["name"])[:200])
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as e:
        sys.exit("%s: %s" % (path, e))
    return man


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "unpack":
        sys.exit(__doc__)
    try:
        unpack(*sys.argv[2:])
    except (ValueError, OSError, EOFError, tarfile.TarError, zlib.error) as e:
        sys.exit("golden_pack.py: %s: %s" % (sys.argv[2], e))
