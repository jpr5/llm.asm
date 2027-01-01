#!/usr/bin/env python3
"""qemu_file.py FILE -- a file's name as QEMU's -drive wants it behind "file=".

In that text a comma begins the next option, and "x:" at the start names a protocol.  So a file called "a.img,file=b.img" is another
file, and one with snapshot=off in its name is written to.  A comma that is there twice is a comma of the name, and an absolute path
has no protocol.  tests/security/source.py wants every name to come through here.
"""
import os
import sys


def qemu_file(name):
    return os.path.abspath(os.fspath(name)).replace(",", ",,")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1]:
        sys.exit(__doc__)
    print(qemu_file(sys.argv[1]))
