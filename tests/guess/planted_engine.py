"""A copy of an engine with a mistake in it: one of its functions returns at once.  For tests that have to see that."""
import os
import struct
import subprocess


def symbols(nm, path):
    """{name: address} of an engine that has its symbols (mk/ways.mk)"""
    out = subprocess.run([nm, path], check=True, capture_output=True, text=True).stdout
    return {p[2]: int(p[0], 16) for p in map(str.split, out.splitlines()) if len(p) == 3}


def planted(path, at, to):
    """a copy of the program (ELF, 64 bits) with a return as the first instruction at this address"""
    b = bytearray(open(path, "rb").read())
    ph, size, n = struct.unpack_from("<Q", b, 32)[0], *struct.unpack_from("<HH", b, 54)
    for i in range(n):
        kind, _, off, va, _, length = struct.unpack_from("<IIQQQQ", b, ph + i * size)
        if kind == 1 and va <= at < va + length:
            ret = b"\xc3" if b[18] == 62 else struct.pack("<I", 0xD65F03C0)
            b[at - va + off:at - va + off + len(ret)] = ret
            with open(to, "wb") as f:
                f.write(b)
            os.chmod(to, 0o755)
            return to
    raise SystemExit("the function isn't in the file")
