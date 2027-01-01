#!/usr/bin/env python3
"""tiecrc.py -- the model check file in plain Python (standard library only).

The reference of the format server/internal/modelcrc reads and writes (and
the bare-metal images check at load): one CRC32C per block of a model file.
Slow (a few MB/s); for model files use the Go tool, server/cmd/tie-crc
(make tie-crc). The tests use this one as an independent second
implementation and to damage check files on purpose.

    tiecrc.py write [--block BYTES] [--part BYTES] [-o OUT] MODEL
    tiecrc.py check [--crc FILE] MODEL

--part: a model longer than that is stored on a bare-metal volume in parts of
that many bytes (aarch64/baremetal/mkimage.sh cuts it so).
"""

import argparse
import os
import struct
import sys
import tempfile

MAGIC = 0x43524354          # "TCRC"
VERSION = 1
HEADER = 32
DEFAULT_BLOCK = 64 << 10
MAX_PARTS = 255


def _table():
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t.append(c)
    return t


_T = _table()


def crc32c(data, crc=0):
    """CRC32C (Castagnoli) of data, continuing crc (the value of the bytes before)."""
    c = crc ^ 0xFFFFFFFF
    t = _T
    for b in data:
        c = t[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _part(size, block, part):
    """The header's part size: part for a longer file, else 0."""
    if part and (part % block or not 0 < part < 1 << 32 or size > MAX_PARTS * part):
        raise ValueError("part size %d: under 4 GiB, a multiple of the block size, at most %d parts" % (part, MAX_PARTS))
    return part if part and size > part else 0


def build(data, block=DEFAULT_BLOCK, part=0):
    """The check file of the bytes data."""
    assert block & (block - 1) == 0 and (4 << 10) <= block <= (8 << 20)
    crcs = [crc32c(data[i:i + block]) for i in range(0, len(data), block)]
    head = struct.pack("<IIQIII", MAGIC, VERSION, len(data), block, len(crcs), _part(len(data), block, part))
    table = struct.pack("<%dI" % len(crcs), *crcs)
    return head + struct.pack("<I", crc32c(table, crc32c(head))) + table


def build_file(path, block=DEFAULT_BLOCK, part=0):
    """The check file of the file at path, read a block at a time."""
    assert block & (block - 1) == 0 and (4 << 10) <= block <= (8 << 20)
    crcs, size = [], 0
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            crcs.append(crc32c(b))
            size += len(b)
    head = struct.pack("<IIQIII", MAGIC, VERSION, size, block, len(crcs), _part(size, block, part))
    table = struct.pack("<%dI" % len(crcs), *crcs)
    return head + struct.pack("<I", crc32c(table, crc32c(head))) + table


def check(data, side):
    """None when data matches the check file side, else the reason."""
    if len(side) < HEADER:
        return "the check file is damaged"
    magic, ver, size, block, n, part, own = struct.unpack_from("<IIQIIII", side)
    if magic != MAGIC or ver != VERSION or block & (block - 1) or not (4 << 10) <= block <= (8 << 20) \
            or part % block or (part and not part < size <= MAX_PARTS * part) \
            or n != (size + block - 1) // block or len(side) != HEADER + 4 * n \
            or crc32c(side[HEADER:], crc32c(side[:28])) != own:
        return "the check file is damaged"
    if size != len(data):
        return "the file has %d bytes, its check file says %d" % (len(data), size)
    for i in range(n):
        if crc32c(data[i * block:(i + 1) * block]) != struct.unpack_from("<I", side, HEADER + 4 * i)[0]:
            return "CRC32C mismatch at offset %d" % (i * block)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    w.add_argument("--part", type=int, default=0)
    w.add_argument("-o")
    w.add_argument("model")
    c = sub.add_parser("check")
    c.add_argument("--crc")
    c.add_argument("model")
    a = ap.parse_args()
    if a.cmd == "write":
        out = a.o or a.model + ".crc"
        side = build_file(a.model, a.block, a.part)
        # (under a name that nobody can know before, and a file of its own: what is at out may be a link)
        fd, part = tempfile.mkstemp(prefix=os.path.basename(out) + ".part", dir=os.path.dirname(out) or ".")
        try:
            with open(fd, "wb") as f:
                f.write(side)
                mask = os.umask(0o077)
                os.umask(mask)
                os.fchmod(f.fileno(), 0o666 & ~mask)
            os.replace(part, out)
        except BaseException:
            os.unlink(part)
            raise
        print("%s: %d blocks of %d" % (out, (len(side) - HEADER) // 4, a.block))
        return 0
    with open(a.model, "rb") as f:
        data = f.read()
    with open(a.crc or a.model + ".crc", "rb") as f:
        why = check(data, f.read())
    print("%s: %s" % (a.model, why or "verified"))
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
