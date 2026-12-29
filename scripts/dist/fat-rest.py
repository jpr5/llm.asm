#!/usr/bin/env python3
"""fat-rest.py check|clear IMAGE.img -- what a raw disk image holds beside its files

A file that was replaced or deleted on a FAT volume is gone from the folder, and its bytes
stay on the disk until something else is written there. Whoever has the whole image has them.

  check   status 1 if the space that belongs to no file, or the end of a file's last
          cluster, has anything but zeros. It says how much, and never what
  clear   writes zeros there (set-config.sh, after every change)

The image is the one that mkimage.sh makes: the FAT32 partition is at 1 MiB."""
import os
import struct
import sys

PARTITION = 1 << 20
PIECE = 4 << 20


class Bad(Exception):
    pass


class Volume:
    def __init__(self, fd):
        self.fd = fd
        b = self.at(PARTITION, 512)
        if b[510:512] != b"\x55\xaa" or b[82:87] != b"FAT32" or struct.unpack_from("<H", b, 11)[0] != 512 or not b[13] or not b[16]:
            raise Bad("no FAT32 partition at 1 MiB")
        self.cluster = b[13] * 512
        reserved, tables = struct.unpack_from("<H", b, 14)[0], b[16]
        sectors, table = struct.unpack_from("<II", b, 32)
        self.data = PARTITION + (reserved + tables * table) * 512
        self.count = (sectors - reserved - tables * table) // b[13]     # clusters, numbered from 2
        if self.count < 1 or (self.count + 2) * 4 > table * 512:
            raise Bad("its file table is too small for the partition")
        raw = self.at(PARTITION + reserved * 512, (self.count + 2) * 4)
        self.table = struct.unpack("<%dI" % (self.count + 2), raw)
        self.end = PARTITION + sectors * 512                            # behind the last cluster, too
        self.used = bytearray(self.count + 2)
        self.ends = []                                                  # (offset, bytes) behind each file's end
        self.walk(struct.unpack_from("<I", b, 44)[0])

    def at(self, offset, n):
        out = b""
        while len(out) < n:
            b = os.pread(self.fd, n - len(out), offset + len(out))
            if not b:
                raise Bad("the image ends early")
            out += b
        return out

    def where(self, c):
        return self.data + (c - 2) * self.cluster

    def chain(self, c):
        """The clusters from this one on, each marked as used."""
        out = []
        while c < 0x0FFFFFF8:
            if not 2 <= c < self.count + 2 or self.used[c]:
                raise Bad("its file table is damaged")
            self.used[c] = 1
            out.append(c)
            c = self.table[c] & 0x0FFFFFFF
        return out

    def walk(self, root):
        folders = [root]
        while folders:
            d = b"".join(self.at(self.where(c), self.cluster) for c in self.chain(folders.pop()))
            for i in range(0, len(d), 32):
                e = d[i:i + 32]
                if e[0] == 0:
                    break
                if e[0] == 0xE5 or e[11] & 0x08 or e[:11] in (b".          ", b"..         "):
                    continue                    # deleted, a label or a part of a long name, the folder itself
                first = struct.unpack_from("<H", e, 20)[0] << 16 | struct.unpack_from("<H", e, 26)[0]
                size = struct.unpack_from("<I", e, 28)[0]
                if e[11] & 0x10:
                    folders.append(first)
                    continue
                left = size
                for c in self.chain(first) if first else []:
                    if left < self.cluster:
                        self.ends.append((self.where(c) + left, self.cluster - left))
                    left = max(0, left - self.cluster)
                if left:
                    raise Bad("a file is shorter than its entry says")

    def rest(self):
        """(offset, bytes) of everything in the partition that no file has."""
        yield from self.ends
        start = None
        for c in range(2, self.count + 3):
            free = c < self.count + 2 and not self.used[c]
            if free and start is None:
                start = c
            elif not free and start is not None:
                yield self.where(start), (c - start) * self.cluster
                start = None
        last = self.where(self.count + 2)
        if last < self.end:
            yield last, self.end - last


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "clear"):
        sys.exit("usage: fat-rest.py check|clear IMAGE.img")
    clear, path, found = sys.argv[1] == "clear", sys.argv[2], 0
    fd = os.open(path, os.O_RDWR if clear else os.O_RDONLY)
    try:
        v = Volume(fd)
        for at, n in v.rest():
            for o in range(at, at + n, PIECE):
                b = v.at(o, min(PIECE, at + n - o))
                if b.count(0) != len(b):
                    found += len(b) - b.count(0)
                    if clear:
                        os.pwrite(fd, bytes(len(b)), o)
        if clear:
            os.fsync(fd)
    finally:
        os.close(fd)
    if found and not clear:
        print("fat-rest.py: %s: %d bytes of something that is no longer a file on it" % (path, found), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Bad, OSError) as e:
        print("fat-rest.py: %s: %s" % (sys.argv[-1], e), file=sys.stderr)
        sys.exit(2)
