#!/usr/bin/env python3
"""cc_image.py -- the parts of cc-image.sh that no standard tool does. Needs
only Python.

  cpio OUT DIR              DIR as an initrd: names in order, all root's, no times
  digest FILE.efi           its Authenticode SHA-256 and SHA-384, which is what
                            firmware measures and what a signature covers
  pcrs FILE.efi KEYS        the PCR 4, 7, 12 and 13 of a machine that starts the
                            signed FILE.efi, as JSON. KEYS has PK, KEK, db
                            (.der)
  uefi-data KEYS OUT        the same four lists as AWS takes them
                            (register-image --uefi-data); with a PK in them
                            Secure Boot is on. Needs python3-virt-firmware
  unsign IN.ko OUT.ko       a kernel module without its signature
  resign IN.ko OUT.ko SIG   a kernel module with SIG (CMS, DER) as its signature
"""
import base64
import hashlib
import json
import os
import re
import stat
import struct
import sys
import uuid
import zlib

# who put a key into the lists: Google's own number, which it writes beside each
# certificate that it is given (December 23, 2026), and which is measured
OWNER = uuid.UUID("d281fad2-8d88-47a4-9792-5baa47bb1b89").bytes_le
X509 = uuid.UUID("a5c059a1-94e4-4aa7-87b5-ab155c2bf072").bytes_le
GLOBAL = uuid.UUID("8be4df61-93ca-11d2-aa0d-00e098032b8c").bytes_le
SECURITY = uuid.UUID("d719b2cb-3d3a-4596-a3bc-dad00e67656f").bytes_le
MODULE_MAGIC = b"~Module signature appended~\n"


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def cpio(out, top):
    paths = []
    for d, dirs, files in os.walk(top):
        paths += [os.path.join(d, n) for n in dirs + files]
    with open(out, "wb") as f:
        def entry(ino, name, mode, data=b""):
            n = name.encode() + b"\0"
            f.write(b"070701" + b"".join(b"%08X" % v for v in (ino, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(n), 0)) + n)
            f.write(bytes(-f.tell() % 4) + data)
            f.write(bytes(-f.tell() % 4))
        for i, p in enumerate(sorted(paths), 1):
            st, name = os.lstat(p), os.path.relpath(p, top)
            if stat.S_ISLNK(st.st_mode):
                entry(i, name, st.st_mode, os.readlink(p).encode())
            else:
                entry(i, name, st.st_mode, b"" if stat.S_ISDIR(st.st_mode) else read(p))
        entry(0, "TRAILER!!!", 0)


def authority(cert):
    """A Secure Boot key list (EFI_SIGNATURE_LIST) with one certificate, as Google makes it."""
    data = OWNER + cert
    return X509 + struct.pack("<III", 28 + len(data), 0, len(data)) + data


def variables(keys):
    """The four lists. dbx, what is refused, has the PK's certificate: no boot file is signed with that
    key. Left out, it would be Google's list, which changes, and PCR 7 with it."""
    pk, kek, db = (authority(read(os.path.join(keys, n + ".der"))) for n in ("PK", "KEK", "db"))
    return {"PK": pk, "KEK": kek, "db": db, "dbx": pk}


def uefi_data(keys):
    from virt.firmware.efi import efivar
    from virt.firmware.varstore.aws import AwsVarStore
    v = efivar.EfiVarList()
    for name, data in variables(keys).items():
        v.create(name).data = data
    return AwsVarStore.base64_varstore(v)


def digest(pe, alg):
    """Authenticode: all of the file but the checksum, the signature's entry
    in the directory, and the signature."""
    nt, = struct.unpack_from("<I", pe, 0x3C)
    if pe[nt:nt + 4] != b"PE\0\0" or struct.unpack_from("<H", pe, nt + 24)[0] != 0x20B:
        sys.exit("cc_image.py: not a 64-bit EFI file")
    checksum, entry = nt + 24 + 64, nt + 24 + 112 + 4 * 8
    at, size = struct.unpack_from("<II", pe, entry)
    end = at if size else len(pe)
    h = hashlib.new(alg, pe[:checksum] + pe[checksum + 4:entry] + pe[entry + 8:end])
    h.update(bytes(-end % 8))       # sbsign fills up to 8 bytes
    return h.digest()


def pcrs(pe, keys):
    v, db = variables(keys), read(os.path.join(keys, "db.der"))
    out = {}
    for alg in ("sha256", "sha384"):
        def h(b):
            return hashlib.new(alg, b).digest()

        def variable(guid, name, data):
            return h(guid + struct.pack("<QQ", len(name), len(data)) + name.encode("utf-16-le") + data)

        def replay(digests):
            v = bytes(hashlib.new(alg).digest_size)
            for d in digests:
                v = h(v + d)
            return v.hex()
        separator = h(bytes(4))
        # the kernel in the file has no entry of its own: the stub starts it
        # without asking the firmware again
        out[alg] = {
            "4": replay([h(b"Calling EFI Application from Boot Option"), separator, digest(pe, alg)]),
            "7": replay([variable(GLOBAL, "SecureBoot", b"\1"), variable(GLOBAL, "PK", v["PK"]),
                         variable(GLOBAL, "KEK", v["KEK"]), variable(SECURITY, "db", v["db"]),
                         variable(SECURITY, "dbx", v["dbx"]), separator, variable(SECURITY, "db", OWNER + db)]),
            # what the stub would take besides the boot file: words from the
            # machine's SMBIOS, files beside it. Nothing
            "12": replay([]), "13": replay([]),
        }
    return out


def unsign(ko):
    if not ko.endswith(MODULE_MAGIC):
        sys.exit("cc_image.py: the module has no signature")
    end = len(ko) - len(MODULE_MAGIC)
    return ko[:end - 12 - struct.unpack(">I", ko[end - 4:end])[0]]


def ours(text):
    """The serial console's text without the kernel's lines that begin in the middle of another line, so that
    the other line is whole again. The kernel writes a line of its own in one go; a program's can be broken."""
    return re.sub(r"(?<=[^\n])(?:\[ *[0-9]+\.[0-9]{6}\] [^\n]*\n)+", "", text)


def carried(text, name):
    """What tie-boot's self test sent over the serial console under that name (server/cmd/tie-boot/carry.go),
    put together from the lines that came through whole. ValueError if some never did."""
    parts, count = {}, 0
    for m in re.finditer(r"carry ([0-9a-f]{8}) (%s ([0-9]+)/([0-9]+) ([A-Za-z0-9+/=]*)) \." % re.escape(name), text):
        if zlib.crc32(m[2].encode()) == int(m[1], 16):
            parts[int(m[3])], count = base64.b64decode(m[5], validate=True), int(m[4])
    lost = [i for i in range(count) if i not in parts]
    if not count or lost:
        raise ValueError("%s: %s of its %d lines did not come through whole" % (name, len(lost) or "none", count))
    data = b"".join(parts[i] for i in range(1, count))
    if hashlib.sha256(data).digest() != parts[0]:
        raise ValueError(name + ": not what was sent")
    return data


def main(a):
    if len(a) == 3 and a[0] == "cpio":
        cpio(a[1], a[2])
    elif len(a) == 2 and a[0] == "digest":
        pe = read(a[1])
        print(digest(pe, "sha256").hex(), digest(pe, "sha384").hex())
    elif len(a) == 3 and a[0] == "pcrs":
        print(json.dumps(pcrs(read(a[1]), a[2])))
    elif len(a) == 3 and a[0] == "uefi-data":
        write(a[2], uefi_data(a[1]))
    elif len(a) == 3 and a[0] == "unsign":
        write(a[2], unsign(read(a[1])))
    elif len(a) == 4 and a[0] == "resign":
        sig = read(a[3])
        write(a[2], unsign(read(a[1])) + sig + struct.pack(">BBBBBxxxI", 0, 0, 2, 0, 0, len(sig)) + MODULE_MAGIC)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
