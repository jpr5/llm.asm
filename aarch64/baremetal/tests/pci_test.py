#!/usr/bin/env python3
"""
pci_test.py -- platform/pci.s and smmu.s on PCI layouts built here: which ECAM
windows of the ACPI MCFG table they look into, which functions they find there,
whose bridge is whose, where an unassigned BAR goes, and which IORT node is the
card's.

The first layouts are those of real machines: one window with the card on bus 0
(AWS c6g and c7g), and three for one segment with the card on bus 39, in the
last (AWS c8g, as its MCFG, IORT and lspci had it on December 27, 2026).
"""

import argparse
import re
import shlex
import struct
import subprocess
import sys

E = 0x20000000


def mcfg(*entries, cut=0):
    b = b"".join(struct.pack("<QHBBI", *e, 0) for e in entries)
    b = b[:len(b) - cut]
    return b"MCFG" + struct.pack("<I", 44 + len(b)) + bytes(36) + b


def iort(*roots):
    """root complexes: (segment, SMMU register base or 0), each with every requester id"""
    nodes, at, where = [], 48, {}
    for smmu in sorted({s for _, s in roots}):
        n = struct.pack("<BHBIII", 4 if smmu else 0, 64, 0, 0, 0, 0) + struct.pack("<Q", smmu) + bytes(40)
        where[smmu] = at
        nodes.append(n)
        at += len(n)
    for seg, smmu in roots:
        nodes.append(struct.pack("<BHBIII", 2, 56, 0, 0, 1, 36) + bytes(12) + struct.pack("<II", seg, 0) + struct.pack("<IIIII", 0, 0xFFFF, 0, where[smmu], 0))
    b = b"".join(nodes)
    return b"IORT" + struct.pack("<I", 48 + len(b)) + bytes(28) + struct.pack("<II", len(nodes), 48) + bytes(4) + b


def fn(vendor, device, multi=False, bus=None, mem=0, pref=0, bars=()):
    c = bytearray(4096)
    struct.pack_into("<HH", c, 0, vendor, device)
    c[0x0E] = (0x80 if multi else 0) | (1 if bus else 0)
    if bus:
        c[0x18:0x1B] = bytes(bus)
        struct.pack_into("<HH", c, 0x20, mem >> 16, mem >> 16)
        struct.pack_into("<HH", c, 0x24, pref >> 16 & 0xFFF0 | 1, pref >> 16 & 0xFFF0 | 1)
        struct.pack_into("<I", c, 0x28, pref >> 32)
    for i, b in enumerate(bars):
        struct.pack_into("<I", c, 0x10 + 4 * i, b)
    return bytes(c)


def bdf(s):
    b, d, f = re.fullmatch(r"([0-9a-f]+):([0-9a-f]+)\.([0-7])", s).groups()
    return int(b, 16) << 8 | int(d, 16) << 3 | int(f)


HOST, NVME = fn(0x1D0F, 0x0200), fn(0x1D0F, 0x8061, bars=[0x80004000])
ENA0 = fn(0x1D0F, 0xEC20, bars=[0, 0, 0xC, 0])                  # no BAR assigned: BAR 2 is 64-bit and prefetchable
ENA1 = fn(0x1D0F, 0xEC20, bars=[0x80110000, 0, 0x8000000C, 0])
BR = 0x0200


def c8g():
    f = {"00:00.0": HOST, "00:01.0": fn(0x1D0F, 0x8250, bars=[0x80000000]), "00:04.0": NVME,
         "01:00.0": fn(0x1D0F, BR, bus=(1, 2, 0x23), mem=0x84100000, pref=0x400002000000),
         "02:00.0": fn(0x1D0F, BR, bus=(2, 3, 0x23), mem=0x84200000, pref=0x400002000000),
         "24:00.0": fn(0x1D0F, BR, bus=(0x24, 0x25, 0x2A), mem=0x88500000, pref=0x400022000000),
         "25:00.0": fn(0x1D0F, BR, bus=(0x25, 0x26, 0x2A), mem=0x88600000, pref=0x400022000000),
         "27:00.0": ENA0}
    for i in range(32):
        f["03:%02x.%d" % (i >> 3, i & 7)] = fn(0x1D0F, BR, True, bus=(3, 4 + i, 4 + i), mem=0x84300000 + i * 0x200000, pref=0x400002000000 + (i << 24))
    for i in range(4):
        f["26:00.%d" % i] = fn(0x1D0F, BR, True, bus=(0x26, 0x27 + i, 0x27 + i), mem=0x88700000 + i * 0x200000, pref=0x400022000000 + (i << 24))
    return f


C8G = [(E, 0, 0, 0), (E, 0, 1, 0x23), (E, 0, 0x24, 0x2A)]
NONE = "none in front of requester id"
# name, the table, {(base, segment): functions}, IORT, the card's (base, bdf), its id, bridge, BAR 0, BAR 2, what smmu.s says; extra
S = 0x60000000
MEM = 0xC0000000        # memory, for pci_scan.s's fw_regs; nothing is there, so a look at it is a fault
CASES = [
    ("AWS c7g: one entry, buses 0 to 255, the card on bus 0", mcfg((E, 0, 0, 255)), {(E, 0): {"00:00.0": HOST, "00:04.0": NVME, "00:05.0": ENA1}},
     iort((0, 0)), (E, "00:05.0"), 0x28, 0, 0x80110000, 0x80000000, NONE),
    ("AWS c8g: three entries, the card on bus 39 in the last one", mcfg(*C8G), {(E, 0): c8g()},
     iort((0, 0)), (E, "27:00.0"), 0x2700, (E, "26:00.0"), 0x88700000, 0x400022000000, NONE),
    ("its entries in another order", mcfg(*C8G[::-1]), {(E, 0): c8g()},
     iort((0, 0)), (E, "27:00.0"), 0x2700, (E, "26:00.0"), 0x88700000, 0x400022000000, NONE),
    ("one entry that doesn't begin with bus 0", mcfg((E, 0, 0x24, 0x2A)), {(E, 0): {k: v for k, v in c8g().items() if k >= "24"}},
     iort((0, 0)), (E, "27:00.0"), 0x2700, (E, "26:00.0"), 0x88700000, 0x400022000000, NONE),
    ("the card on the second segment, with the same bus numbers and an SMMU on the first alone",
     mcfg((E, 0, 0, 3), (E + 0x10000000, 1, 0, 3)),
     {(E, 0): {"00:00.0": HOST, "00:01.0": fn(0x1D0F, BR, bus=(0, 1, 1), mem=0x81000000, pref=0x400000000000), "01:00.0": NVME},
      (E + 0x10000000, 1): {"00:00.0": HOST, "00:01.0": fn(0x1D0F, BR, bus=(0, 1, 1), mem=0x91000000, pref=0x410000000000), "01:00.0": ENA0}},
     iort((0, S), (1, 0)), (E + 0x10000000, "01:00.0"), 0x10100, (E + 0x10000000, "00:01.0"), 0x91000000, 0x410000000000, NONE),
    ("the SMMU on the card's segment", mcfg((E, 0, 0, 0), (E + 0x10000000, 1, 0, 1)),
     {(E, 0): {"00:00.0": HOST}, (E + 0x10000000, 1): {"01:00.0": ENA1}},
     iort((0, 0), (1, S)), (E + 0x10000000, "01:00.0"), 0x10100, 0, 0x80110000, 0x80000000, "SMMUv3 registers at %x" % S),
    ("an empty base, a range that ends before it begins, and half an entry are left out",
     mcfg((0, 0, 0, 255), (E, 0, 9, 3), (E, 0, 0x24, 0x2A), (E, 0, 0x40, 0x41), cut=8), {(E, 0): {k: v for k, v in c8g().items() if k >= "24"}},
     iort((0, 0)), (E, "27:00.0"), 0x2700, (E, "26:00.0"), 0x88700000, 0x400022000000, NONE),
    ("no card", mcfg(*C8G), {(E, 0): {k: v for k, v in c8g().items() if k != "27:00.0"}}, iort((0, 0)), None, 0, 0, 0, 0, None),
    ("more entries than there is room for: no fault", mcfg(*[(E, 0, b, b) for b in range(40)]), {(E, 0): {"00:00.0": HOST, "1f:00.0": ENA1, "27:00.0": ENA0}},
     iort((0, 0)), (E, "1f:00.0"), 0x1F00, 0, 0x80110000, 0x80000000, NONE),
    ("a table's entry that names memory is left out", mcfg((MEM, 0, 0, 0x23), (E, 0, 0x24, 0x2A)), {(E, 0): {k: v for k, v in c8g().items() if k >= "24"}},
     iort((0, 0)), (E, "27:00.0"), 0x2700, (E, "26:00.0"), 0x88700000, 0x400022000000, NONE),
    ("a BAR that names memory is none", mcfg((E, 0, 0, 0)), {(E, 0): {"00:00.0": HOST, "00:05.0": fn(0x1D0F, 0xEC20, bars=[MEM + 0x110000, 0, 0x8000000C, 0])}},
     iort((0, 0)), (E, "00:05.0"), 0x28, 0, 0, 0x80000000, NONE),
    ("a bridge whose window names memory places none", mcfg((E, 0, 0, 1)),
     {(E, 0): {"00:01.0": fn(0x1D0F, BR, bus=(0, 1, 1), mem=MEM, pref=0x400000000000), "01:00.0": ENA0}},
     iort((0, 0)), (E, "01:00.0"), 0x100, (E, "00:01.0"), 0, 0x400000000000, NONE),
    ("an SMMU that is said to be in memory is left alone", mcfg((E, 0, 0, 0)), {(E, 0): {"00:05.0": ENA1}},
     iort((0, MEM)), (E, "00:05.0"), 0x28, 0, 0x80110000, 0x80000000, "that is memory, left alone"),
    ("no MCFG table", None, {}, None, None, 0, 0, 0, 0, None),
]


def rec(a, n, kind, data=b""):
    return struct.pack("<QQQ", a, n, kind) + data


def run(args, table, spaces, io):
    b, seen = b"", set()
    if table:
        for base, seg, lo, hi in [struct.unpack_from("<QHBB", table, o) for o in range(44, len(table) - 15, 16)]:
            for bus in range(lo, hi + 1) if base and base != MEM else ():
                if (base, bus) not in seen:
                    seen.add((base, bus))
                    b += rec(base + (bus << 20), 1 << 20, 0)
        for (base, _), fs in spaces.items():
            for k, c in fs.items():
                b += rec(base + (bdf(k) << 12), len(c), 1, c)
        T = 0x50000000
        b += rec(T, 0x10000, 0) + rec(T + 4, len(table), 1, table) + rec(T + 4, 0, 2)
        b += rec(T + 0x8000, len(io), 1, io) + rec(T + 0x8000, 0, 3)
        b += rec(S, 0x1000, 0) + rec(S + 0x20, 4, 1, bytes(4))          # an SMMU that isn't enabled
    r = subprocess.run(shlex.split(args.run) + [args.bin], input=b + rec(0, 0, 4), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.returncode, r.stdout.decode("latin-1"), r.stderr.decode("latin-1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="qemu-aarch64")
    args = ap.parse_args()
    fails = 0
    for what, table, spaces, io, card, ident, bridge, bar0, bar2, smmu in CASES:
        rc, out, err = run(args, table, spaces, io)
        at = lambda x: x[0] + (bdf(x[1]) << 12) if x else 0
        want = "card %x" % at(card) + (" id %x bridge %x bar0 %x bar2 %x" % (ident, at(bridge), bar0, bar2) if card else "")
        bad = [] if rc == 0 else ["status %d %s" % (rc, err)]
        if want not in out.split("\n"):
            bad.append("wanted: " + want)
        if smmu and "smmu: " + smmu not in out:
            bad.append("wanted: smmu: " + smmu)
        if table and "room" not in what:                                # every function is listed, once, and nothing else
            have = sorted(re.findall(r"^pci: ((?:[0-9a-f]{4}:)?[0-9a-f]{4}) id", out, re.M))
            should = sorted(("%04x:" % seg if seg else "") + "%04x" % bdf(k) for (_, seg), fs in spaces.items() for k in fs)
            if have != should:
                bad.append("functions: %r, wanted %r" % (have, should))
        if not table and "no MCFG table" not in out:
            bad.append("wanted: no MCFG table")
        print(("ok   " if not bad else "FAIL ") + what)
        for x in bad:
            print("     " + x)
        if bad:
            print("     " + out[-1500:].replace("\n", "\n     "))
        fails += bool(bad)
    print("pci: %s" % ("all passed" if not fails else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
