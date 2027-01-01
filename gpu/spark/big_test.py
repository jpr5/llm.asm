#!/usr/bin/env python3
"""big_test.py -- big.py, and large buffers in nvrm.s, without a DGX Spark (make
test-spark-big): the ARM64 program against tests/spark_model.py, whose GPU finds
nothing in one request's memory from 4 GiB less 64 KiB on, as a Spark's did.
Needs what hello_test.py needs, and 2 GB of disk while it runs."""
import os
import shutil
import struct
import sys
import tempfile

import big
import hello_test as t
import job as jobs
import look

model = t.model
GIB = 1 << 30


def copy(m, const, block, grid):
    """k_copy16"""
    to, at, n = struct.unpack_from("<Q", const, 0x168)[0], struct.unpack_from("<Q", const, 0x160)[0], struct.unpack_from("<I", const, 0x170)[0]
    if block != (256, 1, 1) or grid != (-(-n // 256), 1, 1):
        raise model.Wrong("block %s, grid %s" % (block, grid))
    if m.shift and at - min(m.own) >= 4 * GIB:          # a mapping that goes on in another place
        at -= m.shift
    m.wr(to, m.rd(at, 16 * n))


def gpu(shift=0, **kw):
    m = model.Model([{"code": model.kernel("k_copy16"), "regs": 24, "run": copy}], **dict(dict(mem=20 * GIB, free_kib=100 << 20), **kw))
    m.shift = shift
    return m


def pieces(m):
    """The GPU's own memory: [address, bytes] of each piece"""
    return sorted(m.own.items())


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "big")
    said = jobs.build(["tests/sys_model.s"] + jobs.CLIENT[1:] + ["big.s"], p, t.TOOL)
    if said:
        sys.exit("big_test.py: not built:\n" + said)
    run = lambda m, *words: model.run(t.RUN + [p, "0", *map(str, words)], m, 600)

    m = gpu(mem=6 * GIB)
    rc, out = run(m, 0, 4097)
    own = pieces(m)
    t.check("4,097 MiB: three pieces without a gap, all in pages of 2 MiB, the GPU's own", rc == 0 and not m.wrong and [n for _, n in own] == [2 * GIB, 2 * GIB, 2 << 20] and
            all(a + n == b for (a, n), (b, _) in zip(own, own[1:])) and m.given == m.own and "65552 numbers right of 65552" in out, (rc, m.wrong, own, out))
    m = gpu(mem=3 * GIB)
    rc, out = run(m, 0, 2048)
    t.check("2 GiB: one piece", rc == 0 and not m.wrong and [n for _, n in pieces(m)] == [2 * GIB] and "32768 numbers right of 32768" in out, (rc, m.wrong, m.own, out))
    m = gpu(mem=6 * GIB, no_huge=True)
    rc, out = run(m, 0, 5120)
    t.check("no pages of 2 MiB are free: small ones, for each piece, and it stops asking", rc == 0 and not m.wrong and not m.own and m.refused == 64 and
            "81920 numbers right of 81920" in out, (rc, m.wrong, m.how, getattr(m, "refused", 0), out))
    m = gpu(mem=8 * GIB, huge=(3 << 30) + (200 << 20))
    rc, out = run(m, 0, 5121)
    t.check("pages of 2 MiB for 3,272 of 5,121 MiB: the buffer gets all but the last few of them, the rest is small, without a gap", rc == 0 and not m.wrong and
            sum(m.own.values()) >= 3 << 30 and m.given == m.own and m.refused < 64 and "81936 numbers right of 81936" in out, (rc, m.wrong, m.how, getattr(m, "refused", 0), out))

    keep, big.ask.available, big.iommu = (big.ask.available, big.iommu), lambda: 100.0, lambda: "DMA-FQ"
    m = gpu()
    rc, out, log, left = t.job(p, [m], big)
    print(out)
    t.check("the job: 5 and 13 GiB in pieces of at most 2 GiB, every number right", rc == 0 and "RIGHT" in out and len(m.own) == 3 + 7 and max(m.own.values()) == 2 * GIB and
            "81920 numbers right of 81920" in out and "212992 numbers right of 212992" in out and "it translates" in out, (m.own, out))
    m = gpu(mem=6 * GIB)
    keep_wrong, once = model.run, []

    def known(cmd, m_, *a, **kw):                       # (the job's test stops at a model that had something to say: here it has to)
        r = keep_wrong(cmd, m_, *a, **kw)
        once.append(m_.wrong)
        m_.wrong = None
        return r
    model.run = known
    rc, out, log, left = t.job(p, [m], big, ["--old"])
    model.run = keep_wrong
    print(out)
    start = min(m.own)
    t.check("--old: it stops as the Spark did, and says where", rc == 1 and "Xid 31" in out and "NOT RUN TO THE END" in out and len(m.own) == 1 and
            once == ["the GPU has nothing at 0x%x" % (start + model.HOLE)] and
            "4032 MiB into the buffer; 64512 numbers before that were right" in out and "a large buffer: 0x10_" in out and "5120 MiB" in out, (once, out))
    m = gpu(shift=0x10000)
    rc, out, log, left = t.job(p, [m], big)
    t.check("a GPU that reads 64 KiB before the right place: said, with the place", rc == 1 and "WRONG NUMBERS" in out and
            "4194304 KiB into it, the GPU read what is 4194240 KiB into it" in out and "65536 numbers right of 81920" in out, out)
    big.ask.available = lambda: 27.0
    rc, out, log, left = t.job(p, [gpu(mem=GIB)], big)
    t.check("too little memory: nothing is started", rc == 1 and "too little free memory" in out and len(left) == 1, out)
    big.ask.available, big.iommu = keep

    root = os.path.join(d, "root")
    for name, vendor, cls, kind in (("0000:00:00.0", "0x10de", "0x060400", "identity"), ("000f:01:00.0", "0x10de", "0x030200", "DMA")):
        x = os.path.join(root, "sys/bus/pci/devices", name)
        os.makedirs(os.path.join(x, "iommu_group"))
        for f, v in (("vendor", vendor), ("class", cls), ("iommu_group/type", kind)):
            with open(os.path.join(x, f), "w") as o:
                o.write(v + "\n")
    look.ROOT = root
    t.check("the GPU's kind of IOMMU mapping is found", big.iommu() == "DMA", big.iommu())
    look.ROOT = ""
    shutil.rmtree(d)
    print("big_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
