"""Kernel test cases for the gfx11 pack: one launch of one kernel with its
buffers, arguments and expected bytes, run three ways:

- on the emulator (emu.py), here, for every case (tests/test_kernels.py);
- on a GPU, by the hardware runner (tests/hw/gfx11run.asm) through the AMD
  dispatch interface (gpu/amd/dispatch.inc): write_cases() writes each case
  as a file of its own (format below) beside the code image it was made for.

Case file (little-endian), "G11CASE1":
  u32 version 1, u32 kernel descriptor offset in the image, u32 grid x, y, z
  (workgroups), u32 block, u32 LDS bytes, u32 kernarg bytes, u32 buffers,
  u32 relocations, u32 name bytes, then the name,
  the kernarg template, relocations (u32 kernarg offset, u32 buffer: the
  buffer's GPU address is added there as a u64), then per buffer: u32 flags
  (1 input bytes follow, 2 expected bytes follow), u32 0, u64 bytes, [input],
  [expected]. Every section 8-aligned.
"""
import os
import struct

import numpy as np

import emu
import isarec

HERE = os.path.dirname(os.path.abspath(__file__))
GFX11 = os.path.dirname(HERE)
IMAGE_SRC = os.path.join(GFX11, "kernels.inc")

_image = None


def image():
    """the code image (kernels.inc at offset 0), its records and symbols"""
    global _image
    if _image is None:
        _image = emu.load(IMAGE_SRC)
    return _image


class Buf:
    def __init__(self, name, data=None, nbytes=None, expect=None, fill=0):
        self.name = name
        self.data = None if data is None else np.ascontiguousarray(data).view(np.uint8).ravel().copy()
        self.nbytes = int(nbytes if nbytes is not None else len(self.data))
        self.expect = None if expect is None else np.ascontiguousarray(expect).view(np.uint8).ravel().copy()
        self.fill = fill


class Case:
    def __init__(self, name, kd, grid, block, lds=0):
        self.name, self.kd, self.grid, self.block, self.lds = name, kd, tuple(grid), block, lds
        self.bufs = []
        self.args = []                         # ("buf", name) | ("u32", v) | ("f32", v) | ("u64", v)

    def buf(self, name, data=None, nbytes=None, expect=None, fill=0):
        self.bufs.append(Buf(name, data, nbytes, expect, fill))
        return self

    def arg(self, kind, v):
        self.args.append((kind, v))
        return self

    def kernarg(self, addrs):
        out = bytearray()
        relocs = []
        for kind, v in self.args:
            if kind == "buf":
                out += b"\0" * ((-len(out)) % 8)
                relocs.append((len(out), [b.name for b in self.bufs].index(v)))
                out += struct.pack("<Q", addrs.get(v, 0))
            elif kind == "u32":
                out += struct.pack("<I", v & 0xffffffff)
            elif kind == "f32":
                out += struct.pack("<f", v)
            elif kind == "u64":
                out += b"\0" * ((-len(out)) % 8)
                out += struct.pack("<Q", v)
            elif kind == "pad":
                out += b"\0" * v
        return bytes(out), relocs

    # ----------------------------------------------------------- emulator
    def run_emu(self, perturb=False, order=1):
        code, recs, syms = image()
        e = emu.Emu(code, recs, syms, perturb=perturb, order=order)
        addrs = {}
        for b in self.bufs:
            a = e.mem.alloc(b.nbytes, 256, fill=b.fill)
            if b.data is not None:
                e.mem.write(a, b.data)
            addrs[b.name] = a
        karg, _ = self.kernarg(addrs)
        e.launch(self.kd, karg, self.grid, self.block, self.lds)
        return {b.name: e.mem.read(addrs[b.name], b.nbytes) for b in self.bufs}, e

    def check_emu(self, **kw):
        out, e = self.run_emu(**kw)
        bad = []
        for b in self.bufs:
            if b.expect is None:
                continue
            got = out[b.name]
            if not np.array_equal(got, b.expect):
                i = int(np.nonzero(got != b.expect)[0][0])
                bad.append("%s: byte %d of %d differs (got %02x, want %02x; %d bytes differ)" % (
                    b.name, i, b.nbytes, got[i], b.expect[i], int((got != b.expect).sum())))
        return bad, out

    # ----------------------------------------------------------- hardware
    def serialize(self):
        code, recs, syms = image()
        karg, relocs = self.kernarg({})
        name = self.name.encode()
        hdr = struct.pack("<8sIIIIIIIIIII", b"G11CASE1", 1, syms[self.kd], *self.grid,
                          self.block, self.lds, len(karg), len(self.bufs), len(relocs), len(name))

        def pad8(b):
            return b + b"\0" * ((-len(b)) % 8)
        out = pad8(hdr + name) + pad8(karg)
        out += pad8(b"".join(struct.pack("<II", o, i) for o, i in relocs))
        for b in self.bufs:
            flags = (1 if b.data is not None else 0) | (2 if b.expect is not None else 0)
            out += struct.pack("<IIQ", flags, b.fill & 0xff, b.nbytes)
            if b.data is not None:
                out += pad8(b.data.tobytes())
            if b.expect is not None:
                out += pad8(b.expect.tobytes())
        return out


def write_cases(cases, outdir):
    os.makedirs(outdir, exist_ok=True)
    code, recs, syms = image()
    with open(os.path.join(outdir, "image.bin"), "wb") as f:
        f.write(code)
    names = []
    for i, c in enumerate(cases):
        fn = "%03d_%s.case" % (i, c.name)
        with open(os.path.join(outdir, fn), "wb") as f:
            f.write(c.serialize())
        names.append(fn)
    with open(os.path.join(outdir, "cases.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    return names
