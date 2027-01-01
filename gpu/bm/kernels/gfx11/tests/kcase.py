"""Kernel test cases for the gfx11 pack: launches of kernels with their
buffers, arguments and expected bytes, run two ways:

- on the emulator (emu.py), here, for every case (tests/test_kernels.py);
- on a GPU, by the hardware runner (gpu/amd/tests/gfx11run.asm) through
  the AMD dispatch interface (gpu/amd/dispatch.inc): write_cases() writes
  each case as a file of its own (format below) beside the code image it
  was made for (image.bin: kernels.inc at offset 0).

Case file (little-endian), every section 8-aligned:
  "G11CASE2", u32 launches, u32 buffers, u32 name bytes, u32 0, the name;
  per launch: u32 kernel descriptor offset in the image, u32 grid x, y, z
  (workgroups), u32 block, u32 LDS bytes, u32 kernarg bytes, u32
  relocations, then the kernarg template and the relocations (u32 kernarg
  offset, u32 buffer: the buffer's GPU address is added there as a u64);
  per buffer: u32 flags (1: input bytes follow, 2: expected bytes follow,
  4: the runner's dump mode writes it out),
  u32 fill byte, u64 bytes, [input], [expected].
"""
import os
import struct

import numpy as np

import emu

HERE = os.path.dirname(os.path.abspath(__file__))
GFX11 = os.path.dirname(HERE)
IMAGE_SRC = os.path.join(GFX11, "kernels.inc")

_image = None

# G11_DEFINES="MVF_R=4 MVF_U=1": the image assembled with these NASM defines
# (a kernel's build-time variants; the pack's default otherwise)
DEFINES = os.environ.get("G11_DEFINES", "").split()


def define(name, default):
    """a G11_DEFINES value as an int, else the default"""
    for d in DEFINES:
        k, _, v = d.partition("=")
        if k == name:
            return int(v)
    return default


def image():
    """the code image (kernels.inc at offset 0), its records and symbols"""
    global _image
    if _image is None:
        _image = emu.load(IMAGE_SRC, defines=DEFINES)
    return _image


class Buf:
    def __init__(self, name, data=None, nbytes=None, expect=None, fill=0, tol=None, tdt="f32", dump=False):
        self.name = name
        self.dump = dump    # the hardware runner writes the buffer out (g11run DIR GPU dump)
        self.data = None if data is None else np.ascontiguousarray(data).view(np.uint8).ravel().copy()
        self.nbytes = int(nbytes if nbytes is not None else len(self.data))
        self.expect = None if expect is None else np.ascontiguousarray(expect).view(np.uint8).ravel().copy()
        self.fill = fill
        self.tol = tol      # f32 elements within tol of the largest |expected| (fast kernels), not bytes
        self.tdt = tdt      # "i8": int8 elements within tol (codes) instead
        self.nan = False    # f32 elements, any NaN where a NaN is expected (the emulator only)


class Launch:
    def __init__(self, kd, grid, block, lds):
        self.kd, self.grid, self.block, self.lds = kd, tuple(grid), block, lds
        self.args = []


class Case:
    def __init__(self, name, kd=None, grid=None, block=None, lds=0):
        self.name = name
        self.bufs = []
        self.launches = []
        self.tables = {}
        self.hw = True      # False: no bytes to expect from a GPU (a buffer with tol), the emulator only
        if kd:
            self.launch(kd, grid, block, lds)

    def launch(self, kd, grid, block, lds=0):
        self.launches.append(Launch(kd, grid, block, lds))
        return self

    def buf(self, name, data=None, nbytes=None, expect=None, fill=0, tol=None, tdt="f32", dump=False):
        self.bufs.append(Buf(name, data, nbytes, expect, fill, tol, tdt, dump))
        if tol is not None and not dump:
            self.hw = False     # (a buffer with tol and dump: the GPU's bytes are dumped, compared offline)
        return self

    def table(self, name, fields):
        """a buffer of u32, u64 and other buffers' addresses, laid out as kernarg does: the emulator only (the runner's cases have
        addresses in the arguments alone)"""
        self.tables[name] = Launch(None, (1, 1, 1), 0, 0)
        self.tables[name].args = fields
        self.hw = False
        return self.buf(name, nbytes=len(self.kernarg(self.tables[name], {}, False)[0]))

    def arg(self, kind, v):
        """an argument of the last launch: buf, u32, f32, u64"""
        self.launches[-1].args.append((kind, v))
        return self

    def kernarg(self, ln, addrs, known=True):
        out = bytearray()
        relocs = []
        names = [b.name for b in self.bufs] if known else [v for kind, v in ln.args if kind == "buf"]
        for kind, v in ln.args:
            if kind == "buf":
                out += b"\0" * ((-len(out)) % 8)
                relocs.append((len(out), names.index(v)))
                out += struct.pack("<Q", addrs.get(v, 0))
            elif kind == "bufoff":                 # (buffer, byte offset)
                out += b"\0" * ((-len(out)) % 8)
                relocs.append((len(out), names.index(v[0])))
                out += struct.pack("<Q", addrs.get(v[0], 0) + v[1])
            elif kind == "u32":
                out += struct.pack("<I", v & 0xffffffff)
            elif kind == "f32":
                out += struct.pack("<f", v)
            elif kind == "u64":
                out += b"\0" * ((-len(out)) % 8)
                out += struct.pack("<Q", v)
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
        for name, t in self.tables.items():
            e.mem.write(addrs[name], np.frombuffer(self.kernarg(t, addrs)[0], np.uint8))
        for ln in self.launches:
            karg, _ = self.kernarg(ln, addrs)
            e.launch(ln.kd, karg, ln.grid, ln.block, ln.lds)
        return {b.name: e.mem.read(addrs[b.name], b.nbytes) for b in self.bufs}, e

    def check_emu(self, **kw):
        out, e = self.run_emu(**kw)
        bad = [] if any(b.expect is not None and b.nbytes for b in self.bufs) else ["nothing is compared"]
        for b in self.bufs:
            if b.expect is None:
                continue
            got = out[b.name]
            if b.tol is not None and b.tdt == "i8":
                d = np.abs(got.view(np.int8).astype(np.int32) - b.expect.view(np.int8).astype(np.int32))
                if not (d <= b.tol).all():
                    i = int(np.argmax(d))
                    bad.append("%s: code %d: got %d, want %d (%d codes off by more than %d)" % (
                        b.name, i, got.view(np.int8)[i], b.expect.view(np.int8)[i], int((d > b.tol).sum()), b.tol))
                continue
            if b.tol is not None:
                g, w = got.view(np.float32).astype(np.float64), b.expect.view(np.float32).astype(np.float64)
                lim = b.tol * max(np.abs(w).max(), 1e-30)
                d = np.abs(g - w)
                if not (np.isfinite(g).all() and (d <= lim).all()):
                    i = int(np.nanargmax(np.where(np.isfinite(d), d, np.inf)))
                    bad.append("%s: element %d: got %r, want %r (|d| up to %.3g, limit %.3g)" % (
                        b.name, i, g[i], w[i], np.nanmax(d), lim))
                continue
            if b.nan:           # where the contract gives a NaN, any will do: its sign and payload are nobody's promise
                g, w = got.view(np.uint32).copy(), b.expect.view(np.uint32)
                same = np.isnan(got.view(np.float32)) & np.isnan(b.expect.view(np.float32))
                g[same] = w[same]
                got = g.view(np.uint8)
            if not np.array_equal(got, b.expect):
                i = int(np.nonzero(got != b.expect)[0][0])
                bad.append("%s: byte %d of %d differs (got %02x, want %02x; %d bytes differ)" % (
                    b.name, i, b.nbytes, got[i], b.expect[i], int((got != b.expect).sum())))
        return bad, out

    # ----------------------------------------------------------- hardware
    def serialize(self):
        code, recs, syms = image()

        def pad8(b):
            return b + b"\0" * ((-len(b)) % 8)
        name = self.name.encode()
        out = pad8(struct.pack("<8sIIII", b"G11CASE2", len(self.launches), len(self.bufs), len(name), 0) + name)
        for ln in self.launches:
            karg, relocs = self.kernarg(ln, {})
            out += struct.pack("<IIIIIIII", syms[ln.kd], *ln.grid, ln.block, ln.lds, len(karg), len(relocs))
            out += pad8(karg)
            out += pad8(b"".join(struct.pack("<II", o, i) for o, i in relocs))
        for b in self.bufs:
            exp = b.expect is not None and b.tol is None
            flags = (1 if b.data is not None else 0) | (2 if exp else 0) | (4 if b.dump else 0)
            out += struct.pack("<IIQ", flags, b.fill & 0xff, b.nbytes)
            if b.data is not None:
                out += pad8(b.data.tobytes())
            if exp:
                out += pad8(b.expect.tobytes())
        return out


def write_cases(cases, outdir):
    os.makedirs(outdir, exist_ok=True)
    code, recs, syms = image()
    with open(os.path.join(outdir, "image.bin"), "wb") as f:
        f.write(code)
    names = []
    for i, c in enumerate(cases):
        if not c.hw:
            continue
        fn = "%03d_%s.case" % (i, c.name)
        with open(os.path.join(outdir, fn), "wb") as f:
            f.write(c.serialize())
        names.append(fn)
    with open(os.path.join(outdir, "cases.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    return names
