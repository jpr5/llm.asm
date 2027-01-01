"""spark_model.py -- a model of NVIDIA's kernel driver and of a DGX Spark's GPU, as
far as the programs of gpu/spark use them (hello_test.py; tests/sys_model.s is
the other end).

The driver: every request is compared byte for byte with what the driver's
structures want (open-gpu-kernel-modules 580.126.09 to 621.73.07; the first
Spark that answered has 580.196.07 and shader model 0xa04, the defaults here), handles
must exist and be of the right class, and memory is given out as system memory
only: the GPU has none of its own.  The GPU: it reads the queue when its
doorbell rings, follows the commands, reads through the addresses that the
memory half mapped and no others, takes a launch descriptor apart by the
fields of version 5, and computes what the kernel it knows computes.

What it can't tell: whether the real GPU accepts all of this."""
import importlib.util
import mmap
import os
import re
import struct
import subprocess
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
U32, U64 = "<I", "<Q"
# One request's memory in pages of 2 MiB: from here on a DGX Spark's GPU found nothing (Xid 31, December 28, 2026; nvrm.s, "Large buffers")
HOLE = (4 << 30) - (64 << 10)


class Wrong(Exception):
    """The program did what the driver or the GPU would not take."""


def pack(size, **fields):
    """A structure: _OFFSET=(format, value)"""
    b = bytearray(size)
    for k, (f, v) in fields.items():
        struct.pack_into(f, b, int(k[1:]), v)
    return bytes(b)


class Memory:
    def __init__(self, size=256 << 20):
        self.file = tempfile.TemporaryFile()
        self.file.truncate(size)
        self.map = mmap.mmap(self.file.fileno(), size)
        self.next = 0

    def forget(self):
        """All of it zeros again, and no disk taken"""
        size = len(self.map)
        self.file.truncate(0)
        self.file.truncate(size)

    def take(self, size):
        o, self.next = self.next, self.next + (size + 0xFFFF & ~0xFFFF)
        assert self.next <= len(self.map)
        return o


class Model:
    UUID = bytes(range(0x40, 0x50))
    CARD, GPU_ID, INST, MINOR = 3, 0x5A00, 0, 0
    TOKEN = 0x00C10021
    DROPS, CHAINS = (0x1011,), False        # which caches a launch must drop first; does one launch start the next?
    UVM = {0x30000001: 16, 0x4B: 8, 0x25: 40, 0x19: 32, 0x1B: 56, 0x49: 24, 0x21: 9264}

    def __init__(self, kernels, params=368, sm=0xA04, free_kib=60 << 20, dma_map=0, refuse=None, code=None, spoil=None,
                 runs=None, tpcs=24, no_images=False, mem=256 << 20, get=False, chip=(0x1B0, 0xB), no_huge=False, coherent=1, huge=None):
        self.kernels, self.params, self.sm, self.free_kib = kernels, params, sm, free_kib
        self.dma_map, self.refuse = dma_map, refuse or {}
        self.code = code if code is not None else (sm & 0xF00) >> 4 | sm & 0xF
        self.spoil, self.runs, self.tpcs = spoil, runs, tpcs
        self.no_images, self.no_huge, self.huge = no_images, no_huge, huge      # huge: bytes that there are in pages of 2 MiB
        self.coherent = coherent        # do the CPU's accesses look into the GPU's L2 cache?
        self.how = {}                   # (pages of 2 MiB, in the GPU's L2) -> bytes given out so
        self.clock = 1000               # the GPU's, in ns: a microsecond a launch
        self.chip = chip                # architecture, implementation: a GB20B
        self.get = get                  # does the GPU write its read pointer back?  The Spark did not while a program ran
        self.mem = Memory(mem)
        self.files, self.nfile = {}, 1000
        self.objects, self.nobj = {}, 0xC1D00001
        self.gpu_maps = {}              # address -> (bytes, offset): the space the queue uses
        self.own, self.given = {}, {}   # the GPU's own memory: address -> bytes, and what the CPU has let go of
        self.ranges = {}
        self.registered = self.space = self.scheduled = self.reg_channel = False
        self.channel = self.notifier = self.ring = None
        self.compute = False
        self.door = None
        self.got = 0
        self.methods = {}
        self.dead = False
        self.launches = 0
        self.wrong = None
        self.stop = False

    # ------------------------------------------------------------ the system --
    def serve(self, rd, wr):
        def need(n):
            b = b""
            while len(b) < n:
                c = os.read(rd, n - len(b))
                if not c:
                    return None
                b += c
            return b
        while True:
            h = need(64)
            if h is None:
                return
            nr, *a, n = struct.unpack("<8Q", h)
            bufs = [bytearray(need(struct.unpack(U64, need(8))[0])) for _ in range(n)]
            off = 0
            try:
                r = self.call(nr, a, bufs)
                if isinstance(r, tuple):
                    r, off = r
            except (Wrong, struct.error) as e:      # (a number that fits no field is wrong too)
                self.wrong = self.wrong or str(e)
                r = -14
            os.write(wr, struct.pack("<qQ", r, off) + (b"" if nr == 56 else b"".join(bufs)))

    def call(self, nr, a, b):
        if nr == 56:
            path = bytes(b[0]).split(b"\0")[0].decode()
            if path not in ("/proc/meminfo", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia%d" % self.MINOR):
                raise Wrong("it opened " + path)
            self.nfile += 1
            self.files[self.nfile] = {"path": path, "ctl": path == "/dev/nvidiactl"}
            if path in self.refuse:
                return -self.refuse[path]
            return self.nfile
        if nr == 57:
            self.files.pop(a[0])
            return 0
        if nr == 63:
            t = ("MemTotal:       125000000 kB\nMemFree:  1 kB\nMemAvailable:   %d kB\n" % self.free_kib).encode()
            b[0][:len(t)] = t
            return len(t)
        if nr == 222:
            f = self.files[a[4]]
            if "map" not in f:
                raise Wrong("mmap of a file that carries no mapping")
            if f["map"][1] != a[1] or a[5] or a[2] != 3 or not a[3] & 1:
                raise Wrong("mmap differs from the mapping asked for")
            return 0, f["map"][0]
        if nr == 226:
            if self.own.get(a[0]) != a[1] or a[2]:
                raise Wrong("mprotect of 0x%x bytes at 0x%x, rights %d: not a buffer of the GPU's own" % (a[1], a[0], a[2]))
            self.given[a[0]] = a[1]
            return 0
        f = self.files[a[0]]
        req, size = a[1] & 0xFFFFFFFF, len(b[0])
        if req in self.UVM and f["path"] == "/dev/nvidia-uvm":
            if size != self.UVM[req]:
                raise Wrong("request 0x%x of %d bytes" % (req, size))
            return self.uvm(req, b[0], f)
        if size != (req >> 16 & 0x3FFF) or req >> 8 & 0xFF != 0x46:
            raise Wrong("request 0x%x of %d bytes on %s" % (req, size, f["path"]))
        return self.rm(req, b, f, a[0])

    # ------------------------------------------------------- the kernel driver --
    @staticmethod
    def same(what, got, want):
        got = bytes(got)
        if len(got) != len(want):
            raise Wrong("%s: %d bytes, not %d" % (what, len(got), len(want)))
        for i in range(len(want)):
            if got[i] != want[i]:
                raise Wrong("%s: byte %d is 0x%02x, not 0x%02x" % (what, i, got[i], want[i]))

    def obj(self, h, *classes):
        if self.objects.get(h, (None,))[0] not in classes:
            raise Wrong("0x%x is no object of class %s" % (h, " or ".join("%x" % c for c in classes)))
        return self.objects[h]

    def rm(self, req, b, f, fd):
        s = b[0]
        if req == 0xD20046C8:
            struct.pack_into("<BxxxIB", s, 72 * self.CARD, 1, 0xF, 1)
            struct.pack_into(U32, s, 72 * self.CARD + 16, self.GPU_ID)
            struct.pack_into(U32, s, 72 * self.CARD + 56, self.MINOR)
            return 0
        if req == 0xC00446C9:
            if f["ctl"] or not self.files[struct.unpack(U32, s)[0]]["ctl"]:
                raise Wrong("REGISTER_FD joins the wrong files")
            f["joined"] = True
            return 0
        if not f["ctl"]:
            raise Wrong("request 0x%x on %s" % (req, f["path"]))
        if req == 0xC020462B:
            root, parent, new, cls, ptr, size, status = struct.unpack("<IIIIQII", s)
            p = bytes(b[1]) if len(b) > 1 else b""
            if new or status or size != len(p):
                raise Wrong("RM_ALLOC of class %x: its frame" % cls)
            st = self.refuse.get(cls, 0) or self.new(root, parent, cls, p)
            if not st:
                struct.pack_into(U32, s, 8, self.nobj)
                self.nobj += 1
            struct.pack_into(U32, s, 28, st)
            return 0
        if req == 0xC020462A:
            root, h, cmd, flags, ptr, size, status = struct.unpack("<IIIIQII", s)
            if flags or status or size != len(b[1]):
                raise Wrong("RM_CONTROL %x: its frame" % cmd)
            self.obj(root, 0x41)
            struct.pack_into(U32, s, 28, self.refuse.get(cmd, 0) or self.ask(root, h, cmd, b))
            return 0
        if req == 0xC038464E:
            root, dev, h, _, off, size, lin, st, flags, mfd, _ = struct.unpack("<IIIIQQQIIiI", s)
            self.obj(root, 0x41), self.obj(dev, 0x80)
            o = self.obj(h, 0x3E, 0xC661)
            if off or lin or st or flags or size != o[2]["size"]:
                raise Wrong("RM_MAP_MEMORY: not the whole object")
            g = self.files[mfd]
            if (o[0] == 0x3E) != g["ctl"] or (o[0] != 0x3E and not g.get("joined")):
                raise Wrong("RM_MAP_MEMORY of class %x through %s" % (o[0], g["path"]))
            g["map"] = (o[2]["at"], size)
            return 0
        if req == 0xC0404657:
            root, dev, virt, h, off, size, flags, fl2, kind, _, dma, st, _ = struct.unpack("<IIIIQQIIIIQII", s)
            self.obj(root, 0x41), self.obj(dev, 0x80), self.obj(virt, 0x70)
            o = self.obj(h, 0x3E)
            if off or size != o[2]["size"] or flags != 0x8110 or fl2 or kind or st or dma & 0xFFFF:
                raise Wrong("RM_MAP_MEMORY_DMA: its fields")
            struct.pack_into(U32, s, 56, self.dma_map)
            return 0
        raise Wrong("request 0x%x" % req)

    def new(self, root, parent, cls, p):
        if cls != 0x41:
            self.obj(root, 0x41)
        o = {}
        if cls == 0x41:
            if root or parent or p:
                raise Wrong("a client with a parent")
        elif cls == 0x80:
            self.obj(parent, 0x41)
            self.same("device", p, pack(56, _0=(U32, self.INST), _4=(U32, root)))
        elif cls == 0x2080:
            self.obj(parent, 0x80)
            self.same("subdevice", p, bytes(4))
        elif cls == 0x70:
            self.obj(parent, 0x80)
            self.same("virtual memory", p, pack(24, _8=(U64, 0x1FFFFFFFFFFFF)))
        elif cls == 0xC661:
            self.obj(parent, 0x2080)
            self.same("doorbell", p, b"\1\0")
            self.door = self.mem.take(0x10000)
            o = {"size": 0x10000, "at": self.door}
        elif cls == 0x90F1:
            self.obj(parent, 0x80)
            self.same("address space", p, pack(56, _4=(U32, 0x48), _8=(U64, 0x1FFFFFB000000), _40=(U64, 0x1000)))
        elif cls == 0xA06C:
            self.obj(parent, 0x80)
            self.same("group", p, pack(20, _12=(U32, 1)))
        elif cls == 0x9067:
            self.obj(parent, 0xA06C)
            self.obj(struct.unpack_from(U32, p)[0], 0x90F1)
            self.same("context share", p[4:], pack(8, _0=(U32, 1)))
        elif cls == 0x3E:
            self.obj(parent, 0x80)
            size = struct.unpack_from(U64, p, 64)[0]
            kind = struct.unpack_from(U32, p, 4)[0]
            if not kind and self.no_images:
                return 0x57
            if kind != 13 and size < 32 << 20:
                raise Wrong("a small buffer that is no notifier")
            attr = struct.unpack_from(U32, p, 24)[0]
            huge, l2 = attr >> 23 & 3 == 3, attr >> 8 & 3 == 2
            own = attr >> 8 & 3 == 1        # in the GPU's L2, and the CPU's accesses don't look into it
            if own and not (huge and self.coherent):
                raise Wrong("memory of the GPU's own that is small, or on a chip that isn't coherent")
            page = 0x200000 if huge else 0x10000
            if not size:
                raise Wrong("memory of 0 bytes")
            self.same("system memory", p, pack(128, _0=(U32, root), _4=(U32, kind and 13), _8=(U32, 0xC101),
                                               _24=(U32, 0x3A000000 | 3 * huge << 23 | (2 * l2 or own) << 8), _28=(U32, 5 if l2 or own else 9), _32=(U32, 6),
                                               _64=(U64, size), _72=(U64, page), _88=(U64, size - 1)))
            if size & page - 1 or not size:
                raise Wrong("memory of %d bytes" % size)
            if huge and (self.no_huge or self.huge is not None and size > self.huge):
                self.refused = getattr(self, "refused", 0) + 1
                return 0x51                             # NV_ERR_NO_MEMORY
            if size > len(self.mem.map) - self.mem.next:
                return 0x51                             # (more than this model of a machine has)
            if huge and self.huge is not None:
                self.huge -= size
            if l2 and not self.coherent:
                raise Wrong("memory in the L2 cache of a GPU that isn't coherent: the CPU would read old bytes")
            l2 = "own" if own else l2
            self.how[huge, l2] = self.how.get((huge, l2), 0) + size
            o = {"size": size, "at": self.mem.take(size), "own": bool(own), "huge": huge}
        elif cls == 0xC56F:
            self.obj(parent, 0xA06C)
            if len(p) != self.params:
                if len(p) not in (368, 376):
                    raise Wrong("a queue with %d bytes of parameters" % len(p))
                return 0x1F
            err, buf, ring, n, fl, share = struct.unpack_from("<IIQIII", p)
            self.obj(err, 0x3E), self.obj(buf, 0x3E), self.obj(share, 0x9067)
            u = {368: (32, 64), 376: (36, 72)}[self.params]
            want = bytearray(pack(self.params, _0=(U32, err), _4=(U32, buf), _8=(U64, ring), _16=(U32, n), _24=(U32, share)))
            struct.pack_into(U32, want, u[0], buf)
            struct.pack_into(U64, want, u[1], 0x10000)
            self.same("queue", p, bytes(want))
            if n != 1024 or self.at(ring, n * 8) != self.objects[buf][2]["at"]:
                raise Wrong("the queue's ring is not where its memory is mapped")
            self.ring, self.notifier = self.objects[buf][2]["at"], self.objects[err][2]["at"]
            self.channel = self.nobj
        elif cls == 0xCEC0:
            self.obj(parent, 0xC56F)
            if p:
                raise Wrong("the compute class takes no parameters here")
            self.compute = True
        else:
            raise Wrong("an object of class %x" % cls)
        self.objects[self.nobj] = (cls, parent, o)
        return 0

    def ask(self, root, h, cmd, b):
        p = b[1]
        if cmd == 0x205:
            self.obj(h, 0x41)
            self.same("GET_ID_INFO_V2", p, pack(32, _0=(U32, self.GPU_ID)))
            struct.pack_into(U32, p, 8, self.INST)
        elif cmd == 0x20801201:
            self.obj(h, 0x2080)
            self.same("GR_GET_INFO", p[16:], bytes(16))
            for i in range(0, len(b[2]), 8):
                k = struct.unpack_from(U32, b[2], i)[0]
                struct.pack_into(U32, b[2], i + 4, {0x0C: self.sm, 0x09: self.tpcs, 0x20: 2}[k])
        elif cmd == 0x20801701:
            self.obj(h, 0x2080)
            self.same("MC_GET_ARCH_INFO", p, bytes(16))
            struct.pack_into("<III", p, 0, *self.chip, 0xA1)
        elif cmd == 0x20801303:
            self.obj(h, 0x2080)
            self.same("FB_GET_INFO_V2", p, pack(1028, _0=(U32, 1), _4=(U32, 0x3A)))
            struct.pack_into(U32, p, 8, self.coherent)
        elif cmd == 0x2080014A:
            self.obj(h, 0x2080)
            self.same("GET_GID_INFO", p, pack(268, _4=(U32, 2), _8=(U32, 16)))
            p[12:28] = self.UUID
        elif cmd == 0xC36F0108:
            self.obj(h, 0xC56F)
            if not self.compute:
                raise Wrong("the token before the class")
            self.same("token", p, b"\xff" * 4)
            struct.pack_into(U32, p, 0, self.TOKEN)
        elif cmd == 0xA06C0101:
            self.obj(h, 0xA06C)
            self.same("schedule", p, b"\1\0\0")
            if not self.reg_channel:
                raise Wrong("the queue runs before the memory half knows it")
            self.scheduled = True
        else:
            raise Wrong("command %x" % cmd)
        return 0

    # ------------------------------------------------------------ its memory half --
    def uvm(self, req, s, f):
        def client(rmfd, root):
            if not self.files[rmfd]["ctl"]:
                raise Wrong("the memory half got a file that is not the driver's")
            self.obj(root, 0x41)
        st = self.refuse.get(req, 0)
        if req == 0x30000001:
            self.same("UVM_INITIALIZE", s, bytes(16))
            f["init"] = True
            struct.pack_into(U32, s, 8, st)
            return 0
        if req == 0x4B:
            if not self.files[struct.unpack_from(U32, s)[0]].get("init"):
                raise Wrong("UVM_MM_INITIALIZE names a file that is not started")
            struct.pack_into(U32, s, 4, 0x56)               # not supported: the program goes on
            return 0
        if not f.get("init"):
            raise Wrong("the memory half was not started on this file")
        if req in (0x25, 0x19, 0x1B):
            self.same("the GPU's name", s[:16], self.UUID)
        if req == 0x25:
            self.same("UVM_REGISTER_GPU", s[16:], pack(24, _8=("<i", -1)))
            self.registered = True
            struct.pack_into(U32, s, 36, st)
        elif req == 0x19:
            rmfd, root, va, z = struct.unpack_from("<IIII", s, 16)
            client(rmfd, root), self.obj(va, 0x90F1)
            if not self.registered or z:
                raise Wrong("an address space before its GPU")
            self.space = True
            struct.pack_into(U32, s, 28, st)
        elif req == 0x1B:
            rmfd, root, ch, z, base, size, z2 = struct.unpack_from("<IIIIQQQ", s, 16)
            client(rmfd, root), self.obj(ch, 0xC56F)
            if not self.space or z or z2 or base & 0x1FFFFF or size != 64 << 20:
                raise Wrong("UVM_REGISTER_CHANNEL: its fields")
            self.free(base, size)
            self.ranges[base] = size
            self.reg_channel = True
            struct.pack_into(U32, s, 48, st)
        elif req == 0x49:
            base, size, z = struct.unpack("<QQQ", s)
            if z or base & 0xFFFF or size & 0xFFFF or not size:
                raise Wrong("UVM_CREATE_EXTERNAL_RANGE: its fields")
            self.free(base, size)
            self.ranges[base] = size
            struct.pack_into(U32, s, 16, st)
        elif req == 0x21:
            base, size = struct.unpack_from("<QQ", s)
            rmfd, root, h = struct.unpack_from("<III", s, 9248)
            client(rmfd, root)
            o = self.obj(h, 0x3E)
            want = bytearray(9264)
            struct.pack_into("<QQQ16sI", want, 0, base, size, 0, self.UUID, 1)
            struct.pack_into("<QIII", want, 9240, 1, rmfd, root, h)
            self.same("UVM_MAP_EXTERNAL_ALLOCATION", s, bytes(want))
            if self.ranges.get(base) != size or size != o[2]["size"] or not self.space:
                raise Wrong("a mapping outside its range")
            self.gpu_maps[base] = (min(size, HOLE) if o[2]["huge"] else size, o[2]["at"])
            if o[2]["own"]:
                self.own[base] = size
            struct.pack_into(U32, s, 9260, st)
        return 0

    def free(self, base, size):
        for b, n in self.ranges.items():
            if base < b + n and b < base + size:
                raise Wrong("two ranges at 0x%x" % base)

    # ------------------------------------------------------------------ the GPU --
    def at(self, va, size):
        for b, (n, o) in self.gpu_maps.items():
            if b <= va < b + n:
                at = o + va - b
                while va + size > b + n:                # on into the next one: a large buffer's pieces lie one after the other
                    b += n
                    n, there = self.gpu_maps.get(b, (0, 0))
                    if there != at + b - va:
                        raise Wrong("the GPU has nothing at 0x%x" % b)
                return at
        raise Wrong("the GPU has nothing at 0x%x" % va)

    def rd(self, va, size):
        o = self.at(va, size)
        return self.mem.map[o:o + size]

    def wr(self, va, data):
        o = self.at(va, len(data))
        self.mem.map[o:o + len(data)] = data

    def fault(self, xid):
        """The GPU stops; the driver writes the error beside the queue."""
        self.dead = True
        struct.pack_into("<QIHH", self.mem.map, self.notifier, 1, xid, 1, 0xFFFF)

    def watch(self):
        while not self.stop:
            if self.door is not None:
                t = struct.unpack_from(U32, self.mem.map, self.door + 0x90)[0]
                if t:
                    struct.pack_into(U32, self.mem.map, self.door + 0x90, 0)
                    try:
                        if t != self.TOKEN or not self.scheduled:
                            raise Wrong("the doorbell rang with 0x%x" % t)
                        if not self.dead:
                            self.run()
                    except Exception as e:      # (what the emulator refuses in a kernel, too: a GPU says so and goes on, and a program that waits for it ends)
                        self.wrong = self.wrong or str(e) or repr(e)
                        self.fault(31)
                    continue
            time.sleep(0.0002)

    def run(self):
        if self.own != self.given:      # the CPU could still write what the GPU won't see, or read what it won't
            raise Wrong("the doorbell rang while the CPU still had %d buffers of the GPU's own" % (len(self.own) - len(self.given)))
        userd = self.ring + 0x10000
        put = struct.unpack_from(U32, self.mem.map, userd + 140)[0]
        while self.got != put:
            e = struct.unpack_from(U64, self.mem.map, self.ring + 8 * self.got)[0]
            if not e >> 41 & 1:
                raise Wrong("a queue entry without its privilege bit")
            va, n = e & 0xFFFFFFFFFC, e >> 42 & 0x1FFFFF
            words = struct.unpack("<%dI" % n, self.rd(va, 4 * n))
            self.got = (self.got + 1) % 1024
            if self.get:
                struct.pack_into(U32, self.mem.map, userd + 136, self.got)
            i = 0
            while i < n:
                h = words[i]
                if h >> 29 != 1:
                    raise Wrong("0x%x is no method header" % h)
                count, sub, m = h >> 16 & 0x1FFF, h >> 13 & 7, (h & 0xFFF) * 4
                if i + 1 + count > n:
                    raise Wrong("a method runs past the commands")
                for j in range(count):
                    self.method(sub, m + 4 * j, words[i + 1 + j])
                i += 1 + count

    def method(self, sub, m, v):
        g = self.methods
        g[sub, m] = v
        if sub == 0:
            if m == 0x6C:
                if v not in (0x01100001, 0x03100001):       # a release of 64 bits, or that and the time
                    raise Wrong("SEM_EXECUTE 0x%x" % v)
                self.wr(g[0, 0x5C] | g[0, 0x60] << 32, struct.pack(U64, g[0, 0x64] | g[0, 0x68] << 32) +
                        (struct.pack(U64, self.clock) if v >> 25 & 1 else b""))
            elif m not in (0x5C, 0x60, 0x64, 0x68, 0x20):
                raise Wrong("host method 0x%x" % m)
            return
        if sub != 1:
            raise Wrong("subchannel %d" % sub)
        if m == 0:
            if v != 0xCEC0:
                raise Wrong("SET_OBJECT 0x%x" % v)
        elif g.get((1, 0)) != 0xCEC0:
            raise Wrong("a method before its object")
        elif m == 0x2C0:
            if v != 9 or g.get((1, 0x1698)) not in self.DROPS:
                raise Wrong("a launch without its caches dropped")
            self.launch(g[1, 0x2B4] << 8)
            g[1, 0x1698] = 0
        elif m == 0x298 and self.CHAINS and not v:           # the scheduler's cache of descriptors
            pass
        elif m not in (0x7B0, 0x7B4, 0x2A0, 0x2A4, 0x790, 0x794, 0x2E4, 0x2E8, 0x2EC, 0x1698, 0x2B4):
            raise Wrong("compute method 0x%x" % m)

    def launch(self, va):
        g = self.methods
        if (g.get((1, 0x7B0)), g.get((1, 0x7B4)), g.get((1, 0x2A0)), g.get((1, 0x2A4))) != (0x7293, 0, 0x7294, 0):
            raise Wrong("the windows are not set")
        self.at(g[1, 0x790] << 32 | g[1, 0x794], (g[1, 0x2E4] << 32 | g[1, 0x2E8]) * self.tpcs)
        raw = bytes(self.rd(va, 384))
        q = int.from_bytes(raw, "little")
        f = lambda bit, width: q >> bit & (1 << width) - 1
        if (f(468, 4), f(464, 4), f(151, 3)) != (5, 0, 2):
            raise Wrong("the descriptor is not a grid of version 5")
        if f(448, 8) != self.code:                      # as a GPU of another shader model: an exception
            return self.fault(13)
        if self.runs is not None and self.launches >= self.runs:
            return self.fault(13)
        if not fits(f(1128, 9), f(1088, 16) * f(1104, 16) * f(1120, 8)):
            return self.fault(13)
        self.pc = f(1024, 53) << 4
        code, ahead = f(1024, 53) << 4, (f(1920, 9) << 32 | f(1888, 32)) << 8
        if ahead != code or not 1 <= f(1077, 9):
            raise Wrong("what is fetched ahead is not the code")
        self.at(code, f(1077, 9) << 8)                  # and it is mapped to its end
        k = next((k for k in self.kernels if self.rd(code, len(k["code"])) == k["code"]), None)
        if k is None:
            raise Wrong("no kernel of ours at 0x%x" % code)
        k = dict(k, **(k["now"](self) if "now" in k else {}))
        if f(1128, 9) != min(k["regs"] + 2, 255):
            raise Wrong("%d registers, not %d" % (f(1128, 9), k["regs"] + 2))
        if f(1152, 11) << 7 != max(k.get("shared", 0), 0x400):
            raise Wrong("%d bytes of shared memory" % (f(1152, 11) << 7))
        if f(336, 1):
            raise Wrong("a launch after this one")
        if f(1137, 5) != k.get("barriers", 1) or f(624, 2) != 1:    # and a system barrier at the end
            raise Wrong("the descriptor's barriers")
        if not f(1856, 1):
            raise Wrong("constants 0 are not valid")
        const = self.rd(f(1344, 51) << 6, f(1395, 13) << 4)
        block, grid = (f(1088, 16), f(1104, 16), f(1120, 8)), (f(1248, 32), f(1280, 16), f(1312, 16))
        k["run"](self, const, block, grid)
        self.launches += 1
        self.last = raw, bytes(const)
        if not f(288, 1) or f(289, 2) != 2 or not f(300, 1) or not f(291, 1):
            raise Wrong("the release at the end")
        self.wr(f(480, 40), struct.pack("<II", f(544, 32), f(576, 32)))


def fits(regs, threads):
    """Does a core have the registers of a launch's threads?  regs: a descriptor's, the GPU's own two among them"""
    return (regs + 7 & ~7) * threads <= 65536


def hello(m, const, block, grid):
    if struct.unpack_from("<QQ", const, 0x18) != (0x729400000000, 0x729300000000):
        raise Wrong("the windows are not in the constants")
    out, add = struct.unpack_from("<QI", const, 0x160)
    if block != (256, 1, 1) or grid != (1, 1, 1):
        raise Wrong("block %s, grid %s" % (block, grid))
    v = [t * 3 + add & 0xFFFFFFFF for t in range(256)]
    if m.spoil == m.launches + 1:
        v[17] ^= 1
    m.wr(out, struct.pack("<256I", *v))


def kernel(name):
    """A kernel's bytes from sm120.s"""
    with open(os.path.join(os.path.dirname(HERE), "sm120.s")) as f:
        t = f.read()
    t = t[t.index("\n%s:" % name):t.index("\n%s_end:" % name)]
    return b"".join(int(x, 16).to_bytes(8, "little") for x in re.findall(r"0x([0-9a-f]{16})", t))


def tape(raw):
    """A tape's records (tape.py): kind, address, bytes, number, what follows"""
    n = struct.unpack_from("<Q", raw, 8)[0]
    at, out = 64, []
    for _ in range(n):
        kind, _, a, size, x = struct.unpack_from("<IIQQQ", raw, at)
        follows = {1: size, 2: 288, 3: 0, 4: 64}[kind]
        out.append((kind, a, size, x, raw[at + 32:at + 32 + follows]))
        at += 32 + (follows + 7 & ~7)
    assert at == len(raw)
    return out


def whole_kernels():
    """The pack's kernels by name, whole (gpu/arm64/gen.py's copy)"""
    d = os.path.join(ROOT, "gpu", "arm64")
    spec = importlib.util.spec_from_file_location("arm64_gen", os.path.join(d, "gen.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    with tempfile.TemporaryDirectory() as t:
        gen.unpack(t)
        with open(os.path.join(t, "kernels120.bin"), "rb") as f:
            image = f.read()
    with open(os.path.join(d, "kernels120.inc")) as f:
        at = {l.split("KO_")[1].split(",")[0]: int(l.split(",")[1], 0) for l in f if " KO_" in l}
    ends = sorted(at.values()) + [len(image)]
    return {n: image[a:next(b for b in ends if b > a)] for n, a in at.items()}


class Player:
    """The GPU's side of a tape: which kernel each launch has to be, with which descriptor and constants.  Each kernel has to
    be the pack's, and all of it: a real GPU runs into what is missing.
    work(model, name, constants, block, grid, shared) computes it; without one it writes nothing."""

    def __init__(self, raw, work=None):
        self.work, self.launches, self.kernels = work, [], []
        code, last, whole, other = {}, {}, whole_kernels(), {}
        for kind, a, size, x, b in tape(raw):
            if kind == 1:
                last[a] = b
            elif kind == 2:
                q = struct.unpack("<64I", b[32:])
                pc, cva = q[48] | (q[49] & 0x1FFFF) << 32, q[32] | (q[33] & 0x1FFFF) << 32
                code[pc] = last[pc]
                name = b[:32].rstrip(b"\0").decode()
                if last[pc] != whole.get(name):
                    have, want = len(last[pc]), len(whole.get(name, b""))
                    other[name] = "%s on the tape is not the pack's: %d bytes, not %d" % (name, have, want) if have != want else (
                        "%s on the tape is not the pack's: %d bytes, but others" % (name, have))
                self.launches.append({"code": last[pc], "name": b[:32].rstrip(b"\0").decode(), "const": last[cva], "regs": q[20] >> 8 & 0x1FF,
                                      "barriers": q[23] >> 27, "shared": q[17] & 0x3FFFF, "grid": (q[12], q[13] & 0xFFFF, q[14] & 0xFFFF),
                                      "block": (q[18] >> 16, q[19] & 0xFFFF, q[19] >> 16)})
        if other:
            raise Wrong("; ".join(other[n] for n in sorted(other)) + ".  A kernel has changed since the tape was made (or was cut).  To make it again: "
                        "python3 gpu/spark/tape.py qwen3, qwen35 or qwen3-new (x86-64 Linux, half an hour or more).  What a chip ran right with the old bytes "
                        "proves nothing for the new ones: python3 gpu/arm64/gen.py --check says what gpu/chips.tsv still proves")
        for pc, c in code.items():
            self.kernels.append({"code": c, "now": self.now, "run": self.run})

    def now(self, m):
        self.l = self.launches[m.launches % len(self.launches)]
        return self.l

    def run(self, m, const, block, grid):
        l = self.l
        if (bytes(const), block, grid) != (l["const"], l["block"], l["grid"]) or m.rd(m.pc, len(l["code"])) != l["code"]:
            raise Wrong("launch %d is not the tape's %s" % (m.launches, l["name"]))
        if self.work:
            self.work(m, l["name"], const, block, grid, l["shared"])


def ends(p, model):
    """Beside a program: one that still waits 40 seconds after the model has found something wrong is ended.  (On a card a pass has 30 seconds; for the emulator it
    has no limit, and a GPU that stopped never writes the word that it waits for)"""
    while p.poll() is None:
        if model.wrong:
            try:
                p.wait(40)
            except subprocess.TimeoutExpired:
                p.kill()
            return
        time.sleep(0.2)


def run(cmd, model, timeout=600, **kw):
    """Runs a program linked with sys_model.s against the model -> (status, output)"""
    a, b = os.pipe(), os.pipe()
    files = {198: a[1], 199: b[0], 200: model.mem.file.fileno()}
    def child():
        got = {k: os.dup(v) for k, v in files.items()}
        for k, v in got.items():
            os.dup2(v, k)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=child, close_fds=False, **kw)
    os.close(a[1]), os.close(b[0])
    threads = [threading.Thread(target=t, daemon=True) for t in (lambda: model.serve(a[0], b[1]), model.watch, lambda: ends(p, model))]
    for t in threads:
        t.start()
    try:
        out = p.communicate(timeout=timeout)[0].decode()
    finally:
        p.kill()
        p.wait()
        p.stdout.close()
        model.stop = True
        for t in threads:                       # (the program is gone: serve reads its pipe's end)
            t.join(10)
        if not threads[0].is_alive():
            os.close(a[0]), os.close(b[1])
    return p.returncode, out
