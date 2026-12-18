#!/usr/bin/env python3
"""kfdrun.py -- g11run's cases under amdgpu + KFD: a measurement instrument.

  kfdrun.py DIR [--dump] [--secs S] [--only SUBSTR] [--co-only]

amdgpu is never in TIE's path; this runs TIE's own code objects through
ROCm's HIP runtime (ROCr, KFD's AQL queues and page tables) so the same
kernels, launches and bytes can be timed and their clocks and power read
under the stack llama.cpp runs on, beside g11run on TIE's driver.

DIR is what tests/test_kernels.py --write DIR (or a probe script) wrote:
image.bin and the .case files (kcase.py's format). The kernel descriptors
the cases launch are taken from image.bin as they are: image.bin becomes
the .text of an amdgcn code object (ROCm's clang assembles and links it),
each launched descriptor a .kd symbol in it, with code object metadata
naming its kernarg size; HIP loads it like any other. A launch's LDS is
the case's (as g11run gives it: the dynamic size, the metadata's fixed
size 0). Each case
runs once: its buffers filled as the case says, its launches back to back
on one stream (grid in workgroups, x, y, z), then the expected bytes are
compared ([PASS] / [FAIL] as g11run) and with --dump every buffer with
flags 2 or 4 is written to DIR/kfd/<case file>.b<n>. With --secs S each
case's launch list then runs again and again for S seconds; the run's
epoch start and end, the passes and the mean ms a pass are printed (for
an amdgpu sampler's window). KFDRUN_MALLOC_FLAGS=1 / 3 allocates the
buffers fine-grained / uncached (hipExtMallocWithFlags). ROCM (default /opt/rocm/core-10.0) is where
lib/libamdhip64.so and lib/llvm/bin/clang are.
"""
import ctypes as C
import os
import struct
import subprocess
import sys
import time

ROCM = os.environ.get("ROCM", "/opt/rocm/core-10.0")
TARGET = os.environ.get("KFDRUN_TARGET", "gfx1101")


def parse_case(b):
    if b[:8] != b"G11CASE2":
        raise ValueError("not a G11CASE2 file")
    nl, nb, nn = struct.unpack_from("<III", b, 8)
    name = b[24:24 + nn].decode()
    p = (24 + nn + 7) & ~7
    launches = []
    for _ in range(nl):
        kd, gx, gy, gz, blk, lds, nk, nr = struct.unpack_from("<8I", b, p)
        p += 32
        karg = bytearray(b[p:p + nk])
        p = (p + nk + 7) & ~7
        rel = [struct.unpack_from("<II", b, p + 8 * i) for i in range(nr)]
        p = (p + 8 * nr + 7) & ~7
        launches.append(dict(kd=kd, grid=(gx, gy, gz), block=blk, lds=lds, karg=karg, rel=rel))
    bufs = []
    for _ in range(nb):
        fl, fill, n = struct.unpack_from("<IIQ", b, p)
        p += 16
        data = exp = None
        if fl & 1:
            data = b[p:p + n]
            p = (p + n + 7) & ~7
        if fl & 2:
            exp = b[p:p + n]
            p = (p + n + 7) & ~7
        bufs.append(dict(flags=fl, fill=fill, n=n, data=data, exp=exp))
    return name, launches, bufs


def kd_info(image, off):
    gs, _, kargs = struct.unpack_from("<III", image, off)
    rsrc1, = struct.unpack_from("<I", image, off + 48)
    return gs, kargs, ((rsrc1 & 63) + 1) * 8


def build_co(d, image, kds):
    """the code object: image.bin as .text with a function symbol at each launched kernel's code, and each
    launched descriptor copied into .rodata as a .kd symbol (its code entry offset pointing back into .text),
    as LLVM lays a kernel out; metadata naming the kernarg sizes"""
    img = os.path.join(d, "image.bin")
    entries = {off: off + struct.unpack_from("<q", image, off + 16)[0] for off in kds}
    s = ['.amdgcn_target "amdgcn-amd-amdhsa--%s"' % TARGET, ".text", ".p2align 8"]
    prev = 0
    for off, e in sorted(entries.items(), key=lambda kv: kv[1]):
        if e > prev:
            s.append('.incbin "%s", %d, %d' % (img, prev, e - prev))
        if e >= prev:
            s += [".globl k%d" % off, ".protected k%d" % off, ".type k%d,@function" % off, "k%d:" % off]
            prev = e
    s.append('.incbin "%s", %d' % (img, prev))
    s += [".rodata"]
    for off in sorted(kds):
        s += [".p2align 6", ".globl k%d.kd" % off, ".protected k%d.kd" % off, ".type k%d.kd,@object" % off,
              ".size k%d.kd, 64" % off, "k%d.kd:" % off]
        s.append(".byte " + ",".join(str(x) for x in image[off:off + 16]))
        s.append(".quad k%d - k%d.kd" % (off, off))
        s.append(".byte " + ",".join(str(x) for x in image[off + 24:off + 64]))
    s += [".amdgpu_metadata", "---", "amdhsa.kernels:"]
    for off in sorted(kds):
        _, kargs, vg = kd_info(image, off)
        ka = max(8, (kargs + 7) & ~7)
        s += ["  - .name: k%d" % off, "    .symbol: k%d.kd" % off, "    .kernarg_segment_size: %d" % ka,
              "    .group_segment_fixed_size: 0", "    .private_segment_fixed_size: 0",
              "    .kernarg_segment_align: 8", "    .wavefront_size: 32", "    .sgpr_count: 106",
              "    .vgpr_count: %d" % vg, "    .max_flat_workgroup_size: 1024", "    .args:",
              "      - .size: %d" % ka, "        .offset: 0", "        .value_kind: by_value"]
    s += ["amdhsa.target: amdgcn-amd-amdhsa--%s" % TARGET, "amdhsa.version:", "  - 1", "  - 2", "...",
          ".end_amdgpu_metadata", ""]
    src = os.path.join(d, "kfd_image.s")
    co = os.path.join(d, "kfd_image.hsaco")
    open(src, "w").write("\n".join(s))
    clang = os.environ.get("KFDRUN_CLANG", os.path.join(ROCM, "lib/llvm/bin/clang"))
    subprocess.check_call([clang, "-target", "amdgcn-amd-amdhsa", "-mcpu=" + TARGET, "-mcode-object-version=5",
                           "-nostdlib", src, "-o", co])
    return co


class Hip:
    def __init__(self):
        h = C.CDLL(os.path.join(ROCM, "lib/libamdhip64.so"))
        self.h = h
        h.hipGetErrorString.restype = C.c_char_p
        h.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
        h.hipMemcpyHtoD.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        h.hipMemcpyDtoH.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        h.hipMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        h.hipFree.argtypes = [C.c_void_p]
        h.hipModuleLoadData.argtypes = [C.c_void_p, C.c_char_p]
        h.hipModuleGetFunction.argtypes = [C.c_void_p, C.c_void_p, C.c_char_p]
        h.hipEventElapsedTime.argtypes = [C.POINTER(C.c_float), C.c_void_p, C.c_void_p]
        h.hipEventRecord.argtypes = [C.c_void_p, C.c_void_p]
        h.hipEventSynchronize.argtypes = [C.c_void_p]
        self.ck(h.hipInit(0), "hipInit")
        self.ck(h.hipSetDevice(0), "hipSetDevice")

    def ck(self, rc, what):
        if rc:
            raise RuntimeError("%s: %s (%d)" % (what, self.h.hipGetErrorString(rc).decode(), rc))

    def malloc(self, n):
        p = C.c_void_p()
        fl = int(os.environ.get("KFDRUN_MALLOC_FLAGS", "0"), 0)
        if fl:      # hipExtMallocWithFlags: 1 fine-grained, 3 uncached (the buffers' memory type)
            self.ck(self.h.hipExtMallocWithFlags(C.byref(p), C.c_size_t(max(n, 256)), C.c_uint(fl)),
                    "hipExtMallocWithFlags %d" % n)
        else:
            self.ck(self.h.hipMalloc(C.byref(p), C.c_size_t(max(n, 256))), "hipMalloc %d" % n)
        return p.value

    def event(self):
        e = C.c_void_p()
        self.ck(self.h.hipEventCreate(C.byref(e)), "hipEventCreate")
        return e

    def sync(self):
        self.ck(self.h.hipDeviceSynchronize(), "hipDeviceSynchronize")


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(127)
    d = a[0]
    dump = "--dump" in a
    secs = float(a[a.index("--secs") + 1]) if "--secs" in a else 0.0
    only = a[a.index("--only") + 1] if "--only" in a else None
    image = open(os.path.join(d, "image.bin"), "rb").read()
    names = [n for n in open(os.path.join(d, "cases.txt")).read().split() if n]
    if only:
        names = [n for n in names if only in n]
    cases = {}
    kds = set()
    for n in names:
        nm, ls, bs = parse_case(open(os.path.join(d, n), "rb").read())
        cases[n] = (nm, ls, bs)
        kds.update(l["kd"] for l in ls)
    co = build_co(d, image, kds)
    if "--co-only" in a:
        print("kfdrun: wrote %s" % co); return
    hip = Hip()
    h = hip.h
    mod = C.c_void_p()
    hip.ck(h.hipModuleLoadData(C.byref(mod), open(co, "rb").read()), "hipModuleLoadData")
    funcs = {}
    for off in kds:
        f = C.c_void_p()
        hip.ck(h.hipModuleGetFunction(C.byref(f), mod, b"k%d" % off), "hipModuleGetFunction k%d" % off)
        funcs[off] = f.value
    if dump:
        os.makedirs(os.path.join(d, "kfd"), exist_ok=True)
    e0, e1 = hip.event(), hip.event()
    passes = fails = 0
    for fn in names:
        nm, ls, bs = cases[fn]
        ptrs = []
        for b in bs:
            p = hip.malloc(b["n"])
            hip.ck(h.hipMemset(p, b["fill"], b["n"]), "hipMemset")
            if b["data"] is not None:
                hip.ck(h.hipMemcpyHtoD(p, b["data"], b["n"]), "hipMemcpyHtoD")
            ptrs.append(p)
        keep, launches = [], []
        for ln in ls:
            _, kargs, _ = kd_info(image, ln["kd"])
            ka = max(8, (kargs + 7) & ~7)
            karg = bytearray(ln["karg"]) + bytearray(max(0, ka - len(ln["karg"])))
            for o, i in ln["rel"]:
                v, = struct.unpack_from("<Q", karg, o)
                struct.pack_into("<Q", karg, o, v + ptrs[i])
            kb = (C.c_char * len(karg)).from_buffer(karg)
            sz = C.c_size_t(len(karg))
            extra = (C.c_void_p * 5)(1, C.cast(kb, C.c_void_p), 2, C.cast(C.pointer(sz), C.c_void_p), 3)
            keep += [karg, kb, sz, extra]
            launches.append((funcs[ln["kd"]], ln["grid"], ln["block"], ln["lds"], extra))

        def run():
            for f, g, blk, lds, extra in launches:
                hip.ck(h.hipModuleLaunchKernel(f, g[0], g[1], g[2], blk, 1, 1, lds, None, None, extra),
                       "hipModuleLaunchKernel")

        t0 = time.time()
        run()
        hip.sync()
        t1 = time.time()
        ok = True
        for i, b in enumerate(bs):
            if not (b["flags"] & 6):
                continue
            out = C.create_string_buffer(b["n"])
            hip.ck(h.hipMemcpyDtoH(out, ptrs[i], b["n"]), "hipMemcpyDtoH")
            got = out.raw
            if dump:
                open(os.path.join(d, "kfd", "%s.b%d" % (fn, i)), "wb").write(got)
            if b["exp"] is not None and got != b["exp"]:
                k = next(j for j in range(b["n"]) if got[j] != b["exp"][j])
                print("[FAIL] %s: buffer %d differs from byte %d" % (fn, i, k))
                ok = False
        if ok:
            print("[PASS] %s  (%.1f ms once, wall)" % (fn, (t1 - t0) * 1e3))
            passes += 1
        else:
            fails += 1
        if secs > 0:
            n = 0
            w0 = time.time()
            hip.ck(h.hipEventRecord(e0, None), "hipEventRecord")
            while time.time() - w0 < secs:
                run()
                n += 1
                if n % 4 == 0:
                    hip.sync()
            hip.ck(h.hipEventRecord(e1, None), "hipEventRecord")
            hip.ck(h.hipEventSynchronize(e1), "hipEventSynchronize")
            w1 = time.time()
            ms = C.c_float()
            hip.ck(h.hipEventElapsedTime(C.byref(ms), e0, e1), "hipEventElapsedTime")
            print("[LOOP] %s passes %d  %.3f ms a pass  %d launches a pass  epoch %.3f %.3f" % (
                fn, n, ms.value / n, len(launches), w0, w1))
            if dump:
                for i, b in enumerate(bs):
                    if b["flags"] & 4:
                        out = C.create_string_buffer(b["n"])
                        hip.ck(h.hipMemcpyDtoH(out, ptrs[i], b["n"]), "hipMemcpyDtoH")
                        open(os.path.join(d, "kfd", "%s.loop.b%d" % (fn, i)), "wb").write(out.raw)
        sys.stdout.flush()
        for p in ptrs:
            h.hipFree(p)
    print("kfdrun: %d passed, %d failed" % (passes, fails))
    sys.exit(fails)


main()
