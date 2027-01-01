"""inproc.py -- the op runtime inside this process: tieops linked against the tracing NVRM (scripts/gpu/trace/link.sh ops, TRACE_DATA=1),
mapped at its own addresses, run on a model file up to where it would exit, and then called function by function.  What it set up is there:
the kernels' images, ops_ctx, the mode, the family.  x86-64 Linux, no GPU.  One engine a process (fork for the next)."""
import ctypes
import mmap
import os
import struct
import subprocess
import sys

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
FIXED = 0x100000                            # MAP_FIXED_NOREPLACE
PAGE = 4096

# enter(rdi = the program's first stack, rsi = where it starts): keeps this one's registers; back(): where the program would exit
STUB = bytes.fromhex(
    "53" "55" "4154" "4155" "4156" "4157"   # push rbx rbp r12 r13 r14 r15
    "488925" "00010000"                     # mov [rip+0x100],rsp   (at 17)
    "4889fc" "ffe6")                        # mov rsp,rdi; jmp rsi
BACK = 64


def settle():
    """this program again without random addresses, so that the engine's own are free (once)"""
    persona = libc.personality(0xffffffff)
    if not persona & 0x40000:                                   # ADDR_NO_RANDOMIZE
        libc.personality(persona | 0x40000)
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable] + sys.argv)


class Engine:
    def __init__(self, path):
        self.path = path
        b = open(path, "rb").read()
        assert b[:4] == b"\x7fELF" and struct.unpack_from("<H", b, 16)[0] == 2, "a static program at fixed addresses"
        self.entry, phoff = struct.unpack_from("<QQ", b, 24)
        size, n = struct.unpack_from("<HH", b, 54)
        for i in range(n):
            typ, _, off, va, _, filesz, memsz, _ = struct.unpack_from("<IIQQQQQQ", b, phoff + i * size)
            if typ != 1:
                continue
            at, end = va & ~(PAGE - 1), (va + memsz + PAGE - 1) & ~(PAGE - 1)
            got = libc.mmap(at, end - at, 7, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | FIXED, -1, 0)
            if got != at:
                raise SystemExit("inproc: no room at %#x (%s)" % (at, os.strerror(ctypes.get_errno())))
            ctypes.memmove(va, b[off:off + filesz], filesz)
        self.sym, self.names = {}, {}
        for line in subprocess.run(["nm", path], capture_output=True, text=True, check=True).stdout.split("\n"):
            p = line.split()
            if len(p) == 3:
                self.sym[p[2]] = int(p[0], 16)
                self.names.setdefault(int(p[0], 16), p[2])
        self.stub = libc.mmap(None, PAGE, 7, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        save = self.stub + 17 + 0x100
        ctypes.memmove(self.stub, STUB, len(STUB))
        rel = save - (self.stub + BACK + 9)
        # mov eax,edi (the exit status); mov rsp,[rip+..]; pop r15 r14 r13 r12 rbp rbx; ret
        code = bytes.fromhex("89f8" "488b25") + struct.pack("<i", rel) + bytes.fromhex("415f415e415d415c5d5bc3")
        ctypes.memmove(self.stub + BACK, code, len(code))

    def run(self, args, env):
        """the program with these arguments up to its exit -> its status"""
        for name in ("sys_exit_group", "sys_exit"):
            if name in self.sym:                                # mov rax,back; jmp rax
                ctypes.memmove(self.sym[name], b"\x48\xb8" + struct.pack("<Q", self.stub + BACK) + b"\xff\xe0", 12)
        self.room = libc.mmap(None, 8 << 20, 3, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        top = self.room + (8 << 20) - (1 << 16)
        text, ptrs = b"", []
        for s in args:
            ptrs.append(top + len(text))
            text += s.encode() + b"\0"
        argc = len(ptrs)
        ptrs.append(0)
        for k, v in env.items():
            ptrs.append(top + len(text))
            text += ("%s=%s" % (k, v)).encode() + b"\0"
        ptrs += [0, 0, 0]                                       # (the environment's end, an empty auxiliary vector)
        ctypes.memmove(top, text, len(text))
        frame = struct.pack("<Q", argc) + struct.pack("<%dQ" % len(ptrs), *ptrs)
        sp = (top - len(frame)) & ~15
        ctypes.memmove(sp, frame, len(frame))
        return ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(self.stub)(sp, self.entry)

    def call(self, fn, *a):
        """a function by name or address, up to six arguments -> rax"""
        at = self.sym[fn] if isinstance(fn, str) else fn
        a = (list(a) + [0] * 6)[:6]
        return ctypes.CFUNCTYPE(ctypes.c_uint64, *[ctypes.c_uint64] * 6)(at)(*[x & (1 << 64) - 1 for x in a])

    def get(self, at, fmt):
        at = self.sym[at] if isinstance(at, str) else at
        v = struct.unpack("<" + fmt, ctypes.string_at(at, struct.calcsize("<" + fmt)))
        return v[0] if len(v) == 1 else v

    def put(self, at, fmt, *v):
        at = self.sym[at] if isinstance(at, str) else at
        b = struct.pack("<" + fmt, *v)
        ctypes.memmove(at, b, len(b))

    def bytes(self, at, n):
        return ctypes.string_at(self.sym[at] if isinstance(at, str) else at, n)
