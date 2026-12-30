"""The gfx10 pack's instruction records: a kernel source assembled with NASM
for gfx10 (kernels/gfx10 first on the include path, then kernels/gfx11 for
the kernel sources the two packs share), its records read back with the gfx11
pack's reader (kernels/gfx11/tests/isarec.py: the records have gfx11's
spelling, isa.inc), and each record rendered as gfx10 assembly for llvm-mc.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GFX10 = os.path.dirname(HERE)
GFX11 = os.path.join(os.path.dirname(GFX10), "gfx11")
sys.path.insert(0, os.path.join(GFX11, "tests"))
import isarec  # noqa: E402

NASM = os.environ.get("NASM", "nasm")
isarec.written(GFX10)

# gfx11's mnemonics that gfx10 spells otherwise
REN = {"s_load_b32": "s_load_dword", "s_load_b64": "s_load_dwordx2", "s_load_b128": "s_load_dwordx4",
       "s_load_b256": "s_load_dwordx8", "s_load_b512": "s_load_dwordx16",
       "global_load_u8": "global_load_ubyte", "global_load_i8": "global_load_sbyte",
       "global_load_u16": "global_load_ushort", "global_load_i16": "global_load_sshort",
       "global_load_b32": "global_load_dword", "global_load_b64": "global_load_dwordx2",
       "global_load_b96": "global_load_dwordx3", "global_load_b128": "global_load_dwordx4",
       "global_store_b8": "global_store_byte", "global_store_b16": "global_store_short",
       "global_store_b32": "global_store_dword", "global_store_b64": "global_store_dwordx2",
       "global_store_b96": "global_store_dwordx3", "global_store_b128": "global_store_dwordx4",
       "global_atomic_add_u32": "global_atomic_add",
       "ds_load_b32": "ds_read_b32", "ds_load_b64": "ds_read_b64", "ds_load_b128": "ds_read_b128",
       "ds_load_u8": "ds_read_u8", "ds_load_i8": "ds_read_i8", "ds_load_u16": "ds_read_u16",
       "ds_store_b32": "ds_write_b32", "ds_store_b64": "ds_write_b64", "ds_store_b128": "ds_write_b128",
       "ds_store_b8": "ds_write_b8", "ds_store_b16": "ds_write_b16",
       "ds_load_2addr_b32": "ds_read2_b32", "ds_store_2addr_b32": "ds_write2_b32",
       "v_dot4_i32_iu8": "v_dot4_i32_i8", "v_cvt_pk_rtz_f16_f32_e32": "v_cvt_pkrtz_f16_f32_e32"}


def assemble(src, defines=()):
    """NASM src for gfx10 -> (code, (records, symbols)), as isarec.assemble"""
    with tempfile.TemporaryDirectory() as tmp:
        wrap = os.path.join(tmp, "w.asm")
        out = os.path.join(tmp, "w.bin")
        with open(wrap, "w") as f:
            f.write("bits 64\nsection .text\n__text_start:\n%%include \"isa.inc\"\n%%include \"kmath.inc\"\n"
                    "%%include \"%s\"\n__text_end:\n"
                    "section .lst follows=.text align=16\n"
                    "    dq __text_end - __text_start, 0x5453494C31314647\n" % os.path.abspath(src))
        cmd = [NASM, "-f", "bin", "-DISA_LIST", "-I" + GFX10 + "/", "-I" + GFX11 + "/",
               "-I" + os.path.dirname(os.path.abspath(src)) + "/"]
        cmd += ["-D" + d for d in defines] + ["-o", out, wrap]
        subprocess.run(cmd, check=True)
        data = open(out, "rb").read()
    tlen, magic = struct.unpack_from("<QQ", data, len(data) - 16)
    assert magic == 0x5453494C31314647, "no record trailer"
    code = data[:tlen]
    lst = data[(tlen + 15) & ~15:len(data) - 16]
    return code, isarec.parse(lst)


def install():
    """point gfx11's emulator and case tools at the gfx10 image: kcase's
    image source, emu.load (isarec10.assemble), and emu.Emu with the two
    records gfx10 adds (s_waitcnt_vscnt: stores retire at once there;
    s_memrealtime: as s_sendmsg_rtn_b64's counter)"""
    import emu
    import kcase

    class Emu10(emu.Emu):
        trans_use = False

        def i_s_waitcnt_vscnt(self, wv, r):
            pass

        def i_s_memrealtime(self, wv, r):
            n = sum(self.counts.values())
            self.sd(wv, r.items[0], [n & 0xffffffff, n >> 32])

    if not getattr(emu.Emu, "gfx10", False):
        Emu10.gfx10 = True
        emu.Emu = Emu10
        emu.load = lambda path, **kw: (lambda c: (c[0], c[1][0], c[1][1]))(assemble(path, **kw))
    kcase.IMAGE_SRC = os.path.join(GFX10, "kernels.inc")


def w10(w):
    """s_waitcnt: gfx11's fields (the record) -> gfx10's immediate"""
    vm, lg, ex = (w >> 10) & 0x3f, (w >> 4) & 0x3f, w & 7
    return (vm & 0xf) | ((vm >> 4) << 14) | (ex << 4) | (lg << 8)


def render(r):
    """a record as gfx10 assembly"""
    if r.name == "s_waitcnt":
        return "s_waitcnt %d" % w10(r.items[0].value)
    s = isarec.render(r)
    mn = s.split()[0]
    m10 = REN.get(mn, mn)
    s = m10 + s[len(mn):]
    if m10 == "v_dot4_i32_i8":
        s = re.sub(r" neg_lo:\[[0-9,]+\]", "", s)
    return s
