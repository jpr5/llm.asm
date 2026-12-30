"""The gfx12 pack's instruction records: a kernel source assembled with NASM
for gfx12 (kernels/gfx12 first on the include path, then kernels/gfx11 for
the kernel sources the packs share, then kernels/ for gfx10's dot4 GEMMs,
"gfx10/..."), read back with the gfx11 pack's reader (the records keep
gfx11's spelling but for gfx12's waits and barrier, isa.inc), rendered as
gfx12 assembly for llvm-mc; and install(), which points gfx11's emulator
and case tools at the gfx12 image.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GFX12 = os.path.dirname(HERE)
KERNELS = os.path.dirname(GFX12)
GFX11 = os.path.join(KERNELS, "gfx11")
sys.path.insert(0, os.path.join(GFX11, "tests"))
import isarec  # noqa: E402

NASM = os.environ.get("NASM", "nasm")
isarec.written(GFX12)

# the trap temporaries KD's prologue reads (gfx12's workgroup ids), for the renderer
for _i in range(16):
    isarec.SCALAR_NAMES.setdefault(108 + _i, "ttmp%d" % _i)

# gfx11's mnemonics that gfx12 spells otherwise
REN = {"v_min_f32_e32": "v_min_num_f32_e32", "v_max_f32_e32": "v_max_num_f32_e32",
       "v_min_f32_e64": "v_min_num_f32_e64", "v_max_f32_e64": "v_max_num_f32_e64",
       "v_min3_f32": "v_min3_num_f32", "v_max3_f32": "v_max3_num_f32", "v_med3_f32": "v_med3_num_f32",
       "v_min_f32_dpp": "v_min_num_f32_dpp", "v_max_f32_dpp": "v_max_num_f32_dpp",
       "v_lshlrev_b64": "v_lshlrev_b64_e64", "s_waitcnt_depctr": "s_wait_alu", "s_barrier": "s_barrier_wait"}


def assemble(src, defines=()):
    """NASM src for gfx12 -> (code, (records, symbols)), as isarec.assemble"""
    with tempfile.TemporaryDirectory() as tmp:
        wrap = os.path.join(tmp, "w.asm")
        out = os.path.join(tmp, "w.bin")
        with open(wrap, "w") as f:
            f.write("bits 64\nsection .text\n__text_start:\n%%include \"isa.inc\"\n%%include \"kmath.inc\"\n"
                    "%%include \"%s\"\n__text_end:\n"
                    "section .lst follows=.text align=16\n"
                    "    dq __text_end - __text_start, 0x5453494C31314647\n" % os.path.abspath(src))
        cmd = [NASM, "-f", "bin", "-DISA_LIST", "-I" + GFX12 + "/", "-I" + GFX11 + "/", "-I" + KERNELS + "/",
               "-I" + os.path.dirname(os.path.abspath(src)) + "/"]
        cmd += ["-D" + d for d in defines] + ["-o", out, wrap]
        subprocess.run(cmd, check=True)
        data = open(out, "rb").read()
    tlen, magic = struct.unpack_from("<QQ", data, len(data) - 16)
    assert magic == 0x5453494C31314647, "no record trailer"
    code = data[:tlen]
    lst = data[(tlen + 15) & ~15:len(data) - 16]
    return code, isarec.parse(lst)


def render(r):
    """a record as gfx12 assembly"""
    if r.name == "s_barrier":
        return "s_barrier_wait -1"
    if r.name in ("s_wait_loadcnt", "s_wait_dscnt", "s_wait_kmcnt"):
        return "%s %d" % (r.name, r.items[0].value)
    s = isarec.render(r)
    mn = s.split()[0]
    s = REN.get(mn, mn) + s[len(mn):]
    s = re.sub(r"(?<= )glc\b", "scope:SCOPE_DEV", s)
    return s


def install():
    """gfx11's emulator and case tools on the gfx12 image: kcase's image
    source, emu.load (assemble here), and emu.Emu with gfx12's waits
    (s_wait_loadcnt: loads; s_wait_dscnt: LDS; s_wait_kmcnt: scalar loads)
    and its workgroup ids in TTMP9 / TTMP7"""
    import emu
    import kcase

    class Emu12(emu.Emu):
        trans_use = False

        def i_s_wait_loadcnt(self, wv, r):
            self.flush(wv, vm=r.items[0].value, lgkm=63)

        def i_s_wait_dscnt(self, wv, r):
            n = r.items[0].value
            while len([e for e in wv.lgkm_q if e[1] == "lds"]) > n:
                i = next(j for j, e in enumerate(wv.lgkm_q) if e[1] == "lds")
                self.retire(wv, wv.lgkm_q.pop(i))

        def i_s_wait_kmcnt(self, wv, r):
            if r.items[0].value == 0:
                for e in [e for e in wv.lgkm_q if e[1] == "smem"]:
                    wv.lgkm_q.remove(e)
                    self.retire(wv, e)

        def i_s_barrier_signal(self, wv, r):
            pass

        def sread(self, wv, it, w=None):
            v = it.value & 0x1ff
            if not (it.value >> 32) & 1 and 108 <= v <= 123:      # ttmp: the workgroup ids
                return [int(wv.s[v + i]) & 0xffffffff for i in range(w or max(it.width, 1))]
            return super().sread(wv, it, w)

        def run_group(self, entry, karg, user, tg, gid, block, lds):
            # the ids where gfx12 puts them; KD's prologue moves them on
            orig = emu.Wave.__init__

            def init(w, *a, **k):
                orig(w, *a, **k)
                w.s[117] = gid[0]
                w.s[115] = (gid[1] & 0xffff) | ((gid[2] & 0xffff) << 16)
            emu.Wave.__init__ = init
            try:
                return super().run_group(entry, karg, user, tg, gid, block, lds)
            finally:
                emu.Wave.__init__ = orig

    if not getattr(emu.Emu, "gfx12", False):
        Emu12.gfx12 = True
        emu.Emu = Emu12
        emu.load = lambda path, **kw: (lambda c: (c[0], c[1][0], c[1][1]))(assemble(path, **kw))
    kcase.IMAGE_SRC = os.path.join(GFX12, "kernels.inc")
