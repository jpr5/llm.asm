"""Tests of sm86_emu.py: the functional model and each audit rule on small
kernels written with the SASS macros, and the macro decoder on the dense pack.
Needs NASM and NumPy; the decoder test needs kernels/sm86/dense/build/kernels_sm86.o
(make -C 00-engine/kernels/sm86/dense build/kernels_sm86.o)."""
import os
import shutil
import unittest

try:
    import numpy as np
    import sm86_emu as emu
except ImportError:             # NumPy missing: every test skips
    np = emu = None

DENSE_OBJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kernels", "sm86", "dense",
                         "build", "kernels_sm86.o")

# out[tid] = tid + 1 with the pointer's halves, the stall before their
# first read and the store's controls set by the test
STORE = """
k_t:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, {s2r})
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU({mov})
    S_IMAD_WIDE_U32_I   R6, R0, 4, R2, CTRL_WAIT(1, 6)
    S_IADD3_I           R5, R0, 1, RZ, CTRL_ALU(6)
    S_STG_E             R6, 0, R5, {stg}
{after}
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
"""


@unittest.skipUnless(emu is not None and shutil.which("nasm"), "needs NumPy and nasm")
class AuditRules(unittest.TestCase):
    def setUp(self):
        self.window = emu.MEM_READ_WINDOW

    def tearDown(self):
        emu.MEM_READ_WINDOW = self.window

    def run_kernel(self, src, name="k_t", block=32):
        code, syms = emu.assemble(src)
        k = emu.Kernels(code, syms)
        mem = emu.Memory()
        out = mem.zeros(4 * block)
        k.launch(name, (1, 1, 1), block, emu.Params().q(0x160, out).d(0x168, 0x1000).bytes(), mem)
        return mem.get(out, np.uint32, block)

    def store(self, s2r=1, mov=6, stg="CTRL_ALU(6)", after=""):
        return STORE.format(s2r=s2r, mov=mov, stg=stg, after=after)

    def assertHazard(self, src, text):
        with self.assertRaises(emu.Hazard) as e:
            self.run_kernel(src)
        self.assertIn(text, str(e.exception))

    def test_hello_kernel(self):
        src = '%include "hello_kernel.inc"\n'
        out = self.run_kernel(src, "sass_hello_kernel", block=256)
        np.testing.assert_array_equal(out, np.arange(256, dtype=np.uint32) * 3 + 0x1000)

    def test_clean_kernel(self):
        np.testing.assert_array_equal(self.run_kernel(self.store()), np.arange(32, dtype=np.uint32) + 1)

    def test_mov_from_constant_bank_needs_6_cycles(self):
        self.assertHazard(self.store(mov=4), "R3 read 2 cycle(s) early (S_MOV_C0")
        self.run_kernel(self.store(mov=6))

    def test_wait_right_after_the_scoreboard_is_set(self):
        src = self.store(s2r=1).replace("S_MOV_C0            R2, 0x160, CTRL_ALU(1)",
                                        "S_MOV_C0            R2, 0x160, CTRL_WAIT(1, 1)")
        self.assertHazard(src, "waits on scoreboard 0 set 1 cycle(s) before (S_S2R")
        self.run_kernel(src.replace("CTRL_WR(0, 1)", "CTRL_WR(0, 2)"))

    def test_stall_above_11_needs_yield(self):
        self.assertHazard(self.store(after="    S_NOP CTRL_ALU(12)"), "stall 12 without yield")
        self.run_kernel(self.store(after="    S_NOP CTRL_YLD(12)"))

    def test_predicate_to_guard_needs_13_cycles(self):
        src = self.store(after="""
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU({n})
    S_IADD3_I           R8, R0, 1, RZ, CTRL_ALU(6), PRED_P0""")
        self.assertHazard(src.format(n=6), "guard P0 set 6 cycles before (needs 13)")
        self.run_kernel(src.format(n=13).replace("CTRL_ALU(13)", "CTRL_YLD(13)"))

    def test_store_source_overwritten(self):
        late = "    S_NOP CTRL_YLD(11)\n    S_NOP CTRL_YLD(11)\n    S_MOV_I R5, 0, CTRL_ALU(6)"
        emu.MEM_READ_WINDOW = None
        self.assertHazard(self.store(after=late), "R5 overwritten while a memory op may still read it (no scoreboard)")
        # a wait on the store's read scoreboard
        self.run_kernel(self.store(stg="CTRL_RD(1, 2)", after=late.replace("CTRL_ALU(6)", "CTRL_WAIT(2, 6)")))
        emu.MEM_READ_WINDOW = 20
        self.run_kernel(self.store(after=late))
        self.assertHazard(self.store(after="    S_MOV_I R5, 0, CTRL_ALU(6)"), "R5 overwritten")

    def test_guards_split_the_lanes(self):
        # a load under P0 and a write of its destination under !P0 touch other lanes
        src = self.store(after="""
    S_ISETP_U32_I       CMP_LT, P0, R0, 16, CTRL_YLD(13)
    S_LDG_E             R8, R6, 0, CTRL_WR(2, 2), PRED_P0
    S_MOV_I             R8, 0, CTRL_ALU(6), PRED_{guard}
    S_NOP               CTRL_WAIT(4, 1)""")
        self.run_kernel(src.format(guard="NP0"))
        self.assertHazard(src.format(guard="P0"), "R8 overwritten before a wait on scoreboard 2 (S_LDG_E")

    def test_advisory_tensor_latency(self):
        # an IMMA result read before LAT_TC is an advisory, not a hazard
        src = self.store(after="""
    S_IMMA_16832_S8     R8, R12, R16, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R8, 1, RZ, CTRL_ALU(6)""")
        code, syms = emu.assemble(src)
        k = emu.Kernels(code, syms)
        mem = emu.Memory()
        k.launch("k_t", (1, 1, 1), 32, emu.Params().q(0x160, mem.zeros(128)).bytes(), mem)
        self.assertEqual([m for _, m in k.advisories], ["R8 read 18 cycle(s) early (S_IMMA_16832_S8 at 0x60)"])


@unittest.skipUnless(emu is not None and os.path.exists(DENSE_OBJ), "build " + DENSE_OBJ + " first")
class DensePack(unittest.TestCase):
    def test_every_instruction_decodes(self):
        k = emu.Kernels.from_object(DENSE_OBJ, emu.DENSE_MACRO_FILES)
        self.assertEqual(sorted(k.unknown), [])
        self.assertGreater(len(k.code), 10000)


if __name__ == "__main__":
    unittest.main()
