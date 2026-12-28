#!/usr/bin/env python3
"""gemm_test.py -- gemm.py's plans without a GPU: gemm.s against the model of a
DGX Spark (gpu/arm64/tests/engine_test.py), its kernels on the SASS emulator,
on small matrices of each type.

    gemm_test.py [--only TYPE]     (needs nasm, make, python3 with numpy; elsewhere than on ARM64
                                    aarch64-linux-gnu-as and qemu-aarch64)
"""
import argparse
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "arm64", "tests")]
import engine_test as e     # noqa: E402
import gemm                 # noqa: E402
import look                 # noqa: E402


class Gpu(e.Gpu):
    """A launch's kernel may write one number wrong: `spoil` names it"""
    spoil = None

    def launch(self, va):
        super().launch(va)
        if self.spoil and self.list[-1].get("name", "").startswith("k_copy16") and any(l["name"].startswith(self.spoil) for l in self.list[-3:-1]):
            to = int.from_bytes(self.list[-1]["const"][0x168:0x170], "little")
            for i in range(0, 4096, 4):
                self.wr(to + i, bytes((0, 0, 0x80, 0x7F)))


def play(work, program, gpu, kind="Q4_K", m=256, k=512):
    """-> the status of a size that stops, what the job said, what the program said"""
    said = []

    def go(*files):
        rc, out = e.model.run(e.RUN + [program, *files, "0"], gpu, 1200)
        said.append(out[-900:])
        return rc
    del look.LOG[:]
    return gemm.one(work, kind, m, k, 130, 1, go, random.Random(3)), "\n".join(look.LOG), said


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="gemm-") as work:
        _, image = e.build(os.path.join(work, "arm64"))
        program = os.path.join(work, "gemm")
        bad = gemm.link(os.path.join(work, "arm64"), program, e.TOOL)
        e.check("gemm.s builds", not bad, bad)
        if bad:
            return 1
        compute = e.emulator()
        for kind, m, k in (("Q4_K", 256, 512), ("Q5_K", 128, 512), ("Q6_K", 256, 512), ("gate|up", 256, 512)):
            if a.only and kind != a.only:
                continue
            for spoil in (None, "k_kq") if kind == "Q4_K" else (None,):
                gpu = Gpu(image, compute)
                gpu.spoil = spoil
                said = []

                def go(*files):
                    rc, out = e.model.run(e.RUN + [program, *files, "0"], gpu, 1200)
                    said.append(out[-600:])
                    return rc
                del look.LOG[:]
                status = gemm.one(work, kind, m, k, 130, 1, go, random.Random(3))
                text = "\n".join(look.LOG)
                e.check("%s, %d x %d%s: %s" % (kind, m, k, ", with results spoilt" if spoil else "", "it is said" if spoil else "every result right"),
                        not gpu.wrong and status == (2 if spoil else 0) and text.count("T products/s") >= 2, (status, gpu.wrong, said, text[-1500:]))
        # the card stops in the fifth launch, as a DGX Spark did in job 14: what ended before that is said
        gpu = Gpu(image, compute)
        gpu.runs = 4
        rc, text, said = play(work, program, gpu)
        e.check("a card that stops: the programs before that have their times and results",
                rc == 1 and "what ended before that" in text and "today's " in text and "off by" in text and "8-bit numbers" in text
                and "new, whole tiles" not in text and "not the right ones" not in text and "Xid 13" in said[-1], (rc, said, text[-1500:]))
        # the launch that stopped it: 512 threads of 128 registers, and the GPU's own two for each
        launch = gemm.Plan.launch
        gemm.Plan.launch = lambda p, kernel, regs, *more, **kw: launch(p, kernel, 128 if kernel == "k_kq_fixup_128w" else regs, *more, **kw)
        gpu = Gpu(image, compute)
        rc, text, said = play(work, program, gpu)
        gemm.Plan.launch = launch
        e.check("512 threads of 128 registers are refused before the GPU has anything", rc == 1 and "more registers than a core has" in said[-1] and not gpu.list, (rc, said))
        e.check("and the model of the GPU stops at them", not e.model.fits(130, 512) and e.model.fits(128, 512))
    print("gemm_test: " + ("%d FAILED" % e.bad if e.bad else "ok"))
    return 1 if e.bad else 0


if __name__ == "__main__":
    sys.exit(main())
