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
    print("gemm_test: " + ("%d FAILED" % e.bad if e.bad else "ok"))
    return 1 if e.bad else 0


if __name__ == "__main__":
    sys.exit(main())
