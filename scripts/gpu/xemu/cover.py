"""cover.py -- with KERNEL_COVER=DIR the emulators (xemu.py; the AMD kernels': gpu/bm/kernels/gfx11/tests/emu.py) write into DIR, a
file for each process, every instruction of a kernel that they have run in at least one lane.  ways.py reads it."""
import os


class Cover:
    """what the kernels of one image have run: ran.add(pc) in the emulator, said(entry) behind each launch"""
    images = 0

    def __init__(self, code):
        Cover.images += 1
        self.code, self.ran, self.told, self.image = code, set(), set(), Cover.images

    def said(self, entry, size=16):
        new = {pc for pc in self.ran if (entry, pc) not in self.told}
        self.ran.clear()
        if not new:
            return
        self.told.update((entry, pc) for pc in new)
        with open(os.path.join(os.environ["KERNEL_COVER"], "%d.txt" % os.getpid()), "a") as f:
            f.write("".join("%x.%x %x %s\n" % (self.image, entry, pc - entry, bytes(self.code[pc:pc + size]).hex()) for pc in sorted(new)))


def on(code):
    """a Cover, or None if nobody asks"""
    return Cover(code) if os.environ.get("KERNEL_COVER") else None
