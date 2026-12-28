"""sm90.py -- Hopper's instruction words as the words that the emulator reads.

The emulator (xemu.py) decodes sm86's encoding. An SM90 build (scripts/gpu/ops_sm90.sh) has the
same instructions but for the forms below; each is put back here, word for word, so that what runs
is the bytes that go to the card. NVIDIA's nvdisasm -b SM90 reads the forms the same way
(docs/GPU-OPS.md, "The SM90 build (Hopper)"). A form of Blackwell's alone stops it: a uniform
register above 63, a descriptor in UR4 or UR8, a 256-bit load.

  BRA                 the offset in units of 4 bytes, over bits 16..23 and 34..81
  LDC R, c[0x0][x]    kept: sm90.inc's S_LDC_C0, a load with a scoreboard
  VIMNMX              IMNMX
  I2IP.S8.S32.SAT     SAT is another bit
  ATOMG.E.INC         the form with a uniform register
  BAR.SYNC            without DEFER_BLOCKING
  PREEXIT, ACQBULK    nothing to do: NOP
"""
CTRL = ((1 << 23) - 1) << 41
M64 = (1 << 64) - 1


class NotSM90(Exception):
    pass


def word(w):
    lo, hi = w & M64, w >> 64
    op, c, h = lo & 0xfff, hi & CTRL, hi & ((1 << 41) - 1)
    if op == 0x947:
        off = (lo >> 16 & 0xff) | (w >> 34 & (1 << 48) - 1) << 8
        off = (off - (1 << 56) if off >> 55 else off) * 4
        if h >> 18 != 0xe0 or lo >> 24 & 0x3ff:
            raise NotSM90("BRA")
        off &= (1 << 50) - 1
        return (lo & 0xffff) | (off & 0xffffffff) << 32 | (c | 0x3800000 | off >> 32) << 64
    if op in (0x981, 0x986):
        ur = lo >> 32 & 0xff if op == 0x981 else h & 0xff
        if ur != 0x3f or h >> 20 != 0xc1 or h >> 4 & 0xf not in (0, 3):
            raise NotSM90("a load or store with a descriptor or a cache hint")
        return w
    if op in (0x248, 0x848):
        if h & ~0x4000100 != 0x3fe0000:
            raise NotSM90("VIMNMX")
        return (lo & ~0xfff) | (0x217 if op == 0x248 else 0x817) | (c | h & 0x7800000 | (h >> 8 & 1) << 9) << 64
    if op == 0x239:
        if h & ~0xff != 0x1400:
            raise NotSM90("I2IP")
        return lo | (c | 0x1000 | h & 0xff) << 64
    if op == 0x9a8:
        if h != 0x99ee1ff:
            raise NotSM90("ATOMG")
        return (lo & ~0xfff) | 0x3a8 | (c | 0x19ee1ff) << 64
    if op == 0xb1d:
        if h != 0x10000:
            raise NotSM90("BAR.SYNC")
        return lo | c << 64
    if op in (0x82d, 0x82e):
        return (lo & 0xf000) | 0x918 | c << 64
    if op in (0x97e, 0x817, 0x217, 0x3a8, 0x624):
        raise NotSM90("opcode %#x" % op)
    return w


def image(code):
    """a code image; a word that is no SM90 form stays, as one that no macro decodes: running it stops the emulator"""
    out = bytearray(code)
    for o in range(0, len(code) - 15, 16):
        w = int.from_bytes(code[o:o + 16], "little")
        try:
            w = word(w)
        except NotSM90:
            w = 0xfff
        out[o:o + 16] = w.to_bytes(16, "little")
    return bytes(out)
