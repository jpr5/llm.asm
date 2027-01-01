#!/usr/bin/env python3
"""att_test.py -- fast mode's prompt attention for a DGX Spark (gpu/arm64/att.asm)
on the SASS emulator: chunks of many lengths and places in a prompt, heads that
share a K and V in groups of 1 to 7, against sums in binary64; nothing written
outside the chunk's rows, nothing read of the keys after it.

    att_test.py                    SM86's distances between instructions
    XEMU_SCHED=sm120 att_test.py   the same instructions with Blackwell's barriers,
                                   stalls and distances

(needs nasm, python3 with numpy)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
import xemu     # noqa: E402

F = np.float32
NEAR = 4e-3                     # of a chunk's largest result: the K, V and Q are f16, and so are the softmax's weights


def packed(rows, width):
    """The place of each value in the dense prompt GEMMs' f16 (att.asm, HMMA_B_ADDRESS)"""
    r, v = np.meshgrid(np.arange(rows), np.arange(width), indexing="ij")
    return (r // 16 * width * 32 + r % 8 * 64 + (r & 8) + (v & ~15) * 32 + (v & 6) * 8 + (v & 8) // 2 + (v & 1) * 2) // 2


def want(q, k, v, gate, start, scale):
    """[rows, heads, values]; the KV head of a head is given by its K and V"""
    B, nh, hd = q.shape
    out = np.zeros(q.shape)
    q = q.astype(np.float16).astype(np.float64)
    for h in range(nh):
        s = q[:, h] @ k[h].astype(np.float64).T * scale
        s[np.arange(len(k[h]))[None, :] > start + np.arange(B)[:, None]] = -np.inf
        p = np.exp(s - s.max(1, keepdims=True))
        out[:, h] = p @ v[h].astype(np.float64) / p.sum(1, keepdims=True)
    return out if gate is None else out / (1 + np.exp(-gate.astype(np.float64)))


def case(kernels, hd, nkv, group, start, B, sharp, seed, plain=False):
    rng = np.random.default_rng(seed)
    nh, seq, name = nkv * group, start + B, "k_att%d%s" % (hd, "f" if plain else "")
    q = (rng.standard_normal((B, nh, hd)) * sharp).astype(F)
    kv = [rng.standard_normal((seq, nkv, hd)).astype(np.float16) for _ in "kv"]
    if sharp > 1:                                               # scores that grow along the prompt: m has to follow
        kv[0] += (np.linspace(0, 1, seq)[:, None, None] * q[-1:, ::group] / sharp).astype(np.float16)
    mem = xemu.Memory()
    if hd == 128:                                               # [head][key][values], the Q in rows with their K and V beside them
        room = seq // 16 * 16 + 32
        cache = [np.full((nkv, room, hd), np.nan, np.float16) for _ in kv]
        for c, x in zip(cache, kv):
            c[:, :seq] = x.transpose(1, 0, 2)
        row, head, wide, gate = 2 * hd, room * 2 * hd, (nh + 2 * nkv) * hd, None
        rows = rng.standard_normal((B, wide)).astype(F)
        rows[:, :nh * hd] = q.reshape(B, -1)
        qv, gv, size = mem.put(rows), 0, (B * 2 if plain else (B + 15) // 16 * 16) * nh * hd * 2
    else:                                                       # [key][head][values], the gate in rows [head][Q, gate]
        cache = [np.concatenate([x, np.full((16, nkv, hd), np.nan, np.float16)]) for x in kv]
        row, head, wide = 2 * nkv * hd, 2 * hd, nh * hd
        gate = rng.standard_normal((B, nh, hd)).astype(F)
        qv, gv, size = mem.put(q), mem.put(np.stack([q * 0 + 9, gate], 2)), B * nh * hd * 4
    out = mem.zeros(size + 4096, 0xA5)
    scale = hd ** -0.5
    ny = (B + 127) // 128
    p = (xemu.Params().q(0x160, out).q(0x168, mem.put(cache[0])).q(0x170, mem.put(cache[1])).q(0x178, qv).q(0x180, gv).d(0x188, B).d(0x18c, start)
         .d(0x190, wide).d(0x194, nh * hd).d(0x198, row).d(0x19c, head).d(0x1a0, (65536 + group - 1) // group).f(0x1a4, scale * 1.4426950408889634)
         .d(0x1a8, ny))
    st = kernels.launch(name, (nh, ny, 1), 256, p.bytes(), mem, shmem=0x4400 if hd == 128 else 0x8400, regs=248)
    if hd == 128 and not plain:
        at, got = packed(B, nh * hd), mem.get(out, np.float16, size // 2)
        spare = np.ones(size // 2, bool)
        spare[at] = False
        clean = (got.view(np.uint16)[spare] == 0xA5A5).all() and len(set(at.ravel().tolist())) == at.size
        got = got[at].reshape(B, nh, hd)
    else:
        got, clean = mem.get(out, F, size // 4).reshape(B, nh, hd), True
    clean = clean and (mem.get(out + size, np.uint8, 4096) == 0xA5).all()
    right = want(q, [kv[0][:, h // group] for h in range(nh)], [kv[1][:, h // group] for h in range(nh)], gate, start, scale)
    off = float(np.abs(got - right).max() / np.abs(right).max()) if np.isfinite(got).all() else float("inf")
    ok = off < NEAR and clean
    print("%s heads of %d, %d x %d, %d tokens from %d on%s%s: off by %.1e%s, %d cycles" % (
        "ok   " if ok else "FAIL ", hd, nkv, group, B, start, ", sharp" if sharp > 1 else "", ", f32" if plain else "", off, "" if clean else ", written outside the rows", st["cycles"]), flush=True)
    return ok


CASES = ((128, 1, 4, 0, 128, 1), (128, 2, 2, 256, 128, 1), (128, 2, 1, 37, 77, 1), (128, 1, 3, 0, 33, 6), (128, 1, 2, 500, 300, 6), (128, 1, 1, 15, 1, 1), (128, 1, 1, 0, 16, 1),
         (128, 2, 2, 70, 150, 6, 11, True), (128, 1, 4, 0, 9, 1, 12, True),
         (256, 1, 4, 0, 128, 1), (256, 2, 2, 256, 112, 1), (256, 1, 7, 16, 48, 6), (256, 1, 2, 512, 272, 6), (256, 2, 1, 0, 16, 1),
         (128, 1, 2, 0, 9, 1), (256, 1, 2, 0, 9, 1), (256, 1, 2, 37, 77, 1), (128, 1, 1, 0, 200, 12), (256, 1, 1, 0, 200, 12))


def main():
    with open(os.path.join(ROOT, "gpu", "arm64", "att.asm")) as f:
        src = f.read()
    kernels = xemu.Kernels(*xemu.assemble((xemu.sm120() if xemu.SM120 else "") + src, extra_inc=[xemu.Q35 + "/"]))
    only = sys.argv[1:]
    ok = all([case(kernels, *c[:6], *(c[6:] or (i,))) for i, c in enumerate(CASES) if not only or str(i) in only])
    if not only:
        idle = [pc for pc, i in kernels.code.items() if pc not in kernels.meta and i.name not in ("S_NOP", "?") and not (i.name == "S_BRA" and i.target == pc)]
        print("%s %d of the kernels' instructions, all but %d of them run%s" % ("FAIL " if idle else "ok   ", len(kernels.code), len(idle), ": %#x .." % idle[0] if idle else ""))
        ok = ok and not idle
    for h in sorted(xemu.HAZARDS.values()):
        print("HAZARD", h)
    ok = ok and not xemu.HAZARDS
    print("att_test: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
