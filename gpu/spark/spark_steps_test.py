#!/usr/bin/env python3
"""spark_steps_test.py -- job 3 (steps.py, steps.s, tapes/) without a DGX Spark
(make test-spark-steps): the ARM64 player against tests/spark_model.py's driver and
GPU.

The model computes nothing here, so the tapes are played with other sums:
those of the memory as the host leaves it.  Checked: every launch of every
tape reaches the GPU with the tape's descriptor, code and constants, in order,
in each round; a wrong byte is found and named; a GPU that stops; a file that
is no tape.

  --emu NAME   instead plays tapes/NAME.xz as it is, twice, the GPU's kernels
               computed by the SASS emulator (scripts/gpu/xemu; their sm_86
               form: build/gpu/ops first, scripts/gpu/ops.sh; an hour)
"""
import glob
import lzma
import os
import shutil
import struct
import sys
import tempfile
import time

import hello_test as t
import job
import steps

import spark_model as model    # noqa: E402  (hello_test has put tests/ on the path)


def sum64(b):
    b = bytes(b) + bytes(-len(b) % 8)
    h = 0xCBF29CE484222325
    for w in struct.unpack("<%dQ" % (len(b) // 8), b):
        h = (h ^ w) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 29
    return h


def untouched(raw):
    """The tape with the sums of memory that no kernel writes to"""
    out, at = bytearray(raw), 64
    base, size = struct.unpack_from("<QQ", raw, 16)
    mem = bytearray(size)
    for kind, a, n, x, b in model.tape(raw):
        if kind == 4:
            mem = bytearray(size)
        elif kind == 1:
            mem[a - base:a - base + n] = b
        elif kind == 3:
            struct.pack_into("<Q", out, at + 24, sum64(mem[a - base:a - base + n]))
        at += 32 + (len(b) + 7 & ~7)
    return bytes(out)


def emulator():
    """-> work() for model.Player: the sm_86 form of a kernel by name, on the model's memory"""
    sys.path[:0] = [os.path.join(t.gen.ROOT, "scripts", "gpu", "xemu")]
    import subprocess
    import xemu
    import replay
    engine = os.path.join(t.gen.ROOT, "build", "gpu", "ops")
    at = {}
    for l in subprocess.run(["nm", os.path.join(engine, "tieops")], stdout=subprocess.PIPE, check=True).stdout.decode().splitlines():
        p = l.split()
        if len(p) == 3:
            at[p[2]] = int(p[0], 16)
    with open(os.path.join(engine, "tieops"), "rb") as f:
        elf = f.read()
    off, _, _, size, num = struct.unpack_from("<Q", elf, 32)[0], 0, 0, *struct.unpack_from("<HH", elf, 54)
    seg = [struct.unpack_from("<IIQQQQQQ", elf, off + i * size) for i in range(num)]
    images = {}

    class Mem(xemu.Memory):                         # the model's, which refuses an address that nothing is mapped at
        def __init__(self, m):
            self.m = m

        def read(self, va, n):
            return bytes(self.m.rd(va, n))

        def write(self, va, data):
            self.m.wr(va, data)

    def work(m, name, const, block, grid, shared):
        a = at[name]
        s, e = next((at[x], at[y]) for x, y in replay.IMAGES.items() if x in at and at[x] <= a < at[y])
        if s not in images:
            p = next(p for p in seg if p[0] == 1 and p[3] <= s < p[3] + p[5])
            images[s] = xemu.Kernels(elf[p[2] + s - p[3]:p[2] + e - p[3]], {})
        t0 = time.time()
        images[s].syms = {"e": a - s}
        images[s].launch("e", grid, block[0], bytes(const[0x160:0x300]), Mem(m), shmem=max(shared, 0x400), audit=False)
        print("  %3d %-16s %.1f s" % (m.launches + 1, name, time.time() - t0), flush=True)
    return work


def main():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "steps")
    said = job.build(["tests/sys_model.s"] + job.CLIENT[1:] + ["steps.s"], p, t.TOOL)
    if said:
        sys.exit("spark_steps_test.py: not built:\n" + said)

    def play(raw, rounds=1, work=None, timeout=100, how=0, **kw):
        path = os.path.join(d, "a.tape")
        with open(path, "wb") as f:
            f.write(raw)
        player = model.Player(raw, work)
        m = model.Model(player.kernels, **dict({"mem": 512 << 20}, **kw))
        rc, out = model.run(t.RUN + [p, path, str(rounds)] + (["a4", "9999"] if work else ["-", "10", str(how)]), m, timeout)
        return m, rc, out, len(player.launches)

    tapes = {}
    for path in sorted(glob.glob(os.path.join(job.HERE, "tapes", "*.xz"))):
        with lzma.open(path) as f:
            tapes[os.path.splitext(os.path.basename(path))[0]] = f.read()
    if sys.argv[1:2] == ["--emu"]:
        m, rc, out, n = play(tapes[sys.argv[2]], 1, emulator(), None)
        print(out)
        t.check("%s: the emulator's bytes are the tape's, %d launches" % (sys.argv[2], n), rc == 0 and not m.wrong and m.launches == n, m.wrong)
        return 1 if t.bad else 0

    for name, raw in tapes.items():
        raw = untouched(raw)
        tapes[name] = raw
        m, rc, out, n = play(raw, 2)
        t.check("%s: %d launches as on the tape, twice" % (name, n), rc == 0 and not m.wrong and m.launches == 2 * n and
                "launches: %d in 2 rounds, %d wrote the right bytes" % (2 * n, 2 * n) in out, (rc, m.wrong, out))
    big = lambda m: {k for k, n in m.how.items() if n > 32 << 20}      # (the client's own 21 MB are as they were)
    for what, how, kw, want in (("in the GPU's L2 cache, in pages of 2 MiB", 3, {}, (True, True)), ("without either", 0, {}, (False, False)),
                                ("a chip that isn't coherent: not in its L2 cache", 3, {"coherent": 0}, (True, False)),
                                ("a driver that doesn't say: not in its L2 cache", 3, {"refuse": {0x20801303: 0x56}}, (True, False))):
        m, rc, out, n = play(tapes["qwen3"], 1, how=how, **kw)
        t.check("memory " + what, rc == 0 and not m.wrong and big(m) == {want} and "%d wrote the right bytes" % n in out, (rc, m.wrong, m.how, out))
    m, rc, out, n = play(tapes["qwen35"], 9)
    t.check("%d launches: past the queue's 1,024 entries, twice" % (9 * n), rc == 0 and not m.wrong and m.launches == 9 * n > 2048 and
            "%d given, %d ended, read pointer 0" % (9 * n + 1, 9 * n + 1) in out, (rc, m.wrong, out[-600:]))
    raw = tapes["qwen3"]
    # a kernel cut off after 576 bytes, as the first tapes had them (up to a local label): a GPU runs into zeros there
    short, code = raw[:64], next(l["code"] for l in model.Player(raw).launches if l["name"] == "k_x_norm_q")
    for kind, a, size, x, b in model.tape(raw):
        b = b[:576] if b == code else b
        short += struct.pack("<IIQQQ", kind, 0, a, len(b) if kind == 1 else size, x) + b + bytes(-len(b) % 8)
    try:
        model.Player(short)
        t.check("a tape with a cut kernel is refused", False)
    except model.Wrong as e:
        t.check("a tape with a cut kernel is refused", "k_x_norm_q on the tape is not the pack's: 576 bytes, not 9984" in str(e), e)
    m, rc, out, n = play(raw, 1, no_images=True)
    t.check("a driver that gives a large buffer as a notifier only", rc == 0 and not m.wrong and "was refused: 0x57" in out, (rc, m.wrong, out))
    # another sum for the last check of the ninth launch
    at, n, where = 64, 0, []
    for kind, a, size, x, b in model.tape(raw):
        n += kind == 2
        if kind == 2 and n == 9:
            name = b[:32].rstrip(b"\0").decode()
        if kind == 3 and n == 9:
            where.append(at)
        at += 32 + (len(b) + 7 & ~7)
    other = bytearray(raw)
    other[where[-1] + 24] ^= 1
    m, rc, out, n = play(bytes(other), 5)
    t.check("a launch that writes other bytes is named, and the round is the last", rc == 2 and "other bytes: launch 9 of round 1, %s (" % name in out and
            "launches: %d in 1 rounds, %d wrote the right bytes" % (n, n - 1) in out, (rc, m.wrong, out))
    m, rc, out, n = play(raw, 1, runs=8)
    t.check("a GPU that stops: the launch is named", rc == 1 and "stopped at: %s: the GPU did not answer" % name in out and "Xid 13" in out, out)
    m, rc, out, n = play(raw[:8] + bytes(8) + raw[16:64], 1)
    t.check("an empty tape is played as such", rc == 0 and "launches: 0" in out, out)
    path = os.path.join(d, "no.tape")
    with open(path, "wb") as f:
        f.write(b"x" * 100)
    rc, out = model.run(t.RUN + [p, path, "1"], model.Model([]))
    t.check("a file that is no tape", rc == 4 and "no tape" in out, (rc, out))
    # the job as a whole
    packed = os.path.join(d, "tapes")
    os.mkdir(packed)
    for name, b in ((n, tapes[n]) for n in ("qwen3", "qwen35")):
        with lzma.open(os.path.join(packed, name + ".xz"), "wb", preset=0) as f:
            f.write(b)
    steps.ROUNDS, title = 1, steps.JOB

    class Part:
        JOB = title[:3] + (lambda folder: steps.play(folder, packed),) + title[4:]
    new = lambda name, **kw: model.Model(model.Player(tapes[name]).kernels, **kw)
    machines = [new("qwen3"), new("qwen3"), new("qwen35"), new("qwen35")]
    rc, out, log, left = t.job(p, list(machines), Part)
    print(out)
    t.check("the job: both tapes in both ways, every byte right", rc == 0 and "RIGHT: every byte" in out and out.count("wrote the right bytes") == 4 and
            not left and [big(m) for m in machines] == [{(True, True)}, {(False, False)}] * 2, (out, [m.how for m in machines]))
    rc, out, log, left = t.job(p, [new("qwen3", runs=5), new("qwen3")], Part)
    t.check("the first failure ends the job: nothing again, nothing after it", rc == 1 and len(left) == 1 and out.count("gpu: ") == 1 and
            "Xid 13" in out and "NOT RUN TO THE END" in out, (out, left))
    os.mkdir(os.path.join(d, "none"))

    class Empty:
        JOB = title[:3] + (lambda folder: steps.play(folder, os.path.join(d, "none")),) + title[4:]
    rc, out, log, left = t.job(p, [], Empty)
    t.check("no tape there: NOT RUN, and not RIGHT", rc == 1 and "NOT RUN" in out and "RIGHT:" not in out, (rc, out))
    shutil.rmtree(d)
    print("spark_steps_test: " + ("%d FAILED" % len(t.bad) if t.bad else "ok"))
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
