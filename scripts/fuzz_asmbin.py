#!/usr/bin/env python3
"""fuzz_asmbin.py --bin ENGINE [--run "qemu-aarch64 -cpu max"] [--guard GUARD_RUN] [--seconds N] [--seed N] FILE.asmbin ...

A model file is hostile: the CPU engines on .asmbin files with several changes at once.  FILEs are small generated ones
(aarch64/tests/gen_synth_model.py, scripts/test_model_check.py); each is changed in its header, its layer table (version 3),
its tokenizer's header and tables, at random places, or cut short, and the engine runs a prompt on it under
scripts/guard_run.c.  It may refuse the file with its line or run it.  It must not die of a signal, hang, or end without a
line.  --keep DIR: what failed, as JSON (--replay runs such a file, or a folder of them, again; with "within_gb": N in it the
engine gets N GB of address space, and asking for more is a failure: such a file is small, whatever its header says).
"""
import argparse
import json
import os
import pathlib
import random
import shlex
import struct
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzz_gguf as fuzz    # noqa: E402

U32 = {"version": 4, "dim": 8, "hidden": 12, "layers": 16, "heads": 20, "kv": 24, "head_dim": 28, "vocab": 32, "max_seq": 36,
       "eos1": 48, "eos2": 52, "ht_mask": 56, "flags": 60, "q4_mask": 120}
U64 = {"tokenizer": 64, "embed": 72, "off_layers": 80, "stride": 88, "norm": 96, "size": 104, "lm_head": 112}
V3_U32 = {"lin_k": 144, "lin_v": 148, "lin_kd": 152, "lin_vd": 156, "conv": 160, "rot": 164, "flags2": 168,
          **{"id%d" % i: 176 + 4 * i for i in range(10)}}
V3_U64 = {"table": 128, "mask": 136}


class File:
    def __init__(self, path):
        self.name, self.b = os.path.basename(path), open(path, "rb").read()
        self.v3 = self.u32(4) == 3 and self.u64(88) == 0
        self.tok = self.u64(64)

    def u32(self, at):
        return struct.unpack_from("<I", self.b, at)[0]

    def u64(self, at):
        return struct.unpack_from("<Q", self.b, at)[0]


def mutate(f, r):
    """changes: [offset, bytes in hex], or ["cut", bytes]"""
    ops, size = [], len(f.b)
    u32 = lambda at, v: ops.append([at, struct.pack("<I", v & 0xFFFFFFFF).hex()])
    u64 = lambda at, v: ops.append([at, struct.pack("<Q", v & (1 << 64) - 1).hex()])
    small = lambda x: r.choice([0, 1, x - 1, x + 1, 2 * x, x // 2, x + 32, x - 32, x + 64, 3 * x, 255, 256, 32768, 32800, 1 << 31, 0xFFFFFFFF,
                                r.randrange(1 << 32), 32 * r.randrange(1, 40)])
    big = lambda x: r.choice([0, 1, x + 1, x + 4, x + 32, x + 64, x - 64, size, size - 1, size - 64, size + 64, 1 << 32, 1 << 63, (1 << 64) - 64,
                              (1 << 64) - x, 64 * r.randrange(size // 64 + 1), r.randrange(size)])
    tables = [f.tok + f.u64(f.tok + 8 * i) for i in range(4)]
    vocab = f.u32(32)

    def shape():                        # another shape that may fit in the same file
        dim, hd = f.u32(8), f.u32(28)
        for k, v in (("dim", 32 * r.randrange(1, dim // 32 + 1)), ("hidden", 32 * r.randrange(1, f.u32(12) // 32 + 1)),
                     ("head_dim", r.choice([32, 64, hd])), ("max_seq", r.choice([1, 2, 3, 64, 4096, 1 << 20]))):
            if r.random() < .5:
                u32(U32[k], v)
        kv = r.randrange(1, 5)
        if r.random() < .5:
            u32(U32["kv"], kv), u32(U32["heads"], kv * r.randrange(1, 5))
        if r.random() < .3:
            u32(U32["layers"], r.randrange(1, f.u32(16) + 1))
        if r.random() < .2:             # an output matrix of its own: the embedding again
            u32(U32["flags"], f.u32(60) & ~1), u64(U64["lm_head"], f.u64(72) + 64 * r.choice([0, 0, 1, 1 << 14]))
        if f.v3 and r.random() < .5:
            k = r.randrange(1, 5)
            u32(V3_U32["lin_k"], k), u32(V3_U32["lin_v"], k * r.randrange(1, 5))
        if f.v3 and r.random() < .3:
            u32(V3_U32["rot"], 16 * r.randrange(0, 5))
    names = dict(U32, **(V3_U32 if f.v3 else {}))
    wide = dict(U64, **(V3_U64 if f.v3 else {}))
    for _ in range(r.choice([1, 1, 2, 3, 5])):
        k = r.random()
        if k < .25:
            shape()
        elif k < .4:
            at = r.choice(list(names.values())); u32(at, small(f.u32(at)))
        elif k < .55:
            at = r.choice(list(wide.values())); u64(at, big(f.u64(at)))
        elif k < .62:
            at = f.tok + 8 * r.randrange(4); u64(at, big(f.u64(at)))
        elif k < .7 and f.v3:
            at = f.u64(128) + 136 * r.randrange(f.u32(16))
            if r.random() < .3:
                u32(at + 4 * r.randrange(2), r.choice([0, 1, 2, 0x10, 0x550, 0x500, 0x40, r.randrange(1 << 32)]))
            else:
                at += 8 + 8 * r.randrange(16); u64(at, big(f.u64(at)))
        elif k < .76:                   # a token's place among the bytes; all of them moved; a long token
            i, at = r.randrange(vocab + 1), tables[1]
            u32(at + 4 * i, small(f.u32(at + 4 * i)))
        elif k < .8:
            at = tables[1]; last = f.u32(at + 4 * vocab)
            i = r.randrange(1, vocab)
            ops.append([at + 4 * i, struct.pack("<I", last).hex() * (vocab + 1 - i)])
        elif k < .84:
            u32(tables[0] + 4 * r.randrange(256), r.choice([0, vocab - 1, vocab, r.randrange(vocab), 0xFFFFFFFF]))
        elif k < .9:                    # merges: pairs of the first bytes' tokens, or a whole table of one entry
            a, b = (f.u32(tables[0] + 4 * r.choice(b"Hello there")) for _ in "ab")
            e = struct.pack("<QII", r.choice([a << 32 | b, b << 32 | a, r.randrange(1 << 64)]), r.choice([a, b, vocab - 1, vocab, r.randrange(vocab)]),
                            r.choice([0, 1, r.randrange(1 << 20), 0xFFFFFFFE]))
            n = 1 << 19
            if r.random() < .5:
                ops.append([tables[3] + 16 * r.randrange(n), e.hex()])
            else:
                ops.append([tables[3], (e * (n - 1)).hex() if r.random() < .5 else (e * n).hex()])
        elif k < .94:
            ops.append(["cut", r.choice([r.randrange(size), size - 1, size - 64, 127, 128, 255, 256, 0, 4])])
        elif k < .97:
            at = r.randrange(size - 64); ops.append([at, r.randbytes(r.randrange(1, 64)).hex()])
        else:
            at = f.u64(80) if not f.v3 else f.u64(128); ops.append([min(size - 64, at + r.randrange(4096)), r.choice(["0000807f", "0000c07f", "ffff7f7f", "00fc", "ffffffff"]) * 4])
    return ops


PROMPTS = (["--tokens", "1,2,3", "-n", "3"], ["--raw", "-p", "Hello there Hello", "-n", "2"], ["-p", "Hello", "-n", "2"],
           ["--raw", "-p", "Hello", "-n", "2", "--exact"], ["--raw", "-p", "Hello " * 30, "-n", "2", "-t", "3"])


class Place:
    """a copy of each file that is changed in place and put back"""
    def __init__(self, folder, files):
        self.files, self.at = files, {}
        for f in files:
            p = self.at[f.name] = os.path.join(folder, "%d-%s" % (threading.get_ident(), f.name))
            pathlib.Path(p).write_bytes(f.b)

    def run(self, cmd, f, ops, options, seconds):
        p, size = self.at[f.name], len(f.b)
        with open(p, "r+b") as o:
            for at, *v in ops:
                if at == "cut":
                    size = min(size, v[0])
                elif 0 <= at < len(f.b):
                    o.seek(at); o.write(bytes.fromhex(v[0])[:len(f.b) - at])
            o.truncate(size)
        try:
            cmd = cmd + ["-m", p] + (options if "-t" in options else options + ["-t", "1"])
            got = fuzz.run(cmd, seconds)
            return got if got[0] != "hang" else fuzz.run(cmd, 10 * seconds)     # (or only slow)
        finally:
            with open(p, "r+b") as o:
                for at, *v in ops:
                    if at != "cut" and 0 <= at < size:
                        o.seek(at); o.write(f.b[at:at + len(v[0]) // 2])
                if size < len(f.b):
                    o.truncate(size); o.seek(size); o.write(f.b[size:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=os.path.abspath)
    ap.add_argument("--run", default="", help="a program to run the engine with")
    ap.add_argument("--guard", type=os.path.abspath)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--keep")
    ap.add_argument("--replay", action="append", default=[])
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    files = [File(p) for p in a.files]
    cmd = ([a.guard] if a.guard else []) + shlex.split(a.run) + [a.bin]
    lock, count, bad = threading.Lock(), {f.name: [0, 0] for f in files}, []
    end = time.time() + a.seconds
    with tempfile.TemporaryDirectory(prefix="fuzz-asmbin-") as td:
        def one(place, f, ops, options, gb=0):
            limit = ["prlimit", "--as=%d" % (gb << 30)] if gb and not a.run else []
            rc, out, err = place.run(limit + cmd, f, ops, options, a.timeout)
            why = fuzz.judge(rc, out, err)
            if gb and not why and b"not enough memory" in err:
                why = "asks for more than %d GB" % gb
            with lock:
                count[f.name][0] += 1
                count[f.name][1] += rc == 0
                if why:
                    bad.append(why)
                    print("FAIL  %s: %s  (%s %s)" % (f.name, why, " ".join(options)[:80], json.dumps(ops)[:300]), flush=True)
                    if a.keep:
                        os.makedirs(a.keep, exist_ok=True)
                        json.dump(dict(file=f.name, why=why, ops=ops, options=options),
                                  open(os.path.join(a.keep, "asmbin-%d-%d.json" % (a.seed, len(bad))), "w"))
            return rc
        first = Place(td, files)
        for f in files:                 # as they are
            for options in PROMPTS:
                if one(first, f, [], options) != 0:
                    print("FAIL  %s: the file itself is refused" % f.name); bad.append("")
        if a.replay:
            for p in a.replay:
                for q in sorted(os.path.join(p, x) for x in os.listdir(p)) if os.path.isdir(p) else [p]:
                    c = json.load(open(q))
                    for f in files:
                        if f.name == c["file"]:
                            print("%s: status %s" % (os.path.basename(q), one(first, f, c["ops"], c["options"], c.get("within_gb", 0))))
        else:
            def worker(n):
                r, place = random.Random(a.seed * 1000 + n), Place(td, files)
                while time.time() < end:
                    f = r.choice(files)
                    one(place, f, mutate(f, r), r.choice(PROMPTS))
            ts = [threading.Thread(target=worker, args=(n,)) for n in range(a.jobs)]
            for t in ts: t.start()
            for t in ts: t.join()
    for n, (k, ran) in count.items():
        print("%s: %d files, %d of them run" % (n, k, ran))
    print("fuzz_asmbin: seed %d, %s" % (a.seed, "%d FAILED" % len(bad) if bad else "ok"))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
