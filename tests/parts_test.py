#!/usr/bin/env python3
"""parts_test.py -- a GGUF model in several files gives the bytes that it gives as one file (docs/MODELS.md, "Models in several files").

  parts_test.py --bin CMD [--bin35 CMD] | --metal CMD  [--jobs N] [--fuzz SECONDS] [--seed N]

Small models are cut the way llama.cpp's gguf-split does it (a first file with keys alone or with tensors, some files, one with the
table of n-gram rows). Their logits have to be those of the whole file. Then files are missing, swapped, cut short, from another
model, or say something else than the others: one line of error that names the file, exit status 1 or 2, never an answer.
--fuzz: bytes of the files' heads changed at random; the engine may answer or refuse, a signal is a failure.
"""
import argparse
import os
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "exact/ref"), os.path.join(HERE, "exact"), os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "../scripts")]
import models_test as M  # noqa: E402
import steps_test as S  # noqa: E402

PROMPT = [40 + (7 * i + 3 * i * i) % 200 for i in range(40)]
TABLE = "per_layer_token_embd.weight"


def key(name, t, v):
    return struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", t) + struct.pack({2: "<H", 4: "<I", 5: "<i", 6: "<f"}[t], v)


def cut(blob, table, at, says={}, align={}):
    """The files' bytes: tensors [0, at[0]), [at[0], at[1]) ... and, last, the table's file. says[i] = {key: value} instead of what is right."""
    (nk, kv), tens = S.parse(blob)
    groups = [tens[a:b] for a, b in zip([0] + list(at), list(at) + [len(tens)])]
    if table:
        groups.append(S.parse(table)[1])
    out = []
    for i, g in enumerate(groups):
        k = {"split.no": (2, i), "split.count": (2, len(groups)), "split.tensors.count": (5, sum(map(len, groups)))}
        for n, v in says.get(i, {}).items():
            k.pop(n)
            if v is not None:
                k[n] = v if isinstance(v, tuple) else (k.get(n, (2, 0))[0] if n != "split.tensors.count" else 5, v)
        own = b"".join(key(n, t, v) for n, (t, v) in k.items())
        a = align.get(i, 32)
        n = len(k)
        if a != 32:
            own += key("general.alignment", 4, a); n += 1
        head = (nk + n, kv + own) if i == 0 else (n, own)
        out.append(emit(head, g, a))
    return out


def emit(head, tens, a=32):
    if a == 32:
        return S.emit(head, tens)
    whole, off, rows = [b"GGUF" + struct.pack("<IQQ", 3, len(tens), head[0]) + head[1]], 0, []
    for name, dims, t, data in tens:
        whole.append(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off))
        off += len(data) + -len(data) % a
        rows += [data, bytes(-len(data) % a)]
    n = sum(map(len, whole))
    return b"".join(whole + [bytes(-n % a)] + rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", help="the engine (x86-64: the default build)")
    ap.add_argument("--metal", help="tie-metal instead, with models that it has kernels for")
    ap.add_argument("--bin35", help="the engine for Qwen3.5 and Qwen4 (x86-64: the qwen35 build)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--fuzz", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not a.bin and not a.metal:
        ap.error("--bin or --metal")
    refused = (1, 78) if a.metal else (1, 2)
    word = "tie-metal: " if a.metal else "error:"
    fails, asked, tmp = [], 0, tempfile.mkdtemp(prefix="parts-")

    def path(d, i, n):
        return os.path.join(tmp, d, "m-%05d-of-%05d.gguf" % (i + 1, n))

    def write(d, parts, n=None, skip=()):
        os.makedirs(os.path.join(tmp, d), exist_ok=True)
        for i, b in enumerate(parts):
            if i not in skip:
                with open(path(d, i, n or len(parts)), "wb") as f:
                    f.write(b)
        return path(d, 0, n or len(parts))

    def run(cmd, model, *more):
        out = model + ".%d.logits" % (hash(more) & 0xFFFF)
        r = subprocess.run(shlex.split(cmd) + ["-m", model, "-c", "256", "-t", "2", "-n", "3", "--ids" if a.metal else "--tokens", ",".join(map(str, PROMPT)),
                                               "--dump-logits" if a.metal else "--dump-all-logits", out, *more],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
        data = b""
        if os.path.exists(out):
            data = open(out, "rb").read()
            os.unlink(out)
        return r.returncode, r.stderr.decode(errors="replace"), data, r.stdout

    def check(name, ok, why=""):
        nonlocal asked
        asked += 1
        if not ok:
            fails.append(name)
            print("FAIL %s: %s" % (name, why), flush=True)

    two = a.metal or a.bin35 or a.bin
    wide = dict(dim=512, head_dim=256, rot=64, per=2) if a.metal else {}
    q4, q4t = M.qwen4(shape=wide)
    models = {"llama": (a.bin, M.llama(), None), "qwen3": (a.bin, M.qwen3(), None), "gemma-ple": (a.bin, M.gemma(**M.PLE), None),
              "qwen35": (two, M.qwen35(), None), "qwen4": (two, q4, q4t), "deepseek": (a.bin, *M.deepseek())} if not a.metal else {
              "qwen3": (two, M.CASES["load-q4km"]["build"](), None), "gemma-ple": (two, M.CASES["gemma4-ple"]["build"](), None), "qwen35": (two, M.CASES["qwen35-256"]["build"](), None), "qwen4": (two, q4, q4t)}

    # the same bytes
    def same(job):
        fam, mode = job
        cmd, blob, table = models[fam]
        d, n = "%s%s" % (fam, mode), len(S.parse(blob)[1])
        whole = write(d + "/whole", [blob], 1)
        extra = []
        if table:
            write(d + "/t", [table], 1)
            extra = ["--ple", path(d + "/t", 0, 1)]
        want = run(cmd, whole, mode, *extra)
        res = [(d, want[0] == 0 and len(want[2]) > 0, "the whole file: %s" % (want[:2],))]
        if not a.metal:                                     # a file of logits that can't be written: whoever compares it would compare an old one
            no = run(cmd, whole, mode, *extra, "--dump-logits", d + "/none/f")
            res.append((d + ", logits that can't be written", no[0] == 1 and "cannot open the output file of --dump-logits" in no[1], str(no[:2])))
            no = run(cmd, whole, mode, *extra, "--dump-all-logits", d + "/none/f")
            res.append((d + ", all logits that can't be written", no[0] == 1 and "cannot open the output file of --dump-logits" in no[1], str(no[:2])))
        for tag, at, align in (("two", [n // 2], {}), ("keys first", [0, n // 3, n // 2], {}), ("one each", list(range(1, n)), {}), ("a file without tensors", [n // 2, n // 2], {}),
                               ("wider steps", [n // 2], {0: 64, 1: 64, 2: 64}), ("a wider file", [n // 2], {1: 128}), ("later files wider", [0, n // 2], {1: 64, 2: 256})):
            m = write("%s/%s" % (d, tag), cut(blob, table, at, align=align))
            got = run(cmd, m, mode)
            res.append(("%s %s" % (d, tag), got[0] == 0 and got[2:] == want[2:], got[:2]))
            if table:                                       # its own --ple, and the table's file away
                got = run(cmd, m, mode, *extra)
                res.append(("%s %s, --ple" % (d, tag), got[0] == 0 and got[2:] == want[2:], got[:2]))
                os.unlink(path("%s/%s" % (d, tag), len(at) + 1, len(at) + 2))
                got = run(cmd, m, mode, *extra)
                res.append(("%s %s, --ple alone" % (d, tag), got[0] == 0 and got[2:] == want[2:], got[:2]))
                got = run(cmd, m, mode)
                res.append(("%s %s, no table" % (d, tag), got[0] in refused and "is missing" in got[1] and not got[2], got[:2]))
            shutil.rmtree(os.path.join(tmp, d, tag))
        return res

    with ThreadPoolExecutor(a.jobs) as pool:
        for r in pool.map(same, [(f, m) for f in models for m in ("--exact", "--fast")]):
            for x in r:
                check(*x)
    print("%d runs of models in several files, %d wrong" % (asked, len(fails)), flush=True)

    # damaged and mixed up
    n = len(S.parse(q4)[1])
    at = [n // 4, n // 2]
    good = cut(q4, q4t, at)
    other = cut(M.qwen4(shape=dict(wide, heads=8, kv_heads=2))[0], q4t, at)
    many = "in more than 256 files"
    first = write("d/good", good)
    cases = []

    def bad(name, parts, line, skip=(), which=0, count=None):
        write("d/" + name, parts, count, skip)
        cases.append((name, path("d/" + name, which, count or len(parts)), line))

    def put(i, b):
        return good[:i] + [b] + good[i + 1:]

    for i in range(4):
        no = "file %05d of this model" % (i + 1)
        if i:
            bad("without %d" % i, good, no + " is missing", skip=(i,))
            bad("begin with %d" % i, good, "later file of a model", which=i)
            bad("%d twice" % i, put(i, good[1 if i > 1 else 2]), no + " isn't one of its files")
        bad("empty %d" % i, put(i, b""), None if i == 0 else no + " isn't a whole GGUF file")
        bad("text %d" % i, put(i, b"not a model\n" * 9), None if i == 0 else no + ": ")
        bad("version 2 in %d" % i, put(i, good[i][:4] + b"\2" + good[i][5:]), no + ": ")
        for name, says in (("no", {"split.no": 7}), ("no number", {"split.no": None}), ("count", {"split.count": 5}), ("tensors", {"split.tensors.count": 1}),
                           ("no total", {"split.tensors.count": None}), ("total below zero", {"split.tensors.count": -1}), ("a float", {"split.no": (6, float(i))})):
            line = no + " isn't one of its files"
            if i == 0 and name in ("tensors",):
                line = " isn't one of its files"            # (which file is wrong depends on which one is right)
            bad("%s in %d" % (name, i), cut(q4, q4t, at, {i: says}), line)
        # cut inside its keys, its entries, its data
        head = 24 + len(S.parse(good[i])[0][1])
        for k, w in enumerate((8, 23, 30, head - 3, head + 5)):
            bad("cut %d in %d" % (k, i), put(i, good[i][:w]), None if i == 0 and w < (64 if a.metal else 24) else no)
        bad("half of %d" % i, put(i, good[i][:head + (len(good[i]) - head) * 2 // 3]), "error: ")
        # as many tensors, keys, letters as there can't be
        for w, name in ((8, "tensors"), (16, "keys"), (24, "letters")):
            for v in (2 ** 64 - 1, 2 ** 63, 2 ** 40):
                bad("%d %s in %d" % (v, name, i), put(i, good[i][:w] + struct.pack("<Q", v) + good[i][w + 8:]), no + ": ")
        # a place outside
        t = S.parse(good[i])[1]
        e = head + 8 + len(t[0][0]) + 4 + 8 * len(t[0][1]) + 4
        for v in (2 ** 64 - 32, 2 ** 63, len(good[i]) + 32):
            if i < 3:
                bad("place %d in %d" % (v, i), put(i, good[i][:e] + struct.pack("<Q", v) + good[i][e + 8:]), ": its data lies outside the file")
    # a tensor that would go on in the next file: the bytes between them are nobody's
    x = bytearray(good[1])
    t = S.parse(good[1])[1]
    p = 24 + len(S.parse(good[1])[0][1])
    for name, dims, _, data in t[:-1]:
        p += 8 + len(name) + 4 + 8 * len(dims) + 12
    p += 8 + len(t[-1][0]) + 4 + 8 * len(t[-1][1]) + 4
    x[p:p + 8] = struct.pack("<Q", struct.unpack_from("<Q", x, p)[0] + 32)
    bad("over the end", put(1, bytes(x)), "error: ")
    bad("another model's file", put(2, other[2]), "error: ")
    bad("too few names", good[:3], "isn't one of its files")
    bad("too many names", good + good[3:], "isn't one of its files")
    short = cut(q4, q4t, at, {i: {"split.tensors.count": n + 5} for i in range(4)})
    bad("a tensor less than they say", short, "don't have as many tensors")
    # a whole set whose model lacks a tensor: what is missing is said, not that files are (its table stands beside the rest)
    whole = S.parse(q4)
    bad("a set without a tensor", cut(S.emit(whole[0], [t for t in whole[1] if t[0] != "blk.0.ssm_out.weight"]), q4t, at), "blk.0.ssm_out.weight is missing")
    double = [S.parse(b)[1] for b in good]
    kv = lambda i: S.parse(good[i])[0]
    bad("one tensor twice", put(2, S.emit(kv(2), double[1][:1] + double[2][1:])), "error: ")
    bad("300 files", [cut(q4, q4t, at, {0: {"split.count": 300}})[0]], many, count=300)

    def refuses(c):
        name, m, line = c
        r = run(two, m, "--exact")
        ok = r[0] in refused and not r[2] and r[1].count(word) == 1 and (line if line and line != "error: " else word) in r[1]
        return name, ok, "%s, want %r" % ((r[0], r[1][-300:], len(r[2])), line)

    before = len(fails)
    with ThreadPoolExecutor(a.jobs) as pool:
        for r in pool.map(refuses, cases):
            check(*r)
    print("%d damaged or mixed-up sets, %d wrong" % (len(cases), len(fails) - before), flush=True)

    # a name of that form and one file alone; one with the word but another name
    for name, blob, f in (("alone", q4, "x-00001-of-00002.gguf"), ("alone, of one", q4, "x-00001-of-00001.gguf"), ("other name", q4, "00001-of-00002.gguf")):
        d = os.path.join(tmp, "n" + name)
        os.makedirs(d)
        with open(os.path.join(d, f), "wb") as o:
            o.write(blob)
        with open(os.path.join(d, "t"), "wb") as o:
            o.write(q4t)
        r = run(two, os.path.join(d, f), "--exact", "--ple", os.path.join(d, "t"))
        check(name, r[0] == 0 and r[2], r[:2])

    # joined to one file, the table inside: it needs no --ple, and one beside it is refused, as another reader could take the other
    head, tens = S.parse(q4)
    m, t = write("joined", [S.emit(head, tens + S.parse(q4t)[1])], 1), write("table", [q4t], 1)
    alone, both = run(two, m, "--exact"), run(two, m, "--exact", "--ple", t)
    check("joined", alone[0] == 0 and alone[2:] == run(two, write("apart", [q4], 1), "--exact", "--ple", t)[2:], alone[:2])
    check("joined, and --ple", both[0] in refused and not both[2] and ("leave --ple out" in both[1] or a.metal and "belongs into one of them" in both[1]), both[:2])

    if a.fuzz:
        rnd, end, tried, answers = random.Random(a.seed), time.time() + a.fuzz, 0, 0

        def one(seed):
            r = random.Random(seed)
            i = r.randrange(4)
            b = bytearray(good[i])
            top = 24 + len(S.parse(good[i])[0][1]) + 80 * len(S.parse(good[i])[1])
            lo = r.choice((0, max(0, top - 80 * len(S.parse(good[i])[1]) - 120))) if i == 0 else 0
            for _ in range(r.choice((1, 1, 2, 5))):
                w = r.randrange(lo, min(top, len(b)))
                if r.random() < .5:
                    b[w] ^= 1 << r.randrange(8)
                else:
                    b[w:w + 8] = struct.pack("<Q", r.choice((0, 1, 31, 32, 2 ** 31, 2 ** 32 - 1, 2 ** 40, 2 ** 63, 2 ** 64 - 1, len(b), r.getrandbits(64))))
            if r.random() < .1:
                b = b[:r.randrange(len(b))]
            d = "f%d" % seed
            m = write(d, put(i, bytes(b)))
            x = run(two, m, "--exact")
            keep = x[0] not in (0, *refused)
            if not keep:
                shutil.rmtree(os.path.join(tmp, d))
            return seed, i, x[0], x[1][-200:]
        with ThreadPoolExecutor(a.jobs) as pool:
            while time.time() < end:
                for seed, i, code, err in pool.map(one, [rnd.getrandbits(48) for _ in range(a.jobs * 8)]):
                    tried += 1
                    answers += code == 0
                    check("fuzz %d, file %d" % (seed, i + 1), code in (0, *refused), "exit %s %s" % (code, err))
        print("%d changed at random (seed %d), %d of them still answer" % (tried, a.seed, answers), flush=True)
    if not fails:
        shutil.rmtree(tmp)
    else:
        print("the files stay in", tmp, first)
    print("parts_test: %d checks, %d wrong" % (asked, len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
