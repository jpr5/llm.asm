#!/usr/bin/env python3
"""test_model_shapes.py TIEOPS TIE_GPU -- Gemma 4 files whose numbers are each allowed and don't fit together, without a GPU: TIEOPS and
TIE_GPU are linked against the tracing NVRM (scripts/gpu/trace/link.sh ops with TRACE_DATA=1, by which replay.py knows the kernels, and gpu86
with TRACE_FB_MB=60000: an A10G with room for large chunks).

  shared  layers at the end read the caches of others.  Their KV heads are the file's largest number, where they have no matrix of their
          own, and that may be more than the layer has whose caches they read: refused.  The same file with one number for all: taken
  tiles   experts in tiles of 128 rows, the last one half empty, with rows so long that the empty half's mark is a place in them:
          they come in tiles of 64 then.  (The matrix back has 6,400 rows of 192 values: whole tiles of 128)
  sums    the feed-forward widths of more entries than layers add up to more than the buffers take: refused
  ends    experts so wide that a prompt's whole chunk has no kernel for its lists, while the branch beside them is recorded: the engine finds
          it out before it is ready (prompt_check.inc) and reads prompts in shorter ones; the launches of the request behind a long one get
          the addresses that they get in a worker of its own"""
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "aarch64", "tests"), os.path.join(ROOT, "gpu", "vfio")]
import gemma_test as gt  # noqa: E402
import gen_gguf as g  # noqa: E402

bad = 0


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "  " + str(info)[-400:]), flush=True)


class Any:
    """equal to each of these names (gemma_test.build's drop_tensor)"""
    def __init__(self, *names):
        self.names = names

    def __eq__(self, name):
        return name in self.names


def write(path, made):
    """a file of build(blank=True): the matrices are zeros and holes"""
    head, vectors, size = made
    with open(path, "wb") as f:
        f.write(head)
        for at, b in vectors:
            f.seek(at)
            f.write(b)
        f.truncate(size)


def small(kvs, blank=True, **kw):
    v, m = gt.vocabulary()
    kw.setdefault("hidden", (512, 512, 512, 1024, 1024))
    return gt.build(np.random.default_rng(12), dim=256, pattern=(1, 1, 0, 1, 0), heads=8, kvs=kvs, hds=256, kvg=1, hdg=512, window=6,
                    no_v_global=False, vocab=v, merges=m, ple=256, shared=2, blank=blank, types={"ple_proj": g.T_Q8_0},
                    drop_tensor=Any(*("blk.%d.attn_%s.weight" % (l, x) for l in (3, 4) for x in ("k", "v", "k_norm"))), **kw)


def more_widths():
    """13 feed-forward widths for 5 layers: each is 768, and what is left of their sum for the three layers that have caches is 2,816, which
    is their matrices' own width"""
    head, vectors, size = small(1, hidden=(2816, 2816, 2816, 768, 768))
    key = g.s(b"gemma4.feed_forward_length") + struct.pack("<II", 9, 4)
    at = head.index(key) + len(key)
    head = head[:at] + struct.pack("<Q13I", 13, *[768] * 13) + head[at + 8 + 20:]       # (32 bytes more: the data stays aligned)
    return head, [(n + 32, b) for n, b in vectors], size + 32


def wide():
    v, m = gt.vocabulary()
    types = {k: g.T_Q4_K for k in ("emb", "q", "k", "v", "o", "gate", "up", "gu_exps")}
    return gt.build(np.random.default_rng(5), dim=2816, hidden=1024, pattern=(1, 0), heads=16, kvs=8, hds=256, kvg=2, hdg=512, window=1024,
                    vocab=v, merges=m, types=types, moe=(16, 16, 2048), blank=True)


def experts(dim):
    import nemotron_test as nm
    rng = np.random.default_rng(3)
    return nm.build(rng, nm.vocabulary(rng), moe=True, dim=dim, pattern="MFAF", heads=16, kvh=1, hd=128, H=8, P=64, N=128, G=8, E=16, K=6, F=192, Fsh=384,
                    types=dict.fromkeys(("emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh", "up_exps", "down_exps"), g.T_Q8_0))


def starts(tie, d, name, n=3):
    with open(d + "/ids", "w") as f:
        f.write(",".join(str(5 + i) for i in range(n)))
    r = subprocess.run([tie, name, "ids", "ids", "1"], cwd=d, env=dict(os.environ, TIE_FAST="t", TIE_MAX_SEQ="64"), capture_output=True, text=True)
    return r.returncode == 0, r.stderr


def launches(gpu, d, prompts):
    """the worker's frames for prompts one after the other, and the last one's launches: (code, arguments)"""
    out = d + "/trace.bin"
    p = subprocess.Popen([gpu, "-m", "wide.gguf", "-c", "4096", "-t", "1", "--fast", "--slots", "1", "--worker"], cwd=d, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read():
        h = p.stdout.read(8)
        if len(h) < 8:
            raise SystemExit("test_model_shapes: the worker ended: " + p.stderr.read().decode(errors="replace")[-600:])
        n, _, t, _ = struct.unpack("<IBBH", h)
        return t, p.stdout.read(n)
    t, _ = read()
    ends, at = [], 0
    for n in prompts:
        at = os.path.getsize(out)
        body = struct.pack("<IIffQII", 1 | 4, 1, 0.0, 0.95, 1, 1, 0) + struct.pack("<II", 1, n) + struct.pack("<%dI" % n, *(5 + i % 200 for i in range(n)))
        p.stdin.write(struct.pack("<IBBH", len(body), 1, 1, 0) + body)
        p.stdin.flush()
        while True:
            t, b = read()
            if t in (0x83, 0x84):
                ends.append("error" if t == 0x84 else "done")
                break
    p.stdin.close()
    p.wait(60)
    b, runs = open(out, "rb").read(), []
    while at < len(b):
        if b[at:at + 1] == b"L":
            runs.append((struct.unpack_from("<Q", b, at + 16 + 192)[0] & (1 << 49) - 1, b[at + 16 + 256 + 0x160:at + 16 + 256 + 0x260]))
            at += 16 + 1024
        else:
            at += 32 + (4 * struct.unpack_from("<Q", b, at + 8)[0] if b[at:at + 1] == b"S" else 0)
    return ends, runs


def main():
    if sys.argv[1] == "--write":            # the file with shared caches whose numbers fit, for tests/readers/run.py --edges
        with open(sys.argv[2], "wb") as f:
            f.write(small(1, False))
        return 0
    tie, gpu = (os.path.abspath(x) for x in sys.argv[1:3])
    with tempfile.TemporaryDirectory() as d:
        write(d + "/same.gguf", small(1))
        write(d + "/shared.gguf", small(4))
        ok, said = starts(tie, d, "same.gguf")
        check("shared caches, one number of heads: starts", ok, said)
        ok, said = starts(tie, d, "shared.gguf")
        check("shared caches, a reader with more heads than their owner: refused", not ok, "it starts")
        write(d + "/widths.gguf", small(1, hidden=(2816, 2816, 2816, 2816, 2816)))
        ok, said = starts(tie, d, "widths.gguf")
        check("feed-forward widths, one for all layers: starts", ok, said)
        write(d + "/widths.gguf", more_widths())
        ok, said = starts(tie, d, "widths.gguf")
        check("more feed-forward widths than layers, whose sum gives more than the largest: refused", not ok, "it starts")
        for dim, whole in ((6336, True), (6400, False)):
            with open(d + "/experts.gguf", "wb") as f:
                f.write(experts(dim))
            ok, said = starts(tie, d, "experts.gguf", 40)
            r = subprocess.run([sys.executable, ROOT + "/scripts/gpu/xemu/replay.py", tie, d + "/trace.bin", "--names"], capture_output=True, text=True)
            tiles = sorted({x.split()[0] for x in r.stdout.splitlines() if re.match("(ma_)?k_(gm_tile_|x_g[swm]_|x_gl_)", x)})
            check("192 rows of %d values an expert: in tiles of %d" % (dim, 128 if whole else 64), ok and any("k_gm_tile_" in x for x in tiles)
                  and any("k_x_gs_" in x for x in tiles) != whole, said if not ok else tiles or r.stdout + r.stderr)
        write(d + "/wide.gguf", wide())
        alone, want = launches(gpu, d, [300])
        both, got = launches(gpu, d, [1500, 300])
        check("a prompt is read in chunks that have their kernels, and the next one is answered", (alone, both) == (["done"], ["done", "done"]), (alone, both))
        other = [(n, i) for n, (a, b) in enumerate(zip(want, got)) for i in range(0, 256, 4) if a[1][i:i + 4] != b[1][i:i + 4]]
        check("its launches are those of a worker of its own (%d)" % len(want), len(want) > 10 and len(want) == len(got) and not other, (len(want), len(got), other[:12]))
    print("test_model_shapes: " + ("FAILED" if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
