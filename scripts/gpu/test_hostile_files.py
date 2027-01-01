#!/usr/bin/env python3
"""test_hostile_files.py [--gpu TIE_GPU] [--trace TIEOPS] [--nv] [--metal TIE_METAL] [--seconds N] [--seed N] FILE.gguf ...

A model file is hostile: the GPU engines on generated files that contradict themselves, without a GPU (but for Metal).

  --gpu      the GPU containers' engine and, the same objects, the no-OS images': built with the null family, which gives
             the GPU's memory from the host's and runs no kernel (scripts/gpu/vfio.sh null; scripts/gpu/null_linux.sh
             makes it an ordinary program: no hugepage, no root), under scripts/guard_run.c
  --trace    tieops on the tracing driver (scripts/gpu/trace/link.sh ops), the same runtime for the families that the null
             one has no kernels for (experts, gpt-oss, Qwen4): a prompt of 20 tokens and a decode step are recorded.  --drafts:
             with the layer that Qwen4 drafts with, which the files need then
  --nv       tie-nv (gpu/arm64), built here, against the model of a DGX Spark's driver (gpu/spark/tests/spark_model.py)
  --metal    tie-metal, on a Mac with an Apple GPU

From every FILE: the file itself, which the engine has to take; every tensor of its first two layers with other rows and
row lengths, which it has to refuse; damage in the header, which it has to refuse; every number among its keys with other
values, which it may refuse or run. What it must never do: die of a signal, hang, or print a control character out of the
file. --seconds: then changes at random (scripts/fuzz_gguf.py's), for that long.
"""
import argparse
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, *p.split("/")) for p in ("scripts", "gpu/arm64/tests")]
import fuzz_gguf as fuzz    # noqa: E402

UNREAD = ("rope_factors_long.weight",)              # tensors no engine reads
S = lambda b: (struct.pack("<IQ", 8, len(b)) + b).hex()


OWN_HEAD = b"a Gemma 4 file with an LM head of its own (output.weight)"
HANGS = 900     # seconds: a file takes some, and on a machine with much else to do some minutes


def cases(g):
    """(what, changes, has to be refused: a text, for that reason)"""
    yield "as it is", [], False
    a, seen = g.arch + ".", set()
    for n, d, t, _ in g.tn:
        layer = re.match(r"blk\.(\d+)\.", n)
        if layer and int(layer.group(1)) > 1 or "nextn" in n:
            continue
        k, rows = d[0], d[1:]
        block = fuzz.TYPES[t][0] if t != 0 else 32
        other = [[k + block] + rows, [2 * k] + rows]
        if len(rows):
            other += [[k, 2 * rows[0]] + rows[1:], [k, max(1, rows[0] - 1)] + rows[1:], [k, rows[0] + 1] + rows[1:]]
        for o in other:
            yield "%s %s" % (n, o), [["tdims", n, o], ["again"]], n not in UNREAD or None
    eh = next((n for n, *_ in g.tn if n.endswith(".nextn.eh_proj.weight")), None)
    for n, d, t, _ in g.tn if eh else ():               # the layer that Qwen4 drafts with: without it, or with another
        if n.startswith(eh.split("nextn")[0]):          # shape of it, the engine may refuse, run, or run without drafts
            yield "no " + n, [["tdel", n]], None
            block = fuzz.TYPES[t][0] if t != 0 else 32
            for o in [[d[0] + block] + d[1:], [2 * d[0]] + d[1:], [block] + d[1:]] + [[d[0], x] + d[2:] for x in (2 * d[1], d[1] + 1, d[1] - 1, 1) if x] if len(d) > 1 else [[2 * d[0]], [32]]:
                yield "%s %s" % (n, o), [["tdims", n, o], ["again"]], None
            for x in (0, 1, 8, 12, 14, 30):
                if x != t:
                    yield "%s of type %d" % (n, x), [["ttype", n, x], ["again"]], None
    big = next(x for x in g.tn if len(x[1]) == 2 and x[0].startswith("blk.0.") and x[1][0] >= 256)
    norm = next(x for x in g.tn if x[0].startswith("blk.0.") and len(x[1]) == 1)
    yield "a row of 2^25 floats", [["tdims", norm[0], [1 << 25]], ["again"]], True
    yield "a tensor of no dimensions", [["tdims", norm[0], []]], True
    yield "a tensor of 5 dimensions", [["tdims", norm[0], norm[1] + [1] * 4]], True
    yield "rows of 2^40, none of them", [["tdims", big[0], [1 << 40, 0]]], True
    yield "dimensions whose product is 0 in 64 bits", [["tdims", big[0], [big[1][0], 1 << 32, 1 << 32]]], True
    yield "a tensor past the end", [["toff", big[0], 1 << 40]], True
    yield "a tensor that begins at no multiple of 16", [["toff", norm[0], norm[3] + 4]], True
    yield "a tensor whose end is past 2^64", [["toff", big[0], (1 << 64) - 32]], True
    end = len(g.b) - g.data
    for t in sorted({x[2] for x in g.tn}):              # each type's size has to be known where the file's end is checked
        n, d, _, _ = next(x for x in g.tn if x[2] == t)
        yield "a tensor of type %d with its last bytes past the end" % t, [["toff", n, (end - fuzz.size(d, t)) // 32 * 32 + 32]], True
    yield "a tensor cut off", [["cut", 4096]], True
    yield "half a file", [["cut", len(g.b) // 2]], True
    yield "an end inside the header", [["cut", len(g.b) - g.data // 2]], True
    for n in (0, 3, 1 << 31):
        yield "general.alignment %d" % n, [["raw", "general.alignment", struct.pack("<II", 4, n).hex()]], True
    yield "general.alignment of 64 bits", [["raw", "general.alignment", struct.pack("<IQ", 10, 1 << 40).hex()]], None
    for n in (1 << 20, 1 << 32, (1 << 64) - 1, (1 << 64) - 24):
        yield "%d keys" % n, [["nk", n]], True
        yield "%d tensors" % n, [["nt", n]], True
        yield "a string of %d bytes" % n, [["raw", "general.name", struct.pack("<IQ", 8, n).hex() + "41"]], True
        yield "an array of %d numbers" % n, [["raw", "general.name", struct.pack("<IIQ", 9, 10, n).hex()]], True
        yield "an array of %d strings" % n, [["raw", "general.name", struct.pack("<IIQ", 9, 8, n).hex()]], True
    yield "an array of arrays", [["raw", "general.name", struct.pack("<IIQIQ", 9, 9, 1, 4, 0).hex()]], True
    yield "a name of control characters", [["raw", "general.name", S(b"\x1b[2J\x07\n\x9b31m\"\\x")]], None
    for what in (b"\x1b[2J\x07", b"llama"):              # an architecture that no engine has, or not the one of these keys
        if what.decode() != g.arch:
            yield "the architecture %r" % what, [["raw", "general.architecture", S(what)]], None
    yield "fewer tokens than the embedding has rows", [["short", "tokenizer.ggml.tokens", len(g.tokens) - 1], ["short", "tokenizer.ggml.token_type", len(g.tokens) - 1]], True
    for k in ("embedding_length", "feed_forward_length", "expert_feed_forward_length"):    # tensors that fit the keys, in rows
        for n in (32, 96):                                                                 # that no 64 divides
            if any(x == a + k and v[:4] == b"\4\0\0\0" for x, v in g.kv):
                yield "%s = %d, the tensors too" % (k, n), [["num", a + k, n], ["fit"], ["again"]], None
    for n in (1, 2):                                    # a hybrid's first layers have no cache; wide: little room is left
        yield "%d layers, embedding_length = 2048" % n, [["num", a + "block_count", n], ["num", a + "embedding_length", 2048], ["fit"], ["again"]], None
    yield "a context of 0", [["num", a + "context_length", 0]], None
    if g.arch == "gemma4":                              # the embedding is its head: another in the file is refused, not left out
        for n, t in (("output.weight", None), ("output.weight", 8)):
            yield "an LM head of its own%s" % ("" if t is None else " of type %d" % t), [["tadd", n, "token_embd.weight"]] + ([] if t is None else [["ttype", n, t], ["again"]]), OWN_HEAD
    if g.arch == "qwen4exp":
        voc = next(v for k, v in g.kv if k == a + "ple.head_vocab_sizes")
        yield "a head of the table past its end", [["elem", a + "ple.head_offsets", 1, 1 << 30]], True
        yield "a head of the table with no rows", [["elem", a + "ple.head_vocab_sizes", (len(voc) - 16) // 8 - 1, 0]], True
    for k, v in g.kv:
        if k.startswith(a) and v[:4] in (b"\4\0\0\0", b"\5\0\0\0") and k not in seen:
            seen.add(k)
            x, = struct.unpack_from("<I", v, 4)
            for y in sorted({0, 1, 2 * x, x + 1, 3 * x, 257, 512, 1 << 20, 0x7FFFFFFF, 0xFFFFFFFF} - {x}):
                yield "%s = %d" % (k[len(a):], y), [["num", k, y]], None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=os.path.abspath)
    ap.add_argument("--trace", type=os.path.abspath)
    ap.add_argument("--drafts", action="store_true")
    ap.add_argument("--nv", action="store_true")
    ap.add_argument("--metal", type=os.path.abspath)
    ap.add_argument("--guard", type=os.path.abspath)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", help="a folder for the changes that failed (scripts/fuzz_gguf.py's cases)")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    every = [fuzz.Gguf(f) for f in a.files]
    files, tables = [g for g in every if g.arch], [g for g in every if not g.arch]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="hostile-") as td:
        file, table, place = os.path.join(td, "m.gguf"), None, {}
        if tables:                                      # Qwen4's second file, as it is
            table = os.path.join(td, "table.gguf")
            fuzz.apply(tables[0], [], table)
        guard = [a.guard] if a.guard else []
        engines = []
        if a.gpu:
            def gpu(g, mode):
                env = dict(os.environ, TIE_FAST="t") if mode == "--fast" else dict(os.environ, TIE_EXACT="t")
                rc, out, err = fuzz.run(guard + [a.gpu, "-m", file] + (["--ple", table] if g.arch == "qwen4exp" and table else []) +
                                        ["-c", "auto", "-t", "1", "--worker"], HANGS, env)
                return rc, err, b"tie-gpu: READY" in err
            engines += [("tie-gpu, fast", lambda g: gpu(g, "--fast"), None), ("tie-gpu, exact", lambda g: gpu(g, "--exact"), None)]
        if a.trace:
            ids = os.path.join(td, "ids")
            open(ids, "w").write(",".join(map(str, range(1, 21))))

            def trace(g, mode, draft={}):
                env = dict(os.environ, TIE_MAX_SEQ="1024", **draft, **{"TIE_FAST" if mode == "--fast" else "TIE_EXACT": "t"}, **({"TIE_PLE_PATH": table} if table and g.arch == "qwen4exp" else {}))
                rc, out, err = fuzz.run(guard + [a.trace, file, "ids", ids, "2"], HANGS, env, td)
                return rc, err, rc == 0
            if a.drafts:
                engines += [("tieops, drafting, " + m[2:], lambda g, m=m: trace(g, m, {"TIE_DRAFT": "1"}), "draft") for m in ("--fast", "--exact")]
            else:
                engines += [("tieops, " + m[2:], lambda g, m=m: trace(g, m), None) for m in ("--fast", "--exact")]
        if a.nv:
            import engine_test as nv
            program, image = nv.build(os.path.join(td, "nv"))

            def spark(g):
                try:
                    rc, out, _ = nv.engine(program, nv.Gpu(image), file, [5, 6, 7], 1, 256, td, HANGS)
                except subprocess.TimeoutExpired:
                    return "hang", b"", False
                return rc, out if isinstance(out, bytes) else out.encode("latin1", "replace"), rc == 0
            engines.append(("tie-nv", spark, ("qwen3", "qwen35")))
        if a.metal:
            def metal(g, mode):
                rc, out, err = fuzz.run([a.metal, "-m", file, "-c", "256", mode, "--ids", "5,6,7", "-n", "2"] +
                                        (["--ple", table] if g.arch == "qwen4exp" and table else []), HANGS)
                return rc, err, rc == 0
            engines += [("tie-metal, " + m[2:], lambda g, m=m: metal(g, m), ("qwen3", "qwen35", "qwen35moe", "qwen4exp")) for m in ("--fast", "--exact")]
        for name, run, archs in engines:
            for g in files:
                if archs == "draft":
                    fuzz.apply(g, [], file, place)
                    if b"drafting with the model's own layer" not in run(g)[1]:
                        print("FAIL  %s, %s: it doesn't draft" % (name, g.name)); bad += 1
                few = bool(archs) and archs != "draft" and g.arch not in archs      # the file itself, and what has a reason of its own
                if few and not any(isinstance(c[2], bytes) for c in cases(g)):
                    continue
                n, refused, taken, runs = 0, 0, 0, True

                def one(what, ops, must):
                    nonlocal bad, n, refused, taken
                    fuzz.apply(g, ops, file, place)
                    rc, err, up = run(g)
                    why = fuzz.judge(rc, b"", b"error\n" + err)
                    if not why and must and up:
                        why = "taken"
                    if not why and isinstance(must, bytes) and must not in err:
                        why = "refused, but not with %r: %s" % (must.decode(), err.decode("latin1").rstrip("\n").split("\n")[-1][:200])
                    if not why and must is False and not up:
                        why = "refused: %s" % err.decode("latin1").rstrip("\n").split("\n")[-1][:300]
                    n += 1; taken += up; refused += not up
                    if why or a.v:
                        print("%s  %s, %s, %s: %s" % ("FAIL" if why else "ok  ", name, g.name, what, why or err.decode("latin1").rstrip("\n").split("\n")[-1][:200]), flush=True)
                    if why:
                        bad += 1
                        if a.keep:
                            import json
                            os.makedirs(a.keep, exist_ok=True)
                            json.dump(dict(file=g.name, arch=g.arch, why=why, engine=name, ops=ops, options=[]), open(os.path.join(a.keep, "gpu-%s-%d.json" % (g.name[:-5], bad)), "w"))
                if name.startswith(("tie-nv", "tie-metal")) and not few:        # (gpu/metal/gguf.s, the reader of both)
                    one("a key twice", [["dup", "general.name"]], True)
                    one("a list of tokens twice", [["dup", "tokenizer.ggml.tokens"]], True)
                for c in cases(g):
                    if few and c[2] is not False and not isinstance(c[2], bytes):
                        continue
                    if c[2] is False:
                        fuzz.apply(g, [], file, place)
                        no = run(g)[1]
                        if name.startswith("tie") and "nv" not in name and "metal" not in name and re.search(b"no kernel|no graph program|has not run on (a card|this GPU)", no):
                            print("      %s does not run %s: only that it refuses the others too" % (name, g.name)); runs = False; continue
                    one(*(c if runs or not isinstance(c[2], bytes) else (c[0], c[1], True)))
                rnd, end = random.Random(a.seed), time.time() + a.seconds / max(1, len(files) * len(engines))
                while time.time() < end:
                    try:
                        one("at random", fuzz.mutate(g, rnd), None)
                    except (struct.error, OverflowError, OSError):
                        place.clear()
                print("%s  %s, %s: %d files, %d refused, %d taken" % ("ok  " if not bad else "    ", name, g.name, n, refused, taken), flush=True)
    print("test_hostile_files: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
