#!/usr/bin/env python3
"""widths_test.py -- a matrix's rows are at most 32768 numbers long, also where their length is a product of two of the file's numbers.

  widths_test.py --bin CMD [--bin35 CMD] [--run "PREFIX"] [--big]

Every buffer for one row, in the loaders and in the kernels, has room for 32768 numbers. The widths that a file names are held to
that one by one, so what is tried here are the products: Gemma's per-layer embeddings (layers x width), Qwen4's streams (streams x
width). A longer row has to be refused with a line that names the tensor, before anything is read into a buffer; one of just 32768
has to run. Then the longest rows that a file may ask for in the experts, which the x86-64 engines with AVX-512 VNNI put into groups
of 16: the same answer as with the kernels that don't. A file with per-layer embeddings and experts together is refused. And a worker's
CHAT segment that comes when the prompt is nearly full: refused, and the next request is answered as before.  And heads of every width that
an engine takes, up to where it reads token by token: a prompt in chunks gives the logits that it gives one token at a time.
And how many experts a file may have, how many of them a token may take and how wide they may be, in every family that has any
(shared/model_rules.inc), how wide the mixer of a Mamba-2 layer, and how many tokens a row of Qwen4's indexer: a file with the most of it runs, one with a step more is refused.
The same for what several of a file's numbers share (EDGES), and for a whole vocabulary. That both CPUs' loaders compare the same numbers with
the same limits, tests/security/rules/two_loaders.py reads in their sources.
The first files are zeros but for the vectors, so they take no room on the disk. --big: Qwen4's too, 2 GB of zeros.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
from functools import partial
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../gate")]
import gemma_test  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf  # noqa: E402
import gptoss_test  # noqa: E402
import models_test as M  # noqa: E402
import refusal  # noqa: E402
import worker_test as W  # noqa: E402

LONG, BOTH = "has rows of more than 32768 numbers", "per-layer embeddings and experts"
LIST_END = 0        # where the list of tensors of the last file ended (parse)
SIZE = {G.T_Q8_0: (32, 34), G.T_F32: (1, 4), gen_qwen4_gguf.T_BF16: (1, 2), gen_qwen4_gguf.T_F16: (1, 2)}


def gemma(path, mark=None, **kw):
    """a file of zeros but for its vectors; mark: this tensor's rows are ones (F32), so that a row in a wrong place is seen"""
    vocab, _ = gemma_test.vocabulary(269)
    kw = dict(dict(dim=32, heads=1, hidden=32, pattern=(1, 0), kvs=1, kvg=1, hds=32, hdg=32, ctx=64, no_v_global=False,
                   vocab=[*vocab, ("\n\n", 1)], merges=["\n \n"]), **kw)
    head, vectors, size = gemma_test.build(np.random.default_rng(3), blank=True, **kw)
    with open(path, "wb") as f:
        f.write(head)
        for at, b in vectors:
            f.seek(at)
            f.write(b)
        f.truncate(size)
        if mark:
            at, n = place(head, mark)
            ones = np.ones(1 << 20, "<f4").tobytes()
            f.seek(at)
            while n > 0:
                n -= f.write(ones[:n])


def place(head, name):
    """where a tensor of F32 is in the file, and its bytes"""
    (_, _), tens = parse(head)
    dims, off, data = tens[name]
    return data + off, 4 * int(np.prod(dims))


def parse(b):
    """the tensors of a GGUF file's head: {name: (dims, offset, where the data begins)}"""
    at = 8
    nt, nk = struct.unpack_from("<QQ", b, at)
    at += 16
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def text(at):
        n, = struct.unpack_from("<Q", b, at)
        return bytes(b[at + 8:at + 8 + n]).decode(), at + 8 + n

    def value(t, at):
        if t == 8:
            return text(at)[1]
        if t != 9:
            return at + size[t]
        et, n = struct.unpack_from("<IQ", b, at)
        at += 12
        if et != 8:
            return at + n * size[et]
        for _ in range(n):
            at = text(at)[1]
        return at
    for _ in range(nk):
        _, at = text(at)
        t, = struct.unpack_from("<I", b, at)
        at = value(t, at + 4)
    out = {}
    for _ in range(nt):
        name, at = text(at)
        nd, = struct.unpack_from("<I", b, at)
        dims = struct.unpack_from("<%dQ" % nd, b, at + 4)
        _, off = struct.unpack_from("<IQ", b, at + 4 + 8 * nd)
        at += 16 + 8 * nd
        out[name] = (dims, off)
    data = (at + 31) // 32 * 32
    global LIST_END
    LIST_END = at
    return (nk, nt), {k: v + (data,) for k, v in out.items()}


def qwen4(folder, name, **shape):
    """a Qwen4 file of zeros but for its vectors, and its table"""
    made = {}

    def sparse(keys, nkeys, tens, rng, fill):
        infos, at, parts = b"", 0, []
        for tn, t, dims in tens:
            at = (at + 31) // 32 * 32
            w, n = SIZE[t]
            size = int(np.prod([int(d) for d in dims])) // w * n
            if len(dims) == 1:
                parts.append((at, fill(tn, t, dims)))
            infos += G.s(tn.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, at)
            at += size
        head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), nkeys) + keys + infos
        head += b"\0" * (-len(head) % 32)
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(head)
            for p, b in parts:
                f.seek(len(head) + p)
                f.write(b)
            f.truncate(len(head) + at)
        made["path"] = path
        return b""
    was, gen_qwen4_gguf.gguf = gen_qwen4_gguf.gguf, sparse
    try:
        _, rows, width = gen_qwen4_gguf.build(np.random.default_rng(5), M.template("qwen4"), G.vocabulary(np.random.default_rng(11), q35=True), **shape)
    finally:
        gen_qwen4_gguf.gguf = was
    with open(made["path"] + ".ple", "wb") as f:
        f.write(gen_qwen4_gguf.build_ple(np.random.default_rng(6), rows, width, G.T_Q8_0))
    return made["path"]


def experts(family):
    """a file of the family with so many experts, so many a token, so wide"""
    return {"qwen3.6": lambda e, k, f: M.qwen_moe("qwen36", E=e, used=k, F=f),
            "qwen3-moe": lambda e, k, f: M.qwen_moe("qwen3", q3m=True, E=e, used=k, F=f),
            "qwen3-next": lambda e, k, f: M.qwen_moe("qwen3next", nxt=True, shg=G.T_F16, E=e, used=k, F=f),
            "qwen4": lambda e, k, f: M.qwen4(dict(E=e, used=k, F=f)),
            "gpt-oss": lambda e, k, f: gptoss_test.build(M.rng(7), layers=2, experts=e, used=k, ffn=f),
            "gemma4": lambda e, k, f: M.gemma(hidden=160, moe=(e, k, f)),
            "nemotron": lambda e, k, f: M.nemotron(moe=True, E=e, K=k, F=f),
            "inkling": lambda e, k, f: M.inkling(experts=e, used=k, ffn=f)}[family]


# the most experts, the most a token, the widest, and a step of the width: shared/model_rules.inc's limits
MOST = {"qwen3.6": (512, 16, 2048, 256), "qwen3-moe": (512, 16, 2048, 256), "qwen3-next": (512, 16, 2048, 256), "qwen4": (512, 16, 2048, 256),
        "gpt-oss": (256, 16, 4096, 32), "gemma4": (256, 16, 16384, 32), "nemotron": (512, 16, 2048, 32), "inkling": (512, 32, 4096, 64)}


def tokens(n):
    """a llama file of so many tokens; the most of them stand for nothing"""
    texts, types, merges = M.G.arch_vocabulary(M.rng(), "llama", 1024)
    return M.G.build_arch(M.rng(), vocab=(list(texts) + [b"<|unused %d|>" % i for i in range(n - len(texts))], list(types) + [5] * (n - len(texts)), merges), shape=(32, 32, 1, 1, 1, 32))


# The limits that several of a file's numbers share, and those of a whole list: a file that has just as much, and one that has a step more.
# (what one number by itself may be at most, tests/readers finds: a ladder of values for every key)
EDGE = {"tokens": tokens, "qwen3": M.qwen3, "qwen4": lambda **kw: M.qwen4(kw), "deepseek": M.deepseek, "gemma4": M.gemma, "gpt-oss": lambda **kw: gptoss_test.build(M.rng(7), layers=2, **kw),
        "inkling": M.inkling}
EDGES = [
    ("tokens", "the vocabulary", dict(n=(1 << 20) - 1), dict(n=1 << 20)),
    ("qwen3", "heads x their width", dict(shape=(64, 96, 1, 32, 1, 1024)), dict(shape=(64, 96, 1, 33, 1, 1024))),
    ("gemma4", "heads x their width", dict(heads=64, hds=512, hdg=512), dict(heads=66, hds=512, hdg=512)),
    ("gpt-oss", "heads x their width", dict(heads=128, hd=256), dict(heads=130, hd=256)),
    ("deepseek", "heads x their width", dict(heads=64, hd=512), dict(heads=68, hd=512)),
    ("deepseek", "the output's groups x their rank", dict(groups=8, orank=4096), dict(groups=8, orank=4128)),
    ("deepseek", "the n-gram rows of a token", dict(ngram=5, per=8, engram=(1,)), dict(ngram=4, per=11, engram=(1,))),
    ("qwen4", "streams", dict(hc=8, dim=64, per=1), dict(hc=9, dim=64, per=1)),
    ("qwen4", "the streams' rank", dict(lr=4096, hk=16, hv=16), dict(lr=4128, hk=16, hv=16)),
    ("qwen4", "the longest n-gram", dict(ngram=8, per=1, dim=224), dict(ngram=9, per=1, dim=256)),
    ("qwen4", "the n-gram rows of a token", dict(ngram=5, per=8, dim=1024, hk=16, hv=16), dict(ngram=4, per=11, dim=1056, hk=16, hv=16)),
    ("inkling", "visits of layers", dict(passes=31), dict(passes=32)),
    ("inkling", "states of the blocks", dict(layers=40, block=1, core=(10, 29), passes=2), dict(layers=40, block=1, core=(10, 30), passes=2)),
    ("inkling", "a table of distances", dict(nrel=64, extent=32768), dict(nrel=64, extent=32769)),
]


def long_texts(path):
    """a file whose tokens have more bytes together than 32 bits count: the most of them are a megabyte of zeros, which takes no room on the disk"""
    size, many = 1 << 20, (1 << 12) + 1
    marks = [b"<|long %d|>" % i for i in range(many)]
    texts, types, merges = M.G.arch_vocabulary(M.rng(), "llama", 1024)
    blob = M.G.build_arch(M.rng(), vocab=(list(texts) + marks, list(types) + [3] * many, merges), shape=(32, 32, 1, 1, 1, 32))
    at, last = blob.index(struct.pack("<Q", len(marks[0])) + marks[0]), struct.pack("<Q", len(marks[-1])) + marks[-1]
    rest = blob[blob.index(last) + len(last):]
    with open(path, "wb") as f:
        f.write(blob[:at])
        for _ in marks:
            f.write(struct.pack("<Q", size))
            f.seek(size, 1)
        f.write(rest)


def limits(cmd, cmd35, tmp, wrong):
    """-> files tried"""
    tried = []                                      # (each file is made when its turn comes: all of them together are 13 GB)
    for family, (e, k, f, step) in MOST.items():
        make, c = experts(family), cmd35 if family.startswith("qwen") else cmd
        tried += [(c, "%s, %d experts, %d a token, %d wide" % (family, *x), partial(make, *x), fits) for x, fits in (
            ((e, 1, step), True), ((k, k, f), True), ((e + 1, 1, step), False), ((k + 1, k + 1, step), False), ((2, 1, f + step), False))]
    for states, fits in (4080, True), (4096, False):    # 128 + 2 x 4 x states channels: 32768 at most
        tried.append((cmd, "a Mamba-2 mixer of %d channels" % (128 + 8 * states), partial(M.granite4, dim=64, hidden=64, heads=2, kvh=1, G=4, N=states), fits))
    for ratio, fits in (254, True), (255, False), (256, False), (510, False):       # (a byte a layer in the loaders)
        tried.append((cmd35, "Qwen4's indexer with a row for %d tokens" % ratio, partial(M.qwen4, dict(ratio=ratio, top_k=2 * ratio)), fits))
    for family, what, *two in EDGES:
        c = cmd35 if family == "qwen4" else cmd
        tried += [(c, "%s, %s: %s" % (family, what, kw), partial(EDGE[family], **kw), fits) for kw, fits in zip(two, (True, False))]
    path = os.path.join(tmp, "limit.gguf")
    for c, what, made, fits in tried:
        blob = made()
        blob, table = blob if isinstance(blob, tuple) else (blob, None)
        for p, b in (path, blob), (path + ".ple", table):
            if b:
                with open(p, "wb") as f:
                    f.write(b)
            elif os.path.exists(p):
                os.remove(p)
        blob = table = None
        code, said, _ = ask(c, path, tmp)
        if code != (0 if fits else 2):      # (2: the loader's refusal; 1 is an engine that ran into something)
            wrong.append("%s: exit %d, %s" % (what, code, said.strip()[-200:]))
    return len(tried)


def ask(cmd, path, tmp, *more):
    """(exit status, what it said, the logits)"""
    out = os.path.join(tmp, "logits")
    if os.path.exists(out):
        os.remove(out)
    more = list(more) + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else [])
    p = subprocess.run(cmd + ["--exact", "-m", path, "--tokens", "2,17,5", "-c", "64", "-n", "3", "-t", "1", "--print-tokens", "--dump-logits", out] + more,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    return p.returncode, (p.stdout + p.stderr).decode(errors="replace"), open(out, "rb").read() if os.path.exists(out) else b""


def ran(code, said):
    """the file was taken and run: an answer, or the line for one of a file of zeros, whose scores are all the same (no answer: docs/EXACT.md)"""
    return code == 0 or code == 1 and "output is not finite" in said and "tensor" not in said


def nearly_full(cmd, path, wrong, name):
    """a CHAT segment when so many places of the prompt are left: refused or taken, and then a request as before"""
    cfg = SimpleNamespace(run=cmd[:-1], bin=cmd[-1], models=os.path.dirname(path), threads=1, timeout=300,
                          engine_args=["--exact", "-c", "8192"] + (["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []))
    w = W.Worker(cfg, path)
    kind, ready = w.read_frame()
    if kind != W.T_READY:
        wrong.append("%s: %r" % (name, ready))
        return
    ok = [W.seg_tokens([5, 6, 7])]
    first, room = w.request(ok, max_tokens=2), struct.unpack_from("<I", ready, 12)[0]
    if room < 8192:                                 # (the ARM64 engine's prompt has room for so many, however short the context is)
        wrong.append("%s: a context of %d" % (name, room))
    for left in list(range(1, 60)) + [80]:
        for think in (False, True):
            # (past what lies behind the prompt; and ids that are none: the engine looks at them only if it takes the segment for one that fits)
            for more, token in (2 * room, 5), (room, 0xFFFFFFF0):
                r = w.request([W.seg_tokens([5] * (room - left)), W.seg_chat(b""), W.seg_tokens([token] * more)], max_tokens=1, think=think)
                if r["kind"] != "error" or r["code"] != W.E_PROMPT_LEN:
                    wrong.append("%s: %d tokens after CHAT with %d places left: %s %s" % (name, more, left, r["kind"], r.get("code", "")))
                    break
    again = w.request(ok, max_tokens=2)
    if again["kind"] != "done" or again["ids"] != first["ids"]:
        wrong.append("%s: after full prompts the same request gives %s %r, before them %r" % (name, again["kind"], again["ids"], first["ids"]))
    w.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--run", default="")
    ap.add_argument("--big", action="store_true")
    a = ap.parse_args()
    run, wrong, n = a.run.split(), [], 0
    cmd, cmd35 = run + [os.path.abspath(a.bin)], run + [os.path.abspath(a.bin35 or a.bin)]
    x86 = a.bin35 is not None
    types = [("F32", G.T_F32), ("Q8_0", G.T_Q8_0)]
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as tmp:
        path = os.path.join(tmp, "m.gguf")
        for tn, t in types:
            for layers, ple in (2, 16384), (2, 16416), (3, 21920), (128, 16416 if t == G.T_F32 and a.big else 288):
                n += 1
                gemma(path, mark="per_layer_token_embd.weight" if t == G.T_F32 and layers < 4 else None, pattern=tuple(1 - i % 2 for i in range(layers)), ple=ple,
                      types={"ple_emb": t, "ple_proj": G.T_F32})
                code, said, _ = ask(cmd, path, tmp)
                fits = layers * ple <= 32768
                if fits and not ran(code, said) or not fits and (code <= 0 or LONG not in said or "per_layer_token_embd.weight" not in said):
                    wrong.append("%d layers of %d per-layer embeddings, %s: exit %d, %s" % (layers, ple, tn, code, said.strip()[-200:]))
        for what, kw in ("wide input", dict(dim=30848, hidden=32)), ("widest input", dict(dim=32768, hidden=32)), ("wide experts", dict(moe=(2, 1, 8224))), \
                ("widest experts", dict(moe=(2, 1, 16384))), ("8192", dict(dim=8192, moe=(2, 1, 8192))):
            n += 1
            kw = dict(dict(moe=(2, 1, 32), pattern=(1, 0)), **kw)
            blob = gemma_test.build(np.random.default_rng(4), vocab=[*gemma_test.vocabulary(269)[0], ("\n\n", 1)], merges=["\n \n"], heads=1, hidden=32, kvs=1,
                                    kvg=1, hds=32, hdg=32, ctx=64, no_v_global=False, **{k: v for k, v in kw.items() if k != "hidden"})
            with open(path, "wb") as f:
                f.write(blob)
            got = ask(cmd, path, tmp)
            if got[0]:
                wrong.append("Gemma 4, %s: exit %d, %s" % (what, got[0], got[1].strip()[-200:]))
            elif x86 and ask(cmd, path, tmp, "--kernel", "avx2")[2] != got[2]:
                wrong.append("Gemma 4, %s: other logits than with --kernel avx2" % what)
        for what, kw in ("8192", dict(dim=8192, heads=2, kvh=1, ffn=4096)), ("wide input", dict(dim=8256, heads=2, kvh=1, ffn=64)):
            n += 1
            with open(path, "wb") as f:
                f.write(gptoss_test.build(np.random.default_rng(8), layers=1, experts=2, used=1, **kw))
            got = ask(cmd, path, tmp)
            if got[0]:
                wrong.append("gpt-oss, %s: exit %d, %s" % (what, got[0], got[1].strip()[-200:]))
            elif x86 and ask(cmd, path, tmp, "--kernel", "avx2")[2] != got[2]:
                wrong.append("gpt-oss, %s: other logits than with --kernel avx2" % what)
        ids = ",".join(str(40 + i * 7 % 200) for i in range(70))
        for what, c in ("qwen3", cmd), ("qwen3.5", cmd35):
            for hd in list(range(32, 545, 32)) + [672, 992, 1024, 1056]:
                n += 1
                with open(path, "wb") as f:
                    f.write(M.qwen3(shape=(256, 256, 1, 2, 1, hd)) if what == "qwen3" else M.qwen35(shape=(256, 256, 1, 2, 1, hd), rot=32, interval=1))
                got, alone = (ask(c, path, tmp, "--tokens", ids, "-c", "128", *more) for more in ((), ("--no-batch",)))
                if got[0] or alone[0] or got[2] != alone[2]:
                    wrong.append("%s, heads of %d: exit %d and %d, a prompt in chunks gives %s logits" % (what, hd, got[0], alone[0], "the same" if got[2] == alone[2] else "other"))
        n += 1
        gemma(path, ple=32, moe=(4, 2, 32), types={"ple_proj": G.T_F32})
        code, said, _ = ask(cmd, path, tmp)
        if code <= 0 or BOTH not in said:
            wrong.append("per-layer embeddings and experts in one file: exit %d, %s" % (code, said.strip()[-200:]))
        n += limits(cmd, cmd35, tmp, wrong)
        for what, c in ("qwen4", cmd35), ("qwen3.6", cmd35):
            n += 1
            made = M.CASES["qwen4" if what == "qwen4" else "qwen35-moe"]["build"]()
            blob, table = made if isinstance(made, tuple) else (made, None)
            with open(path, "wb") as f:
                f.write(blob)
            if os.path.exists(path + ".ple"):
                os.remove(path + ".ple")
            if table:
                with open(path + ".ple", "wb") as f:
                    f.write(table)
            try:
                nearly_full(c, path, wrong, what)
            except (AssertionError, TimeoutError) as e:
                wrong.append("%s: %s" % (what, e))
        if a.big:
            n += 1
            long_texts(path)
            code, said, _ = ask(cmd, path, tmp)
            if code != 2 or refusal.kind((said.strip().splitlines() or [""])[-1]) != "LONG":
                wrong.append("tokens of 4 GB together: exit %d, %s" % (code, said.strip()[-200:]))
            for dim, hc in (4096, 8), (4128, 8):
                n += 1
                path = qwen4(tmp, "q%d.gguf" % dim, dim=dim, hc=hc, heads=64, kv_heads=8, head_dim=256, rot=64, F=256, Fs=256, E=2, used=1, lr=32, ngram=2, per=3 if dim == 4128 else 4)
                code, said, _ = ask(cmd35, path, tmp)
                if dim * hc <= 32768 and not ran(code, said) or dim * hc > 32768 and (code <= 0 or LONG not in said):
                    wrong.append("Qwen4, %d streams of %d: exit %d, %s" % (hc, dim, code, said.strip()[-200:]))
                os.remove(path)
    for w in wrong:
        print("FAIL", w)
    print("widths_test: %d files, %d wrong" % (n, len(wrong)))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
