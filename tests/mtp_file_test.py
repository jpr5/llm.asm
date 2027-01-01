#!/usr/bin/env python3
"""mtp_file_test.py -- a model whose guessing layer lies in a file of its own (--mtp mtp-NAME.gguf; docs/USAGE.md, "The model's own guessing layer").

  mtp_file_test.py --engine NAME=CMD [--engine NAME=CMD ..] [--starts NAME=CMD ..] [--metal TIE_METAL] [--jobs N] [--fuzz SECONDS] [--seed N] [--only WORD]

Small models with the layer inside are cut in two, as ggml-org and Unsloth publish them: the model without it, and a file with the
layer, an embedding and an output matrix.  In every engine:
- what a request gets is the same, byte for byte, with the file, without it, and with the layer inside the model's file; and as
  many of the layer's guesses are right with the file as with the layer inside (so it's the layer, and it runs);
- READY says of the file, and of a PLE table (--ple), whether it is used, or why not (shared/file_rules.inc);
- a file that is damaged, or another model's, is refused before anything is answered, with one line that says what is wrong.
--starts: an engine without its card (the GPU containers' without a GPU): it starts as with the layer inside, or refuses, and answers nothing.
--fuzz: bytes of the file's head changed at random: the engine answers as without it, or refuses.
"""
import argparse
import math
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "exact/ref"), os.path.join(HERE, "exact"), os.path.join(HERE, "exact/gpu"), os.path.join(HERE, "guess"), os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "../scripts"), HERE]
import gen_gguf as G  # noqa: E402
import models_test as M  # noqa: E402
import nemotron_test as N  # noqa: E402
import steps_test as S  # noqa: E402
import parts_test as P  # noqa: E402
import test_engine as E  # noqa: E402
from test_draft import gguf35  # noqa: E402
import worker_test as W  # noqa: E402

U32, F32, TEXT, LIST = 4, 6, 8, 9
SAID = "error: the guessing layer's file (--mtp)"
EMB = "token_embd.weight"


def keys(kv, n):
    """[[name, type, the value's bytes]]"""
    size, out, p = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}, [], 0

    def value(t, p):
        if t == TEXT:
            return p + 8 + struct.unpack_from("<Q", kv, p)[0]
        if t != LIST:
            return p + size[t]
        e, m = struct.unpack_from("<IQ", kv, p)
        p += 12
        for _ in range(m):
            p = value(e, p)
        return p
    for _ in range(n):
        q = p + 8 + struct.unpack_from("<Q", kv, p)[0]
        name, t = kv[p + 8:q].decode(), struct.unpack_from("<I", kv, q)[0]
        p = value(t, q + 4)
        out.append([name, t, kv[q + 4:p]])
    return out


def packed(ks):
    return len(ks), b"".join(G.s(k.encode()) + struct.pack("<I", t) + v for k, t, v in ks)


def changed(ks, **new):
    """name (without its family) = (type, bytes), or None: the key is left out"""
    out = [k for k in ks if new.get(k[0].split(".", 1)[-1].replace(".", "_"), 0) is not None]
    for i, (k, t, v) in enumerate(out):
        w = new.get(k.split(".", 1)[-1].replace(".", "_"))
        if w:
            out[i] = [k, *w]
    return out


def u32(v):
    return U32, struct.pack("<I", v)


def rows(tens, name):
    """a matrix's values, of a type that this test makes: Q8_0"""
    d, t, b = next((d, t, b) for n, d, t, b in tens if n == name)
    assert t == G.T_Q8_0, (name, t)
    q = np.frombuffer(b, np.uint8, math.prod(d) // 32 * 34).reshape(-1, 34)     # (behind them: up to the next step)
    return (q[:, :2].copy().view("<f2").astype(np.float32) * q[:, 2:].copy().view(np.int8)).reshape(d[1], d[0])


def half(w):
    return np.ascontiguousarray(w.astype("<f4")).view("<u4").__rshift__(16).astype("<u2").tobytes()


def apart(blob, emb="same", heads=True):
    """(the model without its guessing layer, the file with it): keys and tensors, to be changed and written by emit()"""
    (nk, kv), tens = S.parse(blob)
    ks = keys(kv, nk)
    fam = next(v[8:].decode() for k, t, v in ks if k == "general.architecture")
    n = next(struct.unpack("<I", v)[0] for k, t, v in ks if k == fam + ".block_count") - 1
    blk = "blk.%d." % n
    model = lists(changed(ks, block_count=u32(n), nextn_predict_layers=None), n + 1, lambda b, w: b[:-w]), [t for t in tens if not t[0].startswith(blk)]
    own = [list(t) for t in tens if t[0] in (EMB, "output.weight", "output_norm.weight") and heads]
    if emb == "bf16":
        for t in own:
            if t[0] == EMB:
                t[2], t[3] = 30, half(rows(tens, EMB))
    layer = ks, [t for t in tens if t[0].startswith(blk)] + own
    return model, layer, n


def lists(ks, n, to):
    """the lists of the family that have n entries of one size, as to(entries, an entry's bytes) makes them"""
    out, fam = [], next(v[8:].decode() for k, t, v in ks if k == "general.architecture") + "."
    for k, t, v in ks:
        e, m = struct.unpack_from("<IQ", v) if t == LIST else (TEXT, 0)
        if k.startswith(fam) and m == n and e not in (TEXT, LIST):
            w = (len(v) - 12) // n
            b = to(v[12:], w)
            v = struct.pack("<IQ", e, len(b) // w) + b
        out.append([k, t, v])
    return out


def emit(ks, tens):
    return S.emit(packed(ks), tens)


def ask(cmd, m, f, *more):
    """a few tokens of a model beside the file f -> exit status, what it said, the scores, the text"""
    out = "%s.%d.logits" % (f, abs(hash((cmd, m))) & 0xFFFFFF)
    r = subprocess.run(shlex.split(cmd) + ["-m", m, "-c", "256", "-t", "2", "-n", "3", "--tokens", ",".join(map(str, P.PROMPT)), "--dump-all-logits", out, *more],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    data = b""
    if os.path.exists(out):
        with open(out, "rb") as x:
            data = x.read()
        os.unlink(out)
    return r.returncode, r.stderr.decode(errors="replace"), data, r.stdout


def start_mac(cmd, m, f, *more):
    """the same of a worker that nobody asks anything: no scores.  Its lines begin with its name, as the CPU engines' do with "error" """
    r = subprocess.run(shlex.split(cmd) + ["-m", m, "-c", "256", "--worker", *more], stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    return r.returncode, r.stderr.decode(errors="replace").replace("tie-metal: ", "error: "), b"", r.stdout


RULE = dict((n, int(v)) for n, v in re.findall(r"^KP_RULE (\w+), +(\d+)$", open(os.path.join(HERE, "..", "shared", "file_rules.inc")).read(), re.M))


class Opt:
    ctx, engine_args = 256, ""


def ready(cmd, model, guess, *more, slots=1):
    """what READY says of the files beside the model (shared/file_rules.inc) -> {"LAYER": FR_.., "TABLE": FR_..}, "": nothing"""
    o, w = Opt(), shlex.split(cmd)
    o.run, o.bin, o.models = " ".join(w[:-1]), w[-1], ""
    o.engine_args = " ".join(more)
    e = E.Engine(o, model, guess, slots)
    e.close()
    return {f: next((k for k, v in RULE.items() if k.startswith("FR_") and v == e.features // RULE["W_FEAT_" + f] % 16), "") for f in ("LAYER", "TABLE")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=CMD")
    ap.add_argument("--metal", help="the engine for a Mac's GPU: Qwen's two families, one request at a time")
    ap.add_argument("--other", action="append", default=[], metavar="NAME=CMD", help="an engine that is built for other models: Nemotron is one")
    ap.add_argument("--starts", action="append", default=[], metavar="NAME=CMD")
    ap.add_argument("--map", metavar="CMD", help="tests/mtp_map.c: writes down the one file that a GPU container's engine gets, and each tensor in it is looked at")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--fuzz", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="", help="only checks with this word in their name")
    a = ap.parse_args()
    engines, starts = [e.split("=", 1) for e in a.engine] + ([["mac", a.metal]] if a.metal else []), [e.split("=", 1) for e in a.starts]
    if not engines + starts:
        ap.error("--engine, --metal or --starts")
    fails, asked, tmp = [], 0, tempfile.mkdtemp(prefix="mtp-")

    def put(name, blob):
        p = os.path.join(tmp, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(blob)
        return p

    def check(name, ok, why=""):
        nonlocal asked
        asked += 1
        if not ok:
            fails.append(name)
            print("FAIL %s: %s" % (name, why), flush=True)

    dense = M.CASES["qwen35-layer"]["build"]()
    moe = M.qwen_moe("qwen36", mtp=1, head=G.T_Q8_0)
    q8 = dict.fromkeys(("emb", "out", "q", "k", "v", "o", "in", "out_proj", "up", "down", "up_sh", "down_sh"), G.T_Q8_0)
    nemo = M.nemotron(moe=True, dim=288, heads=16, kvh=1, F=160, drafts=True, near=0.02, types=dict(q8, up_exps=N.T_Q4_0, down_exps=N.T_Q4_0))
    models = {"dense": dense, "mixture": moe, "nemotron": nemo}
    others = [e.split("=", 1) for e in a.other]             # (it has Nemotron, and the engine beside it the two of Qwen's)
    pairs = [(e, f) for e in engines for f in models if f != "nemotron" or not others and e[1] != a.metal] + [(e, "nemotron") for e in others]

    # ---- the same bytes, and the layer's guesses ----
    def talk(cmd, model, guess, mode, *more):
        o = Opt()
        w = shlex.split(cmd)
        o.run, o.bin, o.models = " ".join(w[:-1]), w[-1], ""
        try:
            e = E.Engine(o, model, guess, 1, [mode, *more])
            got = e.run(E.requests(e.vocab, e.ctx)[:14])
            return got, e.close()
        except SystemExit as x:                             # (it has ended, and said this)
            return str(x), (0, 0)

    def same(job):
        (eng, cmd), fam, mode = job
        name, res = "%s, %s %s" % (eng, fam, mode), []
        d = name.replace(" ", "").replace(",", "/")
        blob = gguf35(True, False, True) if cmd == a.metal and fam == "mixture" else models[fam]       # (a shape that the Mac has kernels for)
        (mk, mt), (lk, lt), n = apart(blob)
        whole, model, layer = put(d + "/whole.gguf", blob), put(d + "/model.gguf", emit(mk, mt)), put(d + "/mtp-model.gguf", emit(lk, lt))
        want, _ = talk(cmd, model, "off", mode)
        inside = talk(cmd, whole, "4+2", mode)
        res.append((name + ", the layer inside", inside[0] == want and inside[1][0] > 0, "%s" % (inside[1],)))
        alone = talk(cmd, model, "4", mode)
        res.append((name + ", no layer", alone[0] == want and alone[1][1] < inside[1][1], "%s" % (alone[1],)))
        forms = [("the file", layer, model)]
        few = apart(blob, heads=False)[1]
        forms.append(("without an embedding", put(d + "/mtp-shared.gguf", emit(*few)), model))
        forms.append(("BF16 embedding", put(d + "/mtp-bf16.gguf", emit(*apart(blob, "bf16")[1])), model))
        # a file whose data begins at wider steps, and a model in several files
        forms.append(("wider steps", put(d + "/mtp-wide.gguf", P.emit(packed(lk + [["general.alignment", *u32(256)]]), lt, 256)), model))
        for i, b in enumerate(P.cut(emit(mk, mt), None, [0, len(mt) // 2])):
            put(d + "/m-%05d-of-00003.gguf" % (i + 1), b)
        forms.append(("a model in three files", layer, os.path.join(tmp, d, "m-00001-of-00003.gguf")))
        for what, f, m in forms:
            got = talk(cmd, m, "4+2", mode, "--mtp", f)
            res.append(("%s, %s" % (name, what), got[0] == want and got[1] == inside[1], "the same answers: %s; guesses right %s, inside %s%s" % (got[0] == want, got[1], inside[1], "; " + got[0] if isinstance(got[0], str) else "")))
        for g in ("auto+0", "off"):
            got = talk(cmd, model, g, mode, "--mtp", layer)
            res.append(("%s, %s" % (name, g), got[0] == want, "another answer"))
        return res

    jobs = [(e, f, m) for e, f in pairs for m in ("--exact", "--fast") if a.only in "%s, %s %s" % (e[0], f, m)]
    with ThreadPoolExecutor(max(1, a.jobs // 2)) as pool:
        for r in pool.map(same, jobs):
            for x in r:
                check(*x)
    print("%d answers with the layer in its own file, %d wrong" % (asked, len(fails)), flush=True)

    # ---- what READY says of the files beside the model (shared/file_rules.inc): only what the engine really uses is "used" ----
    (mk, mt), (lk, lt), n = apart(dense)
    model, layer = put("ready/model.gguf", emit(mk, mt)), put("ready/layer.gguf", emit(lk, lt))
    q4 = M.CASES["qwen4-256" if a.metal else "qwen4"]["build"]()
    four, table, plain = put("ready/four.gguf", q4[0]), put("ready/table.gguf", q4[1]), put("ready/plain.gguf", M.llama())
    says = [("the layer", model, "auto", ("--mtp", layer), 1, "FR_USED", ""), ("the layer, exact", model, "auto", ("--exact", "--mtp", layer), 1, "FR_USED", ""),
            ("the layer, two slots", model, "auto", ("--mtp", layer), 2, "FR_USED", ""), ("the layer, guessing off", model, "off", ("--mtp", layer), 1, "FR_OFF", ""),
            ("the layer, its guesses off", model, "auto+0", ("--mtp", layer), 1, "FR_OFF", ""), ("no second file", model, "auto", (), 1, "", ""),
            ("the layer, one token at a time", model, "auto", ("--no-batch", "--mtp", layer), 1, "FR_CANNOT", ""), ("the table", four, "auto", ("--ple", table), 1, "", "FR_USED")]
    if a.metal:                                             # families whose guesses it doesn't make: the file stays out, and the model runs
        (nk, nt), (hk, ht), n = apart(M.nemotron(moe=True, drafts=True, near=0.02, dim=384, pattern="MFAFM", heads=16, kvh=1, hd=128, H=8, P=64, N=128, G=8, E=24, K=6, F=192,
                                                          Fsh=320, types=dict(q8, up_exps=N.T_Q4_0, down_exps=N.T_Q4_0)))
        says += [("a table that the model doesn't read", model, "auto", ("--ple", table), 1, "", "FR_NO_READER"),
                 ("a layer of Nemotron's", put("ready/nemo.gguf", emit(nk, nt)), "auto", ("--mtp", put("ready/mtp-nemo.gguf", emit(hk, ht))), 1, "FR_CANNOT", ""),
                 ("a small model beside Gemma 4", put("ready/gemma.gguf", M.CASES["gemma4-moe-mix"]["build"]()), "auto", ("--mtp", layer), 1, "FR_CANNOT", "")]
    for eng, cmd in engines:
        for name, m, g, more, slots, l, t in says:
            if a.only in "%s, %s" % (eng, name) and (cmd != a.metal or slots == 1 and "--no-batch" not in more):
                got = ready(cmd, m, g, *more, slots=slots)
                check("%s, READY: %s" % (eng, name), got == {"LAYER": l, "TABLE": t}, got)
    (nk, nt), (hk, ht), n = apart(nemo)
    alone, own = put("ready/nemotron.gguf", emit(nk, nt)), put("ready/mtp-nemotron.gguf", emit(hk, ht))
    for eng, cmd in [e.split("=", 1) for e in a.other] or [e for e in engines if e[1] != a.metal]:
        for guess, l in (("auto", "FR_USED"), ("off", "FR_OFF")):
            got = ready(cmd, alone, guess, "--mtp", own)
            check("%s, READY: Nemotron's layer, guessing %s" % (eng, guess), got == {"LAYER": l, "TABLE": ""}, got)
        got = ready(cmd, plain, "auto", "--ple", table)
        check("%s, READY: a table that the model doesn't read" % eng, got == {"LAYER": "", "TABLE": "FR_NO_READER"}, got)

    # ---- damaged, and another model's ----
    (mk, mt), (lk, lt), n = apart(dense)
    model, layer = put("bad/model.gguf", emit(mk, mt)), emit(lk, lt)
    good = put("bad/good.gguf", layer)
    cases = []

    def bad(name, b, line, m=model):
        cases.append((name, m, put("bad/" + name.replace(" ", "-").replace("/", "-") + ".gguf", b), line))

    def without(*names):
        return [t for t in lt if t[0] not in names]

    def other(name, **kw):
        return [[n_, kw.get("dims", d), kw.get("t", t), kw.get("data", b)] if n_ == name else [n_, d, t, b] for n_, d, t, b in lt]

    head = 24 + len(packed(lk)[1])
    cases.append(("no such file", model, os.path.join(tmp, "nothing.gguf"), SAID + " cannot be opened"))
    bad("empty", b"", SAID + " isn't a whole GGUF file")
    bad("a text", b"not a model\n" * 9, SAID + ": not a GGUF file")
    bad("version 2", layer[:4] + b"\2" + layer[5:], SAID + ": not a GGUF file of version 3")
    for w in (30, head - 3, head + 40):
        bad("cut at %d" % w, layer[:w], SAID)
    bad("half", layer[:len(layer) // 2], SAID + ", tensor ")
    first = lt[0]
    at = head + 8 + len(first[0]) + 4 + 8 * len(first[1]) + 4
    bad("a place outside", layer[:at] + struct.pack("<Q", len(layer) + 32) + layer[at + 8:], "its data lies outside the file")
    bad("a tensor twice", emit(lk, lt + [lt[0]]), "the tensor is there twice")
    eh = "blk.%d.nextn.eh_proj.weight" % n
    d, t, b = next((d, t, b) for k, d, t, b in lt if k == eh)
    # the family, the count of layers, the numbers
    bad("another family", emit([[k, t_, G.s(b"qwen35moe") if k == "general.architecture" else v] for k, t_, v in lk], lt), "general.architecture is not the model's")
    bad("a family of as many letters", emit([[k, t_, G.s(b"qwen3x") if k == "general.architecture" else v] for k, t_, v in lk], lt), "general.architecture is not the model's")
    bad("no family", emit([k for k in lk if k[0] != "general.architecture"], lt), SAID)
    for v in (n, n + 2):
        bad("%d layers" % v, emit(changed(lk, block_count=u32(v)), lt), "does not have the one layer behind this model's last one")
    bad("no guessing layers", emit(changed(lk, nextn_predict_layers=None), lt), "does not have the one layer behind this model's last one")
    bad("two guessing layers", emit(changed(lk, nextn_predict_layers=u32(2)), lt), "does not have the one layer behind this model's last one")
    for k, t_, v in lk:
        if k.startswith("qwen35.") and t_ in (U32, F32) and k.split(".", 1)[1] not in ("block_count", "nextn_predict_layers"):
            if t_ == F32:
                w = struct.pack("<f", struct.unpack("<f", v)[0] * 1.5)
            else:
                w = struct.pack("<I", struct.unpack("<I", v)[0] * 2)
            bad("another " + k, emit([[k_, y, w if k_ == k else x] for k_, y, x in lk], lt), "the two differ in " + k if k not in STRICT else SAID)
    # its tensors
    bad("no layer", emit(lk, [x for x in lt if not x[0].startswith("blk.")]), "has no guessing layer")
    bad("no eh_proj", emit(lk, without(eh)), "has no guessing layer")
    bad("the layer before", emit(lk, [[k.replace("blk.%d." % n, "blk.%d." % (n - 1)), d_, y, x] for k, d_, y, x in lt]), "has no guessing layer")
    for k in [x[0] for x in lt if x[0].startswith("blk.") and x[0] != eh]:
        bad("without " + k, emit(lk, without(k)), "error: ")
    bad("eh_proj turned round", emit(lk, other(eh, dims=[d[1], d[0]])), "error: ")
    bad("eh_proj too short", emit(lk, other(eh, dims=[d[0], d[1] // 2], data=b[:len(b) // 2])), "error: ")
    e = next(x for x in lt if x[0] == EMB)
    bad("an embedding of fewer tokens", emit(lk, other(EMB, dims=[e[1][0], e[1][1] - 32], data=e[3][:len(e[3]) - 32 * e[1][0] // 32 * 34])), "its token_embd.weight is another one")
    rnd = np.random.default_rng(5)
    w = rows(lt, EMB)
    for name, x in (("another embedding", rnd.standard_normal(w.shape).astype(np.float32)), ("an embedding that has drifted", w + 0.4 * w.std() * rnd.standard_normal(w.shape).astype(np.float32)),
                    ("an embedding of zeros", np.zeros_like(w)), ("an embedding of no numbers", np.full_like(w, np.nan)), ("an embedding turned round", -w)):
        bad(name, emit(lk, other(EMB, t=30, data=half(x))), "its token_embd.weight is another one")
    # models that the file isn't for
    cases.append(("a model with the layer inside", put("bad/whole.gguf", dense), good, "the model's own file has its guessing layer"))
    cases.append(("a model of another family", put("bad/llama.gguf", M.CASES["qwen4"]["build"]()[0]), good, "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5"))
    cases.append(("the mixture's model", put("bad/moe.gguf", emit(*apart(moe)[0])), good, "general.architecture is not the model's"))

    def start(cmd, m, f, *more, **extra):
        """a worker that nobody asks anything: (exit status, what it says, its frames)"""
        # fast mode drafts with the layer, also in a shape that no card has run; exact mode has no switch for such a one
        env = {**os.environ, **({"TIE_DRAFT": "1", "TIE_FAST": "t"} if "--fast" in more else {"TIE_EXACT": "t"}), **extra}
        r = subprocess.run(shlex.split(cmd) + ["-m", m, "-c", "256", *more, "--worker"], stdin=subprocess.DEVNULL, capture_output=True, timeout=300, env=env)
        return r.returncode, r.stderr.decode(errors="replace"), r.stdout, b""

    def said_of(frames):
        """a start's READY: (all of it but what it says of the files, that)"""
        if not frames:
            return b"", {}
        n = struct.unpack_from("<I", frames)[0]
        p = frames[8:8 + n]
        slots, more = W.ready_more(p)
        return (p[:W.ready_size(n)], slots, more % 256, frames[8 + n:]), {f: words[more // RULE["W_FEAT_" + f] % 16] for f in ("LAYER", "TABLE")}

    words = {0: "", **{v: k for k, v in RULE.items() if k.startswith("FR_")}}
    if starts:                                              # shapes that the GPU engines have kernels for
        sys.path.insert(0, os.path.join(HERE, "exact/gpu"))
        import test_draft as D
        models = {(fam, mode): D.gguf35(fam == "mixture", False, True) for fam, mode in (("dense", "--exact"), ("dense", "--fast"), ("mixture", "--fast"))}
    for eng, cmd in starts:
        for (fam, mode), blob in models.items():
            (gk, gt), (hk, ht), _ = apart(blob)
            whole, alone, own = put("starts/%s-whole.gguf" % fam, blob), put("starts/%s.gguf" % fam, emit(gk, gt)), put("starts/mtp-%s.gguf" % fam, emit(hk, ht))
            for i, b in enumerate(P.cut(emit(gk, gt), None, [0, len(gt) // 2])):
                put("starts/%s-%05d-of-00003.gguf" % (fam, i + 1), b)
            want = start(cmd, whole, "", mode)
            drafts = lambda r: "drafting with the model's own layer" in r[1]                        # noqa: E731
            fast = mode == "--fast"                         # (exact mode refuses a file with such a layer until a card has run it)
            said = lambda r: r[1].strip().split("\n")[-1] if r[0] else ""                           # noqa: E731
            check("%s, %s %s, the layer inside" % (eng, fam, mode), (want[0] == 0 and want[2] and drafts(want)) if fast else want[0] in (0, 78), want[:2])
            for what, m, more in (("the file", alone, ["--mtp", own]), ("a model in three files", whole.replace("-whole.gguf", "-00001-of-00003.gguf"), ["--mtp", own]), ("no layer", alone, [])):
                got = start(cmd, m, "", mode, *more)
                without = "starting without it, which changes no answer" in got[1]
                if what == "no layer":
                    ok = got[0] == 0 and not drafts(got) and not without
                elif want[0]:                               # a GPU that doesn't take the two together starts as with the model alone (one in several
                    one = start(cmd, m, "", mode)           # files it doesn't read without the layer's)
                    ok = (got[0], said_of(got[2])[0], said(got)) == (one[0], said_of(one[2])[0], said(one)) and not drafts(got) and without and said(want) in got[1] and (one[0] == 0 or m != alone)
                else:
                    ok = (got[0], said_of(got[2])[0], drafts(got), without) == (want[0], said_of(want[2])[0], drafts(want), False)
                check("%s, %s %s, %s" % (eng, fam, mode, what), ok, got[:2])
                if got[0] == 0:                             # and READY says so
                    want_said = {"LAYER": "" if not more else "FR_NO_START" if without else "FR_USED", "TABLE": ""}
                    check("%s, READY: %s %s, %s" % (eng, fam, mode, what), said_of(got[2])[1] == want_said, said_of(got[2])[1])
        got = start(cmd, put("starts/off.gguf", emit(*apart(models["dense", "--fast"])[0])), "", "--fast", "--mtp", put("starts/mtp-off.gguf", emit(*apart(models["dense", "--fast"])[1])), TIE_DRAFT="0")
        check("%s, READY: the layer, guessing off" % eng, got[0] == 0 and said_of(got[2])[1] == {"LAYER": "FR_OFF", "TABLE": ""}, (got[:2], said_of(got[2])[1]))
        got = start(cmd, put("starts/gemma4.gguf", M.CASES["apart-gpu-gemma4"]["build"]()), "", "--fast", "--mtp", good)
        check("%s, Gemma 4 with a file" % eng, got[0] == 78 and not got[2] and got[1].count("error:") == 1 and "doesn't read the small model that guesses for Gemma 4" in got[1], got[:2])
        q4gpu = M.CASES["qwen4-ud"]["build"]()              # (shapes and types that a card has run)
        for what, m, tab, says_t in (("the table", put("starts/four.gguf", q4gpu[0]), put("starts/table.gguf", q4gpu[1]), "FR_USED"), ("a table that the model doesn't read", os.path.join(tmp, "starts/off.gguf"), table, "FR_NO_READER")):
            got = start(cmd, m, "", "--fast", "--ple", tab)
            check("%s, READY: %s" % (eng, what), got[0] == 0 and said_of(got[2])[1] == {"LAYER": "", "TABLE": says_t}, (got[:2], said_of(got[2])[1]))

    # what is mapped is a GGUF file with the layer inside: every tensor's bytes, at a place in its page that a card can be given
    for fam, blob in {"dense": dense, "mixture": moe}.items() if a.map else ():
        (gk, gt), (hk, ht), n = apart(blob)
        alone = put("map/%s.gguf" % fam, emit(gk, gt))
        for i, b in enumerate(P.cut(emit(gk, gt), None, [0, len(gt) // 2])):
            put("map/%s-%05d-of-00003.gguf" % (fam, i + 1), b)
        for step in (32, 256, 65536):
            own = put("map/mtp-%s-%d.gguf" % (fam, step), P.emit(packed(hk + ([["general.alignment", *u32(step)]] if step > 32 else [])), ht, step))
            for what, m in (("the file", alone), ("a model in three files", alone.replace(".gguf", "-00001-of-00003.gguf"))):
                r = subprocess.run(shlex.split(a.map) + [m, own, own + ".one"], capture_output=True, timeout=60)
                got, ok, why = b"", r.returncode == 0, r.stderr
                if ok:
                    with open(own + ".one", "rb") as f:
                        got = f.read()
                    (nk, kv), _ = S.parse(got)
                    k = {x: (y, z) for x, y, z in keys(kv, nk)}
                    base = 24 + len(kv)
                    want = [x for x in S.parse(blob)[1]]
                    have, p = {}, base
                    for _ in range(struct.unpack_from("<Q", got, 8)[0]):
                        e = p + 8 + struct.unpack_from("<Q", got, p)[0]
                        nd = struct.unpack_from("<I", got, e)[0]
                        have[got[p + 8:e].decode()] = struct.unpack_from("<%dQIQ" % nd, got, e + 4)
                        p = e + 4 + 8 * nd + 12
                    al = struct.unpack("<I", k["general.alignment"][1])[0]
                    data = (p + al - 1) // al * al
                    whole_keys = {x: (y, z) for x, y, z in hk if x.split(".", 1)[1] in ("block_count", "nextn_predict_layers")}
                    ok = al >= 4096 and all(k.get(x) == v for x, v in whole_keys.items()) and sorted(have) == sorted(x[0] for x in want)
                    why = "keys or names"
                    for name, dims, t, b in want if ok else ():
                        h = have[name]
                        if (list(h[:-2]), h[-2]) != (list(dims), t) or got[data + h[-1]:data + h[-1] + len(b)] != bytes(b):
                            ok, why = False, name
                check("the map, %s, %s, steps of %d" % (fam, what, step), ok, why)

    def asked_of(cmd, m, f, *more):
        return (start if [x for x in starts if x[1] == cmd] else start_mac if cmd == a.metal else ask)(cmd, m, f, *more)

    llama = put("bad/llama-tiny.gguf", M.llama())
    (nk, nt), (hk, ht), n = apart(nemo)
    trunk = put("bad/nemotron.gguf", emit(nk, nt))
    lone = [("another layer's list", emit(lists(hk, n + 1, lambda b, w: b[w:2 * w] + b[w:]), ht), "the two differ in nemotron_h_moe."),
            ("lists of the model's length", emit(lists(hk, n + 1, lambda b, w: b[:-w]), ht), "error:")]
    for eng, cmd in others or [e for e in engines if e[1] != a.metal]:
        for name, b, line in lone:
            f = put("bad/nemotron %s.gguf" % name, b)
            r = ask(cmd, trunk, f, "--mtp", f)
            check("%s, %s" % (eng, name), r[0] in (2, 78) and not r[2] and line in r[1], r[:2])
    for eng, cmd in others:
        alone, both = ask(cmd, llama, good), ask(cmd, llama, good, "--mtp", good)
        check(eng + ", a model of another family", alone[0] == 0 and alone[2] and both[0] == 78 and not both[2] and "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5" in both[1], both[:2])

    def refuses(job):
        (eng, cmd), (name, m, f, line) = job
        r = asked_of(cmd, m, f, "--mtp", f)
        ok = r[0] == (78 if line != "error: " or cmd == a.metal else 2) and not r[2] and not r[3] and r[1].count("error:") == 1 and line in r[1]
        if line == "error: " and [x for x in starts if x[1] == cmd]:        # the layer has a fault that the file itself doesn't show: a GPU engine
            ok = r[0] == 0 or r[0] in (2, 78) and not r[2]                  # may run without it, and has words of its own
        return "%s, %s" % (eng, name), ok, "%s, want %r" % ((r[0], r[1][-300:], len(r[2])), line)

    before, jobs = len(fails), [(e, c) for e in engines + starts for c in cases if a.only in "%s, %s" % (e[0], c[0])]
    with ThreadPoolExecutor(a.jobs) as pool:
        for r in pool.map(refuses, jobs):
            check(*r)
    print("%d damaged or mixed-up files, %d wrong" % (len(jobs), len(fails) - before), flush=True)

    engines += starts
    if a.fuzz:
        end, tried, answers = time.time() + a.fuzz, 0, 0
        want = {e[0]: ask(e[1], model, good)[2:] for e in engines}
        big, seeds = head + 90 * len(lt), random.Random(a.seed)

        def one(seed):
            r = random.Random(seed)
            eng, cmd = engines[seed % len(engines)]
            x = bytearray(layer)
            for _ in range(r.choice((1, 1, 2, 5))):
                w = r.choice((r.randrange(big), r.randrange(head, big), r.randrange(2000)))
                if r.random() < .5:
                    x[w] ^= 1 << r.randrange(8)
                else:
                    x[w:w + 8] = struct.pack("<Q", r.choice((0, 1, 31, 32, 2 ** 31, 2 ** 32 - 1, 2 ** 40, 2 ** 63, 2 ** 64 - 1, len(x), r.getrandbits(64))))
            f = put("fuzz/%d.gguf" % seed, bytes(x))
            g = ask(cmd, model, f, "--mtp", f)
            ok = g[0] == 0 and g[2:] == want[eng] or g[0] in (2, 78) and not g[2]
            if ok:
                os.unlink(f)
            return "%s, fuzz %d" % (eng, seed), ok, g[0], g[1][-200:]
        with ThreadPoolExecutor(a.jobs) as pool:
            while time.time() < end:
                for name, ok, code, err in pool.map(one, [seeds.getrandbits(48) for _ in range(a.jobs * 8)]):
                    tried += 1
                    answers += code == 0
                    check(name, ok, "exit %s %s" % (code, err))
        print("%d changed at random (seed %d), %d of them still answer" % (tried, a.seed, answers), flush=True)
    if fails:
        print("the files stay in", tmp)
    else:
        shutil.rmtree(tmp)
    print("mtp_file_test: %d checks in %s, %d wrong" % (asked, ", ".join(e[0] for e in engines), len(fails)))
    return 1 if fails else 0


# keys whose doubled number the gate refuses already, by itself (it isn't the pair's to say)
STRICT = {"qwen35.attention.head_count"}

if __name__ == "__main__":
    sys.exit(main())
