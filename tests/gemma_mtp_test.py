#!/usr/bin/env python3
"""gemma_mtp_test.py -- the small model that guesses for a Gemma 4 model, from its own file (--mtp mtp-NAME.gguf; docs/USAGE.md, "The model's
own guessing layer").

  gemma_mtp_test.py --engine NAME=CMD [--engine NAME=CMD ..] --lib-dir DIR [--left ENGINE] [--jobs N] [--only WORD]

With made-up models (tests/guess/gemma_small.py), in every engine:
- what a request gets is the same, byte for byte, with the file and without it, in exact and in fast mode, one request alone and four at a time;
- in exact mode as many of its guesses are right as by the reference (tests/exact/ref/model.py's operations): one, two and three a pass, so
  that is what it computes, from the keys and values that the big model keeps;
- a file that is damaged, or another model's, is refused before anything is answered, with one line that says what is wrong.
--left ENGINE (one with its symbols: mk/ways.mk; Linux, for this machine): a request leaves nothing in the small model's memory: the outputs, the
inputs and the scores of every slot are read out of the running engine behind its answers, and every byte is 0; and not so with a copy of the
engine whose gmm_wipe returns at once.
"""
import argparse
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "guess")]
import mtp_file_test as T  # noqa: E402  (its helpers: a file apart, and written again)
import bench  # noqa: E402
import gemma_small as S  # noqa: E402
import gen_gguf as G  # noqa: E402
import models_test as M  # noqa: E402
import model as R  # noqa: E402
import parts_test as P  # noqa: E402
import steps_test  # noqa: E402
import test_engine as E  # noqa: E402
import test_left  # noqa: E402

SAID, OWN = T.SAID, S.OWN
ANSWER = 20
MODELS = {
    "dense": lambda: M.gemma(kvs=2, hds=32, kvg=1, hdg=64, pattern=(1, 1, 0, 1, 1, 0), window=9),
    # E2B and E4B in small: an input for each layer, and the last layers read the keys and values of others
    "ple": lambda: M.gemma(window=9, **M.PLE),
    "mixture": lambda: M.gemma(hidden=160, moe=(8, 2, 96), window=40),
}


def read(blob):
    (n, kv), tens = steps_test.parse(blob)
    return T.keys(kv, n), tens


class Opt:
    ctx, engine_args = 256, ""


def talk(cmd, model, guess, reqs, slots, *more):
    """(frames of each request, (guesses right, guesses)), or what the engine said when it ended"""
    o, w = Opt(), shlex.split(cmd)
    o.run, o.bin, o.models = " ".join(w[:-1]), w[-1], ""
    try:
        e = E.Engine(o, model, guess, slots, list(more)) if slots == 1 else E.Engine(with_args(o, more), model, guess, slots)
        got = e.run(reqs(e) if callable(reqs) else reqs)
        return got, e.close()
    except SystemExit as x:
        return str(x), (0, 0)


def with_args(o, more):
    o.engine_args = " ".join(map(shlex.quote, more))
    return o


def tokens(frames):
    return [struct.unpack_from("<I", p)[0] for t, p in frames if t == E.T_TOKEN]


def left(engine, model, small, wipes):
    """[(name, right, why)]: what stays in the small model's memory behind a request"""
    out = subprocess.run(["nm", engine], check=True, capture_output=True, text=True).stdout
    sym, res = {w[2]: int(w[0], 16) for w in map(str.split, out.splitlines()) if len(w) == 3}, []
    if not wipes:
        engine = test_left.planted(engine, sym["gmm_wipe"], os.path.join(os.path.dirname(small), "engine"))
    at = (lambda x86, arm: sym[x86]) if "gmm_hs" in sym else (lambda x86, arm: sym["gmm_v"] + sym[arm])
    for mode, slots in ((m, n) for m in ("--exact", "--fast") for n in (1, 4)):
        e = bench.Engine(types.SimpleNamespace(run="", engine=engine, model=model, ctx=256, threads=2), mode + " --guess auto --guess-layer 3 --mtp " + small, slots)
        with open("/proc/%d/mem" % e.p.pid, "rb", 0) as m:
            def get(a, n):
                m.seek(a)
                b = b""
                while len(b) < n:
                    b += m.read(n - len(b))
                return b

            def word(a):
                return struct.unpack("<Q", get(a, 8))[0]

            def parts():
                W, first, work, size = (word(at(*x)) for x in (("gmm_dim_w", "GV_DIM_W"), ("gmm_hs", "GV_HS"), ("gmm_eh", "GV_EH"), ("gmm_ws", "GV_WS")))
                return {"outputs": get(first, slots * W * 4), "inputs and scores": get(work, size)}
            for n, most in ((1, 30), (2, 7)):
                e.ask(["one two three " * n + "four " * i for i in range(slots)], most, 0)
                have, end = parts(), time.monotonic() + 3
                while any(map(any, have.values())) and time.monotonic() < end:       # (the engine clears up behind the answer's last frame)
                    time.sleep(0.05)
                    have = parts()
                dirty = [k for k, v in have.items() if any(v)]
                res.append(("%s, %d at a time, request %d%s" % (mode, slots, n, "" if wipes else ", gmm_wipe does nothing"), bool(dirty) != wipes, "left: %s" % (dirty or "nothing")))
        e.p.stdin.close()
        e.p.wait()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", action="append", required=True, metavar="NAME=CMD")
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--left", metavar="ENGINE", help="an engine with its symbols: what a request leaves in its memory")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count()))
    ap.add_argument("--only", default="", help="only checks with this word in their name")
    a = ap.parse_args()
    engines = [e.split("=", 1) for e in a.engine]
    R.load(build_dir=a.lib_dir)
    fails, asked, tmp = [], 0, tempfile.mkdtemp(prefix="gemma-mtp-")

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

    # ---- the models, and what the reference guesses ----
    def built(kind):
        ks, tens = read(MODELS[kind]())
        tens = S.tame(ks, tens)
        path = put(kind + "/model.gguf", T.emit(ks, tens))
        big = R.Model(path)
        sk, st = S.make(big, ks, tens)
        small = S.Small(big, sk, st)
        reqs, left = [], np.random.default_rng(4).permutation(np.arange(300, big.emb.M))
        for t in left:                          # prompts whose answers have no two tokens twice: the text itself gives no guess
            prompt = [2, 300, int(t)]
            big.start()
            z = [big.step(x) for x in prompt][-1]
            ans = []
            for _ in range(ANSWER):
                ans.append(int(np.argmax(z)))
                z = big.step(ans[-1], True)
            whole = prompt + ans
            if len({tuple(whole[i:i + 2]) for i in range(len(whole) - 1)}) == len(whole) - 1 and not set(ans) & {0, 1, 2, 3, 106}:
                reqs.append((prompt, ans))
            if len(reqs) == 6:
                break
        want = {n: [small.tally(p, x, n) for p, x in reqs] for n in (1, 2, 3)}
        return kind, (path, ks, tens, sk, st, put(kind + "/mtp-model.gguf", T.emit(sk, st)), reqs, want)
    made = dict(map(built, MODELS))
    for kind, m in made.items():
        n = [tuple(map(sum, zip(*m[7][k]))) for k in (1, 2, 3)]
        print("%s: %d answers of %d tokens; right by the reference with 1, 2, 3 a pass: %s" % (kind, len(m[6]), ANSWER, ", ".join("%d of %d" % x for x in n)), flush=True)
        check(kind + ", the test's own models", len(m[6]) >= 3 and all(0 < r < q for r, q in n), n)

    # ---- the same bytes, and the reference's guesses ----
    def same(job):
        (eng, cmd), kind, mode = job
        path, ks, tens, sk, st, small, reqs, want = made[kind]
        name, res = "%s, %s %s" % (eng, kind, mode), []
        mine = [E.generate_payload([E.seg_tokens(p)], max_tokens=ANSWER) for p, _ in reqs]
        plain = talk(cmd, path, "off", mine, 1, mode)[0]
        if mode == "--exact":
            res.append((name + ", the reference's tokens", [tokens(f) for f in plain] == [x for _, x in reqs], "others"))
            for n in (1, 2, 3):
                got = talk(cmd, path, "4+%d" % n, mine, 1, mode, "--mtp", small)
                sums = tuple(map(sum, zip(*want[n])))
                res.append((name + ", %d guesses a pass" % n, got[0] == plain and got[1] == sums, "the same answers: %s; right %s, by the reference %s%s" % (
                    got[0] == plain, got[1], sums, "; " + got[0] if isinstance(got[0], str) else "")))
        many = lambda e: E.requests(e.vocab, e.ctx)[:14]
        for slots in (1, 4):
            off = talk(cmd, path, "off", many, slots, mode)[0]
            forms = [("the file", small, path)]
            if slots == 1 and mode == "--exact":
                bf16 = [(n, d, 30, T.half(T.rows(st, n))) if t == G.T_Q8_0 else (n, d, t, b) for n, d, t, b in st]
                forms.append(("BF16", put("%s/mtp-bf16.gguf" % kind, T.emit(sk, bf16)), path))
                forms.append(("wider steps", put("%s/mtp-wide.gguf" % kind, P.emit(T.packed(sk + [["general.alignment", *T.u32(256)]]), st, 256)), path))
                for i, b in enumerate(P.cut(T.emit(ks, tens), None, [0, len(tens) // 2])):
                    put("%s/m-%05d-of-00003.gguf" % (kind, i + 1), b)
                forms.append(("a model in three files", small, os.path.join(tmp, kind, "m-00001-of-00003.gguf")))
            for what, f, m in forms:
                for g in ("4+2", "auto+3", "auto") if what == "the file" else ("4+2",):
                    got = talk(cmd, m, g, many, slots, mode, "--mtp", f)
                    res.append(("%s, %s, --guess %s, %d at a time" % (name, what, g, slots), got[0] == off and (g == "auto" or got[1][1] > 0),
                                "another answer, or no guesses: %s%s" % (got[1], "; " + got[0] if isinstance(got[0], str) else "")))
        got = talk(cmd, path, "off", many, 1, mode, "--mtp", small)
        res.append((name + ", nobody guesses", got[0] == talk(cmd, path, "off", many, 1, mode)[0], "another answer"))
        return res

    jobs = [(e, k, m) for e in engines for k in made for m in ("--exact", "--fast") if a.only in "%s, %s %s" % (e[0], k, m)]
    with ThreadPoolExecutor(max(1, a.jobs // 2)) as pool:
        for r in pool.map(same, jobs):
            for x in r:
                check(*x)
    print("%d answers with the small model, %d wrong" % (asked, len(fails)), flush=True)

    # ---- READY says whether it is used, or why not ----
    for eng, cmd in engines:
        for kind, m in made.items():
            for name, guess, more, slots, says in (("used", "auto", (), 1, "FR_USED"), ("used, exact", "auto", ("--exact",), 1, "FR_USED"), ("used, four slots", "auto", (), 4, "FR_USED"),
                                                   ("guessing off", "off", (), 1, "FR_OFF"), ("its guesses off", "auto+0", (), 1, "FR_OFF"),
                                                   ("one token at a time", "auto", ("--no-batch",), 1, "FR_CANNOT")):
                got = T.ready(cmd, m[0], guess, "--mtp", m[5], *more, slots=slots)
                check("%s, %s, READY: %s" % (eng, kind, name), got == {"LAYER": says, "TABLE": ""}, got)

    # ---- damaged, and another model's ----
    model, ks, tens, sk, st, good, _, _ = made["dense"]
    whole, cases = T.emit(sk, st), []

    def bad(name, b, line, m=model):
        cases.append((name, m, put("bad/" + name.replace(" ", "-").replace("/", "-") + ".gguf", b), line))

    def key(name, value, t=None):
        return [[k, t or t_, value] if k == OWN + name else [k, t_, v] for k, t_, v in sk]

    def tensor(name, **kw):
        return [(n, kw.get("dims", d), kw.get("t", t), kw.get("data", b)) if n == name else (n, d, t, b) for n, d, t, b in st]
    head = 24 + len(T.packed(sk)[1])
    cases.append(("no such file", model, os.path.join(tmp, "nothing.gguf"), SAID + " cannot be opened"))
    bad("empty", b"", SAID + " isn't a whole GGUF file")
    for w in (30, head - 3, head + 40):
        bad("cut at %d" % w, whole[:w], SAID)
    bad("half", whole[:len(whole) // 2], SAID + ", tensor ")
    bad("a tensor twice", T.emit(sk, st + [st[0]]), "the tensor is there twice")
    bad("another family", T.emit([[k, t, G.s(b"gemma4") if k == "general.architecture" else v] for k, t, v in sk], st), SAID)
    bad("a family of as many letters", T.emit([[k, t, G.s(b"gemma3-assistant") if k == "general.architecture" else v] for k, t, v in sk], st), "general.architecture is not the model's")
    # its keys
    u = lambda v: struct.pack("<I", v)
    for n, v in (("block_count", 9), ("embedding_length", 100), ("embedding_length", 1 << 20), ("feed_forward_length", 0), ("feed_forward_length", 33),
                 ("attention.head_count", 65)):
        bad("%s %d" % (n, v), T.emit(key(n, u(v)), st), SAID)
    for n in ("block_count", "embedding_length", "feed_forward_length", "attention.head_count", "embedding_length_out", "attention.key_length", "attention.key_length_swa",
              "attention.head_count_kv", "attention.sliding_window_pattern"):
        bad("no " + n, T.emit([k for k in sk if k[0] != OWN + n], st), SAID)
    for n in ("attention.key_length", "attention.value_length", "attention.key_length_swa", "attention.value_length_swa", "attention.sliding_window",
              "rope.dimension_count", "rope.dimension_count_swa"):
        bad("another " + n, T.emit(key(n, u(S.number(sk, OWN + n) * 2)), st), "the two differ in " + n)
    for n in ("rope.freq_base", "rope.freq_base_swa", "attention.layer_norm_rms_epsilon"):
        bad("another " + n, T.emit(key(n, struct.pack("<f", S.number(sk, OWN + n) * 1.5)), st), "the two differ in " + n)
    bad("a width of a head as a text", T.emit(key("attention.sliding_window", G.s(b"9"), T.TEXT), st), SAID)
    bad("another size of model", T.emit(key("embedding_length_out", u(256)), st), "is for a Gemma 4 model of another size")
    bad("more heads than the model", T.emit(key("attention.head_count", u(8)), st), "its attention heads do not go with")
    bad("other KV heads", T.emit(key("attention.head_count_kv", struct.pack("<IQ4I", 4, 4, 1, 1, 1, 1)), st), "its attention heads do not go with")
    bad("no KV heads", T.emit(key("attention.head_count_kv", struct.pack("<IQ4I", 4, 4, 2, 2, 0, 1)), st), "its attention heads do not go with")
    bad("a short list of KV heads", T.emit(key("attention.head_count_kv", struct.pack("<IQ3I", 4, 3, 2, 2, 2)), st), "lacks a key")
    bad("a short pattern", T.emit(key("attention.sliding_window_pattern", struct.pack("<IQ3B", 7, 3, 1, 1, 1)), st), "lacks a key")
    # its tensors
    for n, d, t, b in st:
        bad("without " + n, T.emit(sk, [x for x in st if x[0] != n]), "lacks a tensor, or has it in another shape or type: " + n)
        if len(d) == 2:
            bad(n + " turned round", T.emit(sk, tensor(n, dims=d[::-1])) if d[0] != d[1] else T.emit(sk, tensor(n, dims=[d[0], d[1] // 2], data=b[:len(b) // 2])), "in another shape or type: " + n)
        else:
            bad(n + " as BF16", T.emit(sk, tensor(n, t=30, data=T.half(np.frombuffer(b, "<f4")))), "in another shape or type: " + n)
    n, d, t, b = next(x for x in st if x[0] == "blk.2.ffn_down.weight")
    bad("an infinity", T.emit(sk, tensor(n, data=b"\0\x7c" + b[2:])), n)
    n, d, t, b = next(x for x in st if x[0] == "output_norm.weight")
    bad("no number", T.emit(sk, tensor(n, data=struct.pack("<f", float("nan")) + b[4:])), n)
    n, d, t, b = next(x for x in st if x[0] == "rope_freqs.weight")
    bad("other positions", T.emit(sk, tensor(n, data=struct.pack("<f", 2.0) + b[4:])), n)
    n, d, t, b = next(x for x in st if x[0] == "token_embd.weight")
    bad("fewer tokens", T.emit(sk, tensor(n, dims=[d[0], d[1] - 32], data=b[:len(b) - 34 * d[0]])), n)
    # models that the file isn't for
    dense = T.apart(M.CASES["qwen35-layer"]["build"]())[1]
    bad("a Qwen's file", T.emit(*dense), "general.architecture is not the model's")
    cases.append(("a Llama", put("bad/llama.gguf", M.llama()), good, "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5"))
    cases.append(("a wider Gemma", put("bad/wide.gguf", M.gemma(dim=256, hidden=256, heads=8)), good, "is for a Gemma 4 model of another size"))

    def refuses(job):
        (eng, cmd), (name, m, f, line) = job
        r = T.ask(cmd, m, f, "--mtp", f)
        ok = r[0] == 78 and not r[2] and not r[3] and r[1].count("error:") == 1 and line in r[1]
        return "%s, %s" % (eng, name), ok, "%s, want %r" % ((r[0], r[1][-300:], len(r[2])), line)
    before, jobs = len(fails), [(e, c) for e in engines for c in cases if a.only in "%s, %s" % (e[0], c[0])]
    with ThreadPoolExecutor(a.jobs) as pool:
        for r in pool.map(refuses, jobs):
            check(*r)
    print("%d damaged or mixed-up files, %d wrong" % (len(jobs), len(fails) - before), flush=True)
    if a.left:
        for wipes in (True, False):
            for x in left(a.left, made["dense"][0], made["dense"][5], wipes):
                check(*x)
        print("what a request leaves behind: looked at", flush=True)
    if fails:
        print("the files stay in", tmp)
    else:
        shutil.rmtree(tmp)
    print("gemma_mtp_test: %d checks in %s, %d wrong" % (asked, ", ".join(e[0] for e in engines), len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
