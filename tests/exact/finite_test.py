#!/usr/bin/env python3
"""finite_test.py -- a result that is not finite ends the answer with an error (docs/EXACT.md).

  finite_test.py --bin NAME=CMD [--bin ...] [--bin35 NAME=CMD ...] [--no-point] [--no-score] [--slots N] [--flags "..."]
                 [--plain] [--gpu] [--proves]

Small random files. In one a token's embedding is infinite, so every logit after it is NaN: an answer that
reads it (or generates it: a bias picks it) stops there. In three others one row of the LM head gives +inf,
-inf or NaN, and the other logits are what they were. Asked of the worker: greedy, sampled, with
log-probabilities, with that id banned by a bias or refused by a grammar, several at once with --slots,
speculative steps, SCORE, POINT. Every one must end in ERROR 15 with the same text, no DONE, no token
picked from such logits; the next request must be answered as before. A weight in front of a sigmoid gate that is not
finite (one row of the gate, or all of them) ends every answer, too. A grammar's own -inf is no such
result: the finite file must answer under one. Nor is a temperature that makes logit / temperature overflow:
it gives temperature 0's tokens, after a bias and a grammar too. --no-point, --no-score: an engine that refuses those.
Every one of these files is refused at the start (weights_test.py): --any-weights starts the CPU engines in spite of it.
--proves: an engine that reads a known prompt after such a result (shared/prove.inc).  Where the file gives nothing else, it ends with
status 6 after the first error, and with TIE_PROVE=1 it doesn't start (status 78); where one token's embedding alone is infinite, it goes on.
An Apple GPU: --gpu --plain --no-point --no-spec --no-cli --flags "--exact -c 256".
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "ref"), HERE, os.path.join(HERE, "../../aarch64/tests"), os.path.join(HERE, "../../scripts")]
import model as ref  # noqa: E402
import models_test as M  # noqa: E402
import spec_test  # noqa: E402
import steps_test as S  # noqa: E402
import worker_test as W  # noqa: E402

CODE, TEXT = 15, b"the model's output is not finite"
PROMPT, POISON, ROW = [40, 61, 94, 139, 196], 77, 300
INF16 = struct.pack("<H", 0x7C00)


def with_rows(blob, emb=None, head=None, tied=False):
    """The file with an LM head of its own (tied: an engine that has none; the embedding is it); emb: this token's embedding is infinite; head: row ROW's signs (0: half of each, so NaN)."""
    (nk, kv), tens = S.parse(blob)
    t = {x[0]: x for x in tens}
    e = t["token_embd.weight"]
    if tied:
        t["output.weight"] = e
    elif "output.weight" not in t:
        t["output.weight"] = ["output.weight", e[1], e[2], bytes(e[3])]
        tens.append(t["output.weight"])
    dim = min(e[1])
    size = dim // 32 * 34
    if emb is not None:
        b = bytearray(e[3])
        for k in range(dim // 32):
            b[emb * size + 34 * k:emb * size + 34 * k + 2] = INF16
        e[3] = bytes(b)
    if head is not None:
        b = bytearray(t["output.weight"][3])
        for k in range(dim // 32):
            b[ROW * size + 34 * k:ROW * size + 34 * (k + 1)] = INF16 + head[32 * k:32 * (k + 1)].astype(np.int8).tobytes()
        t["output.weight"][3] = bytes(b)
    return S.emit((nk, kv), tens)


# what a sigmoid comes after; Qwen3.5's attn_q has, for each head, its query's rows and then its gate's, and its attn_gate goes
# through a SiLU
GATES = {"muse": ["attn_gate"], "inkling": ["attn_gate"], "qwen4": ["attn_gate", "attn_qkv_gate", "attn_q", "ssm_beta", "ffn_gate_inp_shexp"],
         "qwen35": ["attn_q", "ssm_beta"], "qwen35-moe": ["attn_q", "ssm_beta", "ffn_gate_inp_shexp"]}


def gates(a, tmp):
    """Files whose gates have a weight that is not finite: (what it is, the engines, the file, more flags)."""
    out = []
    for fam, build, bins in (("muse", lambda: M.muse(small=("o", "down"), cap=0.25), a.bin), ("inkling", M.inkling, a.bin),
                             ("qwen35", M.qwen35, a.bin35), ("qwen35-moe", lambda: M.qwen_moe("qwen36"), a.bin35), ("qwen4", M.qwen4, a.bin35)):
        if not bins or a.gpu:
            continue
        blob, more = build(), []
        if isinstance(blob, tuple):
            more = ["--ple", os.path.join(tmp, fam + ".ple")]
            with open(more[1], "wb") as f:
                f.write(blob[1])
            blob = blob[0]
        head, tens = S.parse(blob)
        seen, shape = set(), {t[0]: t[1] for t in tens}
        for i, (tensor, dims, t, data) in enumerate(tens):
            kind = tensor.split(".", 2)[-1].removesuffix(".weight")
            if kind not in GATES[fam] or kind in seen or t not in (M.Q8, M.F32T):
                continue
            seen.add(kind)
            first = shape[tensor.replace("attn_q.", "attn_q_norm.")][0] * dims[0] // 32 * 34 if kind == "attn_q" else 0
            for what, scale, value in ("inf", 0x7C00, np.inf), ("nan", 0x7E00, np.nan):
                for every in False, True:
                    b, size = bytearray(data), 34 if t == M.Q8 else 4
                    for k in range(first, len(b) if every else first + size, size):
                        b[k:k + size - 32 * (t == M.Q8)] = struct.pack("<H", scale) if t == M.Q8 else struct.pack("<f", value)
                    path = os.path.join(tmp, "%s-%d-%s-%d.gguf" % (fam, i, what, every))
                    with open(path, "wb") as f:
                        f.write(S.emit(head, tens[:i] + [[tensor, dims, t, bytes(b)]] + tens[i + 1:]))
                    out.append(("%s, %s in %s %s" % (fam, what, "all of" if every else "the first of", tensor), bins, path, more))
    return out


class Engine:
    def __init__(self, cmd, path, flags, **env):
        self.p = subprocess.Popen(cmd + ["-m", path, "--worker"] + flags, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ, **env))
        kind, _, b = self.read()
        self.ok = kind == W.T_READY
        self.slots = self.ok and W.ready_more(b)[0] > 1 # (Qwen3.5 has no slots)

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return 0, 0, b""
        n, _, kind, slot = struct.unpack("<IBBH", h)
        return kind, slot, self.p.stdout.read(n)

    def ask(self, *reqs):
        """Each request (kind, payload) in its own slot; per request its tokens, the count of its other frames, and its last frame."""
        for i, (kind, payload) in enumerate(reqs):
            self.p.stdin.write(W.frame(kind, payload, reserved=i))
        self.p.stdin.flush()
        out, left = [[[], 0, None] for _ in reqs], len(reqs)
        while left:
            kind, slot, b = self.read()
            r = out[slot] if slot < len(out) else out[0]
            if kind == W.T_TOKEN:
                r[0].append(struct.unpack_from("<I", b)[0])
            elif kind in (0, W.T_ERROR, W.T_DONE, spec_test.T_SPECD):
                r[2] = (kind, b)
                if kind == 0:
                    return out
                left -= 1
            else:
                r[1] += 1
        return out

    def ended(self, status):
        """What is wrong if it hasn't ended by itself with this status, saying why."""
        try:
            said = self.p.communicate(timeout=60)[1]
        except subprocess.TimeoutExpired:
            self.p.kill()
            return "it goes on"
        if self.p.returncode == 0:                      # (communicate has closed its input: that ended it, not the error)
            return "it goes on: status 0 when its input ends, %r" % said[-200:]
        return None if self.p.returncode == status and b"error: a known prompt gives no finite result" in said else "status %d, %r" % (self.p.returncode, said[-200:])

    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        self.p.stderr.close()
        self.p.wait()


def is_error(end):
    return end[0] == W.T_ERROR and len(end[1]) >= 8 and struct.unpack_from("<I", end[1])[0] == CODE and end[1][8:] == TEXT


def run(cmd, paths, a, want, tied):
    """The list of what is wrong."""
    bad, tok = [], W.seg_tokens
    base = shlex.split(a.flags)
    slots = ["--slots", str(a.slots)] if a.slots else []

    def gen(ids, **kw):
        return W.T_GENERATE, W.generate_payload([tok(ids)], **dict(dict(max_tokens=4, seed=5), **kw))

    def check(name, r, tokens=(), other=0):
        if not (r[2] and is_error(r[2])) or r[0] != list(tokens) or r[1] > other:
            bad.append("%s: tokens %s, %d other frames, then %r" % (name, r[0], r[1], r[2]))

    score = W.T_SCORE, W.score_payload([tok(PROMPT)], [([], [[tok([5])], [tok([6, 7])]])])
    score2 = W.T_SCORE, W.score_payload([tok(PROMPT)], [([], [[tok([5])], [tok([POISON, 7])]])])
    point = W.T_POINT, W.point_payload([tok(PROMPT)], [[[tok([5, POISON])]]])
    ban = [(ROW, -100.0)]
    ways = [("greedy", {}), ("sampled", dict(temp=0.8)), ("log-probabilities", dict(top_n=3)), ("banned by a bias", dict(bias=ban)),
            ("banned, sampled", dict(bias=ban, temp=0.8, top_p=1.0)), ("under a grammar", dict(grammar=(1, b""))),
            ("under a grammar, sampled", dict(grammar=(1, b""), temp=0.8))]
    ways = [w for w in ways if not (a.plain and set(w[1]) - {"temp"})]
    for flags in ([], ["--no-batch"]) if a.batch else ([],):
        for name in ("+inf", "-inf", "nan", "embedding"):
            e = Engine(cmd, paths[name], base + slots + flags)
            if not e.ok:
                return ["no READY: " + e.p.stderr.read().decode(errors="replace").strip()[-300:]]
            tag = " ".join([name] + flags) + ", "
            wrong = a.proves and (name != "embedding" or tied)

            def ask(*reqs):
                nonlocal e
                r = e.ask(*reqs)
                if wrong:
                    left = e.ended(6)
                    if left:
                        bad.append(tag + "after the error: " + left)
                    e = Engine(cmd, paths[name], base + slots + flags)
                return r
            if a.proves:                        # started again
                again = Engine(cmd, paths[name], base + slots + flags, TIE_PROVE="1")
                if again.ok == wrong:
                    bad.append(tag + "TIE_PROVE=1: " + ("READY" if again.ok else "no READY"))
                if wrong:
                    left = again.ended(78)
                    if left:
                        bad.append(tag + "TIE_PROVE=1: " + left)
                else:
                    r = again.ask(gen(PROMPT))[0]
                    if r[0] != want or r[2][0] != W.T_DONE:
                        bad.append(tag + "TIE_PROVE=1, then a request: %s, not %s" % (r, want))
                    again.close()
            ids = PROMPT + [POISON] if name == "embedding" else PROMPT
            if name == "embedding" and tied:    # (every logit row of that id is NaN too: the vector alone)
                if a.point:
                    check(tag + "POINT", ask(point)[0])
                e.close()
                continue
            for way, kw in ways:
                check(tag + way, ask(gen(ids, **kw))[0])
            if a.slots and e.slots:
                for i, r in enumerate(ask(*[gen(ids[i % 3:], **kw) for i, (_, kw) in enumerate(ways[:a.slots])])):
                    if name == "embedding" or i % 3 == 0:
                        check(tag + "slot %d" % i, r)
            if a.score:
                check(tag + "SCORE", ask(score2 if name == "embedding" else score)[0], other=1 if name == "embedding" else 0)
            if a.spec and not (slots and e.slots):
                body = struct.pack("<IIIfQII", spec_test.F_RESET | spec_test.F_PROMPT, 8, 0, 0.0, 0, 1, 0) + tok(ids)
                r = ask((spec_test.T_SPEC, body))[0]
                if not is_error(r[2]) and struct.unpack_from("<I", r[2][1])[0] not in (4, 5):
                    bad.append(tag + "SPEC: %r" % (r,))
            if name == "embedding":
                if a.point:
                    check(tag + "POINT", ask(point)[0])
                r = ask(gen(PROMPT))[0]
                if r[0] != want or r[2][0] != W.T_DONE:
                    bad.append(tag + "the next request: %s, not %s" % (r, want))
                if not a.plain:                 # generated: the bias picks it, the pass that reads it has no answer
                    check(tag + "generated", ask(gen(PROMPT, bias=[(POISON, 100.0)]))[0], [POISON])
                    r = ask(gen(PROMPT, grammar=(1, b"")))[0]
                    if r[2][0] != W.T_DONE or not r[0]:
                        bad.append(tag + "a grammar over finite logits: %s" % (r,))
                    # a temperature so small that logit / temperature is not finite: temperature 0's tokens
                    for way, kw in (("", {}), (", its pick banned", dict(bias=[(want[0], -100.0)])), (", a grammar", dict(grammar=(1, b"")))):
                        cold = [ask(gen(PROMPT, temp=t, top_p=p, **kw))[0][0] for t, p in ((0.0, 1.0), (1e-37, 1.0), (1e-38, 0.9), (1e-39, 1.0), (1e-45, 0.9))]
                        if any(c != cold[0] for c in cold) or not cold[0] or way and cold[0][0] == want[0]:
                            bad.append(tag + "temperatures 0 to 1e-45%s: %s" % (way, cold))
                    if a.slots > 1 and e.slots:
                        r = ask(gen(PROMPT), gen(PROMPT, bias=[(POISON, 100.0)]))
                        check(tag + "generated, the other slot", r[1], [POISON])
                        if r[0][0] != want or r[0][2][0] != W.T_DONE:
                            bad.append(tag + "the slot beside it: %s, not %s" % (r[0], want))
            e.close()
    if a.cli:
        for name in ("+inf", "-inf", "nan", "embedding"):
            ids = PROMPT + [POISON] * (name == "embedding")
            for more in [["-n", "4"]] * (name != "embedding" or not tied) + [["--embed", os.devnull]] * (name == "embedding"):
                r = subprocess.run(cmd + ["-m", paths[name], "--tokens", ",".join(map(str, ids))] + more + base, stdin=subprocess.DEVNULL, capture_output=True)
                if r.returncode != 1 or r.stderr.splitlines()[-1:] != [b"error: " + TEXT]:
                    bad.append("%s %s: exit %d, %r" % (name, more[0], r.returncode, r.stderr[-200:]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", default=[])
    ap.add_argument("--bin35", action="append", default=[])
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--flags", default="--exact -c 256 -t 2 --any-weights")
    ap.add_argument("--slots", type=int, default=0)
    for o in ("point", "score", "spec", "cli", "batch"):
        ap.add_argument("--no-" + o, dest=o, action="store_false")
    ap.add_argument("--plain", action="store_true", help="an engine without biases, grammars and log-probabilities")
    ap.add_argument("--proves", action="store_true", help="an engine that reads a known prompt after such a result")
    ap.add_argument("--gpu", action="store_true", help="a file of the types and shape the GPU engines take")
    a = ap.parse_args()
    ref.load(build_dir=a.lib_dir, cc=a.cc)
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        for fam, blob, bins in (("qwen3", M.qwen3(shape=M.P4, mtypes=M.of(M.Q4K, emb=M.Q8)) if a.gpu else M.qwen3(shape=(64, 96, 2, 2, 1, 32)), a.bin), ("qwen35", None, a.bin35)):
            if not bins:
                continue
            blob, tied = blob or M.qwen35(), fam == "qwen35"
            paths = {}

            def put(name, b):
                paths[name] = os.path.join(tmp, "%s%s.gguf" % (fam, name))
                with open(paths[name], "wb") as f:
                    f.write(b)
            put("plain", with_rows(blob, tied=tied))
            m = ref.Model(paths["plain"], 0)
            want = [g[0] for g in m.greedy(PROMPT, 4)]
            h = ref.Model(paths["plain"], 0).point(PROMPT[:-1], [[[PROMPT[-1]]]])[0][3]
            sign = np.where(h >= 0, 64, -64)
            put("+inf", with_rows(blob, head=sign, tied=tied))
            put("-inf", with_rows(blob, head=-sign, tied=tied))
            half = np.where(np.arange(len(h)) < len(h) // 2, sign, -sign)
            put("nan", with_rows(blob, head=half, tied=tied))
            put("embedding", with_rows(blob, emb=POISON, tied=tied))
            for name, row in (("+inf", np.inf), ("-inf", -np.inf), ("nan", np.nan)):
                z = ref.Model(paths[name], 0).logits(PROMPT, None)[-1]
                if not (z[ROW] == row or np.isnan(z[ROW]) and np.isnan(row)) or np.isfinite(z).sum() != z.size - 1:
                    print("BAD  %s: the file does not give what it should: %r" % (name, z[ROW]))
                    fails += 1
            for b in bins:
                name, cmd = b.split("=", 1)
                bad = run(shlex.split(cmd), paths, a, want, tied)
                fails += bool(bad)
                print("%s %s %s%s" % ("FAIL" if bad else "ok  ", name, fam, " --slots %d" % a.slots if a.slots else ""))
                for x in bad[:12]:
                    print("     " + x)
        made, wrong = gates(a, tmp), 0
        for what, bins, path, more in made:
            for b in bins:
                e = Engine(shlex.split(b.split("=", 1)[1]), path, shlex.split(a.flags) + more)
                r = e.ask((W.T_GENERATE, W.generate_payload([W.seg_tokens(PROMPT * 3)], max_tokens=4, seed=5)))[0] if e.ok else None
                if not r or not is_error(r[2]) or r[0]:
                    wrong += 1
                    print("     %s: %s" % (what, r or "no READY"))
                e.close()
        if made:
            print("%s gates that are not finite: %d files" % ("FAIL" if wrong else "ok  ", len(made)))
        fails += bool(wrong)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
