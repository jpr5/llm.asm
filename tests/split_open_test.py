#!/usr/bin/env python3
"""split_open_test.py -- who may be at the other end of --split, and that engines in worker mode stay in step.

  split_open_test.py --bin ENGINE [--run PREFIX]

Two engines on one small file.  The door: a socket to another address than this machine's own is refused without
--split-unencrypted and --split-secret; a secret is proven, never sent; the proof is Python's hmac over the greetings, and
an end that sends the engine's own bytes back, or has another secret or none, is refused; other modes, another context or
another prompt or steering too.  The worker: both engines get the same frames, one of them later than the other, cancels and all, and
give the same tokens as one engine alone.
"""
import argparse
import hashlib
import hmac
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../aarch64/tests"), os.path.join(HERE, "steer")]
import gen_deepseek_gguf  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_qwen4_gguf  # noqa: E402
import kernel_test as K  # noqa: E402
import split_test as S  # noqa: E402
import worker_test as W  # noqa: E402

HELLO = 96


def own_address():
    """An address of this machine that isn't 127.x.x.x."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))             # (sends nothing)
        a = s.getsockname()[0]
    if a.startswith("127."):
        sys.exit("this test needs an address besides 127.0.0.1")
    return a


def line_at(address, family=socket.AF_INET):
    def pair():
        with socket.create_server((address, 0), family=family) as s:
            a = socket.create_connection(s.getsockname()[:2])
            return a, s.accept()[0]
    return pair


def exactly(s, n):
    b = b""
    while len(b) < n:
        d = s.recv(n - len(b))
        if not d:
            break
        b += d
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    cmd, bad = shlex.split(a.run) + [a.bin], []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    with tempfile.TemporaryDirectory(prefix="split-open-") as tmp:
        model = os.path.join(tmp, "m.gguf")
        with open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb") as f:
            tpl = f.read()
        with open(model, "wb") as f:
            f.write(G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes={})[0])
        ids = ",".join(map(str, S.IDS[:40]))

        def secret(name, data):
            p = os.path.join(tmp, name)
            with open(p, "wb") as f:
                f.write(data)
            return ["--split-secret", p]

        def run(more, line=S.pair, prompts=(ids, ids)):
            """Two engines with these options: their statuses, texts and lines."""
            return S.finish(S.start(cmd, 2, lambda p: ["-m", model, "--tokens", prompts[p], "-n", "6", "-t", "1", "-c", "256", *more[p]], line), 60)

        def refused(what, more, text, line=S.pair, **kw):
            r = run(more, line, **kw)
            check(all(x[0] == 1 for x in r) and any(text in x[2] for x in r), "%s: refused (%s)" % (what, r[0][2].strip().split("\n")[-1][:110]))

        want = subprocess.run(cmd + ["-m", model, "--tokens", ids, "-n", "6", "-t", "1", "-c", "256"], capture_output=True).stdout
        far, plain = line_at(own_address()), ["--split-unencrypted"]
        key, other = secret("key", os.urandom(32)), secret("other", os.urandom(32))
        long = secret("long", os.urandom(4096))

        # the door
        elsewhere = "another address than this machine's own"
        refused("another address", ([], []), elsewhere, far)
        refused("another address, with the switch alone", (plain, plain), elsewhere, far)
        refused("another address, with a secret alone", (key, key), elsewhere, far)
        open_ways = [("another address, with both", far, plain + key), ("a secret of 4,096 bytes", far, plain + long), ("a secret of 64", S.pair, secret("k64", os.urandom(64))),
                     ("a secret of 65", S.pair, secret("k65", os.urandom(65))), ("127.0.0.1", S.pair, []), ("a UNIX socket", socket.socketpair, [])]
        try:
            line_at("::1", socket.AF_INET6)()
            open_ways.append(("::1", line_at("::1", socket.AF_INET6), []))
        except OSError:
            print("  -  no IPv6 here")
        for what, line, more in open_ways:
            r = run((more, more), line)
            check(all(x[0] == 0 and x[1] == want for x in r), "%s: one engine's text %s" % (what, "" if r[0][0] == 0 else r[0][2][-200:]))
        refused("another secret", (key, other), "another secret")
        refused("a secret on one machine only", (key, []), "one machine was given a secret")
        for what, more in (("a secret of 31 bytes", secret("short", b"x" * 31)), ("a secret of 4,097 bytes", secret("big", b"x" * 4097)), ("an empty secret", secret("none", b"")),
                           ("no such file", ["--split-secret", tmp + "/no"]), ("a folder", ["--split-secret", tmp])):
            refused(what, (more, more), "--split-secret wants")
        for v in ("x", "", "1000001", "5s", "-1"):
            refused("--split-wait %r" % v, (["--split-wait", v],) * 2, "--split-wait wants")
        r = S.finish([subprocess.Popen(cmd + ["-m", model, "--tokens", ids, "--split", "1/2:0"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)], 20)[0]
        check(r[0] == 1 and "a connected socket" in r[2], "no socket: refused")

        # who greets has to know the secret: this test is machine 1
        with open(key[1], "rb") as f:
            k = f.read()

        def machine1(proof):
            """The engine as machine 0 with the key, and this test at the other end: what the engine says of proof(ours, its, its proof)."""
            x, y = S.pair()
            p = subprocess.Popen(cmd + ["-m", model, "--tokens", ids, "-n", "6", "-c", "256", "--split", "1/2:%d" % x.fileno(), "--split-wait", "20", *key],
                                 pass_fds=[x.fileno()], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            x.close()
            its = exactly(y, HELLO)
            ours = its[:64] + (os.urandom(32) if proof != "echo" else its[64:])
            y.sendall(ours)
            its_proof = exactly(y, 32)
            right = hmac.new(k, b"TIE split proof\0" + struct.pack("<II", 0, 1) + its + ours, hashlib.sha256).digest()
            mine = hmac.new(k, b"TIE split proof\0" + struct.pack("<II", 1, 0) + ours + its, hashlib.sha256).digest()
            y.sendall({"right": mine, "echo": its_proof, "bit": mine[:-1] + bytes([mine[-1] ^ 1]), "none": bytes(32)}[proof])
            more = exactly(y, 16) if proof == "right" else b""
            y.close()
            return its_proof == right, len(more) == 16, S.finish([p], 30)[0]
        for proof, line in (("right", "ended, or it is out of step"), ("echo", "another secret"), ("bit", "another secret"), ("none", "another secret")):
            its_right, goes_on, r = machine1(proof)
            check(its_right and goes_on == (proof == "right") and r[0] == 1 and line in r[2], "HMAC-SHA-256, %s proof from the other end: %s" % (proof, r[2].strip().split("\n")[-1][:110]))

        # what else has to be alike
        refused("another prompt", ([], []), "other tokens than here", prompts=(ids, ids[:-1] + str(int(ids[-1]) ^ 1)))
        refused("a longer prompt", (["--split-wait", "3"],) * 2, "error: --split: ", prompts=(ids, ids + ",41"))
        refused("another context", ([], ["-c", "512"]), "another context length")
        refused("fast on one machine", ([], ["--fast"]), "another context length")
        refused("another KV cache", (["--fast", "--kv", "f32"], ["--fast", "--kv", "f16"]), "another context length")

        # worker mode: the same frames for both, late for one of them
        def worker(n, frames, lag):
            """n engines; frames: (answers that have to be over, seconds after that, bytes); machine p gets them p * lag later
            -> their TOKEN and DONE frames, without the times"""
            x, y = S.pair()
            ps, out, over = [], [None] * n, threading.Condition()
            ended = [0] * n
            for p in range(n):
                fd = (x, y)[p].fileno()
                ps.append(subprocess.Popen(cmd + ["-m", model, "-c", "1024", "-t", "1", "--slots", "1", "--worker"] + (["--split", "%d/2:%d" % (p + 1, fd)] if n > 1 else []),
                                           pass_fds=[fd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
            x.close(), y.close()

            def feed(p):
                time.sleep(p * lag)
                try:
                    for answers, wait, b in frames:
                        with over:
                            over.wait_for(lambda: ended[p] >= answers, 60)
                        time.sleep(wait)
                        ps[p].stdin.write(b)
                        ps[p].stdin.flush()
                    with over:
                        over.wait_for(lambda: ended[p] >= sum(b[5] == W.T_GENERATE for _, _, b in frames), 60)
                    ps[p].stdin.close()
                except OSError:
                    pass

            def read(p):
                got = []
                while head := ps[p].stdout.read(8):
                    size, _, kind = struct.unpack_from("<IBB", head)
                    body = ps[p].stdout.read(size)
                    if kind in (0x83, 0x84):
                        with over:
                            ended[p] += 1
                            over.notify_all()
                    if kind == 0x82:
                        got.append(struct.unpack_from("<I", body)[0])
                    elif kind != 0x81:
                        got.append((kind, body[:16] + body[32:]))
                out[p] = got
            for f in (feed, read):
                for p in range(n):
                    threading.Thread(target=f, args=(p,), daemon=True).start()
            res = []
            for p in ps:
                try:
                    p.wait(120)
                except subprocess.TimeoutExpired:
                    p.kill()
                res.append((p.wait(), p.stderr.read().decode(errors="replace")))
            time.sleep(0.2)
            return res, out
        ask = lambda n, k, **kw: W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(S.IDS[:n])], max_tokens=k, **kw))
        plainly = [(0, 0, ask(60, 20)), (1, 0.1, ask(90, 20, temp=0.8, seed=7)), (2, 0, ask(30, 9, reset=False)), (3, 0.3, ask(70, 5))]
        (_, one), (res, two) = worker(1, plainly, 0), worker(2, plainly, 0.25)
        check(all(r[0] == 0 for r in res) and two[0] == two[1] == one[0] and sum(isinstance(t, int) for t in one[0]) > 30, "worker: four requests, machine 1 gets them 0.25 s later: one engine's answers %s" % ("" if two[0] == two[1] == one[0] else [[r[0] for r in res], one[0], *two]))
        stopped = 0
        for i in range(8):
            frames = [(0, 0, ask(150, 700)), (0, 0.02 + 0.03 * i, W.frame(W.T_CANCEL)), (1, 0.1, ask(20, 6))]
            res, two = worker(2, frames, 0.15 * (i % 3))
            whole = all(r[0] == 0 for r in res) and two[0] == two[1]
            stopped += whole and len([t for t in two[0] if isinstance(t, int)]) < 706
            if not whole:
                check(False, "worker: a cancel after %d ms: %s" % (20 + 30 * i, [r[1][-200:] for r in res]))
        check(stopped >= 4, "worker: cancels at 8 moments, seen late by machine 1: both stop at the same token (%d stopped before the end)" % stopped)
        # what generating computes, with every mix of row types: the bytes of each token's probabilities.  A file's q, k and v,
        # one product, may be rows of two types there
        def told(cmd1, path, mode, n, more=()):
            x, y = S.pair()
            table = ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []
            ps = [subprocess.Popen(cmd1 + ["-m", path, *table, "-c", "512", "-t", "2", mode, "--worker", *more] + (["--split", "%d/2:%d" % (p + 1, s.fileno())] if n > 1 else []),
                                   pass_fds=[s.fileno()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for p, s in zip(range(n), (x, y))]
            x.close(), y.close()
            for p in ps:
                p.stdin.write(W.frame(W.T_GENERATE, W.generate_payload([W.seg_tokens(S.IDS[:30])], max_tokens=12, top_n=3)))
                p.stdin.flush()
            res = []
            for p in ps:
                got, kind = [], 0
                while kind not in (0x83, 0x84) and (head := p.stdout.read(8)):
                    size, _, kind = struct.unpack_from("<IBB", head)
                    body = p.stdout.read(size)
                    got += [body] if kind in (0x82, 0x86) else []
                res.append(got)
            for p in ps:
                p.stdin.close()
                p.wait(20)
            return res
        q4 = {p + ".weight": G.T_Q4_K for p in S.PROJ}
        for name, types in {
                "q8_0": {}, "q4_k": q4, "v q6_k": {**q4, "attn_v.weight": G.T_Q6_K}, "down q6_k": {**q4, "ffn_down.weight": G.T_Q6_K}, "head q6_k": {**q4, "token_embd.weight": G.T_Q6_K},
                "as Q4_K_M, the first layer": {**q4, "blk.0.attn_v.weight": G.T_Q6_K, "blk.0.ffn_down.weight": G.T_Q6_K, "token_embd.weight": G.T_Q6_K},
                "as Q4_K_M, the second layer": {**q4, "blk.1.attn_v.weight": G.T_Q6_K, "blk.1.ffn_down.weight": G.T_Q6_K, "token_embd.weight": G.T_Q6_K},
                "q6_k": {p + ".weight": G.T_Q6_K for p in S.PROJ + ["token_embd"]}, "q5_k, v and down q6_k": {**{p + ".weight": G.T_Q5_K for p in S.PROJ}, "attn_v.weight": G.T_Q6_K, "ffn_down.weight": G.T_Q6_K},
                "q4_0": {p + ".weight": G.T_Q4_0 for p in S.PROJ}, "f16": {p + ".weight": G.T_F16 for p in S.PROJ}}.items():
            path = os.path.join(tmp, "mix.gguf")
            with open(path, "wb") as f:
                f.write(G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes=types)[0])
            for mode in ("--exact", "--fast-native", "--fast-prompt"):
                (one,), two = told(cmd, path, mode, 1), told(cmd, path, mode, 2)
                check(len(one) == 24 and two == [one, one], "written, %s, %s: one engine's probabilities%s" % (name, mode, "" if two == [one, one] else "; the first other one: %s" % [
                    next((i for i, (u, v) in enumerate(zip(one, t)) if u != v), min(len(one), len(t))) for t in two]))
        # steering: every machine takes the same direction out of the values that all have whole; with two different ones the
        # answer would be wrong without a word, so the greeting compares them
        path, rng, plans = os.path.join(tmp, "steered.gguf"), np.random.default_rng(5), []
        with open(path, "wb") as f:
            f.write(G.build(np.random.default_rng(3), tpl, shape=S.SHAPE, mtypes=q4)[0])
        for i in range(2):
            v = rng.standard_normal(S.SHAPE[0]).astype("<f4")
            plans.append(os.path.join(tmp, "plan%d" % i))
            with open(plans[-1], "wb") as f:
                f.write(K.plan(S.SHAPE[0], {1: [(1.5, 0.0, v, v / np.dot(v, v))]}))
        (plain,), (one,), two = told(cmd, path, "--exact", 1), told(cmd, path, "--exact", 1, ["--steer", plans[0]]), told(cmd, path, "--exact", 2, ["--steer", plans[0]])
        check(len(one) == 24 and one != plain and two == [one, one], "steered: one engine's probabilities, and not those without steering")
        for what, more in (("two different directions", [["--steer", p] for p in plans]), ("one machine steered, the other not", [["--steer", plans[0]], []])):
            x, y = S.pair()
            ps = [subprocess.Popen(cmd + ["-m", path, "-c", "512", "-t", "2", "--exact", "--tokens", "40,41,42", "-n", "2", *m, "--split", "%d/2:%d" % (p + 1, s.fileno())],
                                   pass_fds=[s.fileno()], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for p, s, m in zip(range(2), (x, y), more)]
            x.close(), y.close()
            res = [(p.communicate(timeout=60), p.returncode) for p in ps]
            check(all(r[1] == 1 and not r[0][0] for r in res) and any(b"was given another steering" in r[0][1] for r in res), "%s: refused %s" % (what, [r[0][1][-150:] for r in res]))
        if S.runs("deepseek"):
            blob, rows, width = gen_deepseek_gguf.build(np.random.default_rng(7), **S.DEEP)
            for name, b in (("deep.gguf", blob), ("deep.gguf.ple", gen_qwen4_gguf.build_ple(np.random.default_rng(8), rows, width, G.T_Q8_0))):
                with open(os.path.join(tmp, name), "wb") as f:
                    f.write(b)
            # at a fold every machine has the four copies whole, and the attention's output; a plan for the stream after a layer isn't for this model
            v = rng.standard_normal(S.DEEP["dim"]).astype("<f4")
            v /= np.linalg.norm(v)
            for name, layers, place in (("fold", (0, 1, 2), 3), ("after", (1,), 0)):
                with open(os.path.join(tmp, name), "wb") as f:
                    f.write(K.plan(S.DEEP["dim"], {l: [(1.5, 0.0, v, v)] for l in layers}, place=place))
            path, more = tmp + "/deep.gguf", ["--steer", tmp + "/fold"]
            (plain,), (one,), two = told(cmd, path, "--exact", 1), told(cmd, path, "--exact", 1, more), told(cmd, path, "--exact", 2, more)
            check(len(one) == 24 and one != plain and two == [one, one], "DeepSeek V4.1, steered at its folds: one engine's probabilities, and not those without steering")
            r = subprocess.run(cmd + ["-m", path, "--ple", path + ".ple", "-c", "512", "-t", "2", "--tokens", "40,41,42", "-n", "2", "--steer", tmp + "/after"], capture_output=True)
            check(r.returncode == 78 and b"another number of copies" in r.stderr, "DeepSeek V4.1 with a plan for one copy: refused, not left out without a word: %s" % r.stderr[-150:])
    print("split_open_test: %s" % ("%d failed" % len(bad) if bad else "right"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
