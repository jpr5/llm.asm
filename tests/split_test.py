#!/usr/bin/env python3
"""split_test.py -- a dense model over several engine processes (--split) gives one engine's bytes.

  split_test.py --bin ENGINE [--run PREFIX] [--machines 2,3,4]

Small Qwen3 files of three kinds of rows (Q8_0; Q4_K with Q6_K; Q4_0), a gpt-oss and a DeepSeek V4.1 file with MXFP4 experts, and Qwen's
mixtures of experts (Qwen3.6, with Q8_0 and with Q4_K experts, Qwen3-Next and Qwen3-30B-A3B), which on x86-64 are asm-llm-qwen35's. For each: one engine, then 2, 3 and 4 of them
joined by TCP sockets on this machine, each with another number of threads. The logits after every token of a prompt,
the greedy tokens and the last logits have to be the same bytes in every process; the prompt is read in chunks and one
token at a time. Then what goes wrong has to end in a line and a status, not in an answer or a wait: a machine that
stops in the middle, one that hangs, numbers that change on the way, two machines with different models, values of --split that make no sense, and a family that isn't
split yet. And each process has to keep its own rows only: its memory is measured with a file of 90 MB.
"""
import argparse
import os
import platform
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../aarch64/tests")]
import gen_deepseek_gguf  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_moe_gguf  # noqa: E402
import gen_qwen4_gguf  # noqa: E402
import gemma_test  # noqa: E402
import gptoss_test  # noqa: E402

SHAPE = (512, 1024, 2, 8, 4, 128)               # every product has at least 512 rows, the least that is split
MOE = dict(dim=576, heads=8, kvh=2, hd=64, layers=3, experts=8, used=3, ffn=672, window=20)
# groups of 96 rows, so that a machine's part of them ends inside a group; hd, the index and the streams split too
DEEP = dict(dim=512, heads=8, hd=512, rot=64, qr=512, groups=8, orank=96, ih=8, ihd=128, experts=8, used=3, ffn=672, ehd=128,
            ratios=(0, 2, 1), kv_from=(1, 2), index_from=(1, 2), cand_from=2, engram=(1,))
PROJ = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
KINDS = {"q8_0": {}, "q4_k": dict({p + ".weight": G.T_Q4_K for p in PROJ}, **{"attn_v.weight": G.T_Q6_K, "ffn_down.weight": G.T_Q6_K, "token_embd.weight": G.T_Q6_K}),
         "q4_0": {p + ".weight": G.T_Q4_0 for p in PROJ}, "gpt-oss": "gpt-oss", "deepseek": "deepseek"}
EXPS = ["ffn_%s_exps.weight" % x for x in ("gate", "up", "down")]
MIX = dict(dim=768, heads=8, kv_heads=2, head_dim=64, E=8, used=3, F=768, Fs=1536, layers=4, ctx=2048)
MIXES = {"qwen3.6": MIX, "qwen3.6 q4_k": dict(MIX, mtypes=dict.fromkeys(EXPS, G.T_Q4_K)),
         # (rows of one matrix, or of one product, in two weight types)
         "qwen3.6 mixed": dict(MIX, mtypes=dict.fromkeys(["attn_q.weight", "attn_qkv.weight", "ffn_up_shexp.weight", "ffn_down_exps.weight"], G.T_Q4_K)),
         "qwen3-next": dict(MIX, nxt=True), "qwen3 a3b": dict(MIX, q3m=True)}
IDS = [40 + (7 * i + 3 * i * i) % 800 for i in range(150)]

# 26B-A4B's layers have experts beside the dense feed-forward part, 31B's haven't
GEMMA = dict(dim=768, hidden=1536, pattern=(1, 1, 0, 1, 0), heads=8, kvs=2, hds=64, kvg=2, hdg=128, window=20, ctx=2048)
GEMMAS = {"gemma4 26b": dict(GEMMA, moe=(8, 3, 768)), "gemma4 26b q4_k": dict(GEMMA, moe=(8, 3, 768), types=dict(gu_exps=G.T_Q4_K, down_exps=G.T_Q4_K, q=G.T_Q4_K)),
          "gemma4 31b": GEMMA}
KINDS.update(GEMMAS)
E2B = dict(ple=64)                              # (no machine splits it)

# Qwen4: a table of n-gram rows beside the model, two mixers a layer
QWEN4 = dict(dim=512, heads=16, kv_heads=4, head_dim=64, E=8, used=3, F=768, Fs=1536)
Q4K = ["attn_q.weight", "attn_output.weight", "ssm_out.weight", "hc_attn_down_inject.weight", "ple_key.weight"] + EXPS
MIXES.update({"qwen4": QWEN4, "qwen4 q4_k": dict(QWEN4, mtypes=dict.fromkeys(Q4K, G.T_Q4_K))})


def write(path, blob):
    with open(path, "wb") as f:
        f.write(blob)


def table(path):
    """The option for the table beside a model, if it has one."""
    return ["--ple", path + ".ple"] if os.path.exists(path + ".ple") else []


def engine(path, kind):
    """The engine for such a model: x86-64 has Qwen's mixtures of experts in a build of their own, beside the other."""
    return path + "-qwen35" if kind in MIXES and os.path.exists(path + "-qwen35") else path


def small(kind, path):
    """A small file of KINDS or MIXES at path, and its table, if it has one, at path.ple."""
    def template(name):
        with open(os.path.join(HERE, "../aarch64/tests/%s_chat_template.jinja" % name), "rb") as f:
            return f.read()
    rng, rows = np.random.default_rng(7), None
    if kind.startswith("qwen4"):
        blob, rows, width = gen_qwen4_gguf.build(rng, template("qwen4"), G.vocabulary(np.random.default_rng(7), q35=True), **MIXES[kind])
    elif kind == "deepseek":
        blob, rows, width = gen_deepseek_gguf.build(rng, **DEEP)
    elif kind in MIXES:
        blob = mix(**MIXES[kind])
    elif kind in GEMMAS:
        blob = gemma_test.build(rng, **GEMMAS[kind])
    elif kind == "gpt-oss":
        blob = gptoss_test.build(rng, **MOE)
    else:
        blob = G.build(np.random.default_rng(3), template("qwen3"), shape=SHAPE, mtypes=KINDS[kind])[0]
    write(path, blob)
    if rows is not None:
        write(path + ".ple", gen_qwen4_gguf.build_ple(np.random.default_rng(8), rows, width, G.T_Q8_0))


def mix(seed=7, **kw):
    """One of Qwen's mixtures of experts (MIXES)."""
    name = "qwen3_" if kw.get("q3m") else "qwen3next_" if kw.get("nxt") else "qwen36_"
    with open(os.path.join(HERE, "../aarch64/tests/%schat_template.jinja" % name), "rb") as f:
        rng = np.random.default_rng(seed)
        return gen_moe_gguf.build(rng, f.read(), vocab=G.vocabulary(rng, q35=name == "qwen36_"), **kw)


def runs(kind):
    """Does this machine split such a model?  FP4 experts on x86-64 need AVX-512 VNNI."""
    if kind not in ("gpt-oss", "deepseek") or platform.machine() != "x86_64":
        return True
    with open("/proc/cpuinfo") as f:
        return "avx512_vnni" in f.read()


def pair():
    """The two ends of a TCP connection on this machine."""
    with socket.create_server(("127.0.0.1", 0)) as s:
        a = socket.create_connection(s.getsockname())
        b = s.accept()[0]
    for x in (a, b):
        x.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return a, b


def flipped(at, seen=None):
    """The two ends of a line that changes one bit: that of byte `at` from the first end to the second.  seen: the bytes that went by are added there"""
    (a, x), (y, b) = pair(), pair()

    def way(src, dst, bad):
        n = 0
        while d := src.recv(1 << 16):
            if bad and n <= at < n + len(d):
                d = d[:at - n] + bytes([d[at - n] ^ 4]) + d[at - n + 1:]
            n += len(d)
            if seen is not None:
                seen[0] += len(d)
            dst.sendall(d)
        dst.shutdown(socket.SHUT_WR)

    def carry(*job):
        try:
            way(*job)
        except OSError:                         # an end that is gone
            for s in job[:2]:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
    for job in ((x, y, True), (y, x, False)):
        threading.Thread(target=carry, args=job, daemon=True).start()
    return a, b


def start(cmd, n, args, line=pair):
    """n engines, joined; args(p): the arguments of engine p; line(): the two ends of a connection."""
    ends = {}
    for p in range(n):
        for q in range(p + 1, n):
            ends[p, q], ends[q, p] = line()
    out = []
    for p in range(n):
        fds = [ends[p, q].fileno() for q in range(n) if q != p]
        more = ["--split", "%d/%d:%s" % (p + 1, n, ",".join(map(str, fds)))] if n > 1 else []
        out.append(subprocess.Popen(cmd + args(p) + more, pass_fds=fds, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    for s in ends.values():
        s.close()
    return out


def finish(ps, limit=120):
    """(status, stdout, stderr) of each."""
    end, out = time.time() + limit, []
    for p in ps:
        try:
            o, e = p.communicate(timeout=max(end - time.time(), 0.1))
        except subprocess.TimeoutExpired:
            for q in ps:
                q.kill()
            o, e = p.communicate()
            e += b" (still running after %d s: stopped)" % limit
        out.append((p.returncode, o, e.decode(errors="replace")))
    return out


def begun(seen, limit=60):
    """Waits until the engines have exchanged rows for a while (--split-wait doesn't count before all have loaded)."""
    end = time.time() + limit
    while seen[0] < 1 << 20 and time.time() < end:
        time.sleep(0.01)
    return seen[0] >= 1 << 20


def anon(cmd, n, args):
    """The most memory of its own (not mapped files) that each of n joined engines had, in MB."""
    ps, top = start(cmd, n, args), [0] * n
    while any(p.poll() is None for p in ps):
        for i, p in enumerate(ps):
            try:
                with open("/proc/%d/status" % p.pid) as f:
                    top[i] = max([top[i]] + [int(l.split()[1]) / 1000 for l in f if l.startswith("RssAnon")])
            except (OSError, ValueError):
                pass
        time.sleep(0.005)
    return top if all(r[0] == 0 for r in finish(ps)) else None


def uncounted(ps, size):
    """Has each engine a mapping of its own of so many bytes that the kernel doesn't count as taken?"""
    good = [False] * len(ps)
    while any(p.poll() is None for p in ps) and not all(good):
        for i, p in enumerate(ps):
            try:
                with open("/proc/%d/smaps" % p.pid) as f:
                    text = f.read()
            except OSError:
                continue
            large = 0
            for l in text.split("\n"):
                if l.startswith("Size:"):
                    large = int(l.split()[1]) * 1024
                if l.startswith("VmFlags:") and large >= size and " nr" in l:
                    good[i] = True
        time.sleep(0.01)
    finish(ps)
    return all(good)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--machines", default="2,3,4")
    ap.add_argument("--only", default="", help="the kinds of model with this, or one of these, in their names (a,b)")
    a = ap.parse_args()
    cmd, bad = shlex.split(a.run) + [a.bin], []
    tpl36, a64 = open(os.path.join(HERE, "../aarch64/tests/qwen36_chat_template.jinja"), "rb").read(), "a64" in a.bin   # (on x86-64 another build has this family)
    tpl = open(os.path.join(HERE, "../aarch64/tests/qwen3_chat_template.jinja"), "rb").read()
    q35 = "qwen35" in a.bin
    kinds = MIXES if q35 else {**KINDS, **MIXES} if a64 else KINDS

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        bad.extend([] if ok else [what])

    with tempfile.TemporaryDirectory(prefix="split-") as tmp:
        def args(path, name, all_logits=False, more=()):
            ids = ",".join(map(str, IDS))
            tail = ["-n", "0", "--dump-all-logits"] if all_logits else ["-n", "8", "--dump-logits"]
            return lambda p: ["-m", path, *table(path), "--tokens", ids, "--exact", "-c", "1024", "-t", str(1 + p)] + tail + [os.path.join(tmp, "%s.%d" % (name, p))] + list(more)

        def outputs(name, res):
            return [(r[0], r[1], open(os.path.join(tmp, "%s.%d" % (name, p)), "rb").read() if r[0] == 0 else r[2][-300:]) for p, r in enumerate(res)]

        paths = {}
        for kind in kinds:
            if not any(o in kind for o in a.only.split(",")):
                continue
            if not runs(kind):
                print("  -  %s: not on this processor" % kind)
                continue
            path = paths[kind] = os.path.join(tmp, kind + ".gguf")
            small(kind, path)
            ways = [("every logit of a prompt", dict(all_logits=True)), ("in chunks, 8 tokens written", {}), ("a token at a time, 8 written", dict(more=["--no-batch"]))]
            if not a64 and (kind in MIXES or "26b" in kind):        # experts have other jobs there
                ways += [("with --kernel avx2", dict(more=["--kernel", "avx2"])), ("with --kernel avx2, a token at a time", dict(more=["--kernel", "avx2", "--no-batch"]))]
            for label, kw in ways:
                want = outputs("one", finish(start(cmd, 1, args(path, "one", **kw))))[0]
                check(want[0] == 0 and len(want[2]) > 1000, "%s, %s: one engine%s" % (kind, label, "" if want[0] == 0 else ": " + str(want[2])))
                for n in map(int, a.machines.split(",")):
                    res = finish(start(cmd, n, args(path, "many", **kw)))
                    got = outputs("many", res)
                    off = [p for p, g in enumerate(got) if g != want]
                    stats = re.search(r"split  : .*", res[0][2])
                    check(not off and stats is not None, "%s, %s: %d engines%s" % (kind, label, n, "; " + stats.group(0)[9:] if stats and not off else ": engines %s differ: %s" % (
                        off, [got[p][2] if got[p][0] else "other bytes" for p in off])))

        first, mixed = next(iter(paths.values())), "deepseek" in paths
        seen = [0]
        ps = start(cmd, 3, lambda p: args(first, "gone")(p) + ["-n", "800"], lambda: flipped(-1, seen))
        running = begun(seen) and ps[2].poll() is None
        ps[2].kill()
        res = finish(ps, 20)
        check(running and all(r[0] == 1 and "machine 3 ended" in r[2] or "ended, or it is out of step" in r[2] for r in res[:2]), "a machine that stops: the others end with a line (%s)" % res[0][2].strip().split("\n")[-1])
        # nothing that a clock decides may change the passes: guess-ahead is off, though this text repeats
        again = lambda p: ["-m", first, *table(first), "--tokens", ",".join(map(str, IDS[:9] * 9)), "--exact", "-c", "1024", "-t", str(1 + p), "-n", "40"]
        seen = {(r[0], (re.search(r"(\d+) exchanges", r[2]) or [0, r[2][-200:]])[1]) for _ in range(6) for r in finish(start(cmd, 2, again), 60)}
        check(len(seen) == 1 and next(iter(seen))[0] == 0, "six runs of a text that repeats: the same exchanges on both machines (%s)" % sorted(seen))
        seen = [0]
        ps = start(cmd, 2, lambda p: args(first, "hang")(p) + ["-n", "800", "--split-wait", "2"], lambda: flipped(-1, seen))
        running = begun(seen) and ps[1].poll() is None
        ps[1].send_signal(signal.SIGSTOP)
        t = time.time()
        res = finish(ps[:1], 20)
        took = time.time() - t
        ps[1].kill()
        finish(ps[1:], 5)
        check(running and res[0][0] == 1 and "nothing has moved for a while (--split-wait) between this machine and machine 2;" in res[0][2] and took < 10,
              "a machine that hangs: --split-wait 2 ends the other after %.1f s" % took)
        # one bit changed on the way: in the greeting (96 bytes), the five numbers behind it (16 each: shape, steering, context), a header, its sum, the rows of a short exchange and of a long one
        for at, line in ((3, "another model"), (20, "was given another model"), (49, "another context length"), (57, "was given a secret"),
                         (97, "out of step"), (177, "out of step"), (185, "changed on their way"), (190, "other tokens than here"), (192, "changed on their way"), (5001, "changed on their way"), (300007, "changed on their way"), (900001, "changed on their way")):
            if at > 192 and not mixed:          # (longer exchanges than the other files have)
                continue
            res = finish(start(cmd, 2, args(paths["deepseek"] if mixed else first, "flip"), lambda: flipped(at)), 60)
            check([r[0] for r in res] == [1, 1] and line in res[1][2], "a bit of byte %d changed: %s; status %s" % (at, res[1][2].strip().split("\n")[-1][-140:], [r[0] for r in res]))
        ids = ["--split-model", "0123456789abcdefABCDEF" + "5" * 42], ["--split-model", "0123456789abcdefABCDEF" + "5" * 41 + "4"], []
        for a0, a1, good in ((0, 0, True), (0, 1, False), (0, 2, False), (2, 1, False)):
            res = finish(start(cmd, 2, lambda p: args(first, "ids")(p) + ids[(a0, a1)[p]]), 60)
            check(all(r[0] == 0 if good else r[0] == 1 and "was given another model" in r[2] for r in res), "--split-model: %s" % ("the same" if good else "another one, or none, is refused"))
        for v in ("5" * 63, "5" * 65, "5" * 63 + "g", "", "5" * 63 + "/", "5" * 63 + "`"):
            r = finish(start(cmd, 2, lambda p: args(first, "ids")(p) + ["--split-model", v]), 20)
            check(all(x[0] == 1 and "--split-model wants" in x[2] for x in r), "--split-model %r is refused" % v[-3:])
        other = os.path.join(tmp, "other.gguf")
        with open(other, "wb") as f:
            f.write(mix(**dict(MIX, dim=512)) if q35 else G.build(np.random.default_rng(3), tpl, shape=(512, 512, 2, 8, 4, 128))[0])
        res = finish(start(cmd, 2, lambda p: args((first, other)[p], "two")(p)), 20)
        check(all(r[0] == 1 and "another model" in r[2] for r in res), "two models: both refuse")
        if q35 or a64:
            dense = os.path.join(tmp, "dense35.gguf")
            with open(dense, "wb") as f:
                f.write(G.build35(np.random.default_rng(7), tpl36))
            res = finish(start(cmd, 2, args(dense, "dense")), 20)
            check(all(r[0] == 78 and "are split yet" in r[2] for r in res), "a dense Qwen3.5: refused, for good")
        if not q35:
            e2b = os.path.join(tmp, "e2b.gguf")
            write(e2b, gemma_test.build(np.random.default_rng(7), **E2B))
            res = finish(start(cmd, 2, args(e2b, "e2b")), 20)
            check(all(r[0] == 78 and "are split yet" in r[2] for r in res), "Gemma 4 with a small embedding for each layer (E2B, E4B): refused, for good%s" % ("" if res[0][0] == 78 else " " + str(res)[-300:]))
        # processors that differ: a dense model runs, a mixture is refused at the start where the experts go two ways
        for kind in [] if a64 else [k for k in ("q8_0", "gemma4 26b", "gemma4 31b", "qwen3.6", "qwen4") if k in paths]:
            own = finish(start(cmd, 1, args(paths[kind], "one")))[0][2]
            if "vnni" not in own and "amx" not in own:
                continue
            mixed_cpus = lambda p: args(paths[kind], "cpus")(p) + ["-t", ("2", "5")[p]] + (["--kernel", "avx2"] if p else [])
            res = finish(start(cmd, 2, mixed_cpus), 20)
            if kind in ("q8_0", "gemma4 31b"):
                check([r[0] for r in res] == [0, 0] and res[0][1] == res[1][1], "%s, machines with and without AVX-512: one text" % kind)
            else:
                check(all(r[0] == 1 and "all with AVX-512 VNNI, or none" in r[2] for r in res), "%s, machines with and without AVX-512: refused at the start (%s)" % (kind, res[0][2].strip().split("\n")[-1][-120:]))
        big = os.path.join(tmp, "big.gguf")
        dim, hidden, layers = 1024, 6144, 5
        with open(big, "wb") as f:
            f.write(G.build(np.random.default_rng(3), tpl, shape=(dim, hidden, layers, 8, 4, 128))[0])
        rows = layers * 1.0625 * dim * (2 * dim + dim + 3 * hidden) / 1e6     # q, k and v, output, gate, up and down
        moe = dict(dim=512, heads=8, kvh=2, hd=64, layers=2, experts=32, used=3, ffn=1536, window=20)
        moe_rows = 2 * 32 * 3 * 512 * 1536 * 17 / 32 / 1e6
        if not a.run and mixed:                 # (under an emulator the memory is the emulator's)
            with open(os.path.join(tmp, "bigmoe.gguf"), "wb") as f:
                f.write(gptoss_test.build(np.random.default_rng(7), **moe))
            whole, part = (anon(cmd, n, args(os.path.join(tmp, "bigmoe.gguf"), "many", more=["-n", "60"])) for n in (1, 4))
            saved = part and whole and min(whole[0] - m for m in part)
            check(bool(saved) and saved > 0.8 * moe_rows * 3 / 4, "memory: gpt-oss, 4 engines %s MB, one %s MB; at most %.0f of the experts' %.0f MB can go" % (
                " ".join("%.0f" % m for m in part or []), "%.0f" % whole[0] if whole else "?", moe_rows * 3 / 4, moe_rows))
            deep = dict(DEEP, heads=32, qr=1024, orank=64, experts=32, ffn=1536, ratios=(0, 1), kv_from=(1,), index_from=(1,), cand_from=-1, engram=())
            deep_rows = 2 * (32 * 3 * 512 * 1536 * 17 / 32 + 1.0625 * 1024 * 32 * 512) / 1e6        # the experts, attn_q_b
            with open(os.path.join(tmp, "bigdeep.gguf"), "wb") as f:
                f.write(gen_deepseek_gguf.build(np.random.default_rng(7), **deep)[0])
            whole, part = (anon(cmd, n, args(os.path.join(tmp, "bigdeep.gguf"), "many", more=["-n", "60"])) for n in (1, 4))
            saved = part and whole and min(whole[0] - m for m in part)
            check(bool(saved) and saved > 0.8 * deep_rows * 3 / 4, "memory: DeepSeek V4.1, 4 engines %s MB, one %s MB; at most %.0f of the rows' %.0f MB can go" % (
                " ".join("%.0f" % m for m in part or []), "%.0f" % whole[0] if whole else "?", deep_rows * 3 / 4, deep_rows))
        if not a.run and kinds is not KINDS:
            large = dict(MIX, layers=2, interval=2, E=32, F=1536)
            exps = 2 * 32 * 3 * 768 * 1536 * 17 / 16 / 1e6
            with open(os.path.join(tmp, "bigmix.gguf"), "wb") as f:
                f.write(mix(**large))
            whole, part = (anon(cmd, n, args(os.path.join(tmp, "bigmix.gguf"), "many", more=["-n", "60"])) for n in (1, 4))
            saved = part and whole and min(whole[0] - m for m in part)
            check(bool(saved) and saved > 0.8 * exps * 3 / 4, "memory: Qwen3.6, 4 engines %s MB, one %s MB; at most %.0f of the experts' %.0f MB can go" % (
                " ".join("%.0f" % m for m in part or []), "%.0f" % whole[0] if whole else "?", exps * 3 / 4, exps))
        if not a.run and not q35:
            check(uncounted(start(cmd, 2, args(big, "many", more=["-n", "120"])), rows * 1e6),
                  "memory: the kernel doesn't count the other machines' rows (MAP_NORESERVE): it refuses a model larger than this machine's memory otherwise")
            whole = anon(cmd, 1, args(big, "one", more=["-n", "120"]))
            for n in map(int, a.machines.split(",")):
                part = anon(cmd, n, args(big, "many", more=["-n", "120"]))
                saved = part and whole and min(whole[0] - m for m in part)
                check(bool(saved) and saved > 0.8 * rows * (1 - 1 / n), "memory: %d engines %s MB, one %s MB; at most %.0f of the rows' %.0f MB can go" % (
                    n, " ".join("%.0f" % m for m in part or []), "%.0f" % whole[0] if whole else "?", rows * (1 - 1 / n), rows))
        for v in ("0/2:5", "3/2:5", "1/2", "1/2:", "1/1:", "1/9:1,2,3,4,5,6,7,8", "x", "1/2:3,4", "1/2:3x"):
            r = finish([subprocess.Popen(cmd + args(first, "bad")(0) + ["--split", v], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)], 20)[0]
            check(r[0] == 1 and "--split wants" in r[2], "--split %s is refused" % v)
    print("split: %s" % ("%d failed" % len(bad) if bad else "one engine's bytes"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
